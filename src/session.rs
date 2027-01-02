//! Live recognition: the logic of the web demo's worker (asr/tinyzipf/web/demo_template.html).
//!
//! One streaming pass (320 ms chunks) over all the audio gives the live text; the "open" region (after the last
//! frozen sentence) is re-decoded with full context at every short pause and every 0.32 s of new audio (less often on a
//! slow device), with left context before it. Speech / silence: Silero VAD. A sentence ends when the model's
//! end-of-turn head says the speaker has finished (read at 0.24 s of silence, from a second pass over the turn; a "no"
//! again at 0.48 s), after 3 s of silence anyway, or when the re-decode writes . ? ! and the next sentence has already
//! started; `finish` freezes everything (the last sentence's end: see `close_last`). The language is fixed for the
//! session: to change it, start another one.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::model::Token;

#[cfg(not(feature = "std"))]
use crate::compat::F64Ext;
use crate::text::{W, balance_quotes, cap, end_mark, ends_at, is_end, norm, show_quotes, since, spans, split_word, trim_trail, units, words};
use crate::vad::{CHUNK, VadState};
use crate::{Event, Models, Options, Word};

pub(crate) const SR: i64 = 16000;
/// 40 ms frames: the unit of all cuts and of the VAD flags.
pub(crate) const FR: i64 = 640;
/// Left context of every re-decode.
const CTX: i64 = 4 * SR;
/// Frames of quiet that count as a pause (0.32 s).
const PAUSE: i64 = 8;
/// Silence the end-of-turn head is asked after (0.24 s).
pub(crate) const PAD: i64 = 6;
/// Re-decode at least this often (0.32 s) while there is new audio: the stream's words are often corrected by the
/// re-decode, so this is how soon the right word shows. A slow device re-decodes less often: the gap after each one is
/// twice its time (at most ~1/3 of real time).
const REFRESH: i64 = 5120;
/// Frames of speech (0.2 s) a re-decode waits for when a sound begins.
const ONSET: usize = 5;
/// Frames of speech (0.4 s) behind words that stay when the next re-decode writes nothing.
const HEARD: usize = 10;
/// Audio a re-decode must have heard after a sentence end it writes before that sentence is frozen (s).
const SURE: f64 = 1.5;
/// Small timing skew allowed for the first word after a committed sentence.
const CUT_SKEW: f64 = 0.25;
/// Re-decoded length that forces a cut at the longest pause.
pub(crate) const CAP: i64 = 20 * SR;
/// Silence after the audio of a full pass (the model writes the last word only once it has heard some).
pub(crate) const TAIL: usize = 12800;
/// Minimum leading silence frames (0.32 s) before the first speech of a full pass (unpadded starts and tight
/// post-EOU cuts otherwise drop leading words or return empty).
const LEAD_MIN: usize = 8;

/// A re-decoded region that has passed the bound with no word written on it: the VAD hears speech the model writes
/// nothing on (a language the model does not have, a noise it takes for speech), so no cut ever comes and the region
/// would grow for the whole session.
fn silent_past_bound(dec_len: i64, words: usize) -> bool {
    dec_len > CAP && words == 0
}

pub struct Session<'m> {
    m: &'m Models,
    opt: Options,
    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    t_start: std::time::Instant,
    lang: usize, // its place among the model's languages
    stream: crate::model::Stream<'m>,
    stoks: Vec<Token>,
    pending: Vec<f32>, // input not making a whole frame yet
    aud: Vec<f32>,     // kept audio, whole frames
    vf: Vec<bool>,     // their voiced flags
    last_end: f64,     // end of the last committed word (s)
    aud0: i64,         // sample of aud[0]
    pos: i64,          // samples received (whole frames)
    open0: i64,
    open: Vec<W>,
    sure: Vec<W>, // the words of `open` that the re-decode before it wrote too
    heard: usize, // frames of speech the last re-decode that wrote words had
    full_at: i64,
    full_dirty: bool,
    open_greedy: bool, // true when `open` came from a low_cpu pass (beam < opt.beam or skipped ctx_graph)
    quiet: i64,
    vbuf: Vec<f32>,
    vst: VadState,
    v_on: bool,
    spoke: bool,
    eou: bool,
    turn0: i64,
    gap: f64,
    ctx_len: i64,
    ended: bool,
    ntok: usize,
    dec_len: i64,
    last_shown: String,
    finished: bool,
    ev: Vec<Event>,
    unfinished: bool, // in a pause the end-of-turn head says the speaker goes on after
    skip_stream: bool, // second-pass only (enabled dynamically when falling behind)
    stream_secs: f64,  // cumulative wall time spent in stream.accept()
    stream_aud: i64,   // cumulative samples passed to stream.accept()
    open_ends: Vec<(f64, String)>, // sentence ends the last re-decode wrote (end s, word)
    prev_ends: Vec<(f64, String)>, // and the one before it
    last_frozen: Vec<(f64, String)>, // last few frozen words (end s, norm) to dedup late stream tail after freeze
    committed: Vec<Vec<Word>>, // kept only when tinypar is set, to format with full context at finish()
    ctx_graph: Option<crate::context::ContextGraph>, // context biasing for full-context re-decodes
    close_eou: Option<bool>, // EOU head decision from close_last() when embedded PnC is active
}

impl<'m> Session<'m> {
    /// `lang`: the one language to recognize in: a code of [`Models::langs`], or a plain language the model has variants
    /// of ("uz": its first, "uz-Latn"). No language (""), a list, or a language the model does not have is an
    /// error: to choose among several, run [`crate::lid::Model::detect`] first and pass its answer.
    pub fn new(m: &'m Models, lang: &str, mut opt: Options) -> Result<Session<'m>, String> {
        let lang = m.one_lang(lang)?;
        opt.beam = opt.beam.clamp(1, crate::model::MAX_BEAM);
        Ok(Session {
            m,
            #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
            t_start: std::time::Instant::now(),
            opt,
            lang,
            stream: m.asr.stream(lang),
            stoks: Vec::new(),
            pending: Vec::new(),
            aud: Vec::new(),
            vf: Vec::new(),
            last_end: 0.0,
            aud0: 0,
            pos: 0,
            open0: 0,
            open: Vec::new(),
            sure: Vec::new(),
            heard: 0,
            full_at: 0,
            full_dirty: false,
            open_greedy: false,
            quiet: 0,
            vbuf: Vec::new(),
            vst: VadState::new(),
            v_on: false,
            spoke: false,
            eou: false,
            turn0: 0,
            gap: 0.0,
            ctx_len: 0,
            ended: true,
            ntok: 0,
            dec_len: 0,
            last_shown: String::new(),
            finished: false,
            ev: Vec::new(),
            unfinished: false,
            skip_stream: false,
            stream_secs: 0.0,
            stream_aud: 0,
            open_ends: Vec::new(),
            prev_ends: Vec::new(),
            last_frozen: Vec::new(),
            committed: Vec::new(),
            ctx_graph: None,
            close_eou: None,
        })
    }

    /// Bias full-context re-decodes toward rare / OOV words automatically extracted from prioritized raw text sources
    /// `(text, weight)`. Pass `score <= 0.0` for [`crate::DEFAULT_CONTEXT_SCORE`], or empty `sources` to clear.
    pub fn set_context(&mut self, sources: &[(&str, f32)], score: f32) {
        if sources.is_empty() || sources.iter().all(|(s, w)| s.trim().is_empty() || *w <= 0.0) {
            self.ctx_graph = None;
            return;
        }
        self.ctx_graph = self.m.asr.build_context(self.lang, sources, score);
    }

    /// Bias full-context re-decodes toward explicit hotword phrases. Pass empty `phrases` to clear.
    /// Phrases that encode to a single BPE token (short acronyms, fillers) are kept as given.
    /// At most [`crate::MAX_CONTEXT_PHRASES`] are used, the first ones.
    pub fn set_context_phrases(&mut self, phrases: &[&str], score: f32) {
        if phrases.is_empty() {
            self.ctx_graph = None;
            return;
        }
        self.ctx_graph = self.m.asr.build_context_phrases(self.lang, phrases, score);
    }

    /// The session's language: the model's own code for the one given.
    pub fn lang(&self) -> &str {
        self.m.code(self.lang)
    }

    /// Feed 16 kHz audio (any length); returns what changed.
    pub fn push(&mut self, x: &[f32]) -> Vec<Event> {
        let m = self.m;
        m.with_threads(|| self.push_here(x))
    }

    fn push_here(&mut self, mut x: &[f32]) -> Vec<Event> {
        if self.finished {
            return Vec::new();
        }
        // a frame at a time: a large push is not copied whole
        while self.pending.len() + x.len() >= FR as usize {
            let (a, b) = x.split_at(FR as usize - self.pending.len());
            let mut f = core::mem::take(&mut self.pending);
            f.extend_from_slice(a);
            self.frame(&f);
            f.clear();
            self.pending = f;
            x = b;
        }
        self.pending.extend_from_slice(x);
        core::mem::take(&mut self.ev)
    }

    /// End of audio: everything is frozen (the last `Commit`), then nothing more happens.
    #[cold]
    pub fn finish(&mut self) -> Vec<Event> {
        let m = self.m;
        m.with_threads(|| self.finish_here())
    }

    fn finish_here(&mut self) -> Vec<Event> {
        if self.finished {
            return Vec::new();
        }
        if !self.pending.is_empty() {
            let rest = core::mem::take(&mut self.pending);
            self.frame(&rest);
        }
        self.finished = true;
        if !self.skip_stream {
            self.stoks.extend(self.stream.finish());
        }
        self.redecode(true);
        self.close_last();
        self.commit(true);
        self.stoks.clear();
        self.display();
        if let Some(ref para) = self.m.para {
            let pieces = core::mem::take(&mut self.committed);
            let total_chars: usize = pieces.iter().map(|ws| crate::tinypar::ParaState::split_texts(ws).iter().map(|s| s.chars().count()).sum::<usize>()).sum();
            if pieces.len() >= 2 && total_chars >= crate::tinypar::MIN_PARA_CHARS {
                let formatted = para.format_all(pieces, self.m.code(self.lang));
                self.ev.push(Event::Replace(formatted));
            }
        }
        core::mem::take(&mut self.ev)
    }

    fn now(&self) -> Option<f64> {
        if let Some(c) = &self.opt.clock {
            return Some(c());
        }
        // std::time::Instant panics on wasm32-unknown-unknown: the browser passes its clock
        #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
        return Some(self.t_start.elapsed().as_secs_f64());
        #[cfg(not(all(feature = "std", not(target_arch = "wasm32"))))]
        None
    }

    /// Words out with the given texts, timed by [`spans`] from `from` (s).
    fn out(&self, ws: &[W], texts: impl Iterator<Item = String>, from: f64) -> Vec<Word> {
        let f0 = self.aud0 / FR;
        // the given texts (capitals) on the words; Khmer words cut into timed syllables, Chinese into characters
        let mut ws: Vec<W> = ws.iter().zip(texts).map(|(w, text)| W { w: text, ..w.clone() }).collect();
        ws = units(ws, self.m.asr.langs[self.lang].units);
        // a word may stay on screen longer than its audio is kept: the frames dropped were quiet
        let sp = spans(&ws, from, |f| if f < f0 { Some(false) } else { self.vf.get((f - f0) as usize).copied() });
        ws.into_iter().zip(sp).map(|(w, (start, end))| Word { text: show_quotes(w.w, &self.m.asr.langs[self.lang]), start, end, join: w.join }).collect()
    }

    fn stream_words(&self) -> Vec<W> {
        words(&self.m.asr.pieces, &self.stoks, 0.0)
    }

    /// Frames [a, b) of the kept buffer, with their voiced flags. Clamped: at a sentence end the current frame's
    /// flag is not stored yet (it then counts as unvoiced).
    fn frames(&self, a: i64, b: i64) -> (&[f32], &[bool]) {
        let f0 = self.aud0 / FR;
        let (na, nv) = (self.aud.len() / FR as usize, self.vf.len());
        let (i, j) = ((a - f0) as usize, ((b - f0) as usize).min(na));
        (&self.aud[i * FR as usize..j * FR as usize], &self.vf[i.min(nv)..j.min(nv)])
    }

    /// Samples [a, b) from the kept buffer.
    fn audio(&self, a: i64, b: i64) -> &[f32] {
        let lo = (a - self.aud0).clamp(0, self.aud.len() as i64) as usize;
        let hi = (b - self.aud0).clamp(lo as i64, self.aud.len() as i64) as usize;
        &self.aud[lo..hi]
    }

    /// Drop the first k frames of the kept buffer.
    fn drop_front(&mut self, k: usize) {
        self.aud.drain(..k * FR as usize);
        self.vf.drain(..k.min(self.vf.len()));
        self.aud0 += k as i64 * FR;
    }

    /// Keep only the audio a re-decode can still need (open region + left context).
    fn trim(&mut self) {
        let keep = (self.open0 - CTX).max(0);
        let k = ((keep - self.aud0) / FR).max(0) as usize;
        let k = k.min(self.aud.len() / FR as usize);
        self.drop_front(k);
        // stream tokens before that too, up to a word start (the words after it come out the same)
        let first = |t: &Token| t.frame as i64 * FR >= keep;
        let word = |t: &Token| self.m.asr.pieces.get(t.id as usize).is_some_and(|p| p.starts_with('▁'));
        if let Some(j) = self.stoks.iter().position(first).and_then(|i| (1..=i).rev().find(|&j| word(&self.stoks[j]))) {
            self.stoks.drain(..j);
            self.ntok = self.ntok.saturating_sub(j);
        }
    }

    /// Capital after . ? ! (the re-decode sees the frozen sentence as left context and often continues it in
    /// lowercase).
    fn cap_first(&self, ws: &[W]) -> Vec<Word> {
        self.out(ws, ws.iter().enumerate().map(|(i, w)| if i == 0 && self.ended { cap(&w.w, &self.m.asr.langs[self.lang]) } else { w.w.clone() }), self.last_end)
    }

    fn pnc(&self) -> Option<&'m crate::tpnc::Tpnc> {
        self.m.asr.pnc.as_ref().filter(|p| p.applies_to(self.m.code(self.lang)))
    }

    /// The live tail: the stream's words the re-decode did not write.
    fn tail(&self) -> Vec<W> {
        // stream words after the last word the re-decode wrote (not after the audio it saw: if it wrote nothing for
        // the end, the stream's words stay)
        let o0 = self.open0 as f64 / SR as f64;
        let after = self.open.last().map(|w| w.te + 0.04);
        let mode = self.m.asr.langs[self.lang].units;
        let mut tw = display_tail(self.stream_words(), mode, o0, after);
        dedup_stream_tail(&mut tw, &self.open, &self.last_frozen);
        tw
    }

    /// Frozen words go out once (commit); the open region and the live tail on every change.
    #[cold]
    fn display(&mut self) {
        let tw = self.tail();
        let pnc_live = if self.opt.low_cpu { None } else { self.pnc() };
        let mut open = if pnc_live.is_some() {
            self.out(&self.open, self.open.iter().map(|w| w.w.clone()), self.last_end)
        } else {
            self.cap_first(&self.open)
        };
        let from = open.last().map_or(self.last_end, |w| w.end as f64); // the tail goes on after the open words
        let mut tail: Vec<Word> = self.out(&tw, tw.iter().map(|w| w.w.clone()), from);
        if pnc_live.is_none() && self.open.is_empty() && self.ended {
            if let Some(w) = tail.iter_mut().find(|w| w.text.chars().any(|c| c.is_alphanumeric())) {
                w.text = cap(&w.text, &self.m.asr.langs[self.lang]);
            }
        }
        let mut key = String::new();
        for w in open.iter().chain([Word { text: "\0".into(), start: 0.0, end: 0.0, join: false }].iter()).chain(&tail) {
            key.push_str(&w.text);
            key.push(' ');
        }
        if self.unfinished {
            key.push('\x01');
        }
        if key != self.last_shown {
            self.last_shown = key;
            if let Some(pnc) = pnc_live {
                let n_open = open.len();
                if n_open + tail.len() > 0 {
                    let mut combined = open;
                    combined.extend(tail);
                    pnc.apply_words_with_options(
                        &mut combined,
                        crate::tpnc::TpncOptions {
                            is_eou: Some(false),
                            streaming: true,
                            allow_open_quotes: true,
                            use_timestamps: false,
                            trailing_silence_s: 0.0,
                            emit_quotes: true,
                            suppress_whole_utt_quotes: true,
                        },
                    );
                    tail = combined.split_off(n_open);
                    open = combined;
                    open.retain(|w| !w.text.is_empty());
                    tail.retain(|w| !w.text.is_empty());
                }
            }
            // a pause the end-of-turn head says the speaker goes on after: "..." on the last word shown (no mark or a
            // plain full stop) until speech comes back; shown only, never committed
            let lang = &self.m.asr.langs[self.lang];
            if let Some(w) = if tail.is_empty() { open.last_mut() } else { tail.last_mut() }.filter(|w| self.unfinished && open_end(&w.text, lang)) {
                w.text = close(&w.text, false, lang);
            }
            self.ev.push(Event::Partial { open, tail });
        }
    }

    fn redecode(&mut self, final_pass: bool) {
        // left context, by how the last sentence was cut: none after an end of utterance, 1 s after a dot inside a
        // re-decode, 4 s after a forced cut mid-sentence
        let a = self.aud0.max(self.open0 - self.ctx_len) / FR;
        let b = self.pos / FR; // frames (cuts and the buffer are frame aligned)
        if b * FR - self.open0 < SR / 5 {
            return;
        }
        // A late full stop can trigger a refresh even after the last sentence was frozen.
        // Don't decode an empty pause as another sentence, including at finish. A word
        // from the stream is enough to keep short speech the VAD might have missed.
        if skip_silent_redecode(self.spoke, &self.open, || self.tail()) {
            self.full_dirty = false;
            self.ntok = self.stoks.len();
            return;
        }
        let (x, map) = {
            let (fr, v) = self.frames(a, b);
            compress(fr, v, a)
        };
        self.dec_len = map.len() as i64 * FR;
        if map.is_empty() {
            return;
        }
        let t0 = self.now();
        // the search on this thread: other threads sleep through its small steps (fewer cycles, a few ms later);
        // in low_cpu mode, mid-sentence live refreshes use greedy (beam 1) without context biasing (it needs a beam),
        // while sentence-end / finish use opt.beam
        let (beam, use_ctx) = redecode_mode(self.opt.low_cpu, final_pass, self.opt.beam, self.ctx_graph.is_some());
        let ctx = if use_ctx { self.ctx_graph.as_ref() } else { None };
        let tk = self.m.asr.full(&x, self.lang, beam, true, ctx);
        let secs = match (t0, self.now()) {
            (Some(a), Some(b)) => b - a,
            _ => x.len() as f64 / SR as f64 * self.opt.decode_rtf as f64,
        };
        if !self.skip_stream && x.len() >= SR as usize {
            let rtf = secs / (x.len() as f64 / SR as f64);
            if rtf > 0.45 {
                self.skip_stream = true;
                self.stoks.clear();
            }
        }
        let mult = if self.skip_stream { 1.5 } else if self.opt.low_cpu { 3.0 } else { 2.0 };
        self.gap = mult * secs * SR as f64;
        // output frames are 40 ms = one input frame: back to the original timeline
        let tk: Vec<Token> = tk.iter().map(|t| Token { frame: map[(t.frame as usize).min(map.len() - 1)] as u32, ..*t }).collect();
        let all = words(&self.m.asr.pieces, &tk, 0.0);
        let prev = core::mem::take(&mut self.open);
        // the left context's own words are dropped
        let o0 = self.open0 as f64 / SR as f64 - 0.02;
        let mut open = without_context(all, o0, &self.last_frozen, prev.first());
        // a re-decode never takes away words that two in a row wrote: if it wrote fewer words than the last one, those
        // before its first word stay. A word only one of them wrote goes: over the first moments of a sound the model
        // often guesses words nobody said, and the next re-decode, hearing more, writes others. One that writes nothing at
        // all says nothing about them (the model goes blank on some short sentences): they stay, if they came from
        // enough speech
        let wrote = !open.is_empty();
        let near = |w: &W, l: &[W]| l.iter().any(|o| (o.te - w.te).abs() < 0.5 && norm(&o.w) == norm(&w.w));
        if open.len() < prev.len() {
            let t1 = open.first().map_or(f64::INFINITY, |w| w.t - 0.1);
            let mut keep: Vec<W> = prev.iter().filter(|w| w.te < t1 && (near(w, &self.sure) || (open.is_empty() && self.heard >= HEARD))).cloned().collect();
            keep.extend(open);
            open = keep;
        }
        if wrote {
            self.heard = self.frames(a, b).1.iter().filter(|v| **v).count();
        }
        self.sure = open.iter().filter(|w| near(w, &prev)).cloned().collect();
        let lang_info = &self.m.asr.langs[self.lang];
        let ends = if let Some(pnc) = self.pnc() {
            if open.len() >= 2 && (!self.opt.low_cpu || self.dec_len > CAP) {
                let mut probe: Vec<Word> = open.iter().map(|w| Word { text: w.w.clone(), start: 0.0, end: 0.0, join: w.join }).collect();
                pnc.apply_words_with_options(
                    &mut probe,
                    crate::tpnc::TpncOptions {
                        is_eou: Some(false),
                        streaming: true,
                        allow_open_quotes: false,
                        use_timestamps: false,
                        trailing_silence_s: 0.0,
                        emit_quotes: false,
                        suppress_whole_utt_quotes: true,
                    },
                );
                open.iter()
                    .zip(probe.iter())
                    .filter(|(_, p)| is_end(&p.text, lang_info) && !is_abbrev_dot(&p.text))
                    .map(|(w, _)| (w.te, norm(&w.w)))
                    .collect()
            } else {
                Vec::new()
            }
        } else {
            open.iter().filter(|w| is_end(&w.w, lang_info)).map(|w| (w.te, norm(&w.w))).collect()
        };
        self.prev_ends = core::mem::replace(&mut self.open_ends, ends);
        self.open = open;
        self.full_at = b * FR;
        self.full_dirty = false;
        self.open_greedy = open_needs_final(beam, self.opt.beam, ctx.is_some(), self.ctx_graph.is_some());
        self.ntok = self.stoks.len();
        // no words for 4 s and more than 20 s of audio open (singing, a hum): commit what is on screen and drop the old
        // audio. Cutting at a pause is not enough here: all the words are at the start, so it drops less than comes in
        if !final_pass && self.dec_len > CAP && self.open.last().is_some_and(|w| w.te < (self.pos - CTX) as f64 / SR as f64) {
            self.cut_wordless();
        } else {
            self.commit(false);
        }
    }

    /// The first n open words are final; the open region restarts at sample `cut`, with `ctx` samples of left context.
    fn freeze(&mut self, n: usize, cut: i64, ctx: i64, eou_flag: Option<bool>, suppress_end: bool, unfinished_end: bool) {
        if n == 0 {
            return;
        }
        let mut ws = self.open[..n].to_vec();
        let pnc = self.pnc();
        if pnc.is_none() && self.ended {
            ws[0].w = cap(&ws[0].w, &self.m.asr.langs[self.lang]);
        }
        let ws = balance_quotes(ws);
        let mut words = self.out(&ws, ws.iter().map(|w| w.w.clone()), self.last_end);
        let lang = &self.m.asr.langs[self.lang];
        if let Some(pnc) = pnc {
            let trailing_silence_s = if eou_flag == Some(true) {
                (self.quiet * FR) as f32 / SR as f32
            } else {
                0.0
            };
            pnc.apply_words_with_options(
                &mut words,
                crate::tpnc::TpncOptions {
                    is_eou: eou_flag,
                    streaming: suppress_end,
                    allow_open_quotes: false,
                    use_timestamps: false,
                    trailing_silence_s,
                    emit_quotes: true,
                    suppress_whole_utt_quotes: true,
                },
            );
            words.retain(|w| !w.text.is_empty());
            if self.ended {
                if let Some(w) = words.iter_mut().find(|w| w.text.chars().any(|c| c.is_alphanumeric())) {
                    let mut alpha = w.text.chars().skip_while(|c| !c.is_alphanumeric());
                    let first_lower = alpha.next().is_some_and(|c| c.is_lowercase());
                    if first_lower && !alpha.any(|c| c.is_uppercase()) {
                        w.text = cap(&w.text, lang);
                    }
                }
            }
            if unfinished_end {
                if let Some(last) = words.last_mut().filter(|w| open_end(&w.text, lang)) {
                    last.text = close(&last.text, false, lang);
                }
            } else if eou_flag == Some(true) {
                if let Some(last) = words.last_mut() {
                    if !is_end(&last.text, lang) {
                        last.text = crate::compat::cat_char(trim_trail(&last.text, lang), end_mark(lang));
                    }
                }
            }
        }
        if let Some(w) = words.last() {
            self.last_end = w.end as f64;
        }
        self.ended = if pnc.is_some() {
            words.last().is_some_and(|w| is_end(&w.text, lang))
        } else {
            ends_at(&self.open, n - 1, lang)
        };
        if self.m.para.is_some() {
            self.committed.push(words.clone());
        }
        self.ev.push(Event::Commit(words));
        self.last_frozen = frozen_tail(&self.open[..n]);
        let b = (cut as f64 / FR as f64).round() as i64 * FR;
        self.open.drain(..n);
        self.open0 = b;
        self.ctx_len = ctx;
        self.trim();
    }

    fn commit(&mut self, all: bool) {
        let ws = &self.open;
        let words = ws.len();
        if all {
            let close_eou = self.close_eou.take();
            let (eou_flag, unfinished_end) = match close_eou {
                Some(true) => (Some(true), false),
                Some(false) => (Some(false), true),
                None => (if self.quiet >= PAD || !self.m.asr.has_head() { Some(true) } else { None }, false),
            };
            self.freeze(ws.len(), self.pos, 0, eou_flag, unfinished_end, unfinished_end);
            return;
        }
        let at = |j: usize| ((ws[j].te + ws[j + 1].t) / 2.0 * SR as f64).round() as i64;
        let cut_j = if self.pnc().is_some() {
            sentence_cut_ends(ws, &self.open_ends, &self.prev_ends, self.full_at as f64 / SR as f64, self.dec_len > CAP)
        } else {
            sentence_cut(ws, &self.prev_ends, self.full_at as f64 / SR as f64, self.dec_len > CAP, &self.m.asr.langs[self.lang])
        };
        if let Some(j) = cut_j {
            let cut = at(j);
            self.freeze(j + 1, cut, SR, Some(true), false, false);
            return;
        }
        // no dot: when the re-decoded audio passes CAP, cut at the longest pause between words
        // (or between timed units inside an unspaced word when no inter-word pause exists)
        if self.dec_len > CAP {
            if ws.len() > 1 {
                if let Some(j) = longest_pause(ws) {
                    let cut = at(j);
                    self.freeze(j + 1, cut, CTX, Some(false), true, false);
                    return;
                }
            }
            let mode = self.m.asr.langs[self.lang].units;
            if !ws.is_empty() && mode != crate::model::Units::Word {
                let heard = self.full_at as f64 / SR as f64;
                if let Some((k, split_byte, cut)) = unit_pause_cut(ws, mode, self.open0, heard) {
                    if let Some((head, tail)) = split_word(&self.open[k], split_byte) {
                        self.open[k] = head;
                        self.open.insert(k + 1, tail);
                        self.freeze(k + 1, cut, CTX, Some(false), true, false);
                        return;
                    }
                }
            }
        }
        // a region past the bound that the model wrote no words on is dropped, as end_sentence drops a noise the VAD
        // took for speech: left open, every re-decode would cover all the audio since the session started
        let silent = silent_past_bound(self.dec_len, words);
        if silent {
            self.open0 = self.pos - FR;
            self.ctx_len = 0;
            self.trim();
        }
    }

    /// Commit the words on screen and drop their audio. The last 4 s stay, with the words the stream wrote there.
    fn cut_wordless(&mut self) {
        let max_cut = self.pos as f64 / SR as f64;
        let mut cut = (self.pos - CTX) as f64 / SR as f64;
        let mut stay = 0;
        for w in self.tail() {
            if w.t < cut {
                cut = cut.max((w.te + 0.04).min(max_cut));
                self.open.push(w);
            } else {
                stay += 1;
            }
        }
        // forget the stream's words that are committed here, or they would show twice
        let k = (0..self.stoks.len()).find(|&k| stay > 0 && words(&self.m.asr.pieces, &self.stoks[k..], 0.0).len() <= stay);
        self.stoks.drain(..k.unwrap_or(self.stoks.len()));
        self.ntok = self.stoks.len();
        self.freeze(self.open.len(), (cut * SR as f64).round() as i64, 0, Some(false), true, false);
        // the same word said again after the cut is a new one: do not hide it
        self.last_frozen.iter_mut().for_each(|f| f.0 = f64::NEG_INFINITY);
    }

    /// The sentence is over (end of utterance): freeze the open text, words the re-decode did not give taken from the
    /// stream; a dot is added if the model wrote none.
    fn end_sentence(&mut self) {
        let p0 = self.pos - self.quiet * FR; // where the pause began
        if self.full_dirty || self.open_greedy || self.full_at < self.pos - FR {
            self.redecode(true);
        }
        let o0 = self.open0 as f64 / SR as f64;
        let after = self.open.last().map(|w| w.te + 0.04);
        let lim = p0 as f64 / SR as f64 + 0.5;
        let mode = self.m.asr.langs[self.lang].units;
        let mut extra = display_tail(self.stream_words(), mode, o0, after);
        extra.retain(|w| w.t < lim);
        dedup_stream_tail(&mut extra, &self.open, &self.last_frozen);
        self.open.extend(extra);
        self.spoke = false;
        self.unfinished = false;
        self.turn0 = self.pos;
        let has_pnc = self.pnc().is_some();
        let Some(last) = self.open.last_mut() else {
            // nothing said (a noise the VAD took for speech): done with this audio, as in file mode; left in the open
            // region, it would be decoded again with the next sentence, and the model writes words on it
            self.ended = true;
            self.open0 = self.pos - FR;
            self.ctx_len = 0;
            self.trim();
            return;
        };
        if !has_pnc && !is_end(&last.w, &self.m.asr.langs[self.lang]) {
            last.w = crate::compat::cat_char(trim_trail(&last.w, &self.m.asr.langs[self.lang]), end_mark(&self.m.asr.langs[self.lang]));
        }
        self.freeze(self.open.len(), self.pos - FR, 0, Some(true), false, false);
    }

    /// The most audio the end-of-turn head reads.
    fn eou_win(&self) -> i64 {
        if self.opt.low_cpu { 10 * SR } else { 30 * SR }
    }

    /// End of audio with the last sentence open: if it ends with no mark or a plain full stop, the end-of-turn head
    /// (on the turn with at least 0.24 s of silence after it, as it hears a pause) decides: the speaker had finished,
    /// a full stop (kept, or added); they were cut off mid-thought, "..." (the model writes a full stop on cut-off
    /// speech too: the audio it decodes ends in silence). ? ! and "..." stay. Without the head the text stays.
    fn close_last(&mut self) {
        let lang = &self.m.asr.langs[self.lang];
        if self.open.last().is_none_or(|w| !open_end(&w.w, lang)) {
            return;
        }
        let from = self.aud0.max(self.turn0).max(self.pos - self.eou_win());
        let mut turn = self.audio(from, self.pos).to_vec();
        turn.resize(turn.len() + (PAD - self.quiet.min(PAD)) as usize * FR as usize, 0.0);
        let Some(p) = self.m.eou(&turn, self.lang) else { return };
        self.ev.push(Event::Eou { at: self.pos as f32 / SR as f32, p });
        if let Some(pnc_m) = self.pnc() {
            let finished = if p > 0.5 {
                true
            } else if p <= 0.20 {
                false
            } else {
                let mut probe: Vec<Word> = self.open.iter().map(|w| Word { text: w.w.clone(), start: 0.0, end: 0.0, join: w.join }).collect();
                pnc_m.apply_words_with_options(
                    &mut probe,
                    crate::tpnc::TpncOptions {
                        is_eou: None,
                        streaming: false,
                        allow_open_quotes: false,
                        use_timestamps: false,
                        trailing_silence_s: 0.0,
                        emit_quotes: false,
                        suppress_whole_utt_quotes: true,
                    },
                );
                probe.iter().rev().find(|w| !w.text.is_empty()).is_some_and(|w| is_end(&w.text, &self.m.asr.langs[self.lang]))
            };
            self.close_eou = Some(finished);
        } else if let Some(last) = self.open.last_mut() {
            last.w = close(&last.w, p > 0.5, &self.m.asr.langs[self.lang]);
        }
    }

    /// One 40 ms frame (the last one of the audio may be shorter; it is zero padded).
    fn frame(&mut self, fr: &[f32]) {
        let mut f = vec![0.0; FR as usize];
        f[..fr.len()].copy_from_slice(fr);
        self.aud.extend_from_slice(&f);
        self.pos += FR;
        if !self.skip_stream {
            let t0 = self.now();
            let new = self.stream.accept(fr);
            self.stoks.extend(new);
            if let (Some(a), Some(b)) = (t0, self.now()) {
                self.stream_secs += b - a;
                self.stream_aud += FR;
                // if streaming alone takes >55% of real time over >= 1 s of audio, we can't keep up running both
                // passes: drop streaming and rely on the full-context second pass directly
                if self.stream_aud >= SR && self.stream_secs / (self.stream_aud as f64 / SR as f64) > 0.55 {
                    self.skip_stream = true;
                    self.stoks.clear();
                }
            }
        }
        // Silero, 32 ms chunks; speech from p > vad_on until p <= vad_off
        let (vad_on, vad_off) = (self.m.asr.vad_on, self.m.asr.vad_off);
        self.vbuf.extend_from_slice(&f);
        while self.vbuf.len() >= CHUNK {
            let p = self.m.vad.chunk(&mut self.vst, &self.vbuf[..CHUNK]);
            self.vbuf.drain(..CHUNK);
            self.v_on = p > vad_on || (self.v_on && p > vad_off);
        }
        let voiced = self.v_on;
        // end of utterance: the end-of-turn head at 0.24 s of silence (it was trained on 0-0.5 s of silence after the
        // speech), from a second pass over the turn so far (<= 30 s); ended at P > 0.5, frozen at 0.48 s of silence so
        // the re-decode hears the word's end (speech before that cancels it); a "no" is asked again at 0.48 s; or
        // after 3 s of silence anyway (without the head: 1.6 s)
        if voiced {
            self.spoke = true;
            self.eou = false;
            self.unfinished = false;
        } else if self.spoke {
            let q = self.quiet + 1;
            self.quiet = q; // end_sentence reads where the pause began
            let head = self.m.asr.has_head();
            if head && !self.opt.low_cpu && q == 6 {
                let from = self.aud0.max(self.turn0).max(self.pos - self.eou_win());
                if let Some(p) = self.m.eou(self.audio(from, self.pos), self.lang) {
                    self.ev.push(Event::Eou { at: self.pos as f32 / SR as f32, p });
                    if p > 0.5 {
                        self.eou = true;
                    } else {
                        self.unfinished = true;
                    }
                }
            } else if head && q == 12 {
                // a "not done" at 0.24 s is asked again on the longer silence (still inside the head's 0-0.5 s);
                // in low_cpu mode this is the single EOU check per pause, and its time counts toward `self.gap`
                let mut end = self.eou;
                if !end {
                    let from = self.aud0.max(self.turn0).max(self.pos - self.eou_win());
                    let t0 = if self.opt.low_cpu { self.now() } else { None };
                    let x = self.audio(from, self.pos);
                    if let Some(p) = self.m.eou(x, self.lang) {
                        if self.opt.low_cpu {
                            let secs = match (t0, self.now()) {
                                (Some(a), Some(b)) => b - a,
                                _ => x.len() as f64 / SR as f64 * self.opt.decode_rtf as f64,
                            };
                            self.gap += 3.0 * secs * SR as f64;
                        }
                        self.ev.push(Event::Eou { at: self.pos as f32 / SR as f32, p });
                        end = p > 0.5;
                        self.unfinished = !end;
                    }
                }
                self.eou = false;
                if end {
                    self.end_sentence();
                }
            } else if q == if head { 75 } else { 40 } {
                self.end_sentence();
            }
            self.quiet = q - 1;
        } else if self.aud.len() as i64 > self.eou_win() + 5 * SR {
            // nobody speaks: keep what the end-of-turn head can read (dropped 5 s at a time, since each drop moves all
            // the rest)
            self.drop_front(self.aud.len() / FR as usize - (self.eou_win() / FR) as usize);
        }
        self.quiet = if voiced { 0 } else { self.quiet + 1 };
        self.vf.push(voiced);
        if voiced {
            self.full_dirty = true;
        }
        if self.stoks.len() > self.ntok {
            self.full_dirty = true; // the stream heard something even if the VAD did not say so
        }
        // at most ~1/3 of real time on re-decodes (1/4 in low_cpu): the next one waits for 2x (3x) the audio the last one took
        let refresh = if self.opt.low_cpu { REFRESH * 2 } else { REFRESH };
        // not on the first moments of a sound: the model guesses whole words from 40 ms of it;
        // also skip mid-silence refreshes once EOU already fired and is waiting to freeze at q == 12
        let onset = voiced && self.vf.iter().rev().take(ONSET).any(|v| !v);
        if !self.eou
            && should_redecode(
                self.full_dirty,
                onset,
                self.pos - self.open0,
                self.pos - self.full_at,
                self.gap,
                self.quiet,
                refresh,
            )
        {
            self.redecode(false);
        }
        self.display();
    }
}

/// Beam width and whether context biasing applies on a `redecode` pass: in `low_cpu` mode, mid-sentence
/// refreshes stay greedy (beam 1) without context biasing (it needs a beam), while final passes use `opt.beam` and
/// context.
fn redecode_mode(low_cpu: bool, final_pass: bool, opt_beam: usize, has_ctx: bool) -> (usize, bool) {
    if low_cpu && !final_pass { (1, false) } else { (opt_beam, has_ctx) }
}

/// Whether `open` came from a cheaper pass than `final_pass` would (narrower beam or skipped context biasing),
/// so `end_sentence` must run a final pass before committing.
fn open_needs_final(beam: usize, opt_beam: usize, used_ctx: bool, has_ctx: bool) -> bool {
    beam < opt_beam || (!used_ctx && has_ctx)
}

/// Whether `redecode` can skip an empty silent region (including at `finish`): no VAD speech since the last commit,
/// no open words, and no alphanumeric word in the live stream tail after `open0`.
fn skip_silent_redecode(spoke: bool, open: &[W], tail: impl FnOnce() -> Vec<W>) -> bool {
    !spoke && open.is_empty() && !tail().iter().any(|w| w.w.chars().any(char::is_alphanumeric))
}

/// Whether `frame` should trigger a live re-decode. Once the open region reaches `CAP`, stop waiting for an
/// unbounded adaptive `gap` after `CAP / 4` of new audio so a slow device keeps committing instead of growing memory.
fn should_redecode(
    full_dirty: bool,
    onset: bool,
    open_len: i64,
    since_full: i64,
    gap: f64,
    quiet: i64,
    refresh: i64,
) -> bool {
    let overdue = open_len >= CAP && since_full >= CAP / 4;
    full_dirty && !onset && (overdue || since_full as f64 >= gap) && (quiet >= PAUSE || since_full >= refresh)
}

/// What a full pass sees of frames starting at frame `a`: silence before the first speech cut to 1 s, pauses over
/// 1.6 s to 0.8 + 0.8 s (Silero can mark speech ~0.5 s late; ~2 s of leading silence made the model write nothing for a
/// whole sentence), and 0.8 s of silence after. Returns the audio and the original frame of each kept frame.
pub(crate) fn compress(fr: &[f32], v: &[bool], a: i64) -> (Vec<f32>, Vec<i64>) {
    let n = fr.len() / FR as usize;
    let voiced = |i: usize| v.get(i).copied().unwrap_or(false);
    let first = (0..n).find(|&i| voiced(i));
    let mut keep = Vec::new();
    let mut i = 0;
    while i < n {
        if voiced(i) {
            keep.push(i);
            i += 1;
            continue;
        }
        let mut j = i;
        while j < n && !voiced(j) {
            j += 1;
        }
        let lead = first.is_none_or(|f| i < f);
        for k in i..j {
            let ok = if lead { j - k <= 25 } else { j - i <= 40 || k - i < 20 || j - k <= 20 };
            if ok || (j == n && k - i < 20) {
                keep.push(k);
            }
        }
        i = j;
    }
    // Guarantee at least LEAD_MIN frames of quiet before the first voiced frame; clamp padded frame indices to the
    // first kept real frame so `map` never goes negative (which would wrap `as u32`) or before `open0`.
    let pad = match first {
        Some(f) => LEAD_MIN.saturating_sub(keep.iter().position(|&k| k >= f).unwrap_or(keep.len())),
        None => 0,
    };
    let mut x = Vec::with_capacity((pad + keep.len()) * FR as usize + TAIL);
    x.resize(pad * FR as usize, 0.0);
    for &k in &keep {
        x.extend_from_slice(&fr[k * FR as usize..(k + 1) * FR as usize]);
    }
    x.resize(x.len() + TAIL, 0.0);
    let first_frame = a + keep.first().copied().unwrap_or(0) as i64;
    let map = core::iter::repeat(first_frame).take(pad).chain(keep.into_iter().map(|k| a + k as i64)).collect();
    (x, map)
}

/// The sentence end to cut at. It must be sure: the next sentence has started, the re-decode heard SURE of audio after it
/// (up to `heard`, s), and the re-decode before wrote it there too (`prev`). One over a short stretch can end a sentence
/// at a pause that more audio shows to go on; the open text is on screen either way. Normally only the last end is tried,
/// `past_cap` the earlier ones too: in a lively talk the last one changes with every re-decode, and nothing would be cut.
fn sentence_cut(ws: &[W], prev: &[(f64, String)], heard: f64, past_cap: bool, lang: &crate::model::LangInfo) -> Option<usize> {
    let sure = |&j: &usize| heard - ws[j].te >= SURE && prev.iter().any(|(te, w)| (te - ws[j].te).abs() < 0.12 && *w == norm(&ws[j].w));
    let mut ends = (0..ws.len().saturating_sub(1)).rev().filter(|&j| ends_at(ws, j, lang));
    if past_cap { ends.find(sure) } else { ends.next().filter(sure) }
}

/// Same as `sentence_cut`, using PnC-detected sentence ends `cur_ends` for raw-ASR TZF8 models.
fn sentence_cut_ends(ws: &[W], cur_ends: &[(f64, String)], prev: &[(f64, String)], heard: f64, past_cap: bool) -> Option<usize> {
    let has = |list: &[(f64, String)], j: usize| list.iter().any(|(te, w)| (te - ws[j].te).abs() < 0.12 && *w == norm(&ws[j].w));
    let sure = |&j: &usize| heard - ws[j].te >= SURE && has(prev, j);
    let mut ends = (0..ws.len().saturating_sub(1)).rev().filter(|&j| has(cur_ends, j));
    if past_cap { ends.find(sure) } else { ends.next().filter(sure) }
}

/// Common English honorific/abbreviation periods that should not trigger an internal sentence cut.
pub(crate) fn is_abbrev_dot(w: &str) -> bool {
    let s = w.trim_end_matches(['"', '\'', ')', ']']);
    matches!(
        s.to_ascii_lowercase().as_str(),
        "mr." | "mrs." | "ms." | "dr." | "prof." | "sr." | "jr." | "st." | "vs." | "etc." | "e.g." | "i.e." | "u.s." | "u.k." | "a.m." | "p.m."
    )
}

/// Index j of the longest gap between word j and j + 1.
pub(crate) fn longest_pause(ws: &[W]) -> Option<usize> {
    let mut best = None;
    let mut g = 0.0;
    for j in 0..ws.len().saturating_sub(1) {
        let d = ws[j + 1].t - ws[j].te;
        if d > g {
            g = d;
            best = Some(j);
        }
    }
    best
}

/// Best mid-word unit boundary to cut at when `dec_len > CAP` and no inter-word pause exists
/// (unspaced languages like Chinese or Khmer where an entire utterance can be one `W`).
/// Returns `(word_idx, split_byte, cut_sample)` for the widest gap spanning distinct token frames
/// (`fb > fa`, never splitting inside a single token) whose cut strictly advances past `open0`.
/// Prefers gaps with at least `SURE` seconds of audio heard after them, falling back to any valid
/// gap so rapid continuous speech never stalls past `CAP`.
fn unit_pause_cut(ws: &[W], mode: crate::model::Units, open0: i64, heard: f64) -> Option<(usize, usize, i64)> {
    if mode == crate::model::Units::Word {
        return None;
    }
    let frame = |t: f64| (t * SR as f64 / FR as f64).round() as i64;
    let mut best_sure: Option<(i64, usize, usize, i64)> = None;
    let mut best_any: Option<(i64, usize, usize, i64)> = None;
    for (k, w) in ws.iter().enumerate() {
        let us = units(vec![w.clone()], mode);
        if us.len() < 2 {
            continue;
        }
        let mut byte_off = 0usize;
        for j in 0..us.len() - 1 {
            byte_off += us[j].w.len();
            let (a, b) = (&us[j], &us[j + 1]);
            let (fa, fb) = (frame(a.te), frame(b.t));
            let gap = fb - fa;
            if gap <= 0 {
                continue;
            }
            let cut = ((fa + fb + 1) / 2) * FR;
            if cut <= open0 {
                continue;
            }
            let cand = (gap, k, byte_off, cut);
            if heard - a.te >= SURE && best_sure.is_none_or(|p| gap > p.0) {
                best_sure = Some(cand);
            }
            if best_any.is_none_or(|p| gap > p.0) {
                best_any = Some(cand);
            }
        }
    }
    best_sure.or(best_any).map(|(_, k, off, cut)| (k, off, cut))
}

/// A last word the end-of-turn head may still close: no . ? ! or a plain full stop (not "..."). Not Khmer: its chat
/// style has no mark at the end of a message (and no "...").
pub(crate) fn open_end(w: &str, lang: &crate::model::LangInfo) -> bool {
    // a word as shown has the language's own closing quote (`show_quotes`): a sentence ended inside it is over, as
    // with the model's »
    if lang.quotes.and_then(|(_, close)| w.strip_suffix(close)).is_some_and(|w| is_end(w, lang)) {
        return false;
    }
    lang.code != "km" && (!is_end(w, lang) || (w.ends_with(end_mark(lang)) && !w.ends_with("...")))
}

/// The last word of the audio closed: a full stop if the speaker had finished, else "..." (a full stop taken off).
pub(crate) fn close(w: &str, finished: bool, lang: &crate::model::LangInfo) -> String {
    let base = trim_trail(w.trim_end_matches(end_mark(lang)), lang);
    if finished { crate::compat::cat_char(base, end_mark(lang)) } else { crate::compat::cat2(base, "...") }
}

/// A Mandarin word can span a commit. Split only that word into timed units before
/// filtering: a trailing comma belongs to the old character, an opening quote to the next.
/// Once a full pass supplies open text, keep the original word filter to avoid
/// repeating its last characters when the two passes disagree on timing.
fn display_tail(ws: Vec<W>, mode: crate::model::Units, cut: f64, after: Option<f64>) -> Vec<W> {
    let mut tail = Vec::new();
    for w in ws {
        if w.t >= cut && w.t >= after.unwrap_or(cut) {
            tail.push(w);
        } else if after.is_none() && mode == crate::model::Units::Char && w.t < cut && w.te >= cut {
            let mut suffix = units(vec![w], mode).into_iter().filter(|u| u.t >= cut);
            if let Some(mut first) = suffix.next() {
                first.join = false;
                tail.push(first);
                tail.extend(suffix);
            }
        }
    }
    tail
}

/// The full pass times a word earlier than the stream: the stream's copy of the re-decode's last words (or
/// a partial word piece like "дума" after "думаешь?") can pass the time filter and appear twice in partials
/// or end-of-sentence commits. Drop leading stream words that repeat or prefix-match the last open (or
/// just-frozen) words within 0.8 s.
fn dedup_stream_tail(tw: &mut Vec<W>, open: &[W], last_frozen: &[(f64, String)]) {
    let (lw_te, last): (Option<f64>, Vec<String>) = if let Some(lw) = open.last() {
        (Some(lw.te), open[open.len().saturating_sub(3)..].iter().map(|w| norm(&w.w)).collect())
    } else if let Some((te, _)) = last_frozen.last() {
        (Some(*te), last_frozen.iter().map(|(_, w)| w.clone()).collect())
    } else {
        (None, Vec::new())
    };
    if let Some(lw_te) = lw_te {
        let (mut k, mut j) = (0, 0);
        while k < tw.len() && tw[k].t < lw_te + 0.8 {
            let nt = norm(&tw[k].w);
            let Some(i) = last[j.min(last.len())..].iter().position(|w| {
                *w == nt || (!w.is_empty() && nt.chars().count() >= 2 && (w.starts_with(&nt) || nt.starts_with(w.as_str())))
            }) else {
                break;
            };
            j += i + 1;
            k += 1;
        }
        tw.drain(..k);
    }
}

/// The last few words frozen, for [`without_context`].
pub(crate) fn frozen_tail(ws: &[W]) -> Vec<(f64, String)> {
    ws[ws.len().saturating_sub(3)..].iter().map(|w| (w.te, norm(&w.w))).collect()
}

/// The words of a re-decode without those of its left context, which ends at `cut` (s).
pub(crate) fn without_context(all: Vec<W>, cut: f64, last_frozen: &[(f64, String)], prev_first: Option<&W>) -> Vec<W> {
    let mut open = Vec::new();
    for w in all {
        if keep_open_word(&w, cut, last_frozen, prev_first) {
            open.push(w);
        } else {
            open.extend(since(vec![w], cut));
        }
    }
    open
}

fn keep_open_word(w: &W, cut: f64, last_frozen: &[(f64, String)], prev_first: Option<&W>) -> bool {
    if w.t >= cut {
        return true;
    }
    if last_frozen.iter().any(|(_, f)| *f == norm(&w.w)) {
        return false;
    }
    // A pre-cut word is kept only if:
    // 1. It matches the already-known first open word (its timestamp jittered slightly earlier across `cut`), or
    // 2. No prior open word starts well after `cut`, and it sits within a tight 2-frame skew (0.08 s) clear of
    //    the last frozen word's end (prevents left-context misrecognitions like "direct." -> "Correct." leaking).
    if prev_first.is_some_and(|p| norm(&p.w) == norm(&w.w) && (p.t - w.t).abs() < 0.35) && w.t >= cut - CUT_SKEW {
        return true;
    }
    let last_te = last_frozen.last().map_or(f64::NEG_INFINITY, |&(te, _)| te);
    let prev_far_after_cut = prev_first.is_some_and(|p| p.t >= cut + 0.12);
    !prev_far_after_cut && w.t >= cut - 0.08 && w.t >= last_te + 0.08
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::LangInfo;

    /// An unsure last sentence end holds the cut back, but not past CAP: then the last sure one is taken.
    #[test]
    fn sentence_cut_past_cap() {
        let en = LangInfo::new("en");
        let ws: Vec<W> = [("One.", 2.0), ("Two", 4.0), ("three.", 6.0), ("Four.", 21.0), ("Five", 22.0)].map(|(w, te)| W { w: w.into(), t: te - 0.2, te, ..W::default() }).into();
        let prev = |l: &[(f64, &str)]| l.iter().map(|&(te, w)| (te, norm(w))).collect::<Vec<_>>();
        let cut = |p: &[(f64, &str)], heard, past_cap| sentence_cut(&ws, &prev(p), heard, past_cap, &en);
        let all = [(2.0, "One."), (6.05, "three."), (21.0, "Four.")];
        assert_eq!((cut(&all, 23.0, false), cut(&all, 23.0, true)), (Some(3), Some(3)));
        assert_eq!((cut(&all, 22.0, false), cut(&all, 22.0, true)), (None, Some(2))); // the last one not heard out
        assert_eq!((cut(&all[..2], 23.0, false), cut(&all[..2], 23.0, true)), (None, Some(2))); // or new
        assert_eq!(cut(&[(6.5, "three."), (2.0, "On.")], 23.0, true), None); // moved, another word
        assert_eq!(cut(&[], 23.0, true), None);
    }

    /// An ordinal's dot before a lowercase word is no sentence end, while hard stops (? ! … ። ፧ 。 ।) and Georgian still split.
    #[test]
    fn no_sentence_cut_after_dot_before_lowercase() {
        let de = LangInfo::new("de");
        let ws: Vec<W> = [("Gut.", 1.0), ("Am", 1.5), ("3.", 2.0), ("und", 2.5), ("4.", 3.0), ("Mai", 3.5)]
            .map(|(w, te)| sample_word(w, te))
            .into();
        let prev: Vec<_> = ws.iter().map(|w| (w.te, norm(&w.w))).collect();
        // "3." followed by "und" does NOT split, while "Gut." before "Am" and "4." before "Mai" can.
        assert_eq!(sentence_cut(&ws[..4], &prev, 6.0, false, &de), Some(0));
        assert_eq!(sentence_cut(&ws[1..4], &prev, 6.0, true, &de), None);

        let ord: Vec<W> = [("Gut.", 1.0), ("Bis", 1.5), ("zum", 2.0), ("30.", 2.5), ("wollen", 3.0), ("wir", 3.5)]
            .map(|(w, te)| sample_word(w, te))
            .into();
        let prev_ord: Vec<_> = ord.iter().map(|w| (w.te, norm(&w.w))).collect();
        assert_eq!(sentence_cut(&ord, &prev_ord, 6.0, false, &de), Some(0));
        assert_eq!(sentence_cut(&ord[1..], &prev_ord, 6.0, true, &de), None);

        // Hard stops (? ! … ። ፧ 。 ।) MUST still split before a lowercase word.
        let en = LangInfo::new("en");
        for (end_w, next_w) in [
            ("Ready?", "iPhone"),
            ("Hello!", "world"),
            ("Wait…", "world"),
            ("Wait...", "world"),
            ("ይችላል።", "world"),
            ("ምንድን፧", "world"),
            ("好的。", "world"),
            ("ভালো।", "world"),
        ] {
            let pair = [sample_word(end_w, 1.0), sample_word(next_w, 1.5)];
            let prev_p = vec![(1.0, norm(end_w))];
            assert_eq!(sentence_cut(&pair, &prev_p, 4.0, false, &en), Some(0), "{end_w} {next_w}");
        }

        // Georgian has no capitals, so "." followed by a Georgian word MUST still split.
        let ka = LangInfo::new("ka");
        let geo = [sample_word("ამინდია.", 1.0), sample_word("ხვალ", 1.5)];
        let prev_geo = vec![(1.0, norm("ამინდია."))];
        assert_eq!(sentence_cut(&geo, &prev_geo, 4.0, false, &ka), Some(0));
    }

    /// Raw-ASR models with embedded TPNC have lowercase-only ASR words: sentence_cut_ends must still cut at TPNC ends.
    #[test]
    fn pnc_sentence_cut_preserves_lowercase_asr_vocab() {
        let ws: Vec<W> = [("one", 2.0), ("two", 4.0), ("three", 6.0), ("four", 21.0), ("five", 22.0)]
            .map(|(w, te)| sample_word(w, te))
            .into();
        let ends = |l: &[(f64, &str)]| l.iter().map(|&(te, w)| (te, norm(w))).collect::<Vec<_>>();
        let all = ends(&[(2.0, "one"), (6.05, "three"), (21.0, "four")]);
        assert_eq!(sentence_cut_ends(&ws, &all, &all, 23.0, false), Some(3));
        assert_eq!(sentence_cut_ends(&ws, &all, &all, 22.0, true), Some(2));
    }

    /// The bound on a region the model writes nothing on: it fires only past CAP and only with no words at all, so a
    /// region that has words keeps the pause cut above it.
    #[test]
    fn silent_region_bound() {
        assert!(!silent_past_bound(0, 0));
        assert!(!silent_past_bound(CAP, 0));
        assert!(silent_past_bound(CAP + FR, 0));
        assert!(!silent_past_bound(CAP + FR, 1));
        assert!(!silent_past_bound(CAP + FR, 5));
    }

    #[test]
    fn compress_pads_short_lead_without_negative_frames() {
        let fr = vec![0.0; 20 * FR as usize];
        let mut v = vec![true; 20];
        let (x, map) = compress(&fr, &v, 0);
        assert_eq!(x.len(), (LEAD_MIN + 20) * FR as usize + TAIL);
        assert_eq!(map.len(), LEAD_MIN + 20);
        assert!(map[..LEAD_MIN].iter().all(|&f| f == 0));
        assert_eq!(map[LEAD_MIN], 0);
        assert_eq!(map[LEAD_MIN + 1], 1);
        v[..2].fill(false);
        let (x, map) = compress(&fr, &v, 174);
        assert_eq!(x.len(), (6 + 20) * FR as usize + TAIL);
        assert!(map[..6].iter().all(|&f| f == 174));
        assert_eq!(map[6], 174);
        assert_eq!(map[8], 176);
        v[..10].fill(false);
        let (x, map) = compress(&fr, &v, 100);
        assert_eq!(x.len(), 20 * FR as usize + TAIL);
        assert_eq!(map[0], 100);
        let (x, map) = compress(&fr, &vec![false; 20], 0);
        assert_eq!(x.len(), 20 * FR as usize + TAIL);
        assert_eq!(map.len(), 20);
    }

    /// The end-of-turn rules' marks: no mark or a plain full stop is closed ("..." or the full stop); ? ! "..." stay;
    /// Khmer is never closed.
    #[test]
    fn closing_marks() {
        let (ru, km) = (LangInfo::new("ru"), LangInfo { full_stop: '។', ..LangInfo::new("km") });
        for w in ["идея", "идея.", "идея,", "идея;"] {
            assert!(open_end(w, &ru), "{w}");
            assert_eq!(close(w, false, &ru), "идея...", "{w}");
            assert_eq!(close(w, true, &ru), "идея.", "{w}");
        }
        for w in ["идея?", "идея!", "идея...", "идея…", "«идея?»"] {
            assert!(!open_end(w, &ru), "{w}");
        }
        for w in ["ទៅ", "ទៅ។"] {
            assert!(!open_end(w, &km), "{w}");
        }
        // the same with the language's own quotes, as the words on screen have them
        for (code, quotes) in [("cs", ('„', '“')), ("pl", ('„', '”'))] {
            let l = LangInfo { quotes: Some(quotes), ..LangInfo::new(code) };
            for w in ["konec.»", "konec?»", "«Ano!»"] {
                let shown = show_quotes(w.into(), &l);
                assert!(!open_end(w, &l) && !open_end(&shown, &l), "{shown}");
            }
            assert!(open_end("konec.", &l) && open_end(&show_quotes("konec»".into(), &l), &l));
        }
        // non-Latin full stops stay closed (no double stop or trailing ellipsis)
        for (code, w) in [("bn", "ভালো।"), ("pa", "ਹੈ।"), ("my", "တယ်။"), ("hy", "է։"), ("ja", "です。")] {
            assert!(!open_end(w, &LangInfo::new(code)), "{code}");
        }
        let am = LangInfo { full_stop: '።', ..LangInfo::new("am") };
        for w in ["ይችላል", "ይችላል።", "ከእንጨት፣", "ነገር፤"] {
            assert!(open_end(w, &am), "{w}");
            assert_eq!(close(w, false, &am), alloc::format!("{}...", w.trim_end_matches(['።', '፣', '፤'])), "{w}");
            assert_eq!(close(w, true, &am), alloc::format!("{}።", w.trim_end_matches(['።', '፣', '፤'])), "{w}");
        }
        assert!(!open_end("ምንድን፧", &am));
    }

    #[test]
    fn overdue_redecode_does_not_wait_for_unbounded_gap() {
        let huge_gap = (80 * SR) as f64;
        // Below CAP, still honors adaptive gap.
        assert!(!should_redecode(true, false, CAP - 1, CAP / 4, huge_gap, 0, REFRESH));
        // At CAP, waits until CAP / 4 of new audio arrives since the last full pass.
        assert!(!should_redecode(true, false, CAP, CAP / 4 - 1, huge_gap, 0, REFRESH));
        assert!(should_redecode(true, false, CAP, CAP / 4, huge_gap, 0, REFRESH));
        // Still respects dirty and onset guards.
        assert!(!should_redecode(false, false, CAP, CAP / 4, huge_gap, 0, REFRESH));
        assert!(!should_redecode(true, true, CAP, CAP / 4, huge_gap, 0, REFRESH));
    }

    #[test]
    fn low_cpu_beam_one_with_context_still_triggers_final_pass() {
        // low_cpu mid-sentence refresh skips context biasing even when beam == 1, so open_greedy must stay true
        // to force the final biased pass at sentence end.
        let (beam, used_ctx) = redecode_mode(true, false, 1, true);
        assert_eq!((beam, used_ctx), (1, false));
        assert!(open_needs_final(beam, 1, used_ctx, true));

        // Once the final pass runs, it applies context biasing and clears open_greedy.
        let (beam, used_ctx) = redecode_mode(true, true, 1, true);
        assert_eq!((beam, used_ctx), (1, true));
        assert!(!open_needs_final(beam, 1, used_ctx, true));

        // Without context biasing and beam == 1, mid-sentence greedy already matches the final pass.
        let (beam, used_ctx) = redecode_mode(true, false, 1, false);
        assert_eq!((beam, used_ctx), (1, false));
        assert!(!open_needs_final(beam, 1, used_ctx, false));

        // With low_cpu and beam == 4 (no context), mid-sentence greedy still triggers the final beam pass.
        let (beam, used_ctx) = redecode_mode(true, false, 4, false);
        assert_eq!((beam, used_ctx), (1, false));
        assert!(open_needs_final(beam, 4, used_ctx, false));

        // Without low_cpu, mid-sentence passes already use opt.beam and context.
        let (beam, used_ctx) = redecode_mode(false, false, 1, true);
        assert_eq!((beam, used_ctx), (1, true));
        assert!(!open_needs_final(beam, 1, used_ctx, true));
    }

    fn sample_word(w: &str, t: f64) -> W {
        W {
            w: w.into(),
            t,
            te: t,
            ..W::default()
        }
    }

    #[test]
    fn keeps_first_word_slightly_before_sentence_cut() {
        let frozen = vec![(5.0, norm("sentence."))];
        assert!(keep_open_word(&sample_word("Am", 5.08), 5.10, &frozen, None));
        assert!(keep_open_word(&sample_word("Am", 4.95), 5.10, &frozen, Some(&sample_word("Am", 5.12))));
        assert!(keep_open_word(&sample_word("next", 5.10), 5.10, &frozen, None));
        assert!(!keep_open_word(&sample_word("old", 4.80), 5.10, &frozen, None));
    }

    /// The left context's words go, the first new one stays although it is timed just before the cut.
    #[test]
    fn context_words_go_first_word_stays() {
        let all = || [("nicht", 4.2), ("ausprobiert.", 4.9), ("Und", 5.05), ("mit", 5.3)].map(|(w, t)| sample_word(w, t)).into();
        let text = |frozen: &[W], prev: Option<&W>| {
            without_context(all(), 5.1, &frozen_tail(frozen), prev).into_iter().map(|w| w.w).collect::<Vec<_>>()
        };
        assert_eq!(text(&[sample_word("nicht", 4.2), sample_word("ausprobiert.", 4.9)], None), ["Und", "mit"]);
        assert_eq!(text(&[sample_word("ausprobiert.", 4.9), sample_word("und", 5.0)], None), ["mit"]);
    }

    #[test]
    fn does_not_reintroduce_recent_frozen_word() {
        let frozen = vec![(5.0, norm("Am"))];
        assert!(!keep_open_word(&sample_word("Am", 5.08), 5.10, &frozen, None));
    }

    #[test]
    fn drops_left_context_misrecognition_before_sentence_cut() {
        // Reproduces "Let me be direct." (te=15.60) followed by "We" (t=16.36): cut=15.94,
        // left-context re-decode misrecognizes "direct" as "Correct." / "Right," at t=15.84.
        let frozen = vec![(15.24, norm("me")), (15.28, norm("be")), (15.60, norm("direct."))];
        let prev = sample_word("We", 16.36);
        assert!(!keep_open_word(&sample_word("Right,", 15.84), 15.94, &frozen, Some(&prev)));
        assert!(!keep_open_word(&sample_word("Correct.", 15.84), 15.94, &frozen, Some(&prev)));
        assert!(keep_open_word(&sample_word("We", 16.32), 15.94, &frozen, Some(&prev)));
    }

    #[test]
    fn mandarin_tail_across_commit() {
        use crate::model::Units;
        let pieces = ["旧", "，", "重", "点", "。"].map(String::from);
        let tokens = [0, 1, 2, 3, 4].map(|id| Token { id, frame: 24 + id, logp: 0.0 });
        let stream = |n| words(&pieces, &tokens[..n], 0.0);
        assert!(display_tail(stream(2), Units::Char, 1.0, None).is_empty());
        let mut tail = display_tail(stream(5), Units::Char, 1.0, None);
        assert_eq!(tail.len(), 2);
        assert_eq!((&*tail[0].w, tail[0].t, tail[0].join), ("重", 1.04, false));
        assert_eq!((&*tail[1].w, tail[1].join), ("点。", true));
        // Survives `dedup_stream_tail` after committing "旧。".
        dedup_stream_tail(&mut tail, &[], &[(0.96, norm("旧。"))]);
        assert_eq!(tail.len(), 2);
        assert!(display_tail(stream(5), Units::Word, 1.0, None).is_empty());
        assert!(display_tail(stream(5), Units::Char, 1.0, Some(1.08)).is_empty());
    }

    #[test]
    fn mandarin_tail_preserves_opening_quote_and_internal_comma() {
        let pieces = ["旧", "“重", "，", "点"].map(String::from);
        let tokens = [0, 1, 2, 3].map(|id| Token { id, frame: 24 + id, logp: 0.0 });
        let tail = display_tail(words(&pieces, &tokens, 0.0), crate::model::Units::Char, 1.0, None);
        assert_eq!(tail[0].w, "“重，");
        assert_eq!(tail[1].w, "点");
    }

    #[test]
    fn cap_unit_cut_splits_char_word_and_preserves_word_level_open() {
        let pieces = ["今天", "，", "ASR", "2", "版", "。"].map(String::from);
        let tokens = [0, 1, 2, 3, 4, 5].map(|id| Token { id, frame: [220, 230, 280, 290, 300, 301][id as usize], logp: 0.0 });
        let ws = words(&pieces, &tokens, 0.0);
        assert_eq!(ws.len(), 1);
        assert_eq!(longest_pause(&ws), None);
        // Units::Word is completely untouched.
        assert_eq!(unit_pause_cut(&ws, crate::model::Units::Word, 0, (CAP + FR) as f64 / SR as f64), None);
        // Units::Char picks the widest inter-token pause (frame 230 -> 280, midpoint 255).
        let (k, split_byte, cut) = unit_pause_cut(&ws, crate::model::Units::Char, 0, (CAP + FR) as f64 / SR as f64).unwrap();
        assert_eq!((k, split_byte, cut), (0, "今天，".len(), 255 * FR));
        let (head, tail) = split_word(&ws[0], split_byte).unwrap();
        assert_eq!((head.w.as_str(), head.join), ("今天，", false));
        assert_eq!((tail.w.as_str(), tail.join), ("ASR2版。", true));
        // Remaining open is 1 word-level W; next pass via since() also yields 1 word-level W (no open.len() < prev.len()).
        let o0 = cut as f64 / SR as f64 - 0.02;
        let next_open = since(ws, o0);
        assert_eq!(next_open.len(), 1);
        assert_eq!((next_open[0].w.as_str(), next_open[0].join), ("ASR2版。", true));
    }

    #[test]
    fn cap_unit_cut_keeps_khmer_syllables_and_shared_tokens_intact() {
        let pieces = ["កា", "ខា", "គា"].map(String::from);
        let tokens = [0, 1, 2].map(|id| Token { id, frame: if id < 2 { 200 } else { 250 }, logp: 0.0 });
        let ws = words(&pieces, &tokens, 0.0);
        let (k, split_byte, cut) = unit_pause_cut(&ws, crate::model::Units::Khmer, 0, (CAP + FR) as f64 / SR as f64).unwrap();
        assert_eq!((k, split_byte, cut), (0, "កាខា".len(), 225 * FR));
        let (head, tail) = split_word(&ws[0], split_byte).unwrap();
        assert_eq!((head.w.as_str(), tail.w.as_str(), tail.join), ("កាខា", "គា", true));
        // All units on the same frame: never splits inside a shared frame/token.
        let same = words(&pieces[..2], &tokens[..2], 0.0);
        assert_eq!(unit_pause_cut(&same, crate::model::Units::Khmer, 0, (CAP + FR) as f64 / SR as f64), None);
        // Khmer combining mark + coeng cluster is preserved across cut via since().
        let km_pieces = ["កា", "្", "រ", "គា"].map(String::from);
        let km_tokens = [0, 1, 2, 3].map(|id| Token { id, frame: [200, 210, 220, 260][id as usize], logp: 0.0 });
        let km_ws = words(&km_pieces, &km_tokens, 0.0);
        let (_, sb, c) = unit_pause_cut(&km_ws, crate::model::Units::Khmer, 0, (CAP + FR) as f64 / SR as f64).unwrap();
        assert_eq!((sb, c), ("កា្រ".len(), 240 * FR));
        let km_next = since(km_ws, c as f64 / SR as f64 - 0.02);
        assert_eq!(km_next.len(), 1);
        assert_eq!(km_next[0].w, "គា");
    }

    #[test]
    fn cap_unit_cut_prefers_sure_gap_falls_back_on_short_pauses_and_advances_open0() {
        let pieces = ["甲", "乙", "丙", "丁"].map(String::from);
        // Gap 0->1 is 5 frames (0.20 s < PAUSE) well before SURE; gap 2->3 is 20 frames inside trailing SURE.
        let tokens = [0, 1, 2, 3].map(|id| Token { id, frame: [100, 105, 480, 500][id as usize], logp: 0.0 });
        let ws = words(&pieces, &tokens, 0.0);
        let heard = 505.0 * 0.04; // 20.20 s -> SURE cutoff at 18.70 s (frame 467.5)
        // Prefers the confirmed (heard - a.te >= SURE) gap 1->2 (frame 105 -> 480, midpoint 293).
        let (_, split_byte, cut) = unit_pause_cut(&ws, crate::model::Units::Char, 0, heard).unwrap();
        assert_eq!((split_byte, cut), ("甲乙".len(), 293 * FR));
        // If all gaps are shorter than PAUSE (e.g. 2 frames) and inside SURE, still falls back so CAP never stalls.
        let rapid = [0, 1].map(|id| Token { id, frame: [490, 492][id as usize], logp: 0.0 });
        let ws_rapid = words(&pieces[..2], &rapid, 0.0);
        let (_, sb, c) = unit_pause_cut(&ws_rapid, crate::model::Units::Char, 0, heard).unwrap();
        assert_eq!((sb, c), ("甲".len(), 491 * FR));
        // Even a 1-frame gap separates head and tail cleanly across o0 = cut/SR - 0.02.
        let tight = [0, 1].map(|id| Token { id, frame: [490, 491][id as usize], logp: 0.0 });
        let ws_tight = words(&pieces[..2], &tight, 0.0);
        let (_, sb1, c1) = unit_pause_cut(&ws_tight, crate::model::Units::Char, 0, heard).unwrap();
        assert_eq!((sb1, c1), ("甲".len(), 491 * FR));
        let tight_next = since(ws_tight, c1 as f64 / SR as f64 - 0.02);
        assert_eq!(tight_next.len(), 1);
        assert_eq!(tight_next[0].w, "乙");
        // Never returns a cut <= open0.
        assert_eq!(unit_pause_cut(&ws_rapid, crate::model::Units::Char, 491 * FR, heard), None);
        // Subsequent sentence cut still uses keep_open_word normally (no sticky unit_cut flag).
        let frozen = vec![(5.0, norm("sentence."))];
        assert!(keep_open_word(&sample_word("Am", 5.08), 5.10, &frozen, None));
    }

    #[cfg(feature = "std")]
    #[test]
    fn commit_past_cap_cuts_single_mandarin_word_and_leaves_word_mode_untouched() {
        let dir = std::env::var_os("TINYASR_TEST_MODELS")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| std::path::PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/models")));
        let pieces = ["今天", "，", "ASR", "2", "版", "。"].map(String::from);
        let tokens = [0, 1, 2, 3, 4, 5].map(|id| Token { id, frame: [220, 230, 280, 290, 300, 301][id as usize], logp: 0.0 });
        let ws = words(&pieces, &tokens, 0.0);
        if let Ok(m) = Models::load_file(dir.join("zh.tzf"), dir.join("silero_vad.onnx")) {
            let mut s = Session::new(&m, "zh-Hans", Options { beam: 1, ..Options::default() }).unwrap();
            s.dec_len = CAP + FR;
            s.full_at = CAP + FR;
            s.open = ws.clone();
            s.commit(false);
            assert_eq!(s.open0, 255 * FR);
            assert_eq!(s.ctx_len, CTX);
            assert_eq!(s.open.len(), 1);
            assert_eq!((s.open[0].w.as_str(), s.open[0].join), ("ASR2版。", true));
            let committed: Vec<String> = s
                .ev
                .iter()
                .flat_map(|e| match e {
                    Event::Commit(ws) => ws.iter().map(|w| w.text.clone()).collect(),
                    _ => Vec::new(),
                })
                .collect();
            assert_eq!(committed, ["今", "天，"]);
        }
        if let Ok(m) = Models::load_file(dir.join("en.tzf"), dir.join("silero_vad.onnx")) {
            let mut s = Session::new(&m, "en", Options { beam: 1, ..Options::default() }).unwrap();
            s.dec_len = CAP + FR;
            s.full_at = CAP + FR;
            s.open = ws;
            s.commit(false);
            assert_eq!(s.open0, 0);
            assert!(s.ev.is_empty());
        }
    }

    #[test]
    fn dedup_late_stream_words() {
        let open = vec![sample_word("думаешь?", 1.2)];
        let mut tw = vec![sample_word("дума", 1.3), sample_word("дальше", 1.5)];
        dedup_stream_tail(&mut tw, &open, &[]);
        assert_eq!(tw.len(), 1);
        assert_eq!(tw[0].w, "дальше");

        // Reproduces real-audio AMI clip ami_00193 ("Obviously" -> "Obviously, obviously.")
        let open_en = vec![sample_word("Obviously", 1.0)];
        let mut tw_en = vec![sample_word("obviously", 1.15)];
        dedup_stream_tail(&mut tw_en, &open_en, &[]);
        assert!(tw_en.is_empty());

        // Empty open after a sentence cut falls back to last_frozen
        let frozen = vec![(1.2, norm("hello."))];
        let mut tw_f = vec![sample_word("hello", 1.3), sample_word("next", 1.4)];
        dedup_stream_tail(&mut tw_f, &[], &frozen);
        assert_eq!(tw_f.len(), 1);
        assert_eq!(tw_f[0].w, "next");

        // Same word beyond 0.8 s window is kept
        let mut tw_far = vec![sample_word("hello", 2.5)];
        dedup_stream_tail(&mut tw_far, &[], &frozen);
        assert_eq!(tw_far.len(), 1);
        assert_eq!(tw_far[0].w, "hello");
    }

    #[cfg(feature = "std")]
    #[test]
    fn quiet_is_dropped() {
        let dir = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/models"));
        let Ok(m) = Models::load_file(dir.join("en-ru-uk.tzf"), dir.join("silero_vad.onnx")) else { return };
        let id = |start| m.asr.pieces.iter().position(|p| p.starts_with('▁') == start && p.chars().all(|c| c == '▁' || c.is_alphabetic()) && p.len() > 5).unwrap() as u32;
        let mut r = 1u32;
        let mut noise = |secs: i64| -> Vec<f32> {
            (0..secs * SR).map(|_| {
                r = r.wrapping_mul(1664525).wrapping_add(1013904223);
                ((r >> 16) as f32 / 32768.0 - 1.0) * 0.0017
            }).collect()
        };
        for (low_cpu, win) in [(false, 30), (true, 10)] {
            let mut s = Session::new(&m, "en", Options { low_cpu, clock: Some(alloc::boxed::Box::new(|| 0.0)), ..Options::default() }).unwrap();
            let (mut all, mut at) = (Vec::new(), None);
            for push in [1; 90].into_iter().chain([60]) {
                let x = noise(push);
                let (a, b) = x.split_at(1000);
                s.push(a);
                s.push(b);
                all.extend(x);
                let (kept, sec) = (s.aud.len() as i64, s.pos / SR);
                assert!(kept >= win.min(sec) * SR && kept <= (win + 5) * SR, "{} s kept after {sec} s", kept / SR);
                assert_eq!((s.vf.len() as i64 * FR, s.aud0 + kept, s.pos), (kept, s.pos, all.len() as i64));
                assert!(s.aud == all[all.len() - s.aud.len()..], "not the end of the input after {sec} s");
                if sec == 40 {
                    s.stoks.extend([(true, 20), (false, 0)].map(|(start, back)| Token { id: id(start), frame: (s.pos / FR - back) as u32, logp: 0.0 }));
                }
                if sec >= 40 {
                    let ws = s.stream_words();
                    let now: Vec<(f32, f32)> = s.out(&ws, ws.iter().map(|w| w.w.clone()), 0.0).iter().map(|w| (w.start, w.end)).collect();
                    assert_eq!(now.len(), 1);
                    assert_eq!(*at.get_or_insert(now.clone()), now);
                }
            }
            assert!(s.pending.capacity() <= 2 * FR as usize);
        }
    }

    #[cfg(feature = "std")]
    #[test]
    fn sound_without_words_is_cut() {
        use core::f32::consts::TAU;
        let dir = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/models"));
        let Ok(m) = Models::load_file(dir.join("en-ru-uk.tzf"), dir.join("silero_vad.onnx")) else { return };
        let mut s = Session::new(&m, "ru", Options { low_cpu: true, clock: Some(alloc::boxed::Box::new(|| 0.0)), ..Options::default() }).unwrap();
        let id = m.asr.pieces.iter().position(|p| p.starts_with('▁') && p.len() > 6).unwrap();
        let (mut phase, mut words) = (0.0f32, Vec::new());
        for n in 1..=45 * SR / FR {
            let x: Vec<f32> = ((n - 1) * FR..n * FR)
                .map(|i| {
                    let t = (i % SR) as f32 / SR as f32;
                    let a = 0.5 - 0.5 * (TAU * 4.0 * t).cos();
                    phase = (phase + 130.0 / SR as f32 * (1.0 + 0.15 * (TAU * 2.0 * t).sin())) % 1.0;
                    let u = phase / 130.0;
                    let v = (TAU * u * (280.0 + 420.0 * a)).sin() + 0.5 * (TAU * u * (2200.0 - 1000.0 * a)).sin();
                    0.3 * (-250.0 * u).exp() * v * (0.1 + 0.9 * a)
                })
                .collect();
            for e in s.push(&x) {
                if let Event::Commit(w) = e {
                    words.extend(w.into_iter().map(|w| norm(&w.text)));
                }
            }
            if n == 19 * SR / FR {
                s.stoks.push(Token { id: id as u32, frame: 300, logp: 0.0 });
            }
            assert!((s.aud.len() as i64) < CAP + 2 * CTX, "{} s kept", s.aud.len() as i64 / SR);
            assert!(s.vf.last().is_none_or(|v| *v), "not heard as speech");
        }
        assert_eq!(words.iter().filter(|w| **w == norm(&m.asr.pieces[id])).count(), 1, "{words:?}");
    }

    #[test]
    fn silent_tail_skip_guard() {
        // Pure silence or punctuation-only stream tail skips redecode.
        assert!(skip_silent_redecode(false, &[], Vec::new));
        assert!(skip_silent_redecode(false, &[], || vec![sample_word(".", 1.2), sample_word("。", 1.4)]));
        // A flushed alphanumeric stream word after open0 still triggers redecode.
        assert!(!skip_silent_redecode(false, &[], || vec![sample_word("yes", 1.2)]));
        // Spoken VAD or open words never skip (and do not even need to inspect the tail).
        assert!(!skip_silent_redecode(true, &[], || panic!("tail should not be evaluated when spoke is true")));
        assert!(!skip_silent_redecode(false, &[sample_word("hi", 0.5)], || panic!("tail should not be evaluated when open is non-empty")));
        // A late stream copy of a just-frozen word is deduped by `dedup_stream_tail` and skipped.
        let frozen = vec![(1.2, norm("hello."))];
        let mut tw = vec![sample_word("hello", 1.3)];
        dedup_stream_tail(&mut tw, &[], &frozen);
        assert!(skip_silent_redecode(false, &[], || tw));
    }

    #[cfg(feature = "std")]
    #[test]
    fn finish_silence_skips_redecode_but_stream_word_runs_it() {
        let dir = std::env::var_os("TINYASR_TEST_MODELS")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| std::path::PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/models")));
        let Ok(m) = Models::load_file(dir.join("bg-sr-hr-bs-sl-mk.tzf"), dir.join("silero_vad.onnx")) else { return };
        // Pure silence: finish() must skip redecode(true) and commit no words (#29, #34, #133).
        let mut s = Session::new(&m, "sl", Options { beam: 1, ..Options::default() }).unwrap();
        let mut ev = s.push(&[0.0; 16_000]);
        ev.extend(s.finish());
        assert_eq!(s.full_at, 0, "silent finish should skip redecode(true)");
        assert_eq!(s.dec_len, 0, "silent finish should not run full pass");
        for e in ev {
            if let Event::Commit(ws) = e {
                assert!(ws.is_empty(), "unexpected words on silence: {ws:?}");
            }
        }
        assert!(s.finish().is_empty());

        // Short speech missed by VAD but heard by the stream: finish() must still run redecode(true).
        let mut s2 = Session::new(&m, "sl", Options { beam: 1, ..Options::default() }).unwrap();
        s2.push(&[0.0; 16_000]);
        let id = m.asr.pieces.iter().position(|p| p.starts_with('▁') && p.chars().any(char::is_alphanumeric)).unwrap() as u32;
        s2.stoks.push(Token { id, frame: 10, logp: 0.0 });
        s2.finish();
        assert_eq!(s2.full_at, 16_000, "non-silent stream word should still trigger final redecode");
    }
}
