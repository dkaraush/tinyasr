//! Live recognition: the logic of the web demo's worker (asr/tinyzipf/web/demo_template.html).
//!
//! One streaming pass (320 ms chunks) over all the audio gives the live text; the "open" region (after the last
//! frozen sentence) is re-decoded with full context, with left context before it, at every short pause and every
//! 0.32 to 0.64 s of new audio (the longer the open sentence, the longer the wait; less often on a slow device and in
//! `low_cpu`), preferably in the gap after a word. Speech / silence: Silero VAD. A sentence ends when the model's
//! end-of-turn head says the speaker has finished (read at 0.24 s of silence, from a second pass over the turn; a "no"
//! again at 0.48 s), after 3 s of silence anyway, or when the re-decode writes . ? ! and the next sentence has already
//! started; `finish` freezes everything (the last sentence's end: see `close_last`). The language is fixed for the
//! session: to change it, start another one.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::model::{FrontCache, Token};

#[cfg(not(feature = "std"))]
use crate::compat::F64Ext;
use crate::text::{EOU_TOKEN, W, balance_quotes, cap, end_mark, is_end, norm, show_quotes, spans, trim_trail, units, words};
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
/// Re-decode this often (0.32 s) right after a cut while there is new audio: the stream's words are often
/// corrected by the re-decode, so this is how soon the right word shows. A slow device re-decodes less often: the gap
/// after each one is twice its time (at most ~1/3 of real time).
const REFRESH: i64 = 5120;
/// A re-decode reads the whole open sentence, so the longer that is the longer the wait for the next one: a fifth of
/// it, from `REFRESH` up to this (0.64 s). `low_cpu`: from twice `REFRESH` up to `REFRESH_MAX_LOW` (0.8 s). The length
/// counts from the last cut, with the silence before the speech.
const REFRESH_MAX: i64 = 2 * REFRESH;
const REFRESH_MAX_LOW: i64 = 12800;
/// Frames of quiet that look like the gap after a word (80 ms): a re-decode due soon (`DIP_OF` of the wait gone, and
/// at least the shortest wait) runs there, where the last word is whole.
const DIP: i64 = 2;
/// Three fifths.
const DIP_OF: (i64, i64) = (3, 5);
/// How far a re-decode can move a word of the last one (s).
const RETIMED: f64 = 0.5;
/// Frames of speech (0.2 s) a re-decode waits for when a sound begins.
const ONSET: usize = 5;
/// Frames of speech (0.4 s) behind words that stay when the next re-decode writes nothing.
const HEARD: usize = 10;
/// Audio a re-decode must have heard after a sentence end it writes before that sentence is frozen (s).
const SURE: f64 = 1.5;
/// Re-decoded length that forces a cut at the longest pause.
pub(crate) const CAP: i64 = 20 * SR;
/// Silence after the audio of a full pass (the model writes the last word only once it has heard some).
pub(crate) const TAIL: usize = 12800;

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
    blank: bool,    // the last re-decode wrote no word of the open sentence
    said: bool,     // speech heard since the last one that did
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
    front: FrontCache, // what the last re-decode computed before the encoder
    open_ends: Vec<(f64, String)>, // sentence ends the last re-decode wrote (end s, word)
    prev_ends: Vec<(f64, String)>, // and the one before it
    last_frozen: Vec<(f64, String)>, // last few frozen words (end s, norm) to dedup late stream tail after freeze
    committed: Vec<Vec<Word>>, // kept only when tinypar is set, to format with full context at finish()
    ctx_graph: Option<crate::context::ContextGraph>, // context biasing for full-context re-decodes
}

impl<'m> Session<'m> {
    /// `lang`: the one language to recognize in: a code of [`Models::langs`], or a plain language the model has variants
    /// of ("uz": its first, "uz-Latn"). No language (""), a list, or a language the model does not have is an
    /// error: to choose among several, run [`crate::lid::Model::detect`] first and pass its answer.
    pub fn new(m: &'m Models, lang: &str, opt: Options) -> Result<Session<'m>, String> {
        let lang = m.one_lang(lang)?;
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
            blank: false,
            said: false,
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
            front: FrontCache::default(),
            open_ends: Vec::new(),
            prev_ends: Vec::new(),
            last_frozen: Vec::new(),
            committed: Vec::new(),
            ctx_graph: None,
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

    fn push_here(&mut self, x: &[f32]) -> Vec<Event> {
        if self.finished {
            return Vec::new();
        }
        self.pending.extend_from_slice(x);
        let n = self.pending.len() / FR as usize * FR as usize;
        let frames: Vec<f32> = self.pending.drain(..n).collect();
        for f in frames.chunks_exact(FR as usize) {
            self.frame(f);
        }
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
            let rest = self.stream.finish();
            self.stoks.extend(rest);
        }
        self.redecode(true);
        if self.blank {
            // as at any sentence's end: the words on screen that only the stream wrote
            self.open.extend(self.stream_tail(false));
        }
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
        let sp = spans(&ws, from, |f| usize::try_from(f - f0).ok().and_then(|i| self.vf.get(i).copied()));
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

    /// Keep only the audio a re-decode can still need (open region + left context).
    fn trim(&mut self) {
        let keep = (self.open0 - CTX).max(0);
        let k = ((keep - self.aud0) / FR).max(0) as usize;
        let k = k.min(self.aud.len() / FR as usize);
        self.aud.drain(..k * FR as usize);
        self.vf.drain(..k.min(self.vf.len()));
        self.aud0 += k as i64 * FR;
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
        self.out(ws, ws.iter().enumerate().map(|(i, w)| if i == 0 && self.ended { cap(&w.w) } else { w.w.clone() }), self.last_end)
    }

    /// Whether to search a re-decode again, greedily (`last`: see [`Session::redecode`]; `wrote`: it wrote open words).
    fn again(&self, last: bool, wrote: bool) -> bool {
        last && !wrote && self.opt.beam > 1 && self.unwritten()
    }

    /// Whether words seem to have been said that the open text does not have: the stream wrote some, or without it (it
    /// was dropped) the VAD heard more of a sentence that has words.
    fn unwritten(&self) -> bool {
        if self.skip_stream { self.said && !self.open.is_empty() } else { !self.stream_tail(false).is_empty() }
    }

    /// The stream's words after the open ones. `longer`: as in [`without_copies`].
    fn stream_tail(&self, longer: bool) -> Vec<W> {
        // after the last word the re-decode wrote (not after the audio it saw: if it wrote nothing for the end, the
        // stream's words stay)
        let o0 = self.open0 as f64 / SR as f64;
        let after = self.open.last().map_or(o0, |w| w.te + 0.04);
        let tw: Vec<W> = self.stream_words().into_iter().filter(|w| w.t >= after && w.t >= o0).collect();
        // the full pass times a word earlier than the stream: the stream's copy of the re-decode's last (or the
        // just-frozen) words can pass the time filter
        if let Some(lw) = self.open.last() {
            let last: Vec<String> = self.open[self.open.len().saturating_sub(3)..].iter().map(|w| norm(&w.w)).collect();
            without_copies(tw, &last, lw.te, longer)
        } else if let Some((te, _)) = self.last_frozen.last() {
            let last: Vec<String> = self.last_frozen.iter().map(|(_, w)| w.clone()).collect();
            without_copies(tw, &last, *te, longer)
        } else {
            tw
        }
    }

    /// Frozen words go out once (commit); the open region and the live tail on every change.
    #[cold]
    fn display(&mut self) {
        let tw = self.stream_tail(true);
        // the tail's first letter is capitalized as one string (the first word with a letter)
        let mut open = self.cap_first(&self.open);
        let from = open.last().map_or(self.last_end, |w| w.end as f64); // the tail goes on after the open words
        let mut tail: Vec<Word> = self.out(&tw, tw.iter().map(|w| w.w.clone()), from);
        if self.open.is_empty() && self.ended {
            if let Some(w) = tail.iter_mut().find(|w| w.text.chars().any(|c| c.is_alphanumeric())) {
                w.text = cap(&w.text);
            }
        }
        // a pause the end-of-turn head says the speaker goes on after: "..." on the last word shown (no mark or a
        // plain full stop) until speech comes back; shown only, never committed
        let lang = &self.m.asr.langs[self.lang];
        if let Some(w) = if tail.is_empty() { open.last_mut() } else { tail.last_mut() }.filter(|w| self.unfinished && open_end(&w.text, lang)) {
            w.text = close(&w.text, false, lang);
        }
        let mut key = String::new();
        for w in open.iter().chain([Word { text: "\0".into(), start: 0.0, end: 0.0, join: false }].iter()).chain(&tail) {
            key.push_str(&w.text);
            key.push(' ');
        }
        if key != self.last_shown {
            self.last_shown = key;
            self.ev.push(Event::Partial { open, tail });
        }
    }

    /// `last`: the sentence is over, no later pass can still write its words.
    fn redecode(&mut self, last: bool) {
        // left context, by how the last sentence was cut: none after an end of utterance, 1 s after a dot inside a
        // re-decode, 4 s after a forced cut mid-sentence
        let a = self.aud0.max(self.open0 - self.ctx_len) / FR;
        let b = self.pos / FR; // frames (cuts and the buffer are frame aligned)
        if b * FR - self.open0 < SR / 5 {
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
        // in low_cpu mode, mid-sentence live refreshes use greedy (beam 1), while sentence-end / finish use opt.beam
        let beam = if self.opt.low_cpu && !last { 1 } else { self.opt.beam };
        let mut tk = self.m.asr.full_cached(&x, self.lang, beam, true, self.ctx_graph.as_ref(), &mut self.front);
        let mut once = None;
        // on noisy speech the beam can take silence for the likeliest text of a whole sentence, where a greedy search
        // writes it. In a sentence's last pass that would lose what was said since the one before (or leave a word the
        // stream has half of: "ton" for "tonight"), so there it is searched again; not without a sign of new words,
        // greedy also writes phrases nobody said
        let writes = |t: &Token| t.id != EOU_TOKEN && map[(t.frame as usize).min(map.len() - 1)] * FR >= self.open0;
        if self.again(last, tk.iter().any(writes)) {
            once = self.now();
            tk = self.m.asr.full_cached(&x, self.lang, 1, true, self.ctx_graph.as_ref(), &mut self.front);
        }
        self.blank = !tk.iter().any(writes);
        self.said &= self.blank;
        let took = |end: Option<f64>| match (t0, end) {
            (Some(a), Some(b)) => b - a,
            _ => x.len() as f64 / SR as f64 * self.opt.decode_rtf as f64,
        };
        let secs = took(self.now());
        if !self.skip_stream && x.len() >= SR as usize {
            // the device's speed: one pass, not the second search with it
            let rtf = once.map_or(secs, |t| took(Some(t))) / (x.len() as f64 / SR as f64);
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
        let open: Vec<W> = all.into_iter().filter(|w| w.t >= o0).collect();
        // of the earlier words before its first one (`keep_start`) those stay that two re-decodes in a row wrote: over the
        // first moments of a sound the model often guesses words nobody said, and the next one, hearing more, writes others.
        // One that writes nothing at all says nothing about them (the model goes blank on some short sentences): they stay,
        // if they came from enough speech
        let near = |w: &W, l: &[W]| l.iter().any(|o| (o.te - w.te).abs() < RETIMED && norm(&o.w) == norm(&w.w));
        let blank = open.is_empty();
        let open = keep_start(prev.clone(), open, |w| near(w, &self.sure) || (blank && self.heard >= HEARD));
        if !blank {
            self.heard = self.frames(a, b).1.iter().filter(|v| **v).count();
        }
        self.sure = open.iter().filter(|w| near(w, &prev)).cloned().collect();
        let ends = open.iter().filter(|w| is_end(&w.w, &self.m.asr.langs[self.lang])).map(|w| (w.te, norm(&w.w))).collect();
        self.prev_ends = core::mem::replace(&mut self.open_ends, ends);
        self.open = open;
        self.full_at = b * FR;
        self.full_dirty = false;
        self.ntok = self.stoks.len();
        self.commit(false);
    }

    /// The first n open words are final; the open region restarts at sample `cut`, with `ctx` samples of left context.
    fn freeze(&mut self, n: usize, cut: i64, ctx: i64) {
        if n == 0 {
            return;
        }
        let mut ws = self.open[..n].to_vec();
        if self.ended {
            ws[0].w = cap(&ws[0].w);
        }
        let ws = balance_quotes(ws);
        let words = self.out(&ws, ws.iter().map(|w| w.w.clone()), self.last_end);
        if let Some(w) = words.last() {
            self.last_end = w.end as f64;
        }
        if self.m.para.is_some() {
            self.committed.push(words.clone());
        }
        self.ev.push(Event::Commit(words));
        self.ended = is_end(&self.open[n - 1].w, &self.m.asr.langs[self.lang]);
        let start = n.saturating_sub(3);
        self.last_frozen = self.open[start..n].iter().map(|w| (w.te, norm(&w.w))).collect();
        let b = (cut as f64 / FR as f64).round() as i64 * FR;
        self.open.drain(..n);
        self.open0 = b;
        self.ctx_len = ctx;
        self.trim();
    }

    fn commit(&mut self, all: bool) {
        let ws = &self.open;
        if all {
            self.freeze(ws.len(), self.pos, 0);
            return;
        }
        let at = |j: usize| ((ws[j].te + ws[j + 1].t) / 2.0 * SR as f64).round() as i64;
        // a sentence end that the next sentence has already followed, once the re-decode heard SURE of audio after it
        // and the one before wrote it there too (one over a short stretch can end a sentence at a pause that more
        // audio shows to go on; the open text is on screen either way)
        if let Some(j) = (0..ws.len().saturating_sub(1)).rev().find(|&j| is_end(&ws[j].w, &self.m.asr.langs[self.lang])) {
            let heard = (self.full_at as f64 / SR as f64 - ws[j].te) >= SURE;
            if !heard || !self.prev_ends.iter().any(|(te, w)| (te - ws[j].te).abs() < 0.12 && *w == norm(&ws[j].w)) {
                return;
            }
            let cut = at(j);
            self.freeze(j + 1, cut, SR);
            return;
        }
        // no dot: when the re-decoded audio passes CAP, cut at the longest pause between words
        if self.dec_len > CAP && ws.len() > 1 {
            if let Some(j) = longest_pause(ws) {
                let cut = at(j);
                self.freeze(j + 1, cut, CTX);
            }
        }
    }

    /// The sentence is over (end of utterance): freeze the open text, words the re-decode did not give taken from the
    /// stream; a dot is added if the model wrote none.
    fn end_sentence(&mut self) {
        let p0 = self.pos - self.quiet * FR; // where the pause began
        // low_cpu's passes before this one were greedy: only one just made stands
        let greedy = self.opt.low_cpu && self.full_at < self.pos - FR;
        if greedy || !stands(self.full_dirty, self.full_at, self.open0, p0) || (self.blank && self.unwritten()) {
            self.redecode(true);
        }
        let lim = p0 as f64 / SR as f64 + 0.5;
        let extra: Vec<W> = self.stream_tail(false).into_iter().filter(|w| w.t < lim).collect();
        self.open.extend(extra);
        self.spoke = false;
        self.said = false;
        self.unfinished = false;
        self.turn0 = self.pos;
        let Some(last) = self.open.last_mut() else {
            // nothing said (a noise the VAD took for speech): done with this audio, as in file mode; left in the open
            // region, it would be decoded again with the next sentence, and the model writes words on it
            self.open0 = self.pos - FR;
            self.ctx_len = 0;
            self.trim();
            return;
        };
        if !is_end(&last.w, &self.m.asr.langs[self.lang]) {
            last.w = crate::compat::cat_char(trim_trail(&last.w, &self.m.asr.langs[self.lang]), end_mark(&self.m.asr.langs[self.lang]));
        }
        self.freeze(self.open.len(), self.pos - FR, 0);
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
        let eou_win = if self.opt.low_cpu { 10 * SR } else { 30 * SR };
        let from = self.aud0.max(self.turn0).max(self.pos - eou_win);
        let mut turn = self.audio(from, self.pos).to_vec();
        turn.resize(turn.len() + (PAD - self.quiet.min(PAD)) as usize * FR as usize, 0.0);
        let Some(p) = self.m.eou(&turn, self.lang) else { return };
        self.ev.push(Event::Eou { at: self.pos as f32 / SR as f32, p });
        if let Some(last) = self.open.last_mut() {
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
            let eou_win = if self.opt.low_cpu { 10 * SR } else { 30 * SR };
            if head && !self.opt.low_cpu && q == 6 {
                let from = self.aud0.max(self.turn0).max(self.pos - eou_win);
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
                    let from = self.aud0.max(self.turn0).max(self.pos - eou_win);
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
        }
        self.quiet = if voiced { 0 } else { self.quiet + 1 };
        self.vf.push(voiced);
        if voiced {
            self.full_dirty = true;
            self.said = true;
        }
        if self.stoks.len() > self.ntok {
            self.full_dirty = true; // the stream heard something even if the VAD did not say so
        }
        // not on the first moments of a sound: the model guesses whole words from 40 ms of it
        let onset = voiced && self.vf.iter().rev().take(ONSET).any(|v| !v);
        // at most ~1/3 of real time on re-decodes (1/4 in low_cpu): the next one waits for 2x (3x) the audio the last one took
        let waited = self.pos - self.full_at;
        if self.full_dirty
            && !onset
            && !self.eou // `end_sentence` re-decodes at 0.48 s anyway
            && waited as f64 >= self.gap
            && due(self.pos - self.open0, waited, self.quiet, self.opt.low_cpu)
        {
            self.redecode(false);
        }
        self.display();
    }
}

/// Whether a sentence's end (its pause began at sample `p0`) can keep the last re-decode's text: nothing new was heard
/// since, and that pass of this sentence (open since `open0`) heard a pause after the last word. One over a shorter
/// silence may have cut the word's end off.
fn stands(full_dirty: bool, full_at: i64, open0: i64, p0: i64) -> bool {
    !full_dirty && full_at > open0 && full_at >= p0 + PAUSE * FR
}

/// Whether the open sentence (`open` samples) is due for a re-decode, `waited` samples after the last one, with `quiet`
/// frames of silence behind: at a pause, after the wait its length asks for, or a little before that in the gap after
/// a word.
fn due(open: i64, waited: i64, quiet: i64, low_cpu: bool) -> bool {
    let (shortest, longest) = if low_cpu { (REFRESH * 2, REFRESH_MAX_LOW) } else { (REFRESH, REFRESH_MAX) };
    let wait = (open / 5).clamp(shortest, longest);
    quiet >= PAUSE || waited >= wait || (quiet == DIP && waited >= (wait * DIP_OF.0 / DIP_OF.1).max(shortest))
}

/// The stream's words `tw` without its copies at their start of the `last` words before them (normalized, the last one
/// ending at `te`): stream words within 0.8 s that repeat those or are a piece of one ("дума" after "думаешь?") go.
/// `longer`: so do words one of those is a piece of. For the text on screen only: it may be another word ("so",
/// "something"), and what a sentence's end leaves out is lost.
fn without_copies(mut tw: Vec<W>, last: &[String], te: f64, longer: bool) -> Vec<W> {
    let (mut k, mut j) = (0, 0);
    while k < tw.len() && tw[k].t < te + 0.8 {
        let nt = norm(&tw[k].w);
        let Some(i) = last[j.min(last.len())..].iter().position(|w| {
            *w == nt || (!w.is_empty() && nt.chars().count() >= 2 && (w.starts_with(&nt) || (longer && nt.starts_with(w.as_str()))))
        }) else {
            break;
        };
        j += i + 1;
        k += 1;
    }
    tw.drain(..k);
    tw
}

/// The open words after a re-decode that wrote `open`, `prev` before it. The earlier words before its first one
/// stay if it wrote fewer words than the last one, or if two or more of them would go: that is a phrase it left out, which
/// the words said since the last one can outnumber. One alone is mostly the first word timed later, or corrected. Where the new words begin among the earlier ones: at the same word if it is there (the same words
/// timed later are not a phrase left out, and no word between goes), else by time.
fn keep_start(mut prev: Vec<W>, open: Vec<W>, stays: impl Fn(&W) -> bool) -> Vec<W> {
    let Some(first) = open.first().map(|w| w.t) else {
        prev.retain(stays);
        return prev;
    };
    // the place in `prev` of the new word k, as it was timed then
    let place = |k: usize| {
        let (w, off) = (norm(&open[k].w), |p: &W| (p.t - open[k].t).abs());
        let same = prev.iter().enumerate().filter(|(_, p)| !w.is_empty() && off(p) < RETIMED && norm(&p.w) == w);
        same.min_by(|a, b| off(a.1).total_cmp(&off(b.1))).map(|(i, _)| i)
    };
    let before = prev.iter().take_while(|w| w.te < first - 0.1).count();
    let n = match (0..open.len().min(3)).find_map(|k| Some((k, place(k)?))) {
        Some((0, i)) => i,
        // the first k words changed: as many earlier ones, if near enough, are those
        Some((k, i)) => before.min(i.saturating_sub(k).max(prev.iter().take_while(|w| w.t < first - RETIMED).count())),
        None => before,
    };
    let n = prev[..n].iter().take_while(|w| w.t < first).count();
    if open.len() >= prev.len() && n < 2 {
        return open;
    }
    prev.truncate(n);
    prev.retain(stays);
    prev.extend(open);
    prev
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
    let mut x = Vec::with_capacity(keep.len() * FR as usize + TAIL);
    for &k in &keep {
        x.extend_from_slice(&fr[k * FR as usize..(k + 1) * FR as usize]);
    }
    x.resize(x.len() + TAIL, 0.0);
    (x, keep.into_iter().map(|k| a + k as i64).collect())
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

/// A last word the end-of-turn head may still close: no . ? ! or a plain full stop (not "..."). Not Khmer: its chat
/// style has no mark at the end of a message (and no "...").
pub(crate) fn open_end(w: &str, lang: &crate::model::LangInfo) -> bool {
    lang.code != "km" && (!is_end(w, lang) || (w.ends_with(end_mark(lang)) && !w.ends_with("...")))
}

/// The last word of the audio closed: a full stop if the speaker had finished, else "..." (a full stop taken off).
pub(crate) fn close(w: &str, finished: bool, lang: &crate::model::LangInfo) -> String {
    let base = trim_trail(w.trim_end_matches(end_mark(lang)), lang);
    if finished { crate::compat::cat_char(base, end_mark(lang)) } else { crate::compat::cat2(base, "...") }
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::LangInfo;

    /// The wait for a re-decode grows with the open sentence, between its bounds; a pause or the gap after a word
    /// shortens it, never under the shortest wait.
    #[test]
    fn redecode_waits() {
        let s = |v: f64| (v * SR as f64) as i64;
        // (open sentence s, low_cpu, wait s)
        for (open, low, wait) in [(0.5, false, 0.32), (1.6, false, 0.32), (2.4, false, 0.48), (30.0, false, 0.64), (1.0, true, 0.64), (3.6, true, 0.72), (30.0, true, 0.8)] {
            assert!(due(s(open), s(wait), 0, low), "{open} {low}");
            assert!(!due(s(open), s(wait) - FR, 0, low), "{open} {low}");
            assert!(due(s(open), 0, PAUSE, low), "a pause {open}");
        }
        // the gap after a word: from three fifths of the wait, exactly at 2 quiet frames
        assert!(due(s(30.0), s(0.64) * 3 / 5, DIP, false));
        assert!(!due(s(30.0), s(0.64) * 3 / 5 - FR, DIP, false));
        assert!(!due(s(30.0), s(0.64) * 3 / 5, DIP + 1, false));
        assert!(!due(s(1.0), REFRESH - FR, DIP, false));
        assert!(!due(s(1.0), 2 * REFRESH - FR, DIP, true));
    }

    /// A sentence's end keeps the last re-decode's text only if that pass heard a pause after the last word and
    /// nothing was heard since.
    #[test]
    fn a_sentence_end_hears_the_last_word_out() {
        let p0 = 100 * FR; // where the pause began
        assert!(stands(false, p0 + PAUSE * FR, 0, p0));
        assert!(!stands(false, p0 + (PAUSE - 1) * FR, 0, p0)); // the word's end may be cut off
        assert!(!stands(false, p0 + 2 * FR, 0, p0));
        assert!(!stands(true, p0 + PAUSE * FR, 0, p0)); // something new was heard
        assert!(!stands(false, p0 + PAUSE * FR, p0 + PAUSE * FR, p0)); // no pass over this sentence yet
    }

    /// A re-decode that leaves out the start of the open sentence does not take a phrase away, however many new words it
    /// wrote after it (measured on a noisy Ukrainian dictation); one word less is a correction.
    #[test]
    fn a_redecode_keeps_the_phrase_it_left_out() {
        let ws = |t: &[(&str, f64)]| -> Vec<W> { t.iter().map(|&(w, t)| W { w: w.into(), t, te: t + 0.2, ..W::default() }).collect() };
        let text = |v: Vec<W>| v.iter().map(|w| w.w.clone()).collect::<Vec<_>>().join(" ");
        let prev = [("Бо,", 26.7), ("будь", 27.2), ("ласка,", 27.4), ("сьогодні", 28.2)];
        let second = [("а", 28.8), ("я", 29.0), ("ввечері", 29.1), ("перекажу", 29.9), ("тобі", 30.4)];
        assert_eq!(text(keep_start(ws(&prev), ws(&second), |_| true)), "Бо, будь ласка, сьогодні а я ввечері перекажу тобі");
        // fewer words than before: any word before the first one stays
        assert_eq!(text(keep_start(ws(&prev[..3]), ws(&prev[1..2]), |_| true)), "Бо, будь");
        assert_eq!(text(keep_start(ws(&prev), Vec::new(), |_| true)), "Бо, будь ласка, сьогодні");
        // of the words left out, those that only one re-decode wrote go (`redecode`: `sure`)
        assert_eq!(text(keep_start(ws(&prev), ws(&second), |w| w.w != "Бо,")), "будь ласка, сьогодні а я ввечері перекажу тобі");
        assert_eq!(text(keep_start(ws(&prev), Vec::new(), |_| false)), "");
        // the same first word, timed later: not twice
        assert_eq!(text(keep_start(ws(&[("This", 16.4), ("is", 17.0)]), ws(&[("This", 16.8), ("is", 17.0), ("a", 17.2)]), |_| true)), "This is a");
    }

    /// The same words timed anew are not doubled, however far they moved, and no word between the kept ones and the new
    /// first one goes.
    #[test]
    fn a_redecode_meets_the_kept_words_at_its_first_word() {
        // words of one token (t = te), as short ones come
        let ws = |t: &[(&str, f64, f64)]| -> Vec<W> { t.iter().map(|&(w, t, te)| W { w: w.into(), t, te, ..W::default() }).collect() };
        let text = |v: Vec<W>| v.iter().map(|w| w.w.clone()).collect::<Vec<_>>().join(" ");
        // the first word 0.16 s later, and one word fewer (the last two became one)
        let prev = [("Я", 8.84, 8.84), ("не", 9.16, 9.16), ("проти", 9.48, 9.6), ("вился", 9.7, 10.4)];
        let open = [("Я", 9.0, 9.0), ("не", 9.16, 9.16), ("противился", 9.48, 10.4)];
        assert_eq!(text(keep_start(ws(&prev), ws(&open), |_| true)), "Я не противился");
        // two short first words, both later
        let prev = [("Do", 1.0, 1.0), ("I", 1.12, 1.12), ("have", 1.44, 1.44)];
        let open = [("Do", 1.24, 1.24), ("I", 1.36, 1.36), ("have", 1.48, 1.48), ("to?", 1.6, 1.7)];
        assert_eq!(text(keep_start(ws(&prev), ws(&open), |_| true)), "Do I have to?");
        // the same with the words after them corrected, as many as before (measured: uk, cut-off speech)
        let prev = [("Я", 14.12, 14.12), ("не", 14.12, 14.12), ("знаю.", 14.12, 14.12)];
        let open = [("Я", 14.24, 14.24), ("не", 14.48, 14.48), ("придумав.", 14.48, 14.6)];
        assert_eq!(text(keep_start(ws(&prev), ws(&open), |_| true)), "Я не придумав.");
        // the first word corrected, the next ones the same but later
        let prev = [("Do", 1.0, 1.0), ("I", 1.12, 1.12), ("have", 1.44, 1.44)];
        let open = [("Due", 1.24, 1.24), ("I", 1.36, 1.36), ("have", 1.48, 1.48), ("to?", 1.6, 1.7)];
        assert_eq!(text(keep_start(ws(&prev), ws(&open), |_| true)), "Due I have to?");
        // a phrase well before a corrected word stays whole (measured: uk, noisy)
        let prev = [("Робиш", 0.24, 0.64), ("це", 0.8, 0.8), ("сам,", 1.12, 1.28), ("умина", 1.44, 1.84), ("для", 4.96, 4.96), ("доставка.", 5.04, 5.04)];
        let open = [("Доступ", 4.56, 4.8), ("для", 5.04, 5.04), ("доставки", 5.2, 5.4), ("міжнародний.", 5.68, 5.9)];
        assert_eq!(text(keep_start(ws(&prev), ws(&open), |_| true)), "Робиш це сам, умина Доступ для доставки міжнародний.");
        // the kept phrase's last word ends within 0.1 s of the first new one (measured: uk, noisy)
        let prev = [("І", 0.8, 0.8), ("зверніть", 0.96, 1.24), ("увагу:", 1.4, 1.88), ("з", 2.04, 2.04), ("великоросами", 2.2, 2.68)];
        let open = [("З", 1.92, 1.92), ("великоросами", 2.08, 2.68), ("всі", 2.96, 2.96), ("ці", 3.12, 3.12), ("сили", 3.28, 3.44)];
        assert_eq!(text(keep_start(ws(&prev), ws(&open), |_| true)), "І зверніть увагу: З великоросами всі ці сили");
        // a word said twice stays twice: the new first one is the second of them
        let prev = [("Так,", 1.0, 1.1), ("так,", 1.4, 1.5), ("і", 1.8, 1.8)];
        assert_eq!(text(keep_start(ws(&prev), ws(&prev[1..]), |_| true)), "Так, так, і");
    }

    /// The stream's later copy of the last words is not shown, nor added at a sentence's end ("the whole way. way."
    /// before); a new word stays.
    #[test]
    fn the_stream_does_not_repeat_the_last_words() {
        let ws = |t: &[(&str, f64)]| -> Vec<W> { t.iter().map(|&(w, t)| W { w: w.into(), t, te: t, ..W::default() }).collect() };
        let last = ["the", "whole", "way"].map(String::from);
        let left = |t: &[(&str, f64)]| without_copies(ws(t), &last, 21.44, false).iter().map(|w| w.w.clone()).collect::<Vec<_>>().join(" ");
        assert_eq!(left(&[("way", 21.76)]), "");
        assert_eq!(left(&[("whole", 21.52), ("way", 21.76), ("home", 22.0)]), "home");
        assert_eq!(left(&[("home", 21.76), ("way", 22.0)]), "home way");
        assert_eq!(left(&[("way", 22.4)]), "way"); // too late to be the copy
        assert_eq!(left(&[]), "");
        assert_eq!(left(&[("wa", 21.76)]), ""); // a piece of the last word
        // a longer word: kept in the text, hidden on screen until the next re-decode
        assert_eq!(left(&[("wayside", 21.76)]), "wayside");
        assert!(without_copies(ws(&[("wayside", 21.76)]), &last, 21.44, true).is_empty());
    }

    /// A sentence's end adds the stream's words the re-decode did not write, not its copy of the last ones.
    #[test]
    fn a_sentence_end_does_not_double_the_last_word() {
        let Some(m) = models() else { return };
        let mut s = ticking(&m, false);
        let id = |p: &str| m.asr.pieces.iter().position(|x| x == p).expect("a piece") as u32;
        s.push(&vec![0.0; 2 * SR as usize]);
        s.open = vec![W { w: "I".into(), t: 1.0, te: 1.0, tw: 1.0, ts: vec![(0, 1.0)], ..W::default() }];
        s.stoks = vec![Token { id: id("▁I"), frame: 32, logp: 0.0 }];
        (s.quiet, s.full_at, s.full_dirty, s.ev) = (12, s.pos, false, Vec::new());
        s.end_sentence();
        let text: Vec<String> = s.ev.iter().filter_map(|e| if let Event::Commit(w) = e { Some(w.iter().map(|w| w.text.clone())) } else { None }).flatten().collect();
        assert_eq!(text, ["I."]);
    }

    /// A last pass that wrote nothing is searched again, greedily, if there is a sign of words the open text does not
    /// have; so is a sentence whose last pass is one like that made in its pause.
    #[test]
    fn a_blank_last_pass_is_searched_again() {
        let Some(m) = models() else { return };
        let id = |p: &str| m.asr.pieces.iter().position(|x| x == p).expect("a piece") as u32;
        let word = |t: f64| W { w: "I".into(), t, te: t, tw: t, ts: vec![(0, t)], ..W::default() };
        let mut s = ticking(&m, false);
        s.push(&vec![0.0; 2 * SR as usize]);
        assert!(!s.again(true, false), "nothing was said");
        s.stoks = vec![Token { id: id("▁I"), frame: 25, logp: 0.0 }];
        assert!(s.again(true, false), "the stream wrote a word");
        assert!(!s.again(false, false), "the next pass may write it");
        assert!(!s.again(true, true), "the pass wrote words");
        s.open = vec![word(1.0)];
        assert!(!s.again(true, false), "the word is there");
        // without the stream: speech since the last pass that wrote words
        (s.skip_stream, s.stoks) = (true, Vec::new());
        assert!(!s.again(true, false));
        s.said = true;
        assert!(s.again(true, false));
        s.opt.beam = 1;
        assert!(!s.again(true, false), "it was greedy already");
        // the audio ends and both searches wrote nothing (silence): the stream's word stays
        let mut s = ticking(&m, false);
        s.push(&vec![0.0; 2 * SR as usize]);
        s.stoks = vec![Token { id: id("▁I"), frame: 25, logp: 0.0 }];
        let text: Vec<String> = s.finish().iter().filter_map(|e| if let Event::Commit(w) = e { Some(w.iter().map(|w| w.text.clone())) } else { None }).flatten().collect();
        assert_eq!(text.len(), 1, "{text:?}");
        // a blank pass in the pause does not stand for the sentence's last one: both searches (10 ms of the clock each)
        for (blank, passes) in [(true, 2.0), (false, 0.0)] {
            let mut s = ticking(&m, false);
            s.push(&vec![0.0; 2 * SR as usize]);
            s.stoks = vec![Token { id: id("▁I"), frame: 25, logp: 0.0 }];
            (s.quiet, s.full_at, s.full_dirty, s.blank, s.gap) = (12, s.pos, false, blank, 0.0);
            s.end_sentence();
            assert_eq!((s.gap / (2.0 * 0.01 * SR as f64)).round(), passes, "blank: {blank}");
        }
    }

    /// A session over `m` with a clock that moves 10 ms at each look: every pass "takes" 10 ms.
    fn ticking<'m>(m: &'m Models, low_cpu: bool) -> Session<'m> {
        let n = core::cell::Cell::new(0);
        let clock = move || {
            n.set(n.get() + 1);
            n.get() as f64 * 0.01
        };
        Session::new(m, "en", Options { clock: Some(alloc::boxed::Box::new(clock)), low_cpu, ..Options::default() }).unwrap()
    }

    /// The models of `TINYASR_TEST_ASR` (a .tzf) and `TINYASR_TEST_VAD`; None without them.
    fn models() -> Option<Models> {
        let read = |k: &str| std::env::var_os(k).map(|p| std::fs::read(p).unwrap());
        let (asr, vad) = (read("TINYASR_TEST_ASR")?, read("TINYASR_TEST_VAD")?);
        Some(Models::load(crate::Files { asr: &asr, vad: &vad }).unwrap())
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
    }
}
