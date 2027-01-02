//! Words out of tokens, and the demo's text touches: sentence ends, capitals, paired quotes.

#[cfg(not(feature = "std"))]
use crate::compat::F64Ext;
use alloc::string::String;
use alloc::vec::Vec;

use crate::model::{LangInfo, Token, Units};
use crate::tinypar::starts_lowercase;

/// A word with the times (s) of its first and last token; `tw`: of its last token with a letter or digit (the model
/// often writes trailing punctuation only once it has heard the pause after it); `lp`: log-probability of the last
/// token; `ts`: each token's byte offset in `w` and time (for units inside a word, [`units`]); `join`: no space before
/// it (a unit inside a word).
#[derive(Clone, Debug, Default)]
pub struct W {
    pub w: String,
    pub t: f64,
    pub te: f64,
    pub tw: f64,
    pub lp: f32,
    pub ts: Vec<(usize, f64)>,
    pub join: bool,
}

/// The model's end-of-utterance token (v5.6): not text.
pub const EOU_TOKEN: u32 = 12;

/// Pieces -> words; "▁" starts a word, punctuation sticks to the word before. `t0`: time of frame 0 (s).
pub fn words(pieces: &[String], tk: &[Token], t0: f64) -> Vec<W> {
    let mut out: Vec<W> = Vec::new();
    for k in tk.iter().filter(|k| k.id != EOU_TOKEN) {
        let p = pieces.get(k.id as usize).map_or("", |s| s.as_str());
        let t = t0 + k.frame as f64 * 0.04;
        match out.last_mut() {
            Some(last) if !p.starts_with('▁') => {
                last.ts.push((last.w.len(), t));
                last.w.push_str(p);
                last.te = t;
                if p.chars().any(char::is_alphanumeric) {
                    last.tw = t;
                }
                last.lp = k.logp;
            }
            _ => out.push(W { w: p.replace('▁', ""), t, te: t, tw: t, lp: k.logp, ts: alloc::vec![(0, t)], join: false }),
        }
    }
    out.retain(|w| !w.w.is_empty());
    out
}

/// A letter of a script written without spaces between words: Thai, Lao, Myanmar, Khmer, and [`wide`] without Hangul.
fn unspaced(c: char) -> bool {
    let spaced = matches!(c, '\u{3130}'..='\u{318F}' | '\u{A960}'..='\u{A97F}' | '\u{AC00}'..='\u{D7FF}');
    c.is_alphabetic() && (matches!(c, '\u{0E00}'..='\u{0EFF}' | '\u{1000}'..='\u{109F}' | '\u{1780}'..='\u{17FF}') || wide(c) && !spaced)
}

/// A vowel or tone sign of such a script: written after its consonant, never first.
fn sign(c: char) -> bool {
    matches!(c, '\u{0E30}'..='\u{0E3A}' | '\u{0E45}'..='\u{0E4E}' | '\u{0EB0}'..='\u{0EBD}' | '\u{0EC6}'..='\u{0ECE}'
        | '\u{102B}'..='\u{103E}' | '\u{1056}'..='\u{1059}' | '\u{105E}'..='\u{1060}' | '\u{1062}'..='\u{1064}'
        | '\u{1067}'..='\u{106D}' | '\u{1071}'..='\u{1074}' | '\u{1082}'..='\u{108D}' | '\u{17B4}'..='\u{17D3}')
}

/// The words that start at `t0` (s) or later: what is left of a re-decode without its left context. In a script
/// written without spaces a "word" can be a whole phrase that starts in the left context and goes on after it: that
/// one is cut at its first token from `t0` on, instead of being dropped with everything it says after `t0`.
pub fn since(ws: Vec<W>, t0: f64) -> Vec<W> {
    let cut = |w: W| {
        if w.t >= t0 {
            return Some(w);
        }
        let opening = |c: char| matches!(c, '«' | '“' | '「' | '『' | '《' | '(' | '（' | '"');
        let &(b, t) = w.ts.iter().find(|&&(b, t)| {
            let (p, c) = (w.w[..b].chars().next_back(), w.w[b..].chars().find(|&c| !opening(c)));
            let after_unspaced = p.is_some_and(|p| {
                unspaced(p) || (!p.is_alphanumeric() && w.w[..b].chars().rev().find(|c| c.is_alphanumeric()).is_some_and(unspaced))
            });
            t >= t0
                && c.is_some_and(|c| c.is_alphanumeric() && !sign(c) && (unspaced(c) || after_unspaced))
                && p != Some('\u{17D2}') // a Khmer subscript follows
        })?;
        let ts = w.ts.iter().filter(|x| x.0 >= b).map(|x| (x.0 - b, x.1)).collect();
        Some(W { w: w.w[b..].into(), t, ts, join: true, ..w })
    };
    ws.into_iter().filter_map(cut).collect()
}

/// Split a word at `split_byte` (a strict interior token boundary present in `w.ts`) into `(head, tail)`.
/// Both halves remain word-level `W`s with full token timestamp tables; `tail.join` is `true` so no space is inserted
/// between the committed prefix and the remaining suffix.
pub(crate) fn split_word(w: &W, split_byte: usize) -> Option<(W, W)> {
    if split_byte == 0 || split_byte >= w.w.len() || !w.w.is_char_boundary(split_byte) {
        return None;
    }
    let idx = w.ts.iter().rposition(|&(o, _)| o == split_byte)?;
    let head_ts: Vec<(usize, f64)> = w.ts[..idx].iter().copied().filter(|&(o, _)| o < split_byte).collect();
    if head_ts.is_empty() {
        return None;
    }
    let tail_ts: Vec<(usize, f64)> = w.ts[idx..].iter().filter_map(|&(o, t)| o.checked_sub(split_byte).map(|o| (o, t))).collect();
    let head_w = &w.w[..split_byte];
    let tail_w = &w.w[split_byte..];
    let last_alnum_t = |s: &str, ts: &[(usize, f64)], fallback: f64| {
        ts.iter()
            .enumerate()
            .rev()
            .find_map(|(i, &(o, t))| {
                let end = ts.get(i + 1).map_or(s.len(), |&(next_o, _)| next_o);
                s.get(o..end)?.chars().any(char::is_alphanumeric).then_some(t)
            })
            .unwrap_or(fallback)
    };
    let (head_t, head_te) = (head_ts[0].1, head_ts.last()?.1);
    let (tail_t, tail_te) = (tail_ts[0].1, tail_ts.last()?.1);
    Some((
        W { w: head_w.into(), t: head_t, te: head_te, tw: last_alnum_t(head_w, &head_ts, head_t), lp: w.lp, ts: head_ts, join: w.join },
        W { w: tail_w.into(), t: tail_t, te: tail_te, tw: last_alnum_t(tail_w, &tail_ts, tail_t), lp: w.lp, ts: tail_ts, join: true },
    ))
}

/// Timed units inside words, as the model file says for the language ([`Units`]): whole words; one per character
/// (Chinese: [`char_units`]); or Khmer syllables. Khmer writes no spaces inside a phrase, so a "word" can be a whole
/// phrase: split each word with Khmer letters into syllables, each timed by the tokens it falls in. First clusters (a consonant or independent vowel with its coeng
/// subscripts and signs; ៗ ។ and closing punctuation stay with the cluster before; a Latin or digit run is one unit),
/// then, from the right, a bare consonant cluster (no vowel sign, no subscript) becomes the final consonant of the
/// syllable before it when that one has none yet: ម|ក|ដ|ល់ -> មក|ដល់, ម្ម|ក|រ -> ម្ម|ករ. Units after the first of a
/// word have `join` (no space before). Other words pass unchanged.
pub fn units(ws: Vec<W>, mode: Units) -> Vec<W> {
    match mode {
        Units::Word => ws,
        Units::Char => {
            let mut out = Vec::with_capacity(ws.len());
            for w in ws {
                if w.w.chars().any(wide) { char_units(w, &mut out) } else { out.push(w) }
            }
            out
        }
        Units::Khmer => khmer_units(ws),
    }
}

/// Khmer syllables (see [`units`]).
fn khmer_units(ws: Vec<W>) -> Vec<W> {
    let khmer = |c: char| ('\u{1780}'..='\u{17FF}').contains(&c);
    let latin = |c: char| c.is_ascii_alphanumeric() || c.is_alphabetic() && !khmer(c);
    let mut out = Vec::with_capacity(ws.len());
    for w in ws {
        if !w.w.chars().any(khmer) {
            out.push(w);
            continue;
        }
        let ch: Vec<(usize, char)> = w.w.char_indices().collect();
        // clusters: [start, end) char ranges
        let mut cl: Vec<(usize, usize)> = Vec::new();
        let mut a = 0;
        for i in 1..=ch.len() {
            let new = i == ch.len() || {
                let (c, p) = (ch[i].1, ch[i - 1].1);
                p != '\u{17D2}'
                    && match c {
                        '\u{1780}'..='\u{17B3}' => true,
                        c if latin(c) => !(latin(p) || matches!(p, '.' | ',' | ':' | '\'' | '-')),
                        '«' | '(' | '"' | '“' => true,
                        _ => false,
                    }
            };
            if new {
                cl.push((a, i));
                a = i;
            }
        }
        // a bare consonant: one consonant and only non-vowel signs (់ ៍ ...), no coeng, no vowel sign
        let bare = |(x, y): (usize, usize)| {
            ('\u{1780}'..='\u{17A2}').contains(&ch[x].1)
                && ch[x + 1..y].iter().all(|&(_, c)| matches!(c, '\u{17C9}'..='\u{17D1}' | '\u{17D3}' | '\u{17DD}'))
        };
        let has = |(x, y): (usize, usize), c: char| ch[x..y].iter().any(|&(_, d)| d == c);
        // a cluster with the bantoc ់ is itself a final: it takes none
        let mut fin: Vec<bool> = cl.iter().map(|&r| has(r, '\u{17CB}')).collect();
        let mut keep = vec![true; cl.len()];
        for i in (1..cl.len()).rev() {
            // before a subscript cluster, between two vowel-less consonants, a bare consonant starts its own syllable
            // (រោង|ច|ក្រ); after a written vowel it is the final (ពឹង|ផ្អែក); with the bantoc ់ it is always a final
            let before_sub = cl.get(i + 1).is_some_and(|&r| keep[i + 1] && has(r, '\u{17D2}'));
            let own = before_sub && bare(cl[i - 1]) && !has(cl[i], '\u{17CB}');
            if keep[i] && bare(cl[i]) && !own && !fin[i - 1] && khmer(ch[cl[i - 1].1 - 1].1) && !matches!(ch[cl[i - 1].1 - 1].1, '\u{17D4}'..='\u{17DC}') {
                cl[i - 1].1 = cl[i].1; // the final consonant of the syllable before
                fin[i - 1] = true;
                keep[i] = false;
            }
        }
        let time = |bt: usize| w.ts.iter().rev().find(|(o, _)| *o <= bt).map_or(w.t, |x| x.1);
        for (k, &(x, y)) in cl.iter().enumerate().filter(|(i, _)| keep[*i]) {
            let (b0, b1) = (ch[x].0, ch[y - 1].0);
            let end = if y < ch.len() { ch[y].0 } else { w.w.len() };
            let (t, te) = (time(b0), time(b1));
            out.push(W { w: w.w[b0..end].into(), t, te, tw: te, lp: w.lp, ts: alloc::vec![(0, t)], join: k > 0 || w.join });
        }
    }
    out
}

/// A letter of a script written without spaces, one unit per character (CJK ideographs, kana and later blocks).
fn wide(c: char) -> bool {
    c >= '\u{2E80}' && c.is_alphabetic()
}

/// No spaces (Chinese, [`Units::Char`]): each character is a unit, timed by the token it falls in; a run of other
/// letters or digits (with . , : % inside or after it) is one unit; punctuation stays with the unit before, an opening
/// quote or bracket goes with the unit after. Units after the first of a word have `join`.
fn char_units(w: W, out: &mut Vec<W>) {
    let ch: Vec<(usize, char)> = w.w.char_indices().collect();
    let run = |c: char| c.is_alphanumeric() && !wide(c);
    let opening = |c: char| matches!(c, '«' | '“' | '「' | '『' | '《' | '(' | '（' | '"');
    let mut cl: Vec<(usize, usize)> = Vec::new();
    let mut a = 0;
    for i in 1..=ch.len() {
        let new = i == ch.len() || {
            let (c, p) = (ch[i].1, ch[i - 1].1);
            !opening(p)
                && (wide(c) || opening(c) || run(c) && !(run(p) || matches!(p, '.' | ',' | ':' | '\'' | '-' | '%')))
        };
        if new {
            cl.push((a, i));
            a = i;
        }
    }
    let time = |bt: usize| w.ts.iter().rev().find(|(o, _)| *o <= bt).map_or(w.t, |x| x.1);
    for (k, &(x, y)) in cl.iter().enumerate() {
        let (b0, b1) = (ch[x].0, ch[y - 1].0);
        let end = if y < ch.len() { ch[y].0 } else { w.w.len() };
        let (t, te) = (time(b0), time(b1));
        out.push(W { w: w.w[b0..end].into(), t, te, tw: te, lp: w.lp, ts: alloc::vec![(0, t)], join: k > 0 || w.join });
    }
}

/// Word times (s) for the output, from emission times. A transducer writes a word as its sound ends, not as it begins
/// (its first emission is ~0.2–0.4 s after the word's start): so a word ends at its last emission and begins where the
/// previous word ended (`from` for the first), with the unvoiced frames at both ends cut off — a word after a pause
/// begins where the speech does. `voiced(frame)`: the VAD flag of a 40 ms frame, None when not known (kept).
pub fn spans(ws: &[W], mut from: f64, voiced: impl Fn(i64) -> Option<bool>) -> Vec<(f32, f32)> {
    let lag = lag();
    let mut out: Vec<(i64, i64)> = Vec::with_capacity(ws.len());
    for w in ws {
        // the emissions, moved back by the model's delay; never before the previous word
        let a0 = (((w.t - lag) / 0.04).round() as i64).max((from / 0.04).round() as i64);
        let mut b = ((w.tw.max(w.t) + 0.04 - lag) / 0.04).round() as i64;
        let mut a = a0;
        b = b.max(a + 1);
        #[cfg(feature = "std")]
        if std::env::var("TINYASR_NOTRIM").is_ok() {
            out.push((a, b));
            from = b as f64 * 0.04;
            continue;
        }
        while b - a > 1 && voiced(a) == Some(false) {
            a += 1;
        }
        while b - a > 1 && voiced(b - 1) == Some(false) {
            b -= 1;
        }
        out.push((a, b));
        from = b as f64 * 0.04;
    }
    // words a short gap apart touch (no flicker between them in a highlight)
    for i in 1..out.len() {
        if out[i].0 - out[i - 1].1 <= 3 {
            out[i - 1].1 = out[i].0;
        }
    }
    out.into_iter().map(|(a, b)| ((a as f64 * 0.04) as f32, (b as f64 * 0.04) as f32)).collect()
}

#[cfg(feature = "std")]
fn lag() -> f64 {
    std::env::var("TINYASR_LAG").ok().and_then(|v| v.parse().ok()).unwrap_or(LAG)
}
#[cfg(not(feature = "std"))]
fn lag() -> f64 {
    LAG
}

/// The word was decoded from audio that stops at `t` (s), sooner after its sound than the model's delay: its last
/// emission came early, so it counts as written at the audio's end (`spans` then ends it with the speech).
pub fn heard_until(w: &mut W, t: f64) {
    w.tw = w.tw.max(t + lag() - 0.04);
}

/// How late the transducer writes a word after its sound (s): measured on FLEURS against the speech's own starts and ends.
const LAG: f64 = 0.32;

/// Ends a sentence: . ? ! … (Khmer ។, Persian ؟, Bengali and Punjabi ।, Burmese ။, Armenian ։, Japanese 。,
/// Ethiopic ። ፧) or one of the language's own ends from the model file ("lang.K.ends", Chinese 。？！),
/// optionally followed by a closing quote.
pub fn is_end(w: &str, lang: &LangInfo) -> bool {
    let w = w.strip_suffix(['"', '»']).unwrap_or(w);
    w.ends_with(['.', '?', '!', '…', '។', '؟', '।', '။', '։', '。', '።', '፧'])
        || w.chars().next_back().is_some_and(|c| lang.ends.contains(c))
}

/// Whether a sentence ends at word `j`. Not at a plain `.` when the next word goes on in lower case: that dot
/// belongs to an ordinal or an abbreviation (German "am 3. und 4. Mai"). Not after a title either ("Dr. Smith").
/// Hard stops (? ! … ... ። ፧ 。 । etc.) still end the sentence even before a lowercase word ("Ready? iPhone"), and Georgian letters have no capitals.
pub fn ends_at(ws: &[W], j: usize, lang: &LangInfo) -> bool {
    let Some(w) = ws.get(j) else { return false };
    if !is_end(&w.w, lang) {
        return false;
    }
    if j + 1 < ws.len() && crate::session::is_abbrev_dot(&w.w) {
        return false; // "Dr." before "Smith"
    }
    let stripped = w.w.strip_suffix(['"', '»']).unwrap_or(&w.w);
    let plain_dot = stripped.ends_with('.') && !stripped.ends_with("...");
    !(plain_dot && ws.get(j + 1).is_some_and(|n| starts_lowercase(&n.w)))
}

/// The full stop a sentence gets when the model wrote none (the language's, from the model file).
pub fn end_mark(lang: &crate::model::LangInfo) -> char {
    lang.full_stop
}

/// The quote marks as the language writes them: the model writes « » (two shared tokens), shown as the model file
/// says for the language (Khmer: “ ”).
pub fn show_quotes(w: String, lang: &crate::model::LangInfo) -> String {
    match lang.quotes {
        Some((a, b)) if w.contains(['«', '»']) => w.replace('«', a.encode_utf8(&mut [0; 4])).replace('»', b.encode_utf8(&mut [0; 4])),
        _ => w,
    }
}

/// Without trailing , ; : — – - (Persian ، ؛, Ethiopic ፣ ፤ ፥ ፦ ፡) or the language's own marks from the model file
/// ("lang.K.trim", Chinese ，、；：).
pub fn trim_trail<'a>(w: &'a str, lang: &LangInfo) -> &'a str {
    w.trim_end_matches(|c: char| {
        matches!(c, ',' | ';' | ':' | '—' | '–' | '-' | '،' | '؛' | '፣' | '፤' | '፥' | '፦' | '፡')
            || lang.trim.contains(c)
    })
}

/// Turkish and Azerbaijani: i / İ and ı / I are two letters, not one (see [`lower`], [`upper`]).
pub fn is_dotted_i(lang: &str) -> bool {
    lang.split(['-', '_']).next().is_some_and(|b| b.eq_ignore_ascii_case("tr") || b.eq_ignore_ascii_case("az"))
}

/// `c` in lower case. `dotted_i` (Turkish, Azerbaijani; [`is_dotted_i`]): İ -> i and I -> ı. Unicode's default
/// makes "i\u{307}" of İ, which no model piece writes, and i of I.
pub fn lower(c: char, dotted_i: bool, out: &mut String) {
    match c {
        'İ' if dotted_i => out.push('i'),
        'I' if dotted_i => out.push('ı'),
        c => out.extend(c.to_lowercase()),
    }
}

/// `c` in upper case. `dotted_i`: i -> İ (ı -> I is Unicode's default).
pub fn upper(c: char, dotted_i: bool, out: &mut String) {
    match c {
        'i' if dotted_i => out.push('İ'),
        c => out.extend(c.to_uppercase()),
    }
}

/// A Georgian letter. Unicode calls it lower case, but Georgian has no capitals: its "upper case" (Mtavruli) is only for
/// text set all in capitals, never for the first letter of a sentence.
pub fn georgian(c: char) -> bool {
    matches!(c, '\u{10D0}'..='\u{10FF}')
}

/// The first letter in upper case (not after a digit: "20th"; not in Georgian, which has no capitals). Of a letter that
/// becomes several only the first is a capital: Armenian և -> Եւ.
pub fn cap(w: &str, lang: &LangInfo) -> String {
    match w.char_indices().find(|(_, c)| c.is_alphanumeric()) {
        Some((i, c)) if c.is_alphabetic() && !georgian(c) => {
            let mut s = String::from(&w[..i]);
            if c == 'i' && lang.dotted_i() {
                s.push('İ');
            } else {
                let mut up = c.to_uppercase();
                s.extend(up.next());
                s.extend(up.flat_map(char::to_lowercase));
            }
            s.push_str(&w[i + c.len_utf8()..]);
            s
        }
        _ => w.into(),
    }
}

/// Lower case, letters and digits only (to compare words).
pub fn norm(w: &str) -> String {
    w.to_lowercase().chars().filter(|c| c.is_alphanumeric()).collect()
}

/// A frozen sentence keeps only quotes that pair up. The model (v5.6) puts quote marks in the right places but often picks
/// the wrong direction, so the direction comes from the position first: a mark in front of a word opens, one after it
/// closes; then unmatched marks are dropped.
pub fn balance_quotes(ws: Vec<W>) -> Vec<W> {
    let edge = |s: &str, front: bool| -> usize {
        // bytes of the leading (front) or trailing run of non-letters / non-digits
        if front {
            s.char_indices().find(|(_, c)| c.is_alphanumeric()).map_or(s.len(), |(i, _)| i)
        } else {
            s.len() - s.char_indices().rev().find(|(_, c)| c.is_alphanumeric()).map_or(0, |(i, c)| i + c.len_utf8())
        }
    };
    let mut out: Vec<W> = ws
        .into_iter()
        .map(|mut w| {
            let n = edge(&w.w, true);
            w.w = crate::compat::cat2(&w.w[..n].replace('»', "«"), &w.w[n..]);
            let n = w.w.len() - edge(&w.w, false);
            w.w = crate::compat::cat2(&w.w[..n], &w.w[n..].replace('«', "»"));
            w
        })
        .collect();
    let mut open = Vec::new();
    for (i, w) in out.iter_mut().enumerate() {
        let mut t = String::new();
        for c in w.w.chars() {
            match c {
                '«' => {
                    open.push(i);
                    t.push(c);
                }
                '»' => {
                    if open.pop().is_some() {
                        t.push(c);
                    }
                }
                c => t.push(c),
            }
        }
        w.w = t;
    }
    for i in open {
        if let Some(k) = out[i].w.rfind('«') {
            out[i].w.replace_range(k..k + '«'.len_utf8(), "");
        }
    }
    out.retain(|w| !w.w.is_empty());
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bq(s: &str) -> String {
        let ws = s.split(' ').map(|w| W { w: w.into(), ..W::default() }).collect();
        balance_quotes(ws).iter().map(|w| w.w.as_str()).collect::<Vec<_>>().join(" ")
    }

    #[test]
    fn since_cuts_an_unspaced_phrase() {
        // token starts at 1.0, 1.6, 2.0 s
        let w = |p: [&str; 3]| W {
            w: p.concat(), t: 1.0, te: 2.0, tw: 2.0,
            ts: alloc::vec![(0, 1.0), (p[0].len(), 1.6), (p[0].len() + p[1].len(), 2.0)], ..W::default()
        };
        let left = |p, t0| since(alloc::vec![w(p)], t0).pop().map(|w| (w.w, w.t, w.join));
        // the phrase goes on after the cut: only what was said before it goes
        assert_eq!(left(["แล้ว", "ลูก", "เห็บ"], 1.5), Some(("ลูกเห็บ".into(), 1.6, true)));
        assert_eq!(left(["我", "哋", "去"], 1.9), Some(("去".into(), 2.0, true)));
        // whole, or all of it before the cut
        assert_eq!(left(["我", "哋", "去"], 0.9), Some(("我哋去".into(), 1.0, false)));
        assert_eq!(left(["我", "哋", "去"], 2.1), None);
        // never starts with a vowel sign or punctuation
        assert_eq!(left(["ก", "ิน", "ข้าว"], 1.5), Some(("ข้าว".into(), 2.0, true)));
        assert_eq!(left(["我", "哋", "。"], 1.9), None);
        // words written with spaces are dropped whole, as before
        assert_eq!(left(["spa", "zier", "en"], 1.5), None);
        assert_eq!(left(["안", "녕", "하"], 1.5), None);
        // the kept tokens still time the units
        let u = units(since(alloc::vec![w(["我", "哋", "去"])], 1.5), Units::Char);
        assert_eq!(u.iter().map(|w| (w.w.as_str(), w.t)).collect::<Vec<_>>(), [("哋", 1.6), ("去", 2.0)]);
    }

    #[test]
    fn since_keeps_latin_and_opening_quote_after_unspaced_and_guards_coeng() {
        let mk = |parts: &[(&str, f64)]| {
            let mut w = String::new();
            let mut ts = Vec::new();
            for &(p, t) in parts {
                ts.push((w.len(), t));
                w.push_str(p);
            }
            let (t, te) = (parts[0].1, parts.last().unwrap().1);
            W { w, t, te, tw: te, ts, ..W::default() }
        };
        // Latin/digit run after Chinese punctuation stays intact; mid-Latin token is not split.
        let zh = mk(&[("今天", 8.8), ("，", 9.2), ("ASR", 11.2), ("2", 11.6), ("版", 12.0), ("。", 12.04)]);
        let cut = since(alloc::vec![zh.clone()], 10.18).pop().unwrap();
        assert_eq!((cut.w.as_str(), cut.t, cut.join), ("ASR2版。", 11.2, true));
        let mid_latin = since(alloc::vec![zh], 11.4).pop().unwrap();
        assert_eq!(mid_latin.w, "版。");
        // Opening quote on next unspaced unit is preserved across cut.
        let quoted = mk(&[("今天", 8.8), ("，", 9.2), ("“重", 11.2), ("点”", 11.6)]);
        let qcut = since(alloc::vec![quoted], 10.18).pop().unwrap();
        assert_eq!((qcut.w.as_str(), qcut.t, qcut.join), ("“重点”", 11.2, true));
        // Spaced-script words with punctuation are still dropped whole.
        let en = mk(&[("well", 1.0), ("-", 1.2), ("known", 2.0)]);
        assert!(since(alloc::vec![en], 1.5).is_empty());
        // Khmer combining vowel sign + coeng subscript are never split mid-cluster.
        let km = mk(&[("ក", 1.0), ("ា", 1.1), ("្", 1.4), ("រ", 1.6), ("គា", 2.0)]);
        let km_cut = since(alloc::vec![km], 1.5).pop().unwrap();
        assert_eq!((km_cut.w.as_str(), km_cut.t), ("គា", 2.0));
        // Khmer vowel sign before Latin run still allows cutting at the Latin run.
        let km_lat = mk(&[("ក", 1.0), ("ា", 1.1), ("ABC", 2.0)]);
        let km_lat_cut = since(alloc::vec![km_lat], 1.5).pop().unwrap();
        assert_eq!((km_lat_cut.w.as_str(), km_lat_cut.t), ("ABC", 2.0));
        // split_word preserves unit boundaries and rejects non-token / edge offsets.
        let (head, tail) = split_word(&mk(&[("今天", 8.8), ("，", 9.2), ("ASR", 11.2), ("2", 11.6)]), "今天，".len()).unwrap();
        assert_eq!((head.w.as_str(), head.t, head.te, head.tw, head.join), ("今天，", 8.8, 9.2, 8.8, false));
        assert_eq!((tail.w.as_str(), tail.t, tail.te, tail.tw, tail.join), ("ASR2", 11.2, 11.6, 11.6, true));
        assert!(split_word(&head, 3).is_none()); // inside 2-char token "今天"
        assert!(split_word(&head, 0).is_none());
        assert!(split_word(&head, head.w.len()).is_none());
    }

    #[test]
    fn quotes() {
        assert_eq!(bq("Проект «Кто сверху"), "Проект Кто сверху");
        assert_eq!(bq("Фильм Одиссея» собрал"), "Фильм Одиссея собрал");
        assert_eq!(bq("фильм »Одиссея« собрал"), "фильм «Одиссея» собрал");
        assert_eq!(bq("«Да», сказал он"), "«Да», сказал он");
        assert_eq!(bq("сказал « да"), "сказал да");
    }

    #[test]
    fn caps() {
        let ru = LangInfo::new("ru");
        assert_eq!(cap("20th", &ru), "20th");
        assert_eq!(cap("«привет»", &ru), "«Привет»");
        let ka = LangInfo::new("ka");
        assert_eq!(cap("გამარჯობა", &ka), "გამარჯობა"); // not "Გამარჯობა" (Mtavruli)
        let hy = LangInfo::new("hy");
        assert_eq!((cap("և", &hy).as_str(), cap("բարև", &hy).as_str()), ("Եւ", "Բարև")); // not "ԵՒ"
        for (code, w) in [("tr", "İyi"), ("az", "İyi"), ("en", "Iyi")] {
            assert_eq!(cap("iyi", &LangInfo::new(code)), w, "{code}");
        }
        assert_eq!(cap("istanbul", &LangInfo::new("tr")), "İstanbul");
        assert_eq!(cap("istanbul", &LangInfo::new("az")), "İstanbul");
        assert_eq!(cap("istanbul", &LangInfo::new("en")), "Istanbul");
        assert_eq!(cap("ışık", &LangInfo::new("tr")), "Işık");
        assert!(is_end("конец.»", &ru) && is_end("да?", &ru) && !is_end("так,", &ru));
        let mut zh = LangInfo::new("zh");
        zh.ends = "。？！".into();
        zh.trim = "，、；：".into();
        assert!(is_end("好的。", &zh) && !is_end("好的！", &ru) && trim_trail("然后，", &zh) == "然后");
    }

    #[test]
    fn a_title_does_not_end_a_sentence() {
        let mk = |s: &str| -> Vec<W> { s.split(' ').map(|w| W { w: w.into(), ..W::default() }).collect() };
        let en = LangInfo::new("en");
        for s in ["Dr. Smith", "Mrs. Craig", "Prof. Lee", "St. Petersburg", "U.S. Army"] {
            assert!(!ends_at(&mk(s), 0, &en), "{s}");
        }
        assert!(ends_at(&mk("the Dr."), 1, &en)); // the last word
        assert!(ends_at(&mk("done. Smith"), 0, &en));
    }

    #[test]
    fn own_full_stops() {
        // written by the models of these languages, whose files name no "lang.K.ends"
        for (code, w) in [("bn", "ভালো।"), ("pa", "ਹੈ।"), ("my", "တယ်။"), ("hy", "է։"), ("ja", "です。")] {
            let lang = LangInfo::new(code);
            assert!(is_end(w, &lang), "{code}");
        }
    }

    #[test]
    fn ethiopic_punctuation() {
        let am = LangInfo { full_stop: '።', ..LangInfo::new("am") };
        assert!(is_end("ይችላል።", &am));
        assert!(is_end("ምንድን፧", &am));
        assert!(is_end("ይችላል።»", &am));
        assert!(!is_end("ከእንጨት፣", &am));
        assert!(!is_end("ነገር፤", &am));
        assert_eq!(trim_trail("ከእንጨት፣", &am), "ከእንጨት");
        assert_eq!(trim_trail("ነገር፤", &am), "ነገር");
        assert_eq!(trim_trail("ቃል፥", &am), "ቃል");
        assert_eq!(trim_trail("ርዕስ፦", &am), "ርዕስ");
        assert_eq!(trim_trail("ቃል፡", &am), "ቃል");
        assert_eq!(end_mark(&am), '።');
    }

    #[test]
    fn ends_at_dot_before_lowercase_only() {
        let mk = |s: &str| -> Vec<W> { s.split(' ').map(|w| W { w: w.into(), ..W::default() }).collect() };
        let de = LangInfo::new("de");
        let ws = mk("am 3. und 4. Mai");
        assert!(!ends_at(&ws, 1, &de)); // "3." before "und"
        assert!(ends_at(&ws, 3, &de));  // "4." before "Mai"
        let quoted = mk("«end.» he said.");
        assert!(!ends_at(&quoted, 0, &LangInfo::new("en")));
        assert!(ends_at(&quoted, 2, &LangInfo::new("en"))); // last word
        let en = LangInfo::new("en");
        for (pair, want) in [
            ("Ready? iPhone", true),
            ("Hello! world", true),
            ("Wait… world", true),
            ("Wait... world", true),
            ("«Ready?» iPhone", true),
            ("end. next", false),
        ] {
            let p = mk(pair);
            assert_eq!(ends_at(&p, 0, &en), want, "{pair}");
        }
        let ka = LangInfo::new("ka");
        assert!(ends_at(&mk("ამინდია. ხვალ"), 0, &ka));
        let am = LangInfo { full_stop: '።', ..LangInfo::new("am") };
        assert!(ends_at(&mk("ይችላል። iPhone"), 0, &am));
        assert!(ends_at(&mk("ምንድን፧ iPhone"), 0, &am));
    }
}
