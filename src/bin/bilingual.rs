//! Batch interface. One tab-delimited request per line on stdin.
#[path = "bilingual/consensus.rs"]
mod consensus;
use std::{
    env, fs,
    io::{self, BufRead},
};
use tinyasr::{Models, SAMPLE_RATE, Transcription, lid};

const SR: usize = SAMPLE_RATE as usize;

fn decode(model: &Models, lang: &str, audio: &[f32], beam: usize) -> Result<String, String> {
    decode_prompted(model, lang, audio, beam, "")
}

fn decode_prompted(
    model: &Models,
    lang: &str,
    audio: &[f32],
    beam: usize,
    prompt: &str,
) -> Result<String, String> {
    decode_terms(model, lang, audio, beam, &cue_terms(prompt), 1.3)
}

fn cue_terms(prompt: &str) -> Vec<&str> {
    prompt
        .split(|c: char| !c.is_ascii_alphabetic())
        .filter(|w| w.len() >= 3)
        .collect()
}

fn decode_terms(
    model: &Models,
    lang: &str,
    audio: &[f32],
    beam: usize,
    terms: &[&str],
    weight: f32,
) -> Result<String, String> {
    let mut t = Transcription::new(model, lang, beam)?;
    if !terms.is_empty() {
        t.set_context_phrases(terms, weight);
    }
    let mut text = String::new();
    for piece in audio.chunks(SR).map(Some).chain([None]) {
        if let Some(samples) = piece {
            t.push(samples);
        } else {
            t.finish();
        }
        for word in t.by_ref().flatten() {
            if !text.is_empty() && !word.join {
                text.push(' ');
            }
            text.push_str(&word.text);
        }
    }
    Ok(text)
}

// Tinylid pads each speech span by 200 ms on both sides. Retain the whole waveform
// and cut halfway through the remaining silence. Keep very short words in context.
fn boundaries(ranges: &[(usize, usize)], len: usize) -> Vec<usize> {
    let mut result = vec![0];
    for pair in ranges.windows(2) {
        let (a, b) = (pair[0].1, pair[1].0);
        let last = *result.last().unwrap();
        if a.saturating_sub(last) >= 2 * SR
            && len.saturating_sub(b) >= SR
            && (b.saturating_sub(a) >= SR / 5 || a - last >= 18 * SR)
        {
            result.push(a + (b - a) / 2);
        }
    }
    result.push(len);
    result
}

// A fragment like "abکتاب" alone is weak evidence for a language switch.
fn has_english(text: &str) -> bool {
    text.split(|c: char| !c.is_alphanumeric())
        .any(|w| w.len() >= 2 && w.bytes().all(|b| b.is_ascii_alphabetic()))
}

// An isolated short Latin word may be a name or an accidental transliteration.
// Keep it if the independent English recognizer supports the same spelling.
fn corroborated(text: &str, english: &str) -> bool {
    let mut tokens = text
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.len() >= 2 && w.bytes().all(|c| c.is_ascii_alphabetic()));
    let Some(first) = tokens.next() else {
        return false;
    };
    first.len() >= 5
        || tokens.next().is_some()
        || english
            .split(|c: char| !c.is_alphanumeric())
            .any(|w| w.eq_ignore_ascii_case(first))
}

type Spacing = std::collections::BTreeMap<String, String>;

fn read_spacing(data: &str) -> Result<Spacing, &'static str> {
    let mut map = Spacing::new();
    for line in data.lines() {
        let (source, target) = line.split_once('\t').ok_or("invalid spacing rule")?;
        let letters = |s: &str| {
            s.chars()
                .filter(|c| !matches!(c, ' ' | '\u{200c}'))
                .collect::<String>()
        };
        if source.is_empty()
            || source == target
            || letters(source) != letters(target)
            || !source
                .chars()
                .chain(target.chars())
                .all(|c| matches!(c, 'آ'..='ی' | ' ' | '\u{200c}'))
        {
            return Err("only Persian spacing may change");
        }
        if map.insert(source.to_owned(), target.to_owned()).is_some() {
            return Err("duplicate spacing rule");
        }
    }
    Ok(map)
}

// Apply only at whole-word boundaries. Never join across punctuation.
fn respaced(text: &str, rules: &Spacing) -> String {
    let mut out = String::new();
    let mut words = text.split_whitespace().peekable();
    while let Some(w) = words.next() {
        if !out.is_empty() {
            out.push(' ');
        }
        let head = w.trim_start_matches(|c: char| !c.is_alphanumeric());
        let core = head.trim_end_matches(|c: char| !c.is_alphanumeric());
        if core.is_empty() || !core.chars().all(|c| matches!(c, 'آ'..='ی' | '\u{200c}')) {
            out.push_str(w);
            continue;
        }
        let plain = core.replace('\u{200c}', "");
        let suffix = &head[core.len()..];
        out.push_str(&w[..w.len() - head.len()]);
        if suffix.is_empty() {
            if let Some(next) = words.peek() {
                let second = next.trim_end_matches(|c: char| !c.is_alphanumeric());
                if let Some(joined) = rules.get(&format!("{plain} {second}")) {
                    out.push_str(joined);
                    out.push_str(&next[second.len()..]);
                    words.next();
                    continue;
                }
            }
        }
        out.push_str(rules.get(&plain).map_or(core, String::as_str));
        out.push_str(suffix);
    }
    out
}

fn persian_words(text: &str) -> usize {
    text.split_whitespace()
        .filter(|w| {
            w.chars()
                .any(|c| matches!(c, 'آ'..='غ' | 'ف'..='ي' | 'پ' | 'چ' | 'ژ' | 'ک' | 'گ' | 'ی'))
        })
        .count()
}

// Do not accept a rewrite that introduces more words with a Latin fragment
// glued to a Persian stem. Separate words in either script are fine.
fn fragments(text: &str) -> usize {
    text.split(|c: char| !c.is_alphabetic() && c != '\u{200c}')
        .filter(|w| w.bytes().any(|b| b.is_ascii_alphabetic()) && persian_words(w) > 0)
        .count()
}

struct Choice<'a> {
    text: String,
    branch: &'static str,
    model: &'a Models,
    cues: String,
}

impl Choice<'_> {
    // One segment per unit separator. The first transcript remains the
    // ordinary VAD-aware output. Never send references or audio to a scorer.
    fn alternatives(&self, audio: &[f32], rules: &Spacing) -> Result<String, String> {
        let clean = |s: &str| respaced(s, rules).replace(char::is_control, " ");
        let mut line = format!("{}\t{}", self.branch, clean(&self.text));
        if self.text.is_empty() || !(SR / 4..=30 * SR).contains(&audio.len()) {
            return Ok(line);
        }
        let code = if self.branch == "en" { "en" } else { "fa" };
        for (score, text) in self
            .model
            .alternatives(audio, code, 12, &cue_terms(&self.cues))?
        {
            line.push_str(&format!("\t{score}\t{}", clean(&text)));
        }
        Ok(line)
    }
}

// The first pass produces local English cues. Protect monolingual segments by
// requiring script evidence from the bilingual pass before overriding a specialist.
fn assisted<'a>(
    m: &'a Models,
    en: &'a Models,
    fa: &'a Models,
    lang: &str,
    audio: &[f32],
    beam: usize,
    guard: bool,
    reviewer: Option<&'a Models>,
) -> Result<Choice<'a>, String> {
    let prompt = decode(en, "en", audio, beam)?;
    let mixed = decode_prompted(m, "fa", audio, beam, &prompt)?;
    if lang == "en" && persian_words(&mixed) < 3 {
        return Ok(Choice {
            text: prompt,
            branch: "en",
            model: en,
            cues: String::new(),
        });
    }
    let switching = if guard {
        corroborated(&mixed, &prompt)
    } else {
        has_english(&mixed)
    };
    if switching {
        if let Some(model) = reviewer {
            let alternative = decode_prompted(model, "fa", audio, beam, &prompt)?;
            if corroborated(&alternative, &prompt) && fragments(&alternative) <= fragments(&mixed) {
                return Ok(Choice {
                    text: alternative,
                    branch: "mixed",
                    model,
                    cues: prompt,
                });
            }
        }
        Ok(Choice {
            text: mixed,
            branch: "mixed",
            model: m,
            cues: prompt,
        })
    } else {
        Ok(Choice {
            text: decode(fa, "fa", audio, beam)?,
            branch: "fa",
            model: fa,
            cues: String::new(),
        })
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = env::args().skip(1).collect();
    let vote = args.len() == 8 && args[6] == "--consensus";
    let paths = args.len() == 8 && args[6] == "--paths";
    let review = args.len() == 9 && args[6] == "--review";
    let spacing = if (args.len() == 8 && args[6] == "--balanced") || vote || review || paths {
        Some(read_spacing(&fs::read_to_string(&args[7])?)?)
    } else {
        None
    };
    let assist = (args.len() == 7 && args[6] == "--assist") || spacing.is_some();
    if !matches!(args.len(), 3 | 4 | 6) && !assist {
        return Err(
            "usage: bilingual MODEL.tzf VAD.onnx BEAM [tinylid.bin [EN.tzf FA.tzf [--assist | --balanced RULES.tsv | --paths RULES.tsv | --consensus RULES.tsv | --review RULES.tsv REVIEW.tzf]]]"
                .into(),
        );
    }
    let beam: usize = args[2].parse()?;
    if !(1..=64).contains(&beam) {
        return Err("beam must be 1..64".into());
    }
    let load = |path: &str| -> Result<Models, &'static str> {
        let mut m = Models::load_file(path, &args[1])?;
        m.set_threads(4);
        Ok(m)
    };
    let mut m = load(&args[0])?;
    let reviewer = if review {
        let mut r = load(&args[8])?;
        r.boost_latin_pieces(1.25)?;
        Some(r)
    } else {
        None
    };
    if assist {
        m.boost_latin_pieces(1.25)?;
    }
    let detector = if let Some(path) = args.get(3) {
        let mut detector = lid::Model::from_bytes(&fs::read(path)?)?;
        detector.set_vad(&fs::read(&args[1])?)?;
        Some(detector)
    } else {
        None
    };
    let specialists = if args.len() >= 6 {
        Some((load(&args[4])?, load(&args[5])?))
    } else {
        None
    };
    for line in io::stdin().lock().lines() {
        let line = line?;
        let fields: Vec<_> = line.split('\t').collect();
        if !matches!(fields.len(), 2 | 3 | 4) {
            return Err(
                "expected LANG, PCM path, optionally cues or transcript and feature path".into(),
            );
        }
        let bytes = fs::read(fields[1])?;
        if bytes.len() % 4 != 0 {
            return Err("expected f32le mono 16 kHz audio".into());
        }
        let audio: Vec<_> = bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        drop(bytes);
        if fields.len() == 3 {
            if let Some(code) = fields[0].strip_prefix("nbest-") {
                fs::write(fields[2], m.competing_paths(&audio, code, beam)?)?;
                println!("ok");
                continue;
            }
            let (lang, weight) = fields[0]
                .split_once('@')
                .ok_or("cues require LANG@WEIGHT")?;
            let score: f32 = weight.parse()?;
            if !score.is_finite() || !(0.0..=4.0).contains(&score) {
                return Err("cue weight must be in [0,4]".into());
            }
            let terms: Vec<_> = fields[2]
                .split_whitespace()
                .filter(|w| w.chars().count() <= 40)
                .take(100)
                .collect();
            let text = if score == 0. {
                decode(&m, lang, &audio, beam)?
            } else {
                decode_terms(&m, lang, &audio, beam, &terms, score)?
            };
            println!("{}\t{}", lang, text);
            continue;
        }
        if fields.len() == 4 {
            let code = fields[0].strip_prefix("raw-");
            match m.joiner_example(&audio, code.unwrap_or(fields[0]), fields[2], code.is_some()) {
                Ok(data) => {
                    fs::write(fields[3], data)?;
                    println!("ok");
                }
                Err(reason) => println!("skip {reason}"),
            }
            continue;
        }
        let mode = fields[0];
        let cuts = if mode == "turns" {
            let spans = detector
                .as_ref()
                .and_then(|d| d.speech_ranges(&audio))
                .ok_or("need tinylid for turns")?;
            boundaries(&spans, audio.len())
        } else {
            vec![0, audio.len()]
        };
        let mut langs = Vec::new();
        let mut texts = Vec::new();
        let mut segments: Vec<(usize, usize, String)> = Vec::new();
        for pair in cuts.windows(2) {
            let samples = &audio[pair[0]..pair[1]];
            let lang = match mode {
                "auto" | "turns" => detector
                    .as_ref()
                    .ok_or("need tinylid for auto")?
                    .detect(samples, &m.langs())
                    .map_or_else(|| "fa".into(), |(code, _)| code),
                given => given.to_owned(),
            };
            // Preserve sentence context across pauses unless the language changed.
            if let Some((start, end, previous)) = segments.last_mut() {
                if *previous == lang && pair[1] - *start <= 30 * SR {
                    *end = pair[1];
                    continue;
                }
            }
            segments.push((pair[0], pair[1], lang));
        }
        for (start, end, lang) in segments {
            let samples = &audio[start..end];
            if paths {
                if mode != "turns" {
                    return Err("alternatives require turns mode".into());
                }
                let (en, fa) = specialists.as_ref().ok_or("missing specialists")?;
                let choice = assisted(&m, en, fa, &lang, samples, beam, true, None)?;
                texts.push(choice.alternatives(samples, spacing.as_ref().ok_or("missing rules")?)?);
                continue;
            }
            let recognize = |samples: &[f32]| -> Result<String, String> {
                let text = match &specialists {
                    Some((en, fa)) if assist && matches!(mode, "auto" | "turns") => {
                        assisted(
                            &m,
                            en,
                            fa,
                            &lang,
                            samples,
                            beam,
                            spacing.is_some(),
                            reviewer.as_ref(),
                        )?
                        .text
                    }
                    Some((en, _)) if lang == "en" => decode(en, &lang, samples, beam)?,
                    Some((_, fa)) if lang == "fa" => {
                        let mixed = decode(&m, &lang, samples, beam)?;
                        if has_english(&mixed) {
                            mixed
                        } else {
                            decode(fa, &lang, samples, beam)?
                        }
                    }
                    _ => decode(&m, &lang, samples, beam)?,
                };
                Ok(if let Some(rules) = &spacing {
                    respaced(&text, rules)
                } else {
                    text
                })
            };
            let text = if vote {
                consensus::transcribe(samples, recognize)?
            } else {
                recognize(samples)?
            };
            langs.push(lang);
            if !text.is_empty() {
                texts.push(text);
            }
        }
        if paths {
            println!("{}", texts.join("\u{1f}"));
        } else {
            println!("{}\t{}", langs.join(","), texts.join(" "));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn language_evidence() {
        assert_eq!(fragments("این proابلم test،سلام"), 1);
        assert_eq!(fragments("میروم و test، سلام"), 0);
        assert_eq!(persian_words("با WiFi، خوبه"), 2);
        assert_eq!(persian_words("hello ۱۲۳ world"), 0);
        assert!(has_english("با WiFi، خوبه"));
        assert!(!has_english("abکتاب و ۱۲ و الف"));
        assert!(!has_english("۱۲ ماه"));
    }

    #[test]
    fn corroboration() {
        assert!(!corroborated("یک de و دو", "decade"));
        assert!(!corroborated("این فوab است", "ab"));
        assert!(corroborated("این AI است", "our AI, too"));
        assert!(corroborated("در job و bug هست", ""));
        assert!(corroborated("لطفاً review کن", ""));
    }

    #[test]
    fn spacing_boundaries() {
        let rules = read_spacing("می شود\tمی‌شود\nیکیاز\tیکی از\n").unwrap();
        assert_eq!(
            respaced("«یکیاز» می شود، AI.", &rules),
            "«یکی از» می‌شود، AI."
        );
        assert_eq!(
            respaced("می، شود یا نمی شود؟", &rules),
            "می، شود یا نمی شود؟"
        );
        assert_eq!(respaced("می‌شود و ...", &rules), "می‌شود و ...");
        assert!(read_spacing("خوب\tبد").is_err());
    }

    #[test]
    fn turn_boundaries() {
        assert_eq!(boundaries(&[], 3 * SR), [0, 3 * SR]);
        assert_eq!(
            boundaries(&[(0, SR / 2), (2 * SR, 4 * SR)], 4 * SR),
            [0, 4 * SR]
        );
        assert_eq!(
            boundaries(&[(0, 3 * SR), (4 * SR, 6 * SR)], 6 * SR),
            [0, 7 * SR / 2, 6 * SR]
        );
    }
}
