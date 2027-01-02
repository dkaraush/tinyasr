//! Shallow-fusion context biasing for RNN-T / TDT beam search.
//!
//! Given raw context text (chat title, description/bio, video caption) or explicit phrases:
//! 1. Filters out common words the model already knows as a single SentencePiece BPE token (zero stopword lists,
//!    works across all 75 languages using the loaded model's own vocabulary).
//! 2. Ranks rare / OOV / proper-noun candidates by BPE fertility, piece rarity, source weight, and orthographic cues.
//! 3. Compiles the top phrases into a compact Aho-Corasick automaton over BPE token IDs with exact partial-match
//!    refund on failure fallback (Icefall / Sherpa-ONNX ContextGraph semantics).

use alloc::borrow::Cow;
use alloc::collections::{BTreeMap, VecDeque};
use alloc::string::String;
use alloc::vec::Vec;

/// Default per-BPE-token log-probability bonus for context biasing.
/// Partial matches are 100% refunded on failure fallback; 1.3 sits in the sweet spot for beam=4
/// (strong enough to rescue rare / cross-script words without crowding out true paths).
pub const DEFAULT_CONTEXT_SCORE: f32 = 1.3;

/// Maximum per-BPE-token bias score accepted (prevents `pending` overflow to `+inf` / `NaN` refunds).
const MAX_CONTEXT_SCORE: f32 = 20.0;

/// Maximum bytes scanned per raw text source in [`extract_phrases`].
const MAX_SOURCE_BYTES: usize = 64 * 1024;

/// Maximum number of extracted phrases kept in a context graph.
const MAX_PHRASES: usize = 32;

#[derive(Clone, Debug)]
struct Node {
    edges: Vec<(u32, u16)>, // sorted by token id
    fail: u16,
    pending: f32, // uncommitted bonus along current partial prefix (0 at root and at complete-match nodes)
    output: f32,  // bonus committed when entering this node (its phrase, or a shorter one inside it, is complete)
}

/// Compact Aho-Corasick context graph over BPE token IDs for one language.
#[derive(Clone, Debug)]
pub struct ContextGraph {
    nodes: Vec<Node>,
    /// Fast O(1) root transition table indexed by token id (`0` = no root edge).
    root: Vec<u16>,
}

impl ContextGraph {
    /// Build a context graph from raw prioritized text sources `(text, weight)` using `pieces` and `vocabs` (see [`BpeEncoder`]).
    /// Returns `None` if no biasable phrases are extracted.
    pub fn from_sources(
        pieces: &[String], vocabs: &[Vec<u32>], sources: &[(&str, f32)], score: f32, lang: &str,
    ) -> Option<Self> {
        let phrases = extract_phrases(pieces, vocabs, sources, MAX_PHRASES, lang);
        if phrases.is_empty() {
            return None;
        }
        let refs: Vec<&str> = phrases.iter().map(|s| s.as_str()).collect();
        Self::from_phrases(pieces, vocabs, &refs, score, lang)
    }

    /// Build a context graph from explicit phrases using `pieces` and `vocabs` (see [`BpeEncoder`]).
    /// Unlike [`Self::from_sources`], explicit phrases that encode to a single BPE token
    /// (short acronyms, proper nouns, fillers) are kept: the caller named them on purpose.
    /// Returns `None` if none of the phrases encode into 1..=12 valid tokens.
    pub fn from_phrases(
        pieces: &[String], vocabs: &[Vec<u32>], phrases: &[&str], score: f32, lang: &str,
    ) -> Option<Self> {
        let score = if score > 0.0 && score.is_finite() { score.min(MAX_CONTEXT_SCORE) } else { DEFAULT_CONTEXT_SCORE };
        let dotted_i = crate::text::is_dotted_i(lang);
        let mut bpe = BpeEncoder::new(pieces, vocabs);
        bpe.mandarin = is_mandarin(lang);
        let mut seqs: Vec<Vec<u32>> = Vec::new();
        for &raw in phrases.iter().take(MAX_PHRASES * 2) {
            let hint = normalize_hint(raw, lang);
            let trimmed = hint.trim();
            if trimmed.is_empty() {
                continue;
            }
            // Add original casing, lowercase, and title-case variants so cased models match mid-sentence & sentence-start.
            let mut variants: Vec<String> = Vec::with_capacity(3);
            variants.push(String::from(trimmed));
            let lower = to_lower(trimmed, dotted_i);
            if lower != trimmed {
                variants.push(lower.clone());
            }
            let titled = title_case(&lower, dotted_i);
            if titled != trimmed && titled != lower {
                variants.push(titled);
            }
            for v in variants {
                if let Some(ids) = bpe.encode_phrase(&v) {
                    if !ids.is_empty() && ids.len() <= 12 && !seqs.contains(&ids) {
                        seqs.push(ids);
                    }
                }
            }
        }
        if seqs.is_empty() {
            return None;
        }
        Some(Self::from_token_seqs(&seqs, pieces.len(), score))
    }

    /// Build the Aho-Corasick automaton directly from token ID sequences (also used by unit tests).
    pub(crate) fn from_token_seqs(seqs: &[Vec<u32>], vocab_size: usize, score: f32) -> Self {
        let mut nodes = vec![Node { edges: Vec::new(), fail: 0, pending: 0.0, output: 0.0 }];
        let mut is_end = vec![false];

        // 1. Insert all sequences into trie.
        for seq in seqs {
            if seq.is_empty() {
                continue;
            }
            let mut cur = 0usize;
            let mut complete = true;
            for &tok in seq {
                if let Some(&(_, next)) = nodes[cur].edges.iter().find(|&&(t, _)| t == tok) {
                    cur = next as usize;
                } else {
                    if nodes.len() >= u16::MAX as usize {
                        complete = false;
                        break;
                    }
                    let next = nodes.len() as u16;
                    nodes[cur].edges.push((tok, next));
                    nodes.push(Node { edges: Vec::new(), fail: 0, pending: 0.0, output: 0.0 });
                    is_end.push(false);
                    cur = next as usize;
                }
            }
            if complete {
                is_end[cur] = true;
            }
        }

        for n in &mut nodes {
            n.edges.sort_unstable_by_key(|&(t, _)| t);
        }

        // 2. BFS: compute pending/output scores and Aho-Corasick failure links.
        // `open[n]`: which tokens of the path to n are in no complete phrase yet (their bonus is pending);
        // `ends[n]`: length of the longest phrase that ends at n, n's own or one inside its path (failure links).
        let mut open: Vec<Vec<bool>> = vec![Vec::new(); nodes.len()];
        let mut ends = vec![0usize; nodes.len()];
        let mut q = VecDeque::new();
        let root_edges = nodes[0].edges.clone();
        for &(_, child) in &root_edges {
            let c = child as usize;
            nodes[c].fail = 0;
            if is_end[c] {
                nodes[c].output = score;
                nodes[c].pending = 0.0;
                ends[c] = 1;
            } else {
                nodes[c].pending = score;
            }
            open[c] = vec![!is_end[c]];
            q.push_back(c);
        }

        while let Some(u) = q.pop_front() {
            let u_pending = nodes[u].pending;
            let u_edges = nodes[u].edges.clone();
            for &(tok, child) in &u_edges {
                let c = child as usize;
                let mut f = nodes[u].fail as usize;
                while f != 0 && find_edge(&nodes[f].edges, tok).is_none() {
                    f = nodes[f].fail as usize;
                }
                let fail_target = find_edge(&nodes[f].edges, tok).unwrap_or(0);
                nodes[c].fail = fail_target;
                // a token's bonus is committed once, with the first phrase that completes over it
                let mut path = open[u].clone();
                path.push(true);
                ends[c] = if is_end[c] { path.len() } else { ends[fail_target as usize] };
                let inside = path.len() - ends[c];
                path[inside..].fill(false);
                nodes[c].pending = path.iter().filter(|&&o| o).count() as f32 * score;
                nodes[c].output = u_pending + score - nodes[c].pending;
                open[c] = path;
                q.push_back(c);
            }
        }

        // 3. Build O(1) root transition lookup table.
        let mut root = vec![0u16; vocab_size.max(1)];
        for &(tok, child) in &nodes[0].edges {
            if (tok as usize) < root.len() {
                root[tok as usize] = child;
            }
        }

        ContextGraph { nodes, root }
    }

    /// Advance from `state` on emitted non-blank `token_id`, returning `(next_state, logp_delta)`.
    #[inline]
    pub fn step(&self, state: u16, token_id: u32) -> (u16, f32) {
        if state == 0 {
            let next = self.root.get(token_id as usize).copied().unwrap_or(0);
            if next == 0 {
                return (0, 0.0);
            }
            return match self.nodes.get(next as usize) {
                Some(n) => (next, n.pending + n.output),
                None => (0, 0.0),
            };
        }
        let Some(prev) = self.nodes.get(state as usize) else {
            return (0, 0.0);
        };
        let prev_pending = prev.pending;
        let mut cur = state as usize;
        let next = loop {
            let Some(cn) = self.nodes.get(cur) else {
                break 0;
            };
            if let Some(n) = find_edge(&cn.edges, token_id) {
                break n;
            }
            if cur == 0 {
                break 0;
            }
            cur = cn.fail as usize;
            if cur == 0 {
                break self.root.get(token_id as usize).copied().unwrap_or(0);
            }
        };
        match self.nodes.get(next as usize) {
            Some(n) => (next, n.pending + n.output - prev_pending),
            None => (0, -prev_pending),
        }
    }

    /// Score delta only (used in inner beam loop before creating a surviving hypothesis).
    #[inline]
    pub fn delta(&self, state: u16, token_id: u32) -> f32 {
        self.step(state, token_id).1
    }

    /// Score adjustment at end of utterance: refunds any uncommitted partial prefix bonus.
    #[inline]
    pub fn finalize(&self, state: u16) -> f32 {
        -self.nodes.get(state as usize).map_or(0.0, |n| n.pending)
    }
}

#[inline]
fn find_edge(edges: &[(u32, u16)], tok: u32) -> Option<u16> {
    if edges.len() <= 8 {
        edges.iter().find(|&&(t, _)| t == tok).map(|&(_, n)| n)
    } else {
        edges.binary_search_by_key(&tok, |&(t, _)| t).ok().map(|i| edges[i].1)
    }
}

/// SentencePiece BPE encoder: gives the tokens the model itself writes a word in. These are often not the fewest that
/// spell it, and a bonus on any others never applies. `vocabs`: the token IDs to use, the first set that can write the
/// word wins ([`crate::model::Model::spelling`]).
struct BpeEncoder<'a> {
    pieces: &'a [String],
    vocabs: Vec<Vec<u32>>, // each sorted by piece text
    vocab_size: usize,
    mandarin: bool,
}

impl<'a> BpeEncoder<'a> {
    fn new(pieces: &'a [String], vocabs: &[Vec<u32>]) -> Self {
        let text = |id: u32| {
            let p = pieces.get(id as usize)?;
            (id != 0 && id != crate::text::EOU_TOKEN && !p.is_empty() && !p.starts_with('<')).then_some(p.as_str())
        };
        let sorted = |ids: &Vec<u32>| {
            let mut ids: Vec<u32> = ids.iter().copied().filter(|&id| text(id).is_some()).collect();
            ids.sort_unstable_by_key(|&id| (text(id), id));
            ids
        };
        BpeEncoder { pieces, vocabs: vocabs.iter().map(sorted).collect(), vocab_size: pieces.len().max(1), mandarin: false }
    }

    /// Encode a single word (prepends SentencePiece `▁`, except pure-Han words in Mandarin)
    /// in the first vocabulary that has all its characters, or `None`.
    fn encode_word(&self, word: &str) -> Option<Vec<u32>> {
        let word = &*self.own_marks(word);
        // over 200 characters are over the 12 tokens of a phrase anyway, and merging takes the square of the length
        if word.is_empty() || word.chars().nth(200).is_some() {
            return None;
        }
        let mut s = String::with_capacity(word.len() + 3);
        // Mandarin phrases can occur mid-sentence without a SentencePiece word boundary.
        if !self.mandarin || !word.chars().all(is_han) {
            s.push('▁');
        }
        s.push_str(word);
        self.vocabs.iter().find_map(|ids| self.merge(ids, &s))
    }

    /// A word with the marks inside it as the vocabulary writes them. Keyboards write one ’ or ' for all: the models
    /// write ' in `McDonald's`, ʻ and ʼ in Uzbek (`Oʻzbekiston`, `maʼno`), ״ in Hebrew (`צה״ל`).
    fn own_marks<'w>(&self, word: &'w str) -> Cow<'w, str> {
        if !word.contains(['\'', '’', '‘', '`', '"']) {
            return Cow::Borrowed(word);
        }
        let own = self.vocabs.first();
        let writes = |piece: &str| {
            own.is_some_and(|ids| ids.binary_search_by_key(&piece, |&id| self.pieces[id as usize].as_str()).is_ok())
        };
        let (uzbek, hebrew) = (writes("ʻ"), writes("״"));
        let mut prev = ' ';
        let mark = |c| {
            let to = match c {
                '\'' | '’' | '‘' | '`' if uzbek && matches!(prev, 'o' | 'O' | 'g' | 'G') => 'ʻ',
                '\'' | '’' | '‘' | '`' if uzbek => 'ʼ',
                '’' | '‘' if !writes(c.encode_utf8(&mut [0; 4])) => '\'',
                '"' if hebrew => '״',
                c => c,
            };
            prev = c;
            to
        };
        Cow::Owned(word.chars().map(mark).collect())
    }

    /// BPE: from single characters, join the two neighbours that make the piece with the lowest ID (the earliest merge
    /// of the training) until no two make one.
    fn merge(&self, ids: &[u32], s: &str) -> Option<Vec<u32>> {
        let id = |piece: &str| {
            let i = ids.partition_point(|&id| self.pieces[id as usize].as_str() < piece);
            ids.get(i).copied().filter(|&id| self.pieces[id as usize] == piece)
        };
        // token k is s[cuts[k]..cuts[k + 1]]
        let mut cuts: Vec<usize> = s.char_indices().map(|(i, _)| i).chain([s.len()]).collect();
        while let Some((_, k)) = (1..cuts.len() - 1).filter_map(|k| Some((id(&s[cuts[k - 1]..cuts[k + 1]])?, k))).min() {
            cuts.remove(k);
        }
        cuts.windows(2).map(|w| id(&s[w[0]..w[1]])).collect()
    }

    /// Encode a single word or multi-word phrase (space-separated).
    fn encode_phrase(&self, phrase: &str) -> Option<Vec<u32>> {
        let mut out = Vec::new();
        for w in phrase.split_whitespace() {
            let ids = self.encode_word(w)?;
            out.extend_from_slice(&ids);
        }
        if out.is_empty() { None } else { Some(out) }
    }
}

/// Extract the top rare / OOV words and title bigrams from prioritized raw text sources using the model's BPE vocab.
///
/// Drops common words that encode to a single BPE token (meaning the model already knows them well),
/// URLs, emails, pure numbers, short (<3 char) tokens, and unpronounceable strings.
pub fn extract_phrases(
    pieces: &[String], vocabs: &[Vec<u32>], sources: &[(&str, f32)], max_phrases: usize, lang: &str,
) -> Vec<String> {
    if max_phrases == 0 || sources.is_empty() || pieces.is_empty() {
        return Vec::new();
    }
    let dotted_i = crate::text::is_dotted_i(lang);
    let mut bpe = BpeEncoder::new(pieces, vocabs);
    bpe.mandarin = is_mandarin(lang);
    let mut best: BTreeMap<String, (String, f32)> = BTreeMap::new(); // lower_key -> (display_form, score)

    let mut add_cand = |key: String, display: String, score: f32| match best.get_mut(&key) {
        Some(entry) => {
            if score > entry.1 {
                *entry = (display, score);
            }
        }
        None => {
            best.insert(key, (display, score));
        }
    };

    for &(text, src_weight) in sources {
        if text.is_empty() || src_weight <= 0.0 || !src_weight.is_finite() {
            continue;
        }
        let mut cap = text.len().min(MAX_SOURCE_BYTES);
        while cap > 0 && !text.is_char_boundary(cap) {
            cap -= 1;
        }
        let text = &text[..cap];
        let is_title = src_weight >= 1.8;
        let mut prev_sent_end = true;
        let mut prev_title_word: Option<(String, usize)> = None;

        for raw in text.split_whitespace() {
            let ends_sent = raw.ends_with(['.', '!', '?', '…', '\n']);
            let hint = normalize_hint(raw, lang);
            let cleaned = clean_token(&hint);
            let char_len = cleaned.chars().count();
            if char_len < 3 || char_len > 32 || !is_pronounceable(cleaned) {
                prev_sent_end = ends_sent;
                prev_title_word = None;
                continue;
            }

            let lower = to_lower(cleaned, dotted_i);
            let Some(lower_ids) = bpe.encode_word(&lower) else {
                prev_sent_end = ends_sent;
                prev_title_word = None;
                continue;
            };

            let (is_mid_cap, is_camel, is_acronym) = ortho_flags(cleaned, !prev_sent_end);
            let n_pieces = lower_ids.len();

            // Core BPE-fertility filter:
            // Single-token words are common words the model already knows -> reject them
            // (except CamelCase / acronym brand names explicitly in the chat title).
            let keep = if n_pieces <= 1 {
                is_title && (is_camel || is_acronym) && char_len >= 3
            } else {
                n_pieces <= 8
            };

            if keep {
                let avg_rank = lower_ids.iter().map(|&id| id as f32).sum::<f32>()
                    / (n_pieces as f32 * bpe.vocab_size as f32);
                let ortho = (if is_camel { 1.5 } else { 0.0 })
                    + (if is_mid_cap { 1.0 } else { 0.0 })
                    + (if is_acronym { 1.2 } else { 0.0 });
                let score = src_weight * (n_pieces as f32 + avg_rank + ortho);
                add_cand(lower.clone(), String::from(cleaned), score);
            }

            // For chat/contact titles (e.g. "Pavel Durov"), also consider adjacent 2-word names
            // when at least one word is rare or capitalized.
            if is_title && n_pieces <= 6 {
                if let Some((ref prev_w, prev_n)) = prev_title_word {
                    if prev_n + n_pieces >= 3 && prev_n + n_pieces <= 9 {
                        let mut bigram = String::with_capacity(prev_w.len() + 1 + cleaned.len());
                        bigram.push_str(prev_w);
                        bigram.push(' ');
                        bigram.push_str(cleaned);
                        let bigram_key = to_lower(&bigram, dotted_i);
                        let score = src_weight * ((prev_n + n_pieces) as f32 + 1.5);
                        add_cand(bigram_key, bigram, score);
                    }
                }
                prev_title_word = Some((String::from(cleaned), n_pieces));
            } else {
                prev_title_word = None;
            }

            prev_sent_end = ends_sent;
        }
    }

    let mut ranked: Vec<(String, f32)> = best.into_values().collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    ranked.truncate(max_phrases);
    ranked.into_iter().map(|(display, _)| display).collect()
}

fn is_mandarin(lang: &str) -> bool {
    lang.split(['-', '_']).next().is_some_and(|b| b.eq_ignore_ascii_case("zh"))
}

fn is_han(c: char) -> bool {
    matches!(c, '\u{3400}'..='\u{4DBF}' | '\u{4E00}'..='\u{9FFF}')
}

/// Match the Persian vocabulary even when a hint was typed with an Arabic keyboard.
fn normalize_hint<'a>(s: &'a str, lang: &str) -> Cow<'a, str> {
    let is_fa = lang.split(['-', '_']).next().is_some_and(|b| b.eq_ignore_ascii_case("fa"));
    let fold = |c| match c {
        'ي' => Some('ی'),
        'ك' => Some('ک'),
        'ـ' | '\u{064b}'..='\u{0652}' => None,
        _ => Some(c),
    };
    if is_fa && s.chars().any(|c| fold(c) != Some(c)) {
        Cow::Owned(s.chars().filter_map(fold).collect())
    } else {
        Cow::Borrowed(s)
    }
}

/// Non-alphabetic combining marks that belong inside words in Indic and Southeast Asian scripts
/// (viramas/halants/al-lakuna, nuktas, tone marks, and conjunct/asat signs).
fn is_word_mark(c: char) -> bool {
    matches!(
        c,
        '\u{093C}' | '\u{094D}' // Devanagari nukta, virama
            | '\u{09BC}' | '\u{09CD}' // Bengali/Assamese nukta, virama
            | '\u{0A3C}' | '\u{0A4D}' // Gurmukhi nukta, virama
            | '\u{0ABC}' | '\u{0ACD}' // Gujarati nukta, virama
            | '\u{0B3C}' | '\u{0B4D}' // Odia nukta, virama
            | '\u{0BCD}' // Tamil pulli (virama)
            | '\u{0C3C}' | '\u{0C4D}' // Telugu nukta, virama
            | '\u{0CBC}' | '\u{0CCD}' // Kannada nukta, virama
            | '\u{0D3B}' | '\u{0D3C}' | '\u{0D4D}' // Malayalam viramas
            | '\u{0DCA}' // Sinhala al-lakuna (virama)
            | '\u{0E47}'..='\u{0E4C}' | '\u{0E4E}' // Thai tone & diacritic marks
            | '\u{0EBA}' | '\u{0EC8}'..='\u{0ECC}' | '\u{0ECE}' // Lao virama & tone marks
            | '\u{1037}' | '\u{1039}' | '\u{103A}' // Myanmar dot-below, virama, asat
            | '\u{17C9}'..='\u{17D3}' | '\u{17DD}' // Khmer coeng & signs
    )
}

fn clean_token(raw: &str) -> &str {
    let s = raw.trim_start_matches(|c: char| {
        matches!(c, '@' | '#' | '(' | '[' | '{' | '"' | '\'' | '«' | '“' | '—' | '–' | '-' | '\u{200C}' | '\u{200D}')
    });
    // Keep trailing combining marks (e.g. Sinhala/Tamil virama) while trimming punctuation
    // and edge joiners (so trailing ZWJ emojis like "TinyASR👨‍💻" strip cleanly).
    s.trim_end_matches(|c: char| !c.is_alphanumeric() && !is_word_mark(c))
}

fn is_pronounceable(s: &str) -> bool {
    if s.chars().next().is_some_and(|c| is_word_mark(c) || matches!(c, '\u{200C}' | '\u{200D}')) {
        return false;
    }
    let mut letters = 0usize;
    let mut digits = 0usize;
    let mut prev_joiner = false;
    for c in s.chars() {
        if c == '_' || c == '/' || c == '=' || c == '\\' {
            return false;
        }
        let joiner = matches!(c, '\u{200C}' | '\u{200D}');
        if joiner && prev_joiner {
            return false;
        }
        prev_joiner = joiner;
        if c.is_alphabetic() {
            letters += 1;
        } else if c.is_numeric() {
            digits += 1;
        } else if !is_word_mark(c) && !joiner && !matches!(c, '-' | '\'' | '’' | '‘' | '`' | '"' | '״' | '׳') {
            return false;
        }
    }
    !prev_joiner && letters >= 2 && digits <= 2
}

fn ortho_flags(s: &str, mid_sentence: bool) -> (bool, bool, bool) {
    let mut chars = s.chars();
    let first = chars.next().unwrap_or('a');
    let first_upper = first.is_uppercase();
    let mut has_lower = first.is_lowercase();
    let mut has_internal_upper = false;
    let mut all_upper = first_upper;
    let mut letter_count = if first.is_alphabetic() { 1 } else { 0 };
    for c in chars {
        if c.is_alphabetic() {
            letter_count += 1;
            if c.is_uppercase() {
                if has_lower {
                    has_internal_upper = true;
                }
            } else {
                all_upper = false;
                if c.is_lowercase() {
                    has_lower = true;
                }
            }
        }
    }
    let is_acronym = all_upper && (3..=6).contains(&letter_count);
    let is_camel = has_internal_upper || (first_upper && has_lower && s.chars().skip(1).any(|c| c.is_uppercase()));
    let is_mid_cap = mid_sentence && first_upper && has_lower;
    (is_mid_cap, is_camel, is_acronym)
}

fn to_lower(s: &str, dotted_i: bool) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        crate::text::lower(c, dotted_i, &mut out);
    }
    out
}

fn title_case(s: &str, dotted_i: bool) -> String {
    let mut out = String::with_capacity(s.len());
    let mut cap_next = true;
    for c in s.chars() {
        if c.is_whitespace() {
            out.push(c);
            cap_next = true;
        } else if cap_next {
            crate::text::upper(c, dotted_i, &mut out);
            cap_next = false;
        } else {
            out.push(c);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aho_corasick_complete_and_partial_refund() {
        // Phrase [10, 20, 30] with score 1.5
        let cg = ContextGraph::from_token_seqs(&[vec![10, 20, 30]], 64, 1.5);

        // Complete match: 10 -> 20 -> 30 -> 99
        let (s1, d1) = cg.step(0, 10);
        let (s2, d2) = cg.step(s1, 20);
        let (s3, d3) = cg.step(s2, 30);
        let (s4, d4) = cg.step(s3, 99);
        let total_complete = d1 + d2 + d3 + d4 + cg.finalize(s4);
        assert!((total_complete - 4.5).abs() < 1e-5, "expected +4.5, got {total_complete}");

        // Abandoned partial match: 10 -> 20 -> 99 (must refund to exact 0.0!)
        let (p1, pd1) = cg.step(0, 10);
        let (p2, pd2) = cg.step(p1, 20);
        let (p3, pd3) = cg.step(p2, 99);
        let total_abandoned = pd1 + pd2 + pd3 + cg.finalize(p3);
        assert!(total_abandoned.abs() < 1e-5, "expected 0.0 refund, got {total_abandoned}");

        // Partial match cut off at EOF: 10 -> 20 -> finalize (must refund to exact 0.0!)
        let total_eof_partial = pd1 + pd2 + cg.finalize(p2);
        assert!(total_eof_partial.abs() < 1e-5, "expected 0.0 at EOF, got {total_eof_partial}");
    }

    /// A phrase inside a longer one keeps its bonus when the longer one is abandoned; no token is counted twice.
    #[test]
    fn phrase_inside_an_abandoned_longer_one() {
        let cg = ContextGraph::from_token_seqs(&[vec![10, 20, 30, 40], vec![20, 30], vec![20, 30, 50]], 64, 1.0);
        let total = |seq: &[u32]| {
            let (s, sum) = seq.iter().fold((0, 0.0), |(s, sum), &id| {
                let (n, d) = cg.step(s, id);
                (n, sum + d)
            });
            sum + cg.finalize(s)
        };
        assert_eq!(total(&[5, 20, 30, 9]), 2.0);
        assert_eq!(total(&[10, 20, 30, 9]), 2.0);
        assert_eq!(total(&[10, 20, 30]), 2.0);
        assert_eq!(total(&[10, 20, 30, 40]), 4.0);
        assert_eq!(total(&[10, 20, 30, 50]), 3.0);
        assert_eq!(total(&[10, 20, 9]), 0.0);
    }

    /// Phones write ’ for the apostrophe; no model does.
    #[test]
    fn apostrophes_as_the_vocabulary_writes_them() {
        let encode = |letters: &str, word: &str| {
            let mut pieces: Vec<String> = alloc::vec!["<x>".into(); 13]; // ids 0 (blank) to 12 (<eou>) are not words
            pieces.extend(letters.chars().map(String::from));
            let vocab = [(13..pieces.len() as u32).collect::<Vec<u32>>()];
            let ids = BpeEncoder::new(&pieces, &vocab).encode_word(word)?;
            Some(ids.iter().map(|&id| pieces[id as usize].as_str()).collect::<String>())
        };
        for word in ["don't", "don’t", "don‘t"] {
            assert_eq!(encode("▁dont'", word).as_deref(), Some("▁don't"), "{word}");
        }
        for word in ["o'g'lon", "o‘g‘lon", "o’g’lon", "o`g`lon", "oʻgʻlon"] {
            assert_eq!(encode("▁oglnʻʼ", word).as_deref(), Some("▁oʻgʻlon"), "{word}");
        }
        assert_eq!(encode("▁mano'ʻʼ", "ma’no").as_deref(), Some("▁maʼno"));
        assert_eq!(encode("▁צהל״׳", "צה\"ל").as_deref(), Some("▁צה״ל"));
        for word in ["O‘zbekiston", "צה\"ל", "צה״ל"] {
            assert!(is_pronounceable(word), "{word}");
        }
    }

    #[test]
    fn bpe_filter_drops_common_single_piece_words() {
        // every piece comes after the shorter ones it is merged from, as in a trained vocabulary
        let mut pieces = vec![String::from("<blk>")];
        for p in ["▁the", "▁channel", "▁official", "▁hello", "▁video", "▁t", "iny", "as", "r", "▁z", "ap", "form", "er"] {
            for (i, c) in p.char_indices() {
                if pieces.len() == crate::text::EOU_TOKEN as usize {
                    pieces.push("<eou>".into());
                }
                pieces.push(p[..i + c.len_utf8()].into());
            }
        }
        pieces.extend("aefhilmnoprsty".chars().map(String::from));
        let vocabs = [(1..pieces.len() as u32).collect()];

        let extracted = extract_phrases(
            &pieces,
            &vocabs,
            &[
                ("TinyASR", 2.0),
                ("hello the official channel video about Zapformer https://t.me/test добрый", 1.0),
            ],
            10,
            "en",
        );
        assert!(extracted.iter().any(|w| w.eq_ignore_ascii_case("TinyASR")), "got {extracted:?}");
        assert!(extracted.iter().any(|w| w.eq_ignore_ascii_case("Zapformer")), "got {extracted:?}");
        assert!(!extracted.iter().any(|w| w.eq_ignore_ascii_case("channel")), "should drop common word: {extracted:?}");
        assert!(!extracted.iter().any(|w| w.eq_ignore_ascii_case("official")), "should drop common word: {extracted:?}");
        assert!(!extracted.iter().any(|w| w.eq_ignore_ascii_case("video")), "should drop common word: {extracted:?}");
    }

    #[test]
    fn from_phrases_keeps_single_token_hotwords() {
        // Explicit hotwords that encode to one BPE token ("um", "okay" here) must not be
        // silently dropped: the caller asked for them by name.
        let mut pieces = vec![String::from("<blk>")];
        for p in ["▁um", "▁okay", "▁the", "▁channel"] {
            for (i, c) in p.char_indices() {
                if pieces.len() == crate::text::EOU_TOKEN as usize {
                    pieces.push("<eou>".into());
                }
                pieces.push(p[..i + c.len_utf8()].into());
            }
        }
        let vocabs = [(1..pieces.len() as u32).collect()];
        let id = |s: &str| pieces.iter().position(|p| p == s).unwrap() as u32;
        let (um, okay, the, channel) = (id("▁um"), id("▁okay"), id("▁the"), id("▁channel"));

        let cg = ContextGraph::from_phrases(&pieces, &vocabs, &["um"], 1.5, "en")
            .expect("single-token hotword should build a graph");
        let (s1, d1) = cg.step(0, um);
        let (s2, d2) = cg.step(s1, 99); // next, unrelated token
        assert!((d1 - 1.5).abs() < 1e-5, "bonus paid on the token itself, got {d1}");
        assert!(d2.abs() < 1e-5 && cg.finalize(s2).abs() < 1e-5, "no refund after a complete match");

        // A single-token phrase that is a prefix of a longer one: completing the
        // short phrase pays once, completing the long one pays per token.
        let cg = ContextGraph::from_phrases(&pieces, &vocabs, &["um", "um okay"], 1.5, "en").unwrap();
        let (s1, d1) = cg.step(0, um);
        let (s2, d2) = cg.step(s1, okay);
        assert!((d1 + d2 - 3.0).abs() < 1e-5, "um okay should pay 2 x 1.5, got {}", d1 + d2);
        let (_, d3) = cg.step(s2, 99);
        assert!(d3.abs() < 1e-5, "no refund after a complete match, got {d3}");

        // Multi-token phrases keep working as before.
        let cg = ContextGraph::from_phrases(&pieces, &vocabs, &["the channel"], 1.5, "en").unwrap();
        let (s1, d1) = cg.step(0, the);
        let (_, d2) = cg.step(s1, channel);
        assert!((d1 + d2 - 3.0).abs() < 1e-5, "the channel should pay 2 x 1.5, got {}", d1 + d2);
    }

    #[test]
    fn from_sources_still_drops_common_single_token_words() {
        // Raw-text biasing keeps its stopword filter; only explicit phrases are exempt.
        let mut pieces = vec![String::from("<blk>")];
        for p in ["▁um", "▁okay", "▁the", "▁channel"] {
            for (i, c) in p.char_indices() {
                if pieces.len() == crate::text::EOU_TOKEN as usize {
                    pieces.push("<eou>".into());
                }
                pieces.push(p[..i + c.len_utf8()].into());
            }
        }
        let vocabs = [(1..pieces.len() as u32).collect()];
        assert!(ContextGraph::from_sources(&pieces, &vocabs, &[("um okay the channel", 1.0)], 1.5, "en").is_none());
    }

    #[test]
    fn context_never_panics_on_arbitrary_utf8_and_edge_cases() {
        let pieces: Vec<String> = vec!["<blk>", "▁a", "b", "▁д", "о", "б", "р", "ы", "й"]
            .into_iter()
            .map(String::from)
            .collect();
        let vocabs = [(1..pieces.len() as u32).collect()];
        let nasty = [
            "",
            " ",
            "@",
            "@@@",
            "д",
            "д@а",
            "добрый день 🎉🚀🔥",
            "مرحبا بالعالم 中文 日本語 한국어 ខ្មែរ",
            "e\u{0301}xample\u{200d}test",
            "https://t.me/канал/123 user@домен.рф",
            "a_b_c 1234567890 ---...!!!",
        ];
        for s in nasty {
            let _ = ContextGraph::from_sources(&pieces, &vocabs, &[(s, 2.0), (s, 1.0)], f32::NAN, "ru");
            let _ = ContextGraph::from_sources(&pieces, &vocabs, &[(s, -1.0)], f32::INFINITY, "ru");
            let _ = ContextGraph::from_phrases(&pieces, &vocabs, &[s], 0.0, "ru");
        }
        if let Some(cg) = ContextGraph::from_phrases(&pieces, &vocabs, &["добрый"], 1.5, "ru") {
            // Out-of-bounds state and token IDs must never panic.
            let _ = cg.step(u16::MAX, u32::MAX);
            let _ = cg.delta(u16::MAX, u32::MAX);
            let _ = cg.finalize(u16::MAX);
        }
    }

    #[test]
    fn a_word_is_spelled_by_merges_not_in_the_fewest_pieces() {
        // the pieces of en-ru-uk inside "adherent", in its order; the model writes it so, never as ▁ad|her|ent
        let pieces = [
            "<blk>", "▁", "▁a", "re", "er", "en", "ent", "ad", "ere", "nt", "her", "▁ad", "<eou>", "he", "ren",
            "e", "t", "a", "n", "h", "r", "d",
        ]
        .map(String::from);
        let bpe = BpeEncoder::new(&pieces, &[(1..pieces.len() as u32).collect()]);
        let spelled = bpe.encode_word("adherent").unwrap();
        assert_eq!(spelled.iter().map(|&id| pieces[id as usize].as_str()).collect::<Vec<_>>(), ["▁ad", "h", "ere", "nt"]);
        assert_eq!(bpe.encode_word("adhérent"), None);
        assert_eq!(bpe.encode_word(&"ad".repeat(5000)), None);
    }

    #[test]
    fn a_word_is_spelled_in_the_first_vocabulary_that_has_its_letters() {
        // 2..=8: the English block, from 9 on: the language's own, with some of the same pieces
        let pieces = ["<blk>", "▁", "▁m", "▁ma", "m", "a", "r", "k", "w", "ar", "▁m", "m", "<eou>", "a", "r"].map(String::from);
        let bpe = BpeEncoder::new(&pieces, &[vec![1, 9, 10, 11, 13, 14], (1..15).collect()]);
        assert_eq!(bpe.encode_phrase("mar wk"), Some(vec![10, 9, 1, 8, 7]));
    }

    #[test]
    fn camelcase_hotwords_still_encode_on_lowercase_only_vocab() {
        // Lowercase-only vocabulary (like en.tzf.gz where embedded .tpnc handles casing).
        let mut pieces = vec![String::from("<blk>"), String::from("▁")];
        pieces.extend("abcdefghijklmnopqrstuvwxyz".chars().map(String::from));
        let vocabs = [(1..pieces.len() as u32).collect()];
        let bpe = BpeEncoder::new(&pieces, &vocabs);
        for word in ["YouTube", "TinyASR", "iPhone", "GitHub"] {
            let cg = ContextGraph::from_phrases(&pieces, &vocabs, &[word], 1.0, "en")
                .unwrap_or_else(|| panic!("{word} should encode via lowercase fallback"));
            let lower = word.to_ascii_lowercase();
            let ids = bpe.encode_word(&lower).unwrap();
            let (s, sum) = ids.iter().fold((0, 0.0), |(s, sum), &id| {
                let (n, d) = cg.step(s, id);
                (n, sum + d)
            });
            assert_eq!(sum + cg.finalize(s), ids.len() as f32, "{word}");
        }
        let cg = ContextGraph::from_sources(&pieces, &vocabs, &[("YouTube TinyASR iPhone", 2.0)], 1.0, "en")
            .expect("from_sources should also bias CamelCase words on lowercase-only vocab");
        for lower in ["youtube", "tinyasr", "iphone"] {
            let ids = bpe.encode_word(lower).unwrap();
            let (s, sum) = ids.iter().fold((0, 0.0), |(s, sum), &id| {
                let (n, d) = cg.step(s, id);
                (n, sum + d)
            });
            assert_eq!(sum + cg.finalize(s), ids.len() as f32, "from_sources {lower}");
        }
    }

    #[test]
    fn huge_score_never_produces_nan_refund() {
        let pieces: Vec<String> = vec!["<blk>", "▁f", "▁fo", "ar", "o", "b"].into_iter().map(String::from).collect();
        let vocabs = [(1..pieces.len() as u32).collect()];
        let cg = ContextGraph::from_phrases(&pieces, &vocabs, &["foobar"], f32::MAX, "en").unwrap();
        let (s1, d1) = cg.step(0, 2); // "▁fo"
        let (s2, d2) = cg.step(s1, 4); // "o"
        let (_, d3) = cg.step(s2, 3); // mismatch ("ar" instead of "b") triggers partial refund
        assert!(d1.is_finite() && d2.is_finite() && d3.is_finite(), "non-finite delta: {d1} {d2} {d3}");
    }

    #[test]
    fn extract_phrases_dedups_keeping_highest_score() {
        let pieces: Vec<String> = vec!["<blk>", "▁f", "▁fo", "ar", "o", "b"].into_iter().map(String::from).collect();
        let vocabs = [(1..pieces.len() as u32).collect()];
        let out = extract_phrases(&pieces, &vocabs, &[("foobar", 1.0), ("FooBar", 2.0), ("foobar", 1.5)], 8, "en");
        assert_eq!(out, vec!["FooBar"]);
    }

    #[test]
    fn clean_token_preserves_trailing_marks_and_strips_emojis() {
        for (raw, want) in [
            ("බුදුරජාණන්.", "බුදුරජාණන්"),
            ("රජීව්,", "රජීව්"),
            ("தமிழ்!", "தமிழ்"),
            ("เชียงใหม่.", "เชียงใหม่"),
            ("လို့.", "လို့"),
            ("សប្តាហ៍.", "សប្តាហ៍"),
            ("TinyASR👨‍💻", "TinyASR"),
            ("Zapformer❤️‍🔥", "Zapformer"),
            ("ශ්‍රී👨‍💻", "ශ්‍රී"),
            ("රජීව්\u{200D}🔥", "රජීව්"),
            ("Telegram\u{200C}.", "Telegram"),
            ("\u{200D}TinyASR", "TinyASR"),
        ] {
            assert_eq!(clean_token(raw), want, "{raw:?}");
        }
    }

    #[test]
    fn is_pronounceable_handles_indic_sea_marks_and_rejects_junk() {
        // One word per script arm in `is_word_mark`, plus Persian ZWNJ and Sinhala ZWJ.
        for word in [
            "कृष्ण",       // Devanagari
            "পশ্চিমবঙ্গ", // Bengali
            "ਪ੍ਰਧਾਨ",     // Gurmukhi
            "પ્રેમ",       // Gujarati
            "ପ୍ରଧାନ",     // Odia
            "தமிழ்",       // Tamil
            "కృష్ణ",       // Telugu
            "ಕನ್ನಡ",       // Kannada
            "കൃഷ്ണ",       // Malayalam
            "ශ්‍රී",       // Sinhala (al-lakuna + ZWJ)
            "කමෙන්ට්",     // Sinhala (internal + trailing al-lakuna)
            "เชียงใหม่",   // Thai
            "ບ້ານ",        // Lao
            "မြန်မာ",     // Myanmar
            "ភ្នំពេញ",     // Khmer
            "می\u{200C}خواهم", // Persian ZWNJ
        ] {
            assert!(
                word.chars().any(|c| !c.is_alphanumeric()),
                "test word must contain a non-alphanumeric mark: {word}"
            );
            assert!(is_pronounceable(word), "expected pronounceable: {word}");
        }

        for bad in [
            "\u{0DCA}\u{0DCA}\u{0DCA}", // mark-only
            "ක\u{0DCA}\u{0DCA}",        // single letter + marks
            "\u{0DCA}කමෙන්ට්",          // leading combining mark
            "a\u{200D}\u{200D}b",       // repeated joiners
            "\u{200C}ab",               // leading joiner
            "ab\u{200C}",               // trailing joiner
            "H\u{0338}e\u{0336}l\u{0335}o", // Zalgo combining marks
        ] {
            assert!(!is_pronounceable(bad), "expected rejected: {bad:?}");
        }
    }

    #[test]
    fn extract_phrases_keeps_sinhala_al_lakuna_and_zwj() {
        let mut pieces = vec![String::from("<blk>")];
        for p in ["▁කමෙ", "න්", "ට්", "▁ශ්", "\u{200D}රී", "▁රජී", "ව්"] {
            for (i, c) in p.char_indices() {
                if pieces.len() == crate::text::EOU_TOKEN as usize {
                    pieces.push("<eou>".into());
                }
                pieces.push(p[..i + c.len_utf8()].into());
            }
        }
        let vocabs = [(1..pieces.len() as u32).collect()];
        let extracted = extract_phrases(&pieces, &vocabs, &[("කමෙන්ට් ශ්‍රී👨‍💻 රජීව්.", 2.0)], 10, "si");
        for w in ["කමෙන්ට්", "ශ්‍රී", "රජීව්"] {
            assert!(extracted.iter().any(|x| x == w), "missing {w} in {extracted:?}");
        }
    }

    #[test]
    fn persian_hints_match_the_model_spelling() {
        let mut pieces = vec![String::from("<blk>")];
        for p in ["▁کتاب", "\u{200c}ها", "▁کیش", "▁كي", "ش"] {
            for (i, c) in p.char_indices() {
                if pieces.len() == crate::text::EOU_TOKEN as usize {
                    pieces.push("<eou>".into());
                }
                pieces.push(p[..i + c.len_utf8()].into());
            }
        }
        let vocabs = [(1..pieces.len() as u32).collect()];
        let id = |s: &str| pieces.iter().position(|p| p == s).unwrap() as u32;
        let (ketab, ha, kish_fa, ki_ar) = (id("▁کتاب"), id("\u{200c}ها"), id("▁کیش"), id("▁كي"));
        let books = "كِتـاب\u{200c}ها";
        let raw = ContextGraph::from_sources(&pieces, &vocabs, &[(books, 2.0)], 1.0, "fa").unwrap();
        let explicit = ContextGraph::from_phrases(&pieces, &vocabs, &[books], 1.0, "fa").unwrap();
        for graph in [raw, explicit] {
            let (state, first) = graph.step(0, ketab);
            assert_eq!(first + graph.delta(state, ha), 2.0);
        }
        assert!(!is_pronounceable("کتاب\u{200c}\u{200c}ها"));

        // Normalized single-piece word is kept in explicit phrases and still filtered in raw sources.
        let kish = ContextGraph::from_phrases(&pieces, &vocabs, &["كيش"], 1.0, "fa").unwrap();
        assert_eq!(kish.delta(0, kish_fa), 1.0);
        assert!(ContextGraph::from_sources(&pieces, &vocabs, &[("كيش", 2.0)], 1.0, "fa").is_none());

        // Arabic keeps its own letters (no Persian folding).
        let ar = ContextGraph::from_phrases(&pieces, &vocabs, &["كيش"], 1.0, "ar").unwrap();
        assert_eq!(ar.delta(0, ki_ar), 1.0);
    }

    #[test]
    fn mandarin_han_matches_without_leading_space() {
        let pieces = ["<blk>", "▁", "林", "岚", "▁g", "▁go", "2", "臺", "灣"].map(String::from);
        let vocabs = [(1..pieces.len() as u32).collect()];
        let mut enc = BpeEncoder::new(&pieces, &vocabs);
        assert_eq!(enc.encode_word("林岚"), Some(vec![1, 2, 3]));
        enc.mandarin = true;
        assert_eq!(enc.encode_word("林岚"), Some(vec![2, 3]));
        assert_eq!(enc.encode_word("go"), Some(vec![5]));
        assert_eq!(enc.encode_word("林2"), Some(vec![1, 2, 6]));

        for lang in ["zh", "zh-Hans", "zh-Hant"] {
            let graph = ContextGraph::from_phrases(&pieces, &vocabs, &["林岚", "臺灣"], 1.0, lang).unwrap();
            let (state, first) = graph.step(0, 2); // bare "林" without leading "▁"
            let (end, second) = graph.step(state, 3); // "岚"
            assert_eq!(first + second + graph.finalize(end), 2.0, "{lang} 林岚");
            let (state, first) = graph.step(0, 7); // bare "臺"
            let (end, second) = graph.step(state, 8); // "灣"
            assert_eq!(first + second + graph.finalize(end), 2.0, "{lang} 臺灣");
        }

        // Non-Mandarin languages keep the leading "▁" boundary.
        let en = ContextGraph::from_phrases(&pieces, &vocabs, &["林岚"], 1.0, "en").unwrap();
        assert_eq!(en.step(0, 2).1, 0.0);
    }

    /// Turkish, Azerbaijani: a word with İ is kept (its Unicode lower case, "i\u{307}", has no piece),
    /// and "istanbul" / "irem" title-case to "İstanbul" / "İrem", not "Istanbul" / "Irem".
    #[test]
    fn turkish_dotted_i() {
        let mut pieces = vec![String::from("<blk>")];
        for p in ["▁İ", "▁i", "rem", "▁I", "▁ı", "şık", "stan", "bul"] {
            for (i, c) in p.char_indices() {
                if pieces.len() == crate::text::EOU_TOKEN as usize {
                    pieces.push("<eou>".into());
                }
                pieces.push(p[..i + c.len_utf8()].into());
            }
        }
        let vocabs = [(1..pieces.len() as u32).collect()];
        let id = |s: &str| pieces.iter().position(|p| p == s).unwrap() as u32;
        let (cap_dotted, low_dotted, cap_dotless) = (id("▁İ"), id("▁i"), id("▁I"));

        for lang in ["tr", "az"] {
            assert_eq!(
                extract_phrases(&pieces, &vocabs, &[("İrem Işık", 2.0)], 10, lang),
                ["İrem Işık", "Işık", "İrem"],
                "{lang}"
            );
            // "irem" and "istanbul" bias "İrem" / "İstanbul", not "Irem" / "Istanbul"
            let cg = ContextGraph::from_phrases(&pieces, &vocabs, &["irem", "istanbul"], 1.0, lang).unwrap();
            assert_eq!([cap_dotted, low_dotted, cap_dotless].map(|t| cg.step(0, t).1), [1.0, 1.0, 0.0], "{lang}");
        }
        // Non-dotted-i language still title-cases "istanbul" -> "Istanbul" (dotless I).
        let en = ContextGraph::from_phrases(&pieces, &vocabs, &["istanbul"], 1.0, "en").unwrap();
        assert_eq!([cap_dotted, low_dotted, cap_dotless].map(|t| en.step(0, t).1), [0.0, 1.0, 1.0]);
    }
}
