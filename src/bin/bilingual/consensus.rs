//! Conservative word edits from repeated recognition of the same recording.
use std::collections::BTreeMap;

// Interpolate at offsets in hundredths of an input sample. The integer
// phase keeps the result deterministic, including on long recordings.
fn resample(pcm: &[f32], step: usize) -> Vec<f32> {
    (0..pcm.len().saturating_sub(1) * 100)
        .step_by(step)
        .map(|at| {
            let i = at / 100;
            let part = (at % 100) as f32 * 0.01;
            pcm[i] + part * (pcm[i + 1] - pcm[i])
        })
        .collect()
}

fn key(word: &str) -> String {
    let core = word.trim_matches(|c: char| !c.is_alphanumeric());
    if core.is_empty() {
        return word.to_string();
    }
    core.replace('\u{200c}', "").to_lowercase()
}

type Edits = BTreeMap<(usize, usize), (usize, usize)>;

// Trace a minimal word edit script and group adjacent edits. An agreement
// must cover the same original range, including the anchors for insertions.
fn edits(a: &[String], b: &[String]) -> Edits {
    let cols = b.len() + 1;
    let mut dp = vec![0_u16; (a.len() + 1) * cols];
    for (j, v) in dp[..cols].iter_mut().enumerate() {
        *v = j as u16;
    }
    for i in 1..=a.len() {
        let start = i * cols;
        dp[start] = i as u16;
        for j in 1..cols {
            let k = start + j;
            dp[k] = (1 + dp[k - 1].min(dp[k - cols]))
                .min(dp[k - cols - 1] + u16::from(a[i - 1] != b[j - 1]));
        }
    }
    let mut changes = BTreeMap::new();
    let (mut i, mut j) = (a.len(), b.len());
    let (mut end_a, mut end_b) = (i, j);
    while i != 0 || j != 0 {
        let k = i * cols + j;
        if i > 0 && j > 0 && a[i - 1] == b[j - 1] {
            if i != end_a || j != end_b {
                changes.insert((i, end_a), (j, end_b));
            }
            i -= 1;
            j -= 1;
            (end_a, end_b) = (i, j);
        } else if i > 0 && j > 0 && dp[k] == dp[k - cols - 1] + 1 {
            i -= 1;
            j -= 1;
        } else if i > 0 && dp[k] == dp[k - cols] + 1 {
            i -= 1;
        } else {
            j -= 1;
        }
    }
    if end_a > 0 || end_b > 0 {
        changes.insert((0, end_a), (0, end_b));
    }
    changes
}

fn reconcile(original: &str, slow: &str, fast: &str) -> String {
    let tokens = [original, slow, fast].map(|s| s.split_whitespace().collect::<Vec<_>>());
    // Avoid quadratic memory on unexpected runs of speech without VAD breaks.
    if tokens
        .iter()
        .any(|words| words.is_empty() || words.len() > 512)
    {
        return original.to_owned();
    }
    let [base, left, right] = tokens
        .each_ref()
        .map(|t| t.iter().map(|w| key(w)).collect::<Vec<_>>());
    let right_edits = edits(&base, &right);
    let mut out = Vec::new();
    let mut start = 0;
    for ((i, j), (x, y)) in edits(&base, &left) {
        if let Some(&(u, v)) = right_edits.get(&(i, j)) {
            if left[x..y] == right[u..v] {
                out.extend_from_slice(&tokens[0][start..i]);
                out.extend_from_slice(&tokens[1][x..y]);
                start = j;
            }
        }
    }
    out.extend_from_slice(&tokens[0][start..]);
    out.join(" ")
}

pub(super) fn transcribe(
    pcm: &[f32],
    decode: impl Fn(&[f32]) -> Result<String, String>,
) -> Result<String, String> {
    let original = decode(pcm)?;
    if pcm.len() < 8000 || pcm.len() > 30 * 16000 || original.is_empty() {
        return Ok(original);
    }
    let slow = decode(&resample(pcm, 96))?;
    if slow == original {
        return Ok(original);
    }
    let fast = decode(&resample(pcm, 104))?;
    Ok(reconcile(&original, &slow, &fast))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn word_edits() {
        assert_eq!(
            reconcile("can I see", "can we see", "Can we see?"),
            "can we see"
        );
        assert_eq!(reconcile("یک سه", "یک دو سه", "یک دو سه"), "یک دو سه");
        assert_eq!(reconcile("a a b c", "a b", "a b"), "a b");
        assert_eq!(
            reconcile("این تسته", "این test است", "این test است"),
            "این test است"
        );
        assert_eq!(reconcile("حالا نه", "حالا آره", "حالا شاید"), "حالا نه");
        assert_eq!(reconcile("a b c", "a b", "a b d"), "a b c");
        assert_eq!(reconcile("original", "", ""), "original");
        assert_eq!(reconcile("hello!", "Hello", "hello"), "hello!");
    }

    #[test]
    fn bounds() {
        assert!(resample(&[], 96).is_empty());
        assert_eq!(resample(&[0., 1., 2.], 50), vec![0., 0.5, 1., 1.5]);
        let audio = vec![0.1; 16_000];
        assert!(resample(&audio, 96).len() > audio.len());
        assert!(resample(&audio, 104).len() < audio.len());
    }
}
