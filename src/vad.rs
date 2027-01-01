//! Silero VAD v5 / v6 (16 kHz branch of silero_vad.onnx): speech probability per 512-sample chunk.
//!
//! STFT as a convolution (256-sample window, hop 128) -> magnitude -> 4 convolutions (k=3) with ReLU -> LSTM cell
//! (128) -> ReLU -> linear -> sigmoid. The model sees 64 samples of the previous chunk before each chunk.

use alloc::vec;
use alloc::vec::Vec;

use crate::kernels::{Packed, gemm, sigmoid, tanh};

#[cfg(not(feature = "std"))]
use crate::compat::F32Ext;
use crate::onnx::Graph;

pub const CHUNK: usize = 512;
const CTX: usize = 64;
const H: usize = 128;

struct Conv {
    w: Packed, // out x (in * 3), [in channel][tap]
    b: Vec<f32>,
    stride: usize,
}

pub struct Vad {
    basis: Packed, // 258 x 256: rows 0..129 real, 129..258 imaginary
    convs: Vec<Conv>,
    w_ih: Packed,
    w_hh: Packed,
    b: Vec<f32>, // b_ih + b_hh
    out_w: Vec<f32>,
    out_b: f32,
}

/// The running state of one audio stream.
#[derive(Clone)]
pub struct VadState {
    h: Vec<f32>,
    c: Vec<f32>,
    ctx: Vec<f32>,
}

impl VadState {
    pub fn new() -> VadState {
        VadState { h: vec![0.0; H], c: vec![0.0; H], ctx: vec![0.0; CTX] }
    }
}

impl Default for VadState {
    fn default() -> VadState {
        VadState::new()
    }
}

/// The speech flags of the live session and of file transcription, from Silero's probabilities: hysteresis per chunk
/// (speech from p > `vad_on` until p <= `vad_off`), and per 40 ms frame a hangover that keeps the frame's segment
/// flag on for `hangover` frames after the hysteresis turns off (breaths inside a turn do not cut it into pieces; 0:
/// none). It only looks back, so live and file recognition flag the same audio the same way. The hysteresis runs on
/// its own state: the hangover lengthens segments, it does not make speech easier to start again.
#[derive(Clone, Copy, Default)]
pub(crate) struct SpeechGate {
    on: bool,
    hang: usize,
}

/// One 40 ms frame's flags. `raw`: the thresholds' verdict, for timing (word start / end times). `held`: `raw` or
/// within the hangover after it, for segmenting (silence compression, pauses, sentence ends, end-of-turn checks).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Voiced {
    pub raw: bool,
    pub held: bool,
}

impl SpeechGate {
    /// One Silero chunk's speech probability.
    pub(crate) fn chunk(&mut self, p: f32, vad_on: f32, vad_off: f32) {
        self.on = p > vad_on || (self.on && p > vad_off);
    }

    /// The flags of the frame that ends now (after its chunks were given to [`Self::chunk`]).
    pub(crate) fn frame(&mut self, hangover: usize) -> Voiced {
        let held = if self.on {
            self.hang = hangover;
            true
        } else if self.hang > 0 {
            self.hang -= 1;
            true
        } else {
            false
        };
        Voiced { raw: self.on, held }
    }
}

impl Vad {
    #[cold]
    pub fn from_onnx(b: &[u8]) -> Result<Vad, &'static str> {
        let g = Graph::parse(b)?;
        // weights of the 16 kHz branch: v6 prefixes them with "16k/", v5 with "If_0_then_branch__Inline_0__"
        let pfx = if g.tensor("16k/stft.forward_basis_buffer").is_ok() {
            "16k/"
        } else {
            "If_0_then_branch__Inline_0__"
        };
        let w = |name: &str| -> Result<Vec<f32>, &'static str> {
            let mut key = alloc::string::String::from(pfx);
            key.push_str(name);
            Ok(g.tensor(&key).map_err(|_| "silero_vad.onnx: weights not found (Silero VAD v5 or v6 expected)")?.f32s())
        };
        // a weight of exactly n values
        let wn = |name: &str, n: usize| -> Result<Vec<f32>, &'static str> {
            let v = w(name)?;
            if v.len() == n { Ok(v) } else { Err("silero_vad.onnx: a weight has an unexpected size (Silero VAD v5 or v6 expected)") }
        };
        let basis = wn("stft.forward_basis_buffer", 258 * 256)?;
        let mut convs = Vec::new();
        for (i, (cin, cout, stride)) in [(129, 128, 1), (128, 64, 2), (64, 64, 2), (64, 128, 1)].into_iter().enumerate() {
            let wt = wn(&crate::compat::cat_idx("encoder.", i, ".reparam_conv.weight"), cout * cin * 3)?;
            convs.push(Conv { w: Packed::from_rows(&wt, cout, cin * 3), b: wn(&crate::compat::cat_idx("encoder.", i, ".reparam_conv.bias"), cout)?, stride });
        }
        let (bi, bh) = (wn("decoder.rnn.bias_ih", 4 * H)?, wn("decoder.rnn.bias_hh", 4 * H)?);
        Ok(Vad {
            basis: Packed::from_rows(&basis, 258, 256),
            convs,
            w_ih: Packed::from_rows(&wn("decoder.rnn.weight_ih", 4 * H * H)?, 4 * H, H),
            w_hh: Packed::from_rows(&wn("decoder.rnn.weight_hh", 4 * H * H)?, 4 * H, H),
            b: bi.iter().zip(&bh).map(|(a, b)| a + b).collect(),
            out_w: wn("decoder.decoder.2.weight", H)?,
            out_b: wn("decoder.decoder.2.bias", 1)?[0],
        })
    }

    /// Speech probability of the next 512 samples.
    pub fn chunk(&self, st: &mut VadState, x: &[f32]) -> f32 {
        assert_eq!(x.len(), CHUNK);
        // context + chunk, reflect-padded by 64 on the right
        let n = CTX + CHUNK;
        let mut a = vec![0.0; n + 64];
        a[..CTX].copy_from_slice(&st.ctx);
        a[CTX..n].copy_from_slice(x);
        for i in 0..64 {
            a[n + i] = a[n - 2 - i];
        }
        st.ctx.copy_from_slice(&x[CHUNK - CTX..]);
        // STFT magnitudes: 4 frames x 129 bins (time-major)
        let t = (a.len() - 256) / 128 + 1;
        let mut frames = vec![0.0; t * 256];
        for (i, f) in frames.chunks_exact_mut(256).enumerate() {
            f.copy_from_slice(&a[i * 128..i * 128 + 256]);
        }
        let spec = gemm(&frames, t, &self.basis, None);
        let mut h: Vec<f32> = spec.chunks_exact(258).flat_map(|r| (0..129).map(move |k| (r[k] * r[k] + r[129 + k] * r[129 + k]).sqrt())).collect();
        let (mut frames, mut ch) = (t, 129);
        for c in &self.convs {
            let out_t = (frames - 1) / c.stride + 1;
            let col = im2col(&h, frames, ch, out_t, c.stride);
            h = gemm(&col, out_t, &c.w, Some(&c.b));
            h.iter_mut().for_each(|v| *v = v.max(0.0));
            (frames, ch) = (out_t, c.w.n);
        }
        // one frame of 128 left: LSTM cell (gates i, f, g, o)
        let gi = gemm(&h[..H], 1, &self.w_ih, Some(&self.b));
        let gh = gemm(&st.h, 1, &self.w_hh, None);
        for j in 0..H {
            let g = |k: usize| gi[k * H + j] + gh[k * H + j];
            let (i, f, c, o) = (sigmoid(g(0)), sigmoid(g(1)), tanh(g(2)), sigmoid(g(3)));
            st.c[j] = f * st.c[j] + i * c;
            st.h[j] = o * tanh(st.c[j]);
        }
        let z: f32 = st.h.iter().zip(&self.out_w).map(|(h, w)| h.max(0.0) * w).sum::<f32>() + self.out_b;
        sigmoid(z)
    }
}

/// Rows of [channel][tap] for a k=3, pad=1 convolution over time-major input (frames x ch).
pub fn im2col(x: &[f32], frames: usize, ch: usize, out_frames: usize, stride: usize) -> Vec<f32> {
    let mut col = vec![0.0; out_frames * ch * 3];
    for (t, row) in col.chunks_exact_mut(ch * 3).enumerate() {
        for j in 0..3 {
            let src = (t * stride + j) as isize - 1;
            if src < 0 || src as usize >= frames {
                continue;
            }
            let s = &x[src as usize * ch..(src as usize + 1) * ch];
            for (i, v) in s.iter().enumerate() {
                row[i * 3 + j] = *v;
            }
        }
    }
    col
}

#[cfg(test)]
mod tests {
    use super::SpeechGate;
    use alloc::vec::Vec;

    /// (raw, held) flags of frames with one chunk each, probabilities `ps`, thresholds 0.5 / 0.35.
    fn both(ps: &[f32], hangover: usize) -> (Vec<bool>, Vec<bool>) {
        let mut g = SpeechGate::default();
        ps.iter()
            .map(|&p| {
                g.chunk(p, 0.5, 0.35);
                let v = g.frame(hangover);
                (v.raw, v.held)
            })
            .unzip()
    }

    fn flags(ps: &[f32], hangover: usize) -> Vec<bool> {
        both(ps, hangover).1
    }

    #[test]
    fn hysteresis_without_hangover_is_unchanged() {
        let ps = [0.1, 0.6, 0.4, 0.36, 0.3, 0.45, 0.6, 0.2];
        let mut on = false;
        let old: Vec<bool> = ps
            .iter()
            .map(|&p| {
                on = p > 0.5 || (on && p > 0.35);
                on
            })
            .collect();
        assert_eq!(both(&ps, 0), (old.clone(), old));
    }

    #[test]
    fn raw_flags_ignore_the_hangover() {
        let ps = [0.9, 0.1, 0.1, 0.9, 0.1, 0.1, 0.1];
        let (raw, held) = both(&ps, 2);
        assert_eq!(raw, both(&ps, 0).0);
        assert_eq!(raw, [true, false, false, true, false, false, false]);
        assert_eq!(held, [true, true, true, true, true, true, false]);
    }

    #[test]
    fn hangover_holds_speech_for_n_frames() {
        let ps = [0.9, 0.1, 0.1, 0.1, 0.1, 0.1];
        assert_eq!(flags(&ps, 2), [true, true, true, false, false, false]);
        // a short gap is bridged, and the count starts again after the speech that follows it
        let ps = [0.9, 0.1, 0.9, 0.1, 0.1, 0.1, 0.1];
        assert_eq!(flags(&ps, 2), [true, true, true, true, true, false, false]);
    }

    #[test]
    fn hangover_does_not_restart_speech_below_vad_on() {
        // 0.45 is above vad_off but below vad_on: speech held only by the hangover must not resume on it
        let ps = [0.9, 0.1, 0.45, 0.45, 0.45];
        assert_eq!(flags(&ps, 1), [true, true, false, false, false]);
    }
}
