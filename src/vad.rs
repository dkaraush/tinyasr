//! Silero VAD v5 / v6 (16 kHz branch of silero_vad.onnx): speech probability per 512-sample chunk.
//!
//! STFT as a convolution (256-sample window, hop 128) -> magnitude -> 4 convolutions (k=3) with ReLU -> LSTM cell
//! (128) -> ReLU -> linear -> sigmoid. The model sees 64 samples of the previous chunk before each chunk.

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;

use crate::kernels::{Packed, gemm_into, sigmoid, tanh};

#[cfg(not(feature = "std"))]
use crate::compat::F32Ext;
use crate::onnx::Graph;

pub const CHUNK: usize = 512;
const CTX: usize = 64;
const H: usize = 128;
const STFT_FRAMES: usize = (CTX + CHUNK + 64 - 256) / 128 + 1; // 4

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

/// Reusable L1-resident scratch buffers for `Vad::chunk` (~24.5 KiB), eliminating per-chunk heap allocations.
#[derive(Clone)]
struct VadScratch {
    a: [f32; CTX + CHUNK + 64],
    frames: [f32; STFT_FRAMES * 256],
    spec: [f32; STFT_FRAMES * 258],
    col: [f32; STFT_FRAMES * 129 * 3],
    ping: [f32; STFT_FRAMES * 129],
    pong: [f32; STFT_FRAMES * 128],
    gi: [f32; 4 * H],
    gh: [f32; 4 * H],
}

impl VadScratch {
    fn new() -> Box<Self> {
        Box::new(Self {
            a: [0.0; CTX + CHUNK + 64],
            frames: [0.0; STFT_FRAMES * 256],
            spec: [0.0; STFT_FRAMES * 258],
            col: [0.0; STFT_FRAMES * 129 * 3],
            ping: [0.0; STFT_FRAMES * 129],
            pong: [0.0; STFT_FRAMES * 128],
            gi: [0.0; 4 * H],
            gh: [0.0; 4 * H],
        })
    }
}

/// The running state of one audio stream.
#[derive(Clone)]
pub struct VadState {
    h: [f32; H],
    c: [f32; H],
    ctx: [f32; CTX],
    scratch: Box<VadScratch>,
}

impl VadState {
    pub fn new() -> VadState {
        VadState { h: [0.0; H], c: [0.0; H], ctx: [0.0; CTX], scratch: VadScratch::new() }
    }
}

impl Default for VadState {
    fn default() -> VadState {
        VadState::new()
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
        let sc = &mut *st.scratch;
        // context + chunk, reflect-padded by 64 on the right
        let n = CTX + CHUNK;
        sc.a[..CTX].copy_from_slice(&st.ctx);
        sc.a[CTX..n].copy_from_slice(x);
        for i in 0..64 {
            sc.a[n + i] = sc.a[n - 2 - i];
        }
        st.ctx.copy_from_slice(&x[CHUNK - CTX..]);
        // STFT magnitudes: 4 frames x 129 bins (time-major)
        for (i, f) in sc.frames.chunks_exact_mut(256).enumerate() {
            f.copy_from_slice(&sc.a[i * 128..i * 128 + 256]);
        }
        gemm_into(&sc.frames, STFT_FRAMES, &self.basis, None, &mut sc.spec);
        for (fi, r) in sc.spec.chunks_exact(258).enumerate() {
            let dst = &mut sc.ping[fi * 129..(fi + 1) * 129];
            for k in 0..129 {
                dst[k] = (r[k] * r[k] + r[129 + k] * r[129 + k]).sqrt();
            }
        }
        let (mut frames, mut ch) = (STFT_FRAMES, 129);
        let mut in_ping = true;
        for c in &self.convs {
            let out_t = (frames - 1) / c.stride + 1;
            let col_len = out_t * ch * 3;
            let out_len = out_t * c.w.n;
            let col = &mut sc.col[..col_len];
            if in_ping {
                im2col_into(&sc.ping[..frames * ch], frames, ch, out_t, c.stride, col);
                let out = &mut sc.pong[..out_len];
                gemm_into(col, out_t, &c.w, Some(&c.b), out);
                out.iter_mut().for_each(|v| *v = v.max(0.0));
            } else {
                im2col_into(&sc.pong[..frames * ch], frames, ch, out_t, c.stride, col);
                let out = &mut sc.ping[..out_len];
                gemm_into(col, out_t, &c.w, Some(&c.b), out);
                out.iter_mut().for_each(|v| *v = v.max(0.0));
            }
            in_ping = !in_ping;
            (frames, ch) = (out_t, c.w.n);
        }
        // one frame of 128 left: LSTM cell (gates i, f, g, o)
        let h_in = if in_ping { &sc.ping[..H] } else { &sc.pong[..H] };
        gemm_into(h_in, 1, &self.w_ih, Some(&self.b), &mut sc.gi);
        gemm_into(&st.h, 1, &self.w_hh, None, &mut sc.gh);
        for j in 0..H {
            let g = |k: usize| sc.gi[k * H + j] + sc.gh[k * H + j];
            let (i, f, c, o) = (sigmoid(g(0)), sigmoid(g(1)), tanh(g(2)), sigmoid(g(3)));
            st.c[j] = f * st.c[j] + i * c;
            st.h[j] = o * tanh(st.c[j]);
        }
        let z: f32 = st.h.iter().zip(&self.out_w).map(|(h, w)| h.max(0.0) * w).sum::<f32>() + self.out_b;
        sigmoid(z)
    }
}

/// Writes rows of [channel][tap] for a k=3, pad=1 convolution over time-major input (frames x ch) into `col`.
fn im2col_into(x: &[f32], frames: usize, ch: usize, out_frames: usize, stride: usize, col: &mut [f32]) {
    debug_assert_eq!(col.len(), out_frames * ch * 3);
    for (t, row) in col.chunks_exact_mut(ch * 3).enumerate() {
        for j in 0..3 {
            let src = (t * stride + j) as isize - 1;
            if src < 0 || src as usize >= frames {
                for i in 0..ch {
                    row[i * 3 + j] = 0.0;
                }
                continue;
            }
            let s = &x[src as usize * ch..(src as usize + 1) * ch];
            for (i, v) in s.iter().enumerate() {
                row[i * 3 + j] = *v;
            }
        }
    }
}

/// Rows of [channel][tap] for a k=3, pad=1 convolution over time-major input (frames x ch).
pub fn im2col(x: &[f32], frames: usize, ch: usize, out_frames: usize, stride: usize) -> Vec<f32> {
    let mut col = vec![0.0; out_frames * ch * 3];
    im2col_into(x, frames, ch, out_frames, stride, &mut col);
    col
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::gemm;

    fn ref_chunk(vad: &Vad, h: &mut Vec<f32>, c: &mut Vec<f32>, ctx: &mut Vec<f32>, x: &[f32]) -> f32 {
        let n = CTX + CHUNK;
        let mut a = vec![0.0; n + 64];
        a[..CTX].copy_from_slice(ctx);
        a[CTX..n].copy_from_slice(x);
        for i in 0..64 {
            a[n + i] = a[n - 2 - i];
        }
        ctx.copy_from_slice(&x[CHUNK - CTX..]);
        let t = (a.len() - 256) / 128 + 1;
        let mut frames = vec![0.0; t * 256];
        for (i, f) in frames.chunks_exact_mut(256).enumerate() {
            f.copy_from_slice(&a[i * 128..i * 128 + 256]);
        }
        let spec = gemm(&frames, t, &vad.basis, None);
        let mut feat: Vec<f32> = spec
            .chunks_exact(258)
            .flat_map(|r| (0..129).map(move |k| (r[k] * r[k] + r[129 + k] * r[129 + k]).sqrt()))
            .collect();
        let (mut nf, mut ch) = (t, 129);
        for conv in &vad.convs {
            let out_t = (nf - 1) / conv.stride + 1;
            let col = im2col(&feat, nf, ch, out_t, conv.stride);
            feat = gemm(&col, out_t, &conv.w, Some(&conv.b));
            feat.iter_mut().for_each(|v| *v = v.max(0.0));
            (nf, ch) = (out_t, conv.w.n);
        }
        let gi = gemm(&feat[..H], 1, &vad.w_ih, Some(&vad.b));
        let gh = gemm(h, 1, &vad.w_hh, None);
        for j in 0..H {
            let g = |k: usize| gi[k * H + j] + gh[k * H + j];
            let (ig, fg, cg, og) = (sigmoid(g(0)), sigmoid(g(1)), tanh(g(2)), sigmoid(g(3)));
            c[j] = fg * c[j] + ig * cg;
            h[j] = og * tanh(c[j]);
        }
        let z: f32 = h.iter().zip(&vad.out_w).map(|(hv, w)| hv.max(0.0) * w).sum::<f32>() + vad.out_b;
        sigmoid(z)
    }

    #[test]
    fn scratch_chunk_matches_reference_bit_exact() {
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 33) as f32 / (1u64 << 31) as f32) * 0.2 - 0.1
        };
        let mut fill = |n: usize| (0..n).map(|_| next()).collect::<Vec<f32>>();

        let vad = Vad {
            basis: Packed::from_rows(&fill(258 * 256), 258, 256),
            convs: [(129, 128, 1), (128, 64, 2), (64, 64, 2), (64, 128, 1)]
                .into_iter()
                .map(|(cin, cout, stride)| Conv {
                    w: Packed::from_rows(&fill(cout * cin * 3), cout, cin * 3),
                    b: fill(cout),
                    stride,
                })
                .collect(),
            w_ih: Packed::from_rows(&fill(4 * H * H), 4 * H, H),
            w_hh: Packed::from_rows(&fill(4 * H * H), 4 * H, H),
            b: fill(4 * H),
            out_w: fill(H),
            out_b: fill(1)[0],
        };

        let mut st = VadState::new();
        let (mut rh, mut rc, mut rctx) = (vec![0.0; H], vec![0.0; H], vec![0.0; CTX]);
        for _ in 0..8 {
            let chunk = fill(CHUNK);
            let got = vad.chunk(&mut st, &chunk);
            let want = ref_chunk(&vad, &mut rh, &mut rc, &mut rctx, &chunk);
            assert_eq!(got.to_bits(), want.to_bits());
            assert_eq!(st.h.as_slice(), rh.as_slice());
            assert_eq!(st.c.as_slice(), rc.as_slice());
            assert_eq!(st.ctx.as_slice(), rctx.as_slice());
        }
    }
}
