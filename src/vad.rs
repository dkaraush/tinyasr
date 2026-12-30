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

    pub fn reset(&mut self) {
        self.h.fill(0.0);
        self.c.fill(0.0);
        self.ctx.fill(0.0);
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

    /// Speech probability of the next 512 samples (stack scratch buffers, NaN/Inf-safe, clamped to [-1, 1];
    /// `gemm` returns pooled `Vec<f32>` buffers).
    pub fn chunk(&self, st: &mut VadState, x: &[f32]) -> f32 {
        assert_eq!(x.len(), CHUNK);
        const N: usize = CTX + CHUNK;
        let mut a = [0.0f32; N + 64];
        a[..CTX].copy_from_slice(&st.ctx);
        for i in 0..CHUNK {
            let v = x[i];
            a[CTX + i] = if v.is_finite() { v.clamp(-1.0, 1.0) } else { 0.0 };
        }
        for i in 0..64 {
            a[N + i] = a[N - 2 - i];
        }
        st.ctx.copy_from_slice(&a[N - CTX..N]);
        // STFT magnitudes: 4 frames x 129 bins (time-major)
        let mut frames = [0.0f32; 4 * 256];
        for i in 0..4 {
            frames[i * 256..(i + 1) * 256].copy_from_slice(&a[i * 128..i * 128 + 256]);
        }
        let spec = gemm(&frames, 4, &self.basis, None);
        // Ping-pong fixed scratch buffers (max conv input = 4 * 129 * 3 = 1548 floats = 6 KiB)
        let mut buf_a = [0.0f32; 4 * 129];
        let mut buf_b = [0.0f32; 4 * 129];
        let mut col = [0.0f32; 4 * 129 * 3];
        for i in 0..4 {
            let r = &spec[i * 258..(i + 1) * 258];
            let dst = &mut buf_a[i * 129..(i + 1) * 129];
            for k in 0..129 {
                dst[k] = (r[k] * r[k] + r[129 + k] * r[129 + k]).sqrt();
            }
        }
        let (mut nf, mut ch) = (4usize, 129usize);
        let mut use_a = true;
        for c in &self.convs {
            let out_t = (nf - 1) / c.stride + 1;
            let (src, dst) = if use_a { (&buf_a[..nf * ch], &mut buf_b[..out_t * c.w.n]) } else { (&buf_b[..nf * ch], &mut buf_a[..out_t * c.w.n]) };
            let cbuf = &mut col[..out_t * ch * 3];
            cbuf.fill(0.0);
            for t in 0..out_t {
                let row = &mut cbuf[t * ch * 3..(t + 1) * ch * 3];
                for j in 0..3 {
                    let sidx = (t * c.stride + j) as isize - 1;
                    if sidx < 0 || sidx as usize >= nf {
                        continue;
                    }
                    let s = &src[sidx as usize * ch..(sidx as usize + 1) * ch];
                    for (ii, &v) in s.iter().enumerate() {
                        row[ii * 3 + j] = v;
                    }
                }
            }
            let h_out = gemm(cbuf, out_t, &c.w, Some(&c.b));
            for (d, &v) in dst.iter_mut().zip(h_out.iter()) {
                *d = v.max(0.0);
            }
            nf = out_t;
            ch = c.w.n;
            use_a = !use_a;
        }
        let h_final = if use_a { &buf_a[..H] } else { &buf_b[..H] };
        let gi = gemm(h_final, 1, &self.w_ih, Some(&self.b));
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
