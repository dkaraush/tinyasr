//! `Packed` products on Accelerate (`accelerate` feature, Apple targets): `cblas_sgemm`, which Apple runs on the CPU's
//! matrix unit (AMX from A13 / M1, SME on M4 / A18 class) where there is one, and on NEON elsewhere. A product is one
//! call, not split by `par` (a cluster's cores share the matrix unit), so results are the same for any thread count.
//! On an M4 Accelerate stays on the calling thread up to about half a billion multiply-adds (the products of a pass
//! with integer weights are far smaller) and adds threads of its own from about a billion. Sums run in another order
//! than the panel kernel's: results agree with it to float rounding, not bit for bit. A host that links the static
//! library adds Accelerate.framework itself.
#![allow(unsafe_code)]

#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    // cblas.h (the LP64 interface: 32-bit sizes, on every OS version): C = alpha op(A) op(B) + beta C
    fn cblas_sgemm(
        order: i32,
        trans_a: i32,
        trans_b: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        b: *const f32,
        ldb: i32,
        beta: f32,
        c: *mut f32,
        ldc: i32,
    );
}

const ROW_MAJOR: i32 = 101;
const NO_TRANS: i32 = 111;
const TRANS: i32 = 112;

/// A matrix dimension as cblas takes it (the model's and a piece's sizes are far below i32::MAX; more is a bug).
fn dim(v: usize) -> i32 {
    i32::try_from(v).expect("tinyasr: matrix dimension out of range")
}

/// out (m x n, written whole; m = a.len() / k) = a (m x k) * w^T (+ bias per column), w: n x k rows.
pub fn gemm_rows(a: &[f32], w: &[f32], n: usize, k: usize, bias: Option<&[f32]>, out: &mut [f32]) {
    let m = a.len() / k;
    if m == 0 || n == 0 {
        return;
    }
    assert!(w.len() / k >= n && out.len() / n >= m); // divided: the products could wrap on 32-bit targets
    let beta = match bias {
        Some(bias) => {
            out.chunks_exact_mut(n).take(m).for_each(|r| r.copy_from_slice(&bias[..n]));
            1.0
        }
        None => 0.0, // out is not read
    };
    // SAFETY: a holds m x k values, w n x k, out m x n (asserted); cblas reads and writes only those (lda = ldb = k,
    // ldc = n), and every dimension is at least 1.
    unsafe {
        cblas_sgemm(ROW_MAJOR, NO_TRANS, TRANS, dim(m), dim(n), dim(k), 1.0, a.as_ptr(), dim(k), w.as_ptr(), dim(k), beta, out.as_mut_ptr(), dim(n));
    }
}
