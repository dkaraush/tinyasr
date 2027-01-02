//! `Quant` products on Arm's matrix unit (SME2, Apple M4 / A18 class and later): the integer arithmetic of the `sdot`
//! kernel (`neon::panel4`, the one Apple CPUs use) - the same activation codes, exact int32 sums per group, the same
//! float steps - so the results are the same bits. Off unless the host turns it on (`set_matrix_unit`,
//! `tinyasr_set_matrix_unit`; std builds: TINYASR_SME=1 / 0 overrides), and then only on a CPU with FEAT_SME2 and a
//! 64-byte streaming vector.
//!
//! Weights stay the one copy in the `Lay::Dot4` panels (the `sdot` kernel reads the same bytes): 64 bytes hold 2 steps
//! of 4 k x 8 outputs, and ZIP.Q of two neighbouring panels gives, per step, 16 outputs x 4 k, the operand of SMOPA
//! (outputs in the order 0-3, 8-11, 4-7, 12-15: the sums are put back in order with TBL); int4 bytes are expanded in
//! registers (LSL #4, AND 0xf0). Activations are repacked per call: 16 rows x 4 k per vector.
//!
//! Safety of streaming mode:
//! - everything between SMSTART and SMSTOP is the one assembly function below: no compiler-written code runs there.
//! - signals are blocked around it. xnu (seen on macOS 27.3) delivers a signal to a thread in streaming mode with the
//!   mode still on, so a handler's first NEON instruction faults, and the return from it zeroes the Z registers above
//!   128 bits (silently wrong sums).
//! - one thread at a time: the unit is shared by a core cluster. A second caller takes the NEON path.
//! - PSTATE.SM and PSTATE.ZA must both be off on entry (a caller that holds live ZA state keeps it: NEON path).

#![allow(unsafe_code)]

use super::{Lay, Quant, pack_rows, pack_rows16};
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU8, Ordering};

/// Products of fewer multiply-adds stay on the NEON kernels: below this, blocking the signals, entering the mode and
/// repacking cost as much as the product.
const MIN_WORK: usize = 1 << 18;
/// Up to how many rows `matvec` multiplies (at most 4: its accumulators).
const FEW_ROWS: usize = 2;

static ENABLED: AtomicBool = AtomicBool::new(false);
static BUSY: AtomicBool = AtomicBool::new(false);

// The tests' own switch and counter, per thread (tests run side by side). `TEST_MIN`: the smallest product that goes
// to the unit, `usize::MAX`: none; it overrides `wanted` and `min_work`, and such a thread waits for a busy unit.
#[cfg(test)]
std::thread_local! {
    pub(super) static TEST_MIN: core::cell::Cell<Option<usize>> = const { core::cell::Cell::new(None) };
    static USED: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
}

/// `kernels::matrix_unit`.
pub(super) fn state(set: Option<bool>) -> i32 {
    if let Some(on) = set {
        set_enabled(on);
    }
    if !supported() || super::path() != super::Path::Dot { 0 } else { 1 + wanted() as i32 }
}

/// Products this thread has run on the matrix unit so far.
#[cfg(test)]
pub fn products() -> usize {
    USED.get()
}

pub fn set_enabled(on: bool) {
    ENABLED.store(on, Ordering::Relaxed);
}

/// Whether the CPU can run these kernels: FEAT_SME2 and a streaming vector of exactly 64 bytes (the layouts'), and 64-bit
/// pointers (`Job` as the assembly reads it; arm64_32 has 32-bit ones). Reads the vector length (RDSVL) only after the
/// sysctls allow it: nothing here can fault on a CPU or system without SME.
pub fn supported() -> bool {
    // 0 not known yet, 1 no, 2 yes
    static S: AtomicU8 = AtomicU8::new(0);
    match S.load(Ordering::Relaxed) {
        0 => {
            let yes = cfg!(target_pointer_width = "64")
                && sysctl(c"hw.optional.arm.FEAT_SME2") != 0
                && sysctl(c"hw.optional.arm.sme_max_svl_b") >= 64
                && streaming_vl() == 64;
            S.store(1 + yes as u8, Ordering::Relaxed);
            yes
        }
        v => v == 2,
    }
}

fn sysctl(name: &core::ffi::CStr) -> u64 {
    unsafe extern "C" {
        fn sysctlbyname(name: *const core::ffi::c_char, old: *mut core::ffi::c_void, oldlen: *mut usize, new: *const core::ffi::c_void, newlen: usize) -> i32;
    }
    let mut v: u64 = 0;
    let mut n = core::mem::size_of::<u64>();
    // SAFETY: v holds n bytes; sysctlbyname writes at most n (a 4-byte value fills the low half: little-endian).
    let r = unsafe { sysctlbyname(name.as_ptr(), &mut v as *mut u64 as *mut core::ffi::c_void, &mut n, core::ptr::null(), 0) };
    if r == 0 { v } else { 0 }
}

/// The streaming vector length in bytes (RDSVL, legal outside streaming mode).
fn streaming_vl() -> u64 {
    let v: u64;
    // SAFETY: the sysctls said SME2 is there and usable (`supported`).
    unsafe { core::arch::asm!(".arch_extension sme", "rdsvl {v}, #1", v = out(reg) v, options(nomem, nostack, preserves_flags)) };
    v
}

/// PSTATE.SM | PSTATE.ZA << 1 (SVCR).
fn svcr() -> u64 {
    let v: u64;
    // SAFETY: read only on a CPU with SME (`supported`).
    unsafe { core::arch::asm!("mrs {v}, S3_3_C4_C2_2", v = out(reg) v, options(nomem, nostack, preserves_flags)) };
    v
}

fn wanted() -> bool {
    #[cfg(test)]
    if TEST_MIN.get().is_some() {
        return true;
    }
    #[cfg(feature = "std")]
    {
        static E: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
        let forced = E.get_or_init(|| match std::env::var("TINYASR_SME").as_deref() {
            Ok("0") => Some(false),
            Ok("1") => Some(true),
            _ => None,
        });
        if let Some(v) = *forced {
            return v;
        }
    }
    ENABLED.load(Ordering::Relaxed)
}

fn min_work() -> usize {
    #[cfg(test)]
    if let Some(v) = TEST_MIN.get() {
        return v;
    }
    MIN_WORK
}

#[repr(C)]
struct Job {
    act: *const i8, // blocks of 16 rows: for every 4 k, 16 rows x those 4 codes
    sa: *const f32, // per block of 16 rows, per group: 16 row scales
    rows: usize,
    w: *const u8,       // the panels (Lay::Dot4)
    s: *const f32,      // their scales
    panels: usize,
    panel_bytes: usize,
    scale_bytes: usize, // per panel
    zero_w: *const u8,  // a panel of zeros, and its scales: stands in for the panels past the last
    zero_s: *const f32,
    order: *const u32, // `ORDER`
    bias: *const f32, // padded to a multiple of 32
    out: *mut f32,    // rows x n
    n: usize,
    k: usize,
    ng: usize,
    steps: usize, // weight vectors (per panel) in a group: g / 8, int4: g / 16
    int4: usize,
}

/// Where each output of a `matmul` tile's 16 columns is after ZIP.Q.
static ORDER: [u32; 16] = [0, 1, 2, 3, 8, 9, 10, 11, 4, 5, 6, 7, 12, 13, 14, 15];

type Sigset = u32;
const SIG_BLOCK: i32 = 1;
const SIG_SETMASK: i32 = 3;
unsafe extern "C" {
    fn pthread_sigmask(how: i32, set: *const Sigset, old: *mut Sigset) -> i32;
}

/// Gives the unit back, also when unwinding.
struct Unit;

impl Drop for Unit {
    fn drop(&mut self) {
        BUSY.store(false, Ordering::Release);
    }
}

/// out (m x n) = a (m or, wide, m / 2 rows of k) x W^T + bias, as `Quant::block4` over all rows and panels. False:
/// not done (off, not supported, too small, the unit busy): the caller takes its own kernels.
pub(super) fn gemm(q: &Quant, a: &[f32], m: usize, bias: &[f32], wide: bool, out: &mut [f32]) -> bool {
    let (n, k, g) = (q.n, q.k, q.group);
    let small = m * n * k < min_work();
    if m == 0 || q.lay != Lay::Dot4 || small || !wanted() || !supported() || svcr() != 0 {
        return false;
    }
    let claim = || BUSY.compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed).is_ok();
    #[cfg_attr(not(test), allow(unused_mut))]
    let mut claimed = claim();
    // a test's thread waits for the unit, so that its count of products is exact
    #[cfg(test)]
    while !claimed && TEST_MIN.get().is_some() {
        core::hint::spin_loop();
        claimed = claim();
    }
    if !claimed {
        return false;
    }
    let _unit = Unit;
    let ng = k / g;
    let (rows, sa) = if wide { pack_rows16(a, m / 2, k, g) } else { pack_rows(a, m, k, g) };
    // few rows: multi-vector SDOT (a weight vector per instruction); more: SMOPA (16 rows of a tile at once)
    let few = !q.int4 && m <= FEW_ROWS && g % 32 == 0;
    let act = if few { broadcast(&rows, m, k) } else { interleave(&rows, m, k) };
    crate::pool::give_i8(rows);
    let sab = if few {
        sa
    } else {
        let b = by_blocks(&sa, m, ng);
        crate::pool::give(sa);
        b
    };
    let np = n.div_ceil(8);
    let pb = q.panel_bytes();
    let zero_w = vec![0u8; pb];
    let zero_s = vec![0f32; ng * 8];
    let mut b = vec![0f32; n.div_ceil(32) * 32];
    b[..n].copy_from_slice(&bias[..n]);
    // what the assembly reads and writes
    assert!(out.len() >= m * n && q.w.len() >= np * pb && q.s.len() >= np * ng * 8 && k % g == 0 && g % 16 == 0);
    assert!(n > 0 && act.len() == if few { m * 8 * k } else { m.div_ceil(16) * 16 * k });
    assert!(sab.len() == if few { m * ng } else { m.div_ceil(16) * 16 * ng });
    let job = Job {
        act: act.as_ptr(),
        sa: sab.as_ptr(),
        rows: m,
        w: q.w.as_ptr(),
        s: q.s.as_ptr(),
        panels: np,
        panel_bytes: pb,
        scale_bytes: ng * 8 * 4,
        zero_w: zero_w.as_ptr(),
        zero_s: zero_s.as_ptr(),
        order: ORDER.as_ptr(),
        bias: b.as_ptr(),
        out: out.as_mut_ptr(),
        n,
        k,
        ng,
        steps: if few { g / 32 } else if q.int4 { g / 16 } else { g / 8 },
        int4: q.int4 as usize,
    };
    let all: Sigset = !0;
    let mut old: Sigset = 0;
    // SAFETY: plain signal mask calls on this thread.
    if unsafe { pthread_sigmask(SIG_BLOCK, &all, &mut old) } != 0 {
        return false;
    }
    // SAFETY: the CPU has SME2 with 64-byte vectors and neither SM nor ZA is on (above); the job's pointers cover
    // `rows` rows, `panels` panels and `rows` x n outputs (asserted above; rows past `rows` and columns past n are
    // neither read from out nor written).
    unsafe {
        if few {
            matvec(&job);
        } else {
            matmul(&job);
        }
        pthread_sigmask(SIG_SETMASK, &old, core::ptr::null_mut());
    }
    crate::pool::give_i8(act);
    crate::pool::give(sab);
    #[cfg(test)]
    USED.set(USED.get() + 1);
    true
}

/// Plain int8 rows (m x k) -> every 4 codes eight times over (half a vector), the operand of `matvec`: a half for each
/// of the two 4 k steps in a panel's vector.
fn broadcast(rows: &[i8], m: usize, k: usize) -> Vec<i8> {
    use core::arch::aarch64::*;
    let mut out = crate::pool::any_i8(m * 8 * k); // every value is written
    assert!(k.is_multiple_of(4) && rows.len() >= m * k);
    for (src, dst) in rows[..m * k].chunks_exact(4).zip(out.chunks_exact_mut(32)) {
        // SAFETY: 4 codes in, 32 bytes out.
        unsafe {
            let v = vreinterpretq_s8_s32(vld1q_dup_s32(src.as_ptr() as *const i32));
            vst1q_s8(dst.as_mut_ptr(), v);
            vst1q_s8(dst.as_mut_ptr().add(16), v);
        }
    }
    out
}

/// Scales per row and group (m x ng) -> per block of 16 rows and per group, the 16 rows' (`matmul`).
fn by_blocks(sa: &[f32], m: usize, ng: usize) -> Vec<f32> {
    let mut out = vec![0f32; m.div_ceil(16) * 16 * ng];
    for r in 0..m {
        for c in 0..ng {
            out[((r / 16) * ng + c) * 16 + r % 16] = sa[r * ng + c];
        }
    }
    out
}

/// Plain int8 rows (m x k) -> blocks of 16 rows, for every 4 k the 16 rows' 4 codes (rows past m: zeros).
fn interleave(rows: &[i8], m: usize, k: usize) -> Vec<i8> {
    use core::arch::aarch64::*;
    let blocks = m.div_ceil(16);
    let mut out = crate::pool::any_i8(blocks * 16 * k); // every value is written
    let zero = vec![0i8; k];
    assert!(k % 16 == 0 && rows.len() >= m * k);
    for b in 0..blocks {
        let dst = &mut out[b * 16 * k..(b + 1) * 16 * k];
        for four in 0..4 {
            let src: [&[i8]; 4] = core::array::from_fn(|i| {
                let r = b * 16 + four * 4 + i;
                if r < m { &rows[r * k..(r + 1) * k] } else { &zero[..] }
            });
            for x in (0..k).step_by(16) {
                // SAFETY: each row holds k codes, x + 16 <= k; dst holds 16 * k bytes and the last store ends at
                // (x / 4 + 3) * 64 + four * 16 + 16 <= 16 * k.
                unsafe {
                    let v: [uint32x4_t; 4] = core::array::from_fn(|i| vreinterpretq_u32_s8(vld1q_s8(src[i].as_ptr().add(x))));
                    let (t0, t1) = (vtrn1q_u32(v[0], v[1]), vtrn2q_u32(v[0], v[1]));
                    let (t2, t3) = (vtrn1q_u32(v[2], v[3]), vtrn2q_u32(v[2], v[3]));
                    let (w, y) = (vreinterpretq_u64_u32(t0), vreinterpretq_u64_u32(t2));
                    let (z, u) = (vreinterpretq_u64_u32(t1), vreinterpretq_u64_u32(t3));
                    let c = [vtrn1q_u64(w, y), vtrn1q_u64(z, u), vtrn2q_u64(w, y), vtrn2q_u64(z, u)];
                    for (s, c) in c.iter().enumerate() {
                        vst1q_s8(dst.as_mut_ptr().add((x / 4 + s) * 64 + four * 16), vreinterpretq_s8_u64(*c));
                    }
                }
            }
        }
    }
    out
}

/// Registers: x1/x2 activations of the two row blocks (16 rows each) of this pass, x3/x4 their row scales, x5 rows
/// left, x6 their first output row, x7 n, x8 first output column, x9 groups left, x10 group, x11 step, x16/x17
/// activation cursors, x19-x22 weight cursors of 4 panels (32 outputs), x23-x26 their scale cursors, x27 bit 0: a
/// second row block, bit 1: a second column block. ZA tiles za0..za3.s: row block x column block, 16 x 16 int32.
/// z8 `ORDER`, z16/z17 column scales, z18/z19 bias, p2/p3 the columns of each block that are within n.
#[unsafe(naked)]
unsafe extern "C" fn matmul(job: *const Job) {
    core::arch::naked_asm!(
        ".arch_extension sme2",
        "stp d8, d9, [sp, #-160]!",
        "stp d10, d11, [sp, #16]",
        "stp d12, d13, [sp, #32]",
        "stp d14, d15, [sp, #48]",
        "stp x19, x20, [sp, #64]",
        "stp x21, x22, [sp, #80]",
        "stp x23, x24, [sp, #96]",
        "stp x25, x26, [sp, #112]",
        "stp x27, x28, [sp, #128]",
        "str x30, [sp, #144]",
        "smstart",
        "ptrue p0.b",
        "ptrue p1.s, vl8",
        "ptrue pn8.b",
        "ldr x1, [x0, #{act}]",
        "ldr x3, [x0, #{sa}]",
        "ldr x5, [x0, #{rows}]",
        "ldr x6, [x0, #{out}]",
        "ldr x7, [x0, #{n}]",
        "ldr x13, [x0, #{order}]",
        "ld1w {{z8.s}}, p0/z, [x13]",
        // ---- 32 rows
        "12:",
        "ldr x13, [x0, #{k}]",
        "lsl x13, x13, #4",
        "add x2, x1, x13",
        "ldr x13, [x0, #{ng}]",
        "add x4, x3, x13, lsl #6",
        "mov x8, #0",
        // ---- 32 columns
        "20:",
        "mov x27, #0",
        "cmp x5, #16",
        "b.le 21f",
        "orr x27, x27, #1",
        "21:",
        "add x13, x8, #16",
        "cmp x13, x7",
        "b.ge 22f",
        "orr x27, x27, #2",
        "22:",
        "whilelt p2.s, x8, x7",
        "whilelt p3.s, x13, x7",
        // the 4 panels from output x8 on (panel x8 / 8), zeros past the last
        "lsr x13, x8, #3",
        "ldr x14, [x0, #{panels}]",
        "ldr x15, [x0, #{pb}]",
        "ldr x12, [x0, #{sbytes}]",
        "ldr x16, [x0, #{w}]",
        "ldr x17, [x0, #{s}]",
        "ldr x30, [x0, #{zw}]",
        "ldr x28, [x0, #{zs}]",
        "madd x16, x13, x15, x16",
        "madd x17, x13, x12, x17",
        ".macro PANEL wreg, sreg",
        "cmp x13, x14",
        "csel \\wreg, x16, x30, lo",
        "csel \\sreg, x17, x28, lo",
        "add x16, x16, x15",
        "add x17, x17, x12",
        "add x13, x13, #1",
        ".endm",
        "PANEL x19, x23",
        "PANEL x20, x24",
        "PANEL x21, x25",
        "PANEL x22, x26",
        ".purgem PANEL",
        // bias of these columns
        "ldr x13, [x0, #{bias}]",
        "add x13, x13, x8, lsl #2",
        "ld1w {{z18.s}}, p0/z, [x13]",
        "ld1w {{z19.s}}, p0/z, [x13, #1, mul vl]",
        "mov x16, x1",
        "mov x17, x2",
        "ldr x9, [x0, #{ng}]",
        "mov x10, #0",
        // ---- one group
        "30:",
        "zero {{za}}",
        "ldr x11, [x0, #{steps}]",
        "ldr x13, [x0, #{int4}]",
        "cbnz x13, 50f",
        // int8: 8 k per step
        ".macro MOPA x0, x1, y0, y1, y2, y3, za, zb",
        "smopa \\za\\().s, p0/m, p0/m, \\x0\\().b, \\y0\\().b",
        "smopa \\za\\().s, p0/m, p0/m, \\x1\\().b, \\y1\\().b",
        "tbz x27, #1, 39f",
        "smopa \\zb\\().s, p0/m, p0/m, \\x0\\().b, \\y2\\().b",
        "smopa \\zb\\().s, p0/m, p0/m, \\x1\\().b, \\y3\\().b",
        "39:",
        ".endm",
        "40:",
        "ld1b {{z20.b}}, p0/z, [x19]",
        "ld1b {{z21.b}}, p0/z, [x20]",
        "ld1b {{z22.b}}, p0/z, [x21]",
        "ld1b {{z23.b}}, p0/z, [x22]",
        "add x19, x19, #64",
        "add x20, x20, #64",
        "add x21, x21, #64",
        "add x22, x22, #64",
        // per 4 k step, the 16 outputs of two panels (order: `ORDER`)
        "zip {{z24.q-z25.q}}, z20.q, z21.q",
        "zip {{z26.q-z27.q}}, z22.q, z23.q",
        "ld1b {{z0.b-z1.b}}, pn8/z, [x16]",
        "add x16, x16, #128",
        "MOPA z0, z1, z24, z25, z26, z27, za0, za1",
        "tbz x27, #0, 41f",
        "ld1b {{z2.b-z3.b}}, pn8/z, [x17]",
        "MOPA z2, z3, z24, z25, z26, z27, za2, za3",
        "41:",
        "add x17, x17, #128",
        "subs x11, x11, #1",
        "b.ne 40b",
        "b 60f",
        // int4: 16 k per step, the bytes expanded to two int8 vectors (low nibbles: k, high: k + 8)
        "50:",
        "ld1b {{z20.b}}, p0/z, [x19]",
        "ld1b {{z21.b}}, p0/z, [x20]",
        "ld1b {{z22.b}}, p0/z, [x21]",
        "ld1b {{z23.b}}, p0/z, [x22]",
        "add x19, x19, #64",
        "add x20, x20, #64",
        "add x21, x21, #64",
        "add x22, x22, #64",
        "lsl z4.b, z20.b, #4",
        "lsl z5.b, z21.b, #4",
        "lsl z6.b, z22.b, #4",
        "lsl z7.b, z23.b, #4",
        "and z20.b, z20.b, #0xf0",
        "and z21.b, z21.b, #0xf0",
        "and z22.b, z22.b, #0xf0",
        "and z23.b, z23.b, #0xf0",
        "zip {{z24.q-z25.q}}, z4.q, z5.q", // k, k + 8
        "zip {{z26.q-z27.q}}, z6.q, z7.q",
        "zip {{z28.q-z29.q}}, z20.q, z21.q", // k + 4, k + 12
        "zip {{z30.q-z31.q}}, z22.q, z23.q",
        "ld1b {{z0.b-z1.b}}, pn8/z, [x16]",
        "ld1b {{z2.b-z3.b}}, pn8/z, [x16, #2, mul vl]",
        "add x16, x16, #256",
        "MOPA z0, z1, z24, z28, z26, z30, za0, za1",
        "MOPA z2, z3, z25, z29, z27, z31, za0, za1",
        "tbz x27, #0, 51f",
        "ld1b {{z0.b-z1.b}}, pn8/z, [x17]",
        "ld1b {{z2.b-z3.b}}, pn8/z, [x17, #2, mul vl]",
        "MOPA z0, z1, z24, z28, z26, z30, za2, za3",
        "MOPA z2, z3, z25, z29, z27, z31, za2, za3",
        "51:",
        "add x17, x17, #256",
        "subs x11, x11, #1",
        "b.ne 50b",
        ".purgem MOPA",
        // ---- the group's sums, scaled, into out: acc = fma(acc, sum, row scale x column scale), + bias at the end
        "60:",
        "ld1w {{z0.s}}, p1/z, [x23]",
        "ld1w {{z1.s}}, p1/z, [x24]",
        "splice z16.s, p1, {{z0.s, z1.s}}",
        "ld1w {{z0.s}}, p1/z, [x25]",
        "ld1w {{z1.s}}, p1/z, [x26]",
        "splice z17.s, p1, {{z0.s, z1.s}}",
        "add x23, x23, #32",
        "add x24, x24, #32",
        "add x25, x25, #32",
        "add x26, x26, #32",
        // tile, row scales, first row of the tile's block, column scales, bias, columns, byte offset of its columns
        ".macro ROW src, pg",
        "cmp x15, x30",
        "b.ge 79f",
        "ld1rw {{z0.s}}, p0/z, [x11]",
        "add x11, x11, #4",
        "fmul z0.s, z0.s, z20.s",
        "cbz x10, 71f",
        "ld1w {{z2.s}}, \\pg/z, [x13]",
        "b 72f",
        "71:",
        "mov z2.s, #0",
        "72:",
        "fmla z2.s, p0/m, \\src\\().s, z0.s",
        "cmp x9, #1",
        "b.ne 73f",
        "fadd z2.s, z2.s, z21.s",
        "73:",
        "st1w {{z2.s}}, \\pg, [x13]",
        "add x13, x13, x14",
        "add x15, x15, #1",
        ".endm",
        ".macro TILE za, sa, off, sw, bias, pg, col",
        "lsl x14, x7, #2",
        "add x13, x6, x8, lsl #2",
        "add x13, x13, #\\col",
        "mov x15, #\\off",
        "madd x13, x15, x14, x13",
        "add x11, \\sa, x10, lsl #6",
        "mov z20.d, \\sw\\().d",
        "mov z21.d, \\bias\\().d",
        "sub x30, x5, #\\off",
        "mov x15, #16",
        "cmp x30, x15",
        "csel x30, x30, x15, lt",
        "mov x15, #0",
        "78:",
        "mov w12, w15",
        "mova {{z4.s-z7.s}}, \\za\\()h.s[w12, 0:3]",
        "scvtf {{z4.s-z7.s}}, {{z4.s-z7.s}}",
        // the columns back in order
        "tbl z4.s, {{z4.s}}, z8.s",
        "tbl z5.s, {{z5.s}}, z8.s",
        "tbl z6.s, {{z6.s}}, z8.s",
        "tbl z7.s, {{z7.s}}, z8.s",
        "ROW z4, \\pg",
        "ROW z5, \\pg",
        "ROW z6, \\pg",
        "ROW z7, \\pg",
        "cmp x15, x30",
        "b.lt 78b",
        "79:",
        ".endm",
        "TILE za0, x3, 0, z16, z18, p2, 0",
        "tbz x27, #1, 61f",
        "TILE za1, x3, 0, z17, z19, p3, 64",
        "61:",
        "tbz x27, #0, 63f",
        "TILE za2, x4, 16, z16, z18, p2, 0",
        "tbz x27, #1, 63f",
        "TILE za3, x4, 16, z17, z19, p3, 64",
        "63:",
        ".purgem TILE",
        ".purgem ROW",
        "add x10, x10, #1",
        "subs x9, x9, #1",
        "b.ne 30b",
        "add x8, x8, #32",
        "cmp x8, x7",
        "b.lo 20b",
        // next 32 rows
        "subs x5, x5, #32",
        "b.le 90f",
        "ldr x13, [x0, #{k}]",
        "add x1, x1, x13, lsl #5",
        "ldr x13, [x0, #{ng}]",
        "add x3, x3, x13, lsl #7",
        "lsl x13, x7, #7",
        "add x6, x6, x13",
        "b 12b",
        "90:",
        "smstop",
        "ldp d10, d11, [sp, #16]",
        "ldp d12, d13, [sp, #32]",
        "ldp d14, d15, [sp, #48]",
        "ldp x19, x20, [sp, #64]",
        "ldp x21, x22, [sp, #80]",
        "ldp x23, x24, [sp, #96]",
        "ldp x25, x26, [sp, #112]",
        "ldp x27, x28, [sp, #128]",
        "ldr x30, [sp, #144]",
        "ldp d8, d9, [sp], #160",
        "ret",
        act = const core::mem::offset_of!(Job, act),
        sa = const core::mem::offset_of!(Job, sa),
        rows = const core::mem::offset_of!(Job, rows),
        w = const core::mem::offset_of!(Job, w),
        s = const core::mem::offset_of!(Job, s),
        panels = const core::mem::offset_of!(Job, panels),
        pb = const core::mem::offset_of!(Job, panel_bytes),
        sbytes = const core::mem::offset_of!(Job, scale_bytes),
        zw = const core::mem::offset_of!(Job, zero_w),
        zs = const core::mem::offset_of!(Job, zero_s),
        order = const core::mem::offset_of!(Job, order),
        bias = const core::mem::offset_of!(Job, bias),
        out = const core::mem::offset_of!(Job, out),
        n = const core::mem::offset_of!(Job, n),
        k = const core::mem::offset_of!(Job, k),
        ng = const core::mem::offset_of!(Job, ng),
        steps = const core::mem::offset_of!(Job, steps),
        int4 = const core::mem::offset_of!(Job, int4),
    )
}

/// `matmul` for few rows of int8 weights (up to `FEW_ROWS`). A panel's vector holds 8 outputs x 4 k (lanes 0-7), then
/// the same outputs' next 4 k (lanes 8-15); against a vector whose halves repeat the row's same codes (`broadcast`),
/// SDOT gives per output two partial sums, added at the group end. Two panels (16 outputs) a pass. ZA array vectors
/// w8 + 2r (first panel) and + 2r + 1 (second) of each quarter accumulate row r.
///
/// Registers: x1 the row codes at the group's start (rows 8k bytes apart), x2 that stride, x3 row scales,
/// x5 rows, x6 out, x7 n, x14 first output column, x9 groups left, x10 group, x11 step, x16 code cursor, x19/x20 weight
/// cursors, x23/x24 their scale cursors. z20 column scales, z21 bias, p2 the columns within n.
#[unsafe(naked)]
unsafe extern "C" fn matvec(job: *const Job) {
    core::arch::naked_asm!(
        ".arch_extension sme2",
        "stp d8, d9, [sp, #-96]!",
        "stp d10, d11, [sp, #16]",
        "stp d12, d13, [sp, #32]",
        "stp d14, d15, [sp, #48]",
        "stp x19, x20, [sp, #64]",
        "stp x23, x24, [sp, #80]",
        "smstart",
        "ptrue p0.b",
        "ptrue p1.s, vl8",
        "ptrue pn8.b",
        "ldr x3, [x0, #{sa}]",
        "ldr x5, [x0, #{rows}]",
        "ldr x6, [x0, #{out}]",
        "ldr x7, [x0, #{n}]",
        "ldr x2, [x0, #{k}]",
        "lsl x2, x2, #3",
        "mov w8, #0",
        "mov x14, #0",
        // ---- 16 outputs
        "22:",
        "whilelt p2.s, x14, x7",
        "lsr x13, x14, #3",
        "ldr x15, [x0, #{pb}]",
        "ldr x12, [x0, #{sbytes}]",
        "ldr x19, [x0, #{w}]",
        "ldr x23, [x0, #{s}]",
        "madd x19, x13, x15, x19",
        "madd x23, x13, x12, x23",
        "add x20, x19, x15",
        "add x24, x23, x12",
        "add x13, x13, #1",
        "ldr x15, [x0, #{panels}]",
        "cmp x13, x15",
        "b.lo 23f",
        "ldr x20, [x0, #{zw}]",
        "ldr x24, [x0, #{zs}]",
        "23:",
        "ldr x13, [x0, #{bias}]",
        "add x13, x13, x14, lsl #2",
        "ld1w {{z21.s}}, p0/z, [x13]",
        "ldr x1, [x0, #{act}]",
        "ldr x9, [x0, #{ng}]",
        "mov x10, #0",
        // ---- one group
        "24:",
        "zero {{za}}",
        "ldr x11, [x0, #{steps}]",
        "mov x16, x1",
        // 32 k per step
        ".macro DOT8 off0, off1",
        "ld1b {{z8.b-z11.b}}, pn8/z, [x13]",
        "sdot za.s[w8, \\off0, vgx4], {{z0.b-z3.b}}, {{z8.b-z11.b}}",
        "sdot za.s[w8, \\off1, vgx4], {{z4.b-z7.b}}, {{z8.b-z11.b}}",
        ".endm",
        "25:",
        "ld1b {{z0.b-z3.b}}, pn8/z, [x19]",
        "ld1b {{z4.b-z7.b}}, pn8/z, [x20]",
        "add x19, x19, #256",
        "add x20, x20, #256",
        "mov x13, x16",
        "DOT8 0, 1",
        "cmp x5, #1",
        "b.eq 26f",
        "add x13, x13, x2",
        "DOT8 2, 3",
        "cmp x5, #2",
        "b.eq 26f",
        "add x13, x13, x2",
        "DOT8 4, 5",
        "cmp x5, #3",
        "b.eq 26f",
        "add x13, x13, x2",
        "DOT8 6, 7",
        "26:",
        "add x16, x16, #256",
        "subs x11, x11, #1",
        "b.ne 25b",
        ".purgem DOT8",
        // ---- the group's sums, scaled, into out, as `matmul` does
        "32:",
        "ld1w {{z0.s}}, p1/z, [x23]",
        "ld1w {{z1.s}}, p1/z, [x24]",
        "splice z20.s, p1, {{z0.s, z1.s}}",
        "add x23, x23, #32",
        "add x24, x24, #32",
        "add x11, x3, x10, lsl #2",
        "ldr x15, [x0, #{ng}]",
        "lsl x15, x15, #2",
        "add x13, x6, x14, lsl #2",
        "mov x16, x5",
        ".macro ROW off0, off1",
        "mova {{z0.d-z3.d}}, za.d[w8, \\off0, vgx4]",
        "mova {{z4.d-z7.d}}, za.d[w8, \\off1, vgx4]",
        "add z0.s, z0.s, z1.s",
        "add z2.s, z2.s, z3.s",
        "add z4.s, z4.s, z5.s",
        "add z6.s, z6.s, z7.s",
        "add z0.s, z0.s, z2.s",
        "add z4.s, z4.s, z6.s",
        // lanes 0-7: the outputs' first 4 k of every 8, lanes 8-15: the other 4
        "mov z1.d, z0.d",
        "ext z1.b, z1.b, z0.b, #32",
        "add z0.s, z0.s, z1.s",
        "mov z1.d, z4.d",
        "ext z1.b, z1.b, z4.b, #32",
        "add z4.s, z4.s, z1.s",
        "splice z0.s, p1, z0.s, z4.s",
        "scvtf z1.s, p0/m, z0.s",
        "ld1rw {{z0.s}}, p0/z, [x11]",
        "add x11, x11, x15",
        "fmul z0.s, z0.s, z20.s",
        "cbz x10, 33f",
        "ld1w {{z2.s}}, p2/z, [x13]",
        "b 34f",
        "33:",
        "mov z2.s, #0",
        "34:",
        "fmla z2.s, p0/m, z1.s, z0.s",
        "cmp x9, #1",
        "b.ne 35f",
        "fadd z2.s, z2.s, z21.s",
        "35:",
        "st1w {{z2.s}}, p2, [x13]",
        "add x13, x13, x7, lsl #2",
        ".endm",
        "ROW 0, 1",
        "cmp x16, #1",
        "b.eq 36f",
        "ROW 2, 3",
        "cmp x16, #2",
        "b.eq 36f",
        "ROW 4, 5",
        "cmp x16, #3",
        "b.eq 36f",
        "ROW 6, 7",
        "36:",
        ".purgem ROW",
        // the next group: codes 8 bytes of broadcast per code further
        "ldr x13, [x0, #{steps}]",
        "lsl x13, x13, #8",
        "add x1, x1, x13",
        "add x10, x10, #1",
        "subs x9, x9, #1",
        "b.ne 24b",
        "add x14, x14, #16",
        "cmp x14, x7",
        "b.lo 22b",
        "smstop",
        "ldp d10, d11, [sp, #16]",
        "ldp d12, d13, [sp, #32]",
        "ldp d14, d15, [sp, #48]",
        "ldp x19, x20, [sp, #64]",
        "ldp x23, x24, [sp, #80]",
        "ldp d8, d9, [sp], #96",
        "ret",
        act = const core::mem::offset_of!(Job, act),
        sa = const core::mem::offset_of!(Job, sa),
        rows = const core::mem::offset_of!(Job, rows),
        w = const core::mem::offset_of!(Job, w),
        s = const core::mem::offset_of!(Job, s),
        panels = const core::mem::offset_of!(Job, panels),
        pb = const core::mem::offset_of!(Job, panel_bytes),
        sbytes = const core::mem::offset_of!(Job, scale_bytes),
        zw = const core::mem::offset_of!(Job, zero_w),
        zs = const core::mem::offset_of!(Job, zero_s),
        bias = const core::mem::offset_of!(Job, bias),
        out = const core::mem::offset_of!(Job, out),
        n = const core::mem::offset_of!(Job, n),
        k = const core::mem::offset_of!(Job, k),
        ng = const core::mem::offset_of!(Job, ng),
        steps = const core::mem::offset_of!(Job, steps),
    )
}
