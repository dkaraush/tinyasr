//! tinylid's C ABI for Android (JNI shim), iOS (static lib) and WebAssembly. Declared in include/tinylid.h;
//! the summary below uses void* for the model handle.
//!
//! ```c
//! void*  tinylid_load(const uint8_t* model, size_t len);          // NULL on error
//! void   tinylid_free(void* m);
//! uint32_t    tinylid_num_languages(const void* m);
//! const char* tinylid_language(const void* m, uint32_t i);       // NUL-terminated code, e.g. "uk"
//! int32_t tinylid_predict(const void* m, const float* audio, size_t n, uint32_t sample_rate,
//!                         int32_t exact, float* probs_out);     // probs_out[num_languages]; 0 = ok
//! void   tinylid_set_threads(void* m, uint32_t threads);      // before sharing m; std builds only
//! void   tinylid_set_parallel_for(void* m, parallel_for, void* user, uint32_t threads); // the host's pool instead
//! int32_t tinylid_predict_parallel(...);                   // tinylid_predict on those threads
//! int32_t tinylid_detect(const void* m, const float* audio, size_t n, const char* candidates,
//!                        char* lang_out, size_t lang_len, float* p_out); // the one language for tinyasr; 1 = found
//! int32_t tinylid_restrict(const void* m, const float* probs, const char* langs, float* out);
//!                         // probs limited to a comma-separated list of codes ("ru,en"); 0 = ok
//! int32_t tinylid_set_vad(void* m, const uint8_t* silero, size_t len); // before sharing m; 0 = ok
//! int64_t tinylid_speech(const void* m, const float* audio, size_t n, float* out); // speech samples into out[n]
//! int32_t tinylid_log_mel(const void* m, const float* audio, size_t n, uint32_t sample_rate,
//!                         float* out);                     // out[80 * 3000], Whisper/Ear input
//! uint8_t* tinylid_alloc(size_t len); void tinylid_dealloc(uint8_t* p, size_t len);  // wasm only
//! ```

#![allow(unsafe_code)]

use alloc::boxed::Box;
use alloc::vec::Vec;

use crate::lid::{Mode, Model};

pub struct Handle {
    model: Model,
    names: Vec<Vec<u8>>, // NUL-terminated language codes
}

fn valid_slice_ptr<T>(p: *const T, n: usize) -> bool {
    if p.is_null() || !p.is_aligned() {
        return false;
    }
    let Some(bytes) = n.checked_mul(core::mem::size_of::<T>()) else {
        return false;
    };
    bytes <= isize::MAX as usize && p.addr().checked_add(bytes).is_some()
}

unsafe fn as_ref_checked<'a, T>(p: *const T) -> Option<&'a T> {
    if p.is_null() || !p.is_aligned() { None } else { unsafe { p.as_ref() } }
}

unsafe fn as_mut_checked<'a, T>(p: *mut T) -> Option<&'a mut T> {
    if p.is_null() || !p.is_aligned() { None } else { unsafe { p.as_mut() } }
}

unsafe fn slice_from_raw<'a, T>(p: *const T, n: usize) -> Option<&'a [T]> {
    if !valid_slice_ptr(p, n) {
        return None;
    }
    if n == 0 {
        return Some(&[]);
    }
    Some(unsafe { core::slice::from_raw_parts(p, n) })
}

fn ranges_overlap<T>(a: *const T, an: usize, b: *const T, bn: usize) -> bool {
    if an == 0 || bn == 0 {
        return false;
    }
    let (Some(ab), Some(bb)) = (an.checked_mul(core::mem::size_of::<T>()), bn.checked_mul(core::mem::size_of::<T>())) else {
        return true;
    };
    let (a0, b0) = (a.addr(), b.addr());
    let (Some(a1), Some(b1)) = (a0.checked_add(ab), b0.checked_add(bb)) else {
        return true;
    };
    a0 < b1 && b0 < a1
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinylid_load(data: *const u8, len: usize) -> *mut Handle {
    let Some(bytes) = (unsafe { slice_from_raw(data, len) }) else {
        return core::ptr::null_mut();
    };
    match Model::from_bytes(bytes) {
        Ok(model) => {
            let names = model.languages().iter().map(|l| l.bytes().chain([0]).collect()).collect();
            Box::into_raw(Box::new(Handle { model, names }))
        }
        Err(_) => core::ptr::null_mut(),
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinylid_free(h: *mut Handle) {
    if !h.is_null() && h.is_aligned() {
        drop(unsafe { Box::from_raw(h) });
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinylid_num_languages(h: *const Handle) -> u32 {
    unsafe { as_ref_checked(h) }.map_or(0, |h| h.names.len() as u32)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinylid_language(h: *const Handle, i: u32) -> *const u8 {
    unsafe { as_ref_checked(h) }.and_then(|h| h.names.get(i as usize)).map_or(core::ptr::null(), |n| n.as_ptr())
}

/// Lets `tinylid_predict_parallel` use up to `threads` threads (see `Model::set_threads`). Call it before the model is
/// used from more than one thread. No effect without `std`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinylid_set_threads(h: *mut Handle, threads: u32) {
    let Some(h) = (unsafe { as_mut_checked(h) }) else { return };
    #[cfg(feature = "std")]
    h.model.set_threads(threads as usize);
    #[cfg(not(feature = "std"))]
    let _ = (h, threads);
}

/// `tinylid_predict_parallel`'s bigger steps through the host's parallel-for (`threads`: how many it runs at once), as
/// `tinyasr_set_parallel_for` (the same function types: one pool can serve both); NULL: one thread. Call it before
/// the model is used from more than one thread.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinylid_set_parallel_for(h: *mut Handle, f: Option<crate::ffi::ParallelFor>, user: *mut core::ffi::c_void, threads: u32) {
    let Some(h) = (unsafe { as_mut_checked(h) }) else { return };
    #[cfg(feature = "std")]
    {
        let Some(f) = f else {
            h.model.set_threads(1);
            return;
        };
        let user = User(user);
        h.model.set_parallel_for(threads as usize, move |n, task: &(dyn Fn(usize) + Sync)| {
            unsafe extern "C" fn tramp(ctx: *mut core::ffi::c_void, i: usize) {
                // SAFETY: ctx is the `&task` below, alive until the host's parallel-for returns.
                let task = unsafe { &*(ctx as *const &(dyn Fn(usize) + Sync)) };
                task(i);
            }
            let ctx = &task as *const &(dyn Fn(usize) + Sync) as *mut core::ffi::c_void;
            // SAFETY: the host's function, with its pointer; it returns only when every task has run.
            unsafe { f(user.get(), n, tramp, ctx) };
        });
    }
    #[cfg(not(feature = "std"))]
    let _ = (h, f, user, threads);
}

/// The host's `user` pointer, handed back to its parallel-for from whichever thread runs a step.
#[cfg(feature = "std")]
struct User(*mut core::ffi::c_void);
// SAFETY: the host promises its parallel-for may be called from any thread (tinylid.h).
#[cfg(feature = "std")]
unsafe impl Send for User {}
#[cfg(feature = "std")]
unsafe impl Sync for User {}

#[cfg(feature = "std")]
impl User {
    /// (a method: closures capture the whole wrapper, not its field)
    fn get(&self) -> *mut core::ffi::c_void {
        self.0
    }
}

/// Silero VAD (silero_vad.onnx) for `tinylid_speech` (see `Model::set_vad`). Call it before the model is used from
/// more than one thread. 0, or -1 when the data isn't a Silero VAD v5 / v6 (or a NULL pointer).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinylid_set_vad(h: *mut Handle, data: *const u8, len: usize) -> i32 {
    let Some(h) = (unsafe { as_mut_checked(h) }) else { return -1 };
    let Some(bytes) = (unsafe { slice_from_raw(data, len) }) else {
        return -1;
    };
    match h.model.set_vad(bytes) {
        Ok(()) => 0,
        Err(_) => -1,
    }
}

/// Only the speech in mono 16 kHz audio (see `Model::speech`), end to end in `out` (`n` floats at most, non-overlapping):
/// how many samples, or -1 without `tinylid_set_vad` (or with a NULL / misaligned / overlapping pointer).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinylid_speech(h: *const Handle, audio: *const f32, n: usize, out: *mut f32) -> i64 {
    let Some(h) = (unsafe { as_ref_checked(h) }) else { return -1 };
    let Some(audio_s) = (unsafe { slice_from_raw(audio, n) }) else {
        return -1;
    };
    if !valid_slice_ptr(out as *const f32, n) || ranges_overlap(audio, n, out as *const f32, n) {
        return -1;
    }
    let Some(ranges) = h.model.speech_ranges(audio_s) else { return -1 };
    let mut at = 0;
    for (s, e) in ranges {
        let len = e - s;
        // SAFETY: `valid_slice_ptr(out, n)` and `!ranges_overlap(audio, n, out, n)` verified above; `at + len <= n`.
        unsafe { core::ptr::copy_nonoverlapping(audio_s.as_ptr().add(s), out.add(at), len) };
        at += len;
    }
    at as i64
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinylid_predict(
    h: *const Handle,
    audio: *const f32,
    n: usize,
    sample_rate: u32,
    exact: i32,
    probs_out: *mut f32,
) -> i32 {
    unsafe { predict(h, audio, n, sample_rate, exact, probs_out, false) }
}

/// `tinylid_predict` on the threads `tinylid_set_threads` allows; the same result.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinylid_predict_parallel(
    h: *const Handle,
    audio: *const f32,
    n: usize,
    sample_rate: u32,
    exact: i32,
    probs_out: *mut f32,
) -> i32 {
    unsafe { predict(h, audio, n, sample_rate, exact, probs_out, true) }
}

unsafe fn predict(h: *const Handle, audio: *const f32, n: usize, sample_rate: u32, exact: i32, probs_out: *mut f32, parallel: bool) -> i32 {
    let Some(h) = (unsafe { as_ref_checked(h) }) else { return -1 };
    let Some(audio) = (unsafe { slice_from_raw(audio, n) }) else {
        return -1;
    };
    if !valid_slice_ptr(probs_out as *const f32, h.names.len())
        || !(sample_rate == crate::lid::SAMPLE_RATE || crate::lid::RATES.contains(&sample_rate))
    {
        return -1;
    }
    let mode = if exact != 0 { Mode::Exact } else { Mode::Fast };
    let probs = if parallel {
        h.model.predict_resampled_parallel(audio, sample_rate, mode)
    } else {
        h.model.predict_resampled(audio, sample_rate, mode)
    };
    if probs.len() != h.names.len() {
        return -1;
    }
    unsafe { core::ptr::copy_nonoverlapping(probs.as_ptr(), probs_out, probs.len()) };
    0
}

/// `probs` (num_languages values from tinylid_predict) limited to the comma-separated codes in `langs`, as
/// `Model::restrict`: a language outside the list gives its probability to its most likely listed close language
/// (else to `other`). `out` holds num_languages values; `out` may equal `probs`. NULL or empty `langs`: a copy.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinylid_restrict(h: *const Handle, probs: *const f32, langs: *const core::ffi::c_char, out: *mut f32) -> i32 {
    let Some(h) = (unsafe { as_ref_checked(h) }) else { return -1 };
    let n = h.names.len();
    let Some(p_slice) = (unsafe { slice_from_raw(probs, n) }) else {
        return -1;
    };
    if !valid_slice_ptr(out as *const f32, n) {
        return -1;
    }
    let p = p_slice.to_vec();
    let list = if langs.is_null() { "" } else { unsafe { core::ffi::CStr::from_ptr(langs) }.to_str().unwrap_or("") };
    let allowed: Vec<&str> = list.split(',').map(str::trim).filter(|c| !c.is_empty()).collect();
    let r = h.model.restrict(&p, &allowed);
    unsafe { core::ptr::copy_nonoverlapping(r.as_ptr(), out, n) };
    0
}

/// The one language of the comma-separated `candidates` spoken in mono 16 kHz audio (see `Model::detect`), for
/// `tinyasr_session_new` / `tinyasr_file_new`: its code, NUL-terminated, in `lang_out` (`lang_len` bytes), its
/// probability in `p_out` (may be NULL). NULL or empty `candidates`: every language of the model. 1: found; 0: no
/// speech, or no candidate the model knows; -1: a NULL pointer, `candidates` not UTF-8, or `lang_out` too small.
/// `lang_out` is an empty string unless 1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinylid_detect(
    h: *const Handle,
    audio: *const f32,
    n: usize,
    candidates: *const core::ffi::c_char,
    lang_out: *mut core::ffi::c_char,
    lang_len: usize,
    p_out: *mut f32,
) -> i32 {
    if lang_len == 0 || !valid_slice_ptr(lang_out as *const u8, lang_len) {
        return -1;
    }
    unsafe { lang_out.write(0) };
    if !p_out.is_null() && !p_out.is_aligned() {
        return -1;
    }
    let Some(h) = (unsafe { as_ref_checked(h) }) else { return -1 };
    let Some(audio) = (unsafe { slice_from_raw(audio, n) }) else {
        return -1;
    };
    let list = if candidates.is_null() { Ok("") } else { unsafe { core::ffi::CStr::from_ptr(candidates) }.to_str() };
    let Ok(list) = list else { return -1 };
    let list: Vec<&str> = list.split(',').map(str::trim).filter(|c| !c.is_empty()).collect();
    let Some((lang, p)) = h.model.detect(audio, &list) else { return 0 };
    if lang.len() >= lang_len {
        return -1;
    }
    unsafe {
        core::ptr::copy_nonoverlapping(lang.as_ptr(), lang_out as *mut u8, lang.len());
        lang_out.add(lang.len()).write(0);
        if !p_out.is_null() {
            p_out.write(p);
        }
    }
    1
}

/// Fixed C log-mel buffer dimensions: 80 mels x 3000 frames (tinylid.h).
const LOG_MEL_MELS: usize = 80;
const LOG_MEL_FLOATS: usize = LOG_MEL_MELS * 3000;

/// Whisper log-mel (80 x 3000, channel-major) of the first 30 s, for running Ear-style models.
/// Returns -1 when the model's mel count is not 80: the C buffer is fixed at 80 * 3000 floats
/// (tinylid.h), while the loader accepts models with 1..=1024 mels.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinylid_log_mel(h: *const Handle, audio: *const f32, n: usize, sample_rate: u32, out: *mut f32) -> i32 {
    let Some(h) = (unsafe { as_ref_checked(h) }) else { return -1 };
    let Some(audio) = (unsafe { slice_from_raw(audio, n) }) else {
        return -1;
    };
    if !valid_slice_ptr(out as *const f32, LOG_MEL_FLOATS)
        || h.model.n_mels() != LOG_MEL_MELS
        || !(sample_rate == crate::lid::SAMPLE_RATE || crate::lid::RATES.contains(&sample_rate))
    {
        return -1;
    }
    let audio = crate::lid::resample(crate::lid::first_30s(audio, sample_rate), sample_rate, crate::lid::SAMPLE_RATE);
    let mel = h.model.log_mel_30s(&audio);
    if mel.len() != LOG_MEL_FLOATS {
        return -1;
    }
    unsafe { core::ptr::copy_nonoverlapping(mel.as_ptr(), out, mel.len()) };
    0
}

/// 16-byte aligned, so a JS host can place f32 audio in wasm memory. NULL if `len` is too large.
/// Native hosts use their own allocator, so these two exist only in wasm builds.
#[cfg(target_arch = "wasm32")]
#[unsafe(no_mangle)]
pub extern "C" fn tinylid_alloc(len: usize) -> *mut u8 {
    match layout(len) {
        Some(l) => unsafe { alloc::alloc::alloc(l) },
        None => core::ptr::null_mut(),
    }
}

#[cfg(target_arch = "wasm32")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinylid_dealloc(p: *mut u8, len: usize) {
    if let (false, true, Some(l)) = (p.is_null(), p.addr() % 16 == 0, layout(len)) {
        unsafe { alloc::alloc::dealloc(p, l) };
    }
}

#[cfg(target_arch = "wasm32")]
fn layout(len: usize) -> Option<core::alloc::Layout> {
    core::alloc::Layout::from_size_align(len.max(1), 16).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    use alloc::vec::Vec;

    fn minimal_tlid(n_mels: usize) -> Vec<u8> {
        let (d, heads, n_langs, n_bins) = (4usize, 1usize, 1usize, 201usize);
        let push_f32_mat = |buf: &mut Vec<u8>, rows: usize, cols: usize| {
            buf.push(0);
            buf.extend_from_slice(&(rows as u32).to_le_bytes());
            buf.extend_from_slice(&(cols as u32).to_le_bytes());
            buf.resize(buf.len() + rows * cols * 4, 0);
        };
        let mut b = b"TLID".to_vec();
        for v in [1u32, n_mels as u32, d as u32, heads as u32, 0u32, n_langs as u32] {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b.push(2);
        b.extend_from_slice(b"en");
        b.resize(b.len() + n_mels * n_bins * 4, 0);
        push_f32_mat(&mut b, d, n_mels * 3);
        push_f32_mat(&mut b, d, 1);
        push_f32_mat(&mut b, d, d * 3);
        push_f32_mat(&mut b, d, 1);
        push_f32_mat(&mut b, d, 1);
        push_f32_mat(&mut b, d, 1);
        push_f32_mat(&mut b, 1, d);
        push_f32_mat(&mut b, 1, 1);
        push_f32_mat(&mut b, d, 1);
        push_f32_mat(&mut b, d, 1);
        push_f32_mat(&mut b, n_langs, d);
        push_f32_mat(&mut b, n_langs, 1);
        b
    }

    #[test]
    fn log_mel_rejects_non_80_mel_models() {
        let audio = [0.0f32; 320];
        let mut out = vec![-9.0f32; LOG_MEL_FLOATS];
        for n_mels in [40usize, 128usize] {
            let raw = minimal_tlid(n_mels);
            let h = unsafe { tinylid_load(raw.as_ptr(), raw.len()) };
            assert!(!h.is_null());
            let rc = unsafe { tinylid_log_mel(h, audio.as_ptr(), audio.len(), 16_000, out.as_mut_ptr()) };
            unsafe { tinylid_free(h) };
            assert_eq!(rc, -1, "{n_mels}-mel model must be refused");
            assert_eq!(out[0], -9.0, "buffer must remain untouched on rejection");
        }
        let raw80 = minimal_tlid(80);
        let h80 = unsafe { tinylid_load(raw80.as_ptr(), raw80.len()) };
        assert!(!h80.is_null());
        let rc = unsafe { tinylid_log_mel(h80, audio.as_ptr(), audio.len(), 16_000, out.as_mut_ptr()) };
        unsafe { tinylid_free(h80) };
        assert_eq!(rc, 0, "80-mel model must succeed");
    }

    #[test]
    fn speech_rejects_overlapping_buffers() {
        let raw = minimal_tlid(80);
        let h = unsafe { tinylid_load(raw.as_ptr(), raw.len()) };
        assert!(!h.is_null());
        let mut buf = [0.0f32; 16];
        assert!(ranges_overlap(buf.as_ptr(), 8, unsafe { buf.as_ptr().add(4) }, 8));
        assert!(!ranges_overlap(buf.as_ptr(), 8, unsafe { buf.as_ptr().add(8) }, 8));
        let rc = unsafe { tinylid_speech(h, buf.as_ptr(), 8, buf.as_mut_ptr()) };
        unsafe { tinylid_free(h) };
        assert_eq!(rc, -1);
    }
}
