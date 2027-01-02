//! tinylid's C ABI for Android (JNI shim), iOS (static lib), Linux/macOS shared libraries, and WebAssembly.
//! Declared in include/tinylid.h; the summary below uses void* for the model handle.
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

use crate::ffi::{bytes_checked, f32_slice, f32_slice_mut, ffi_guard, set_last_error, validate_f32_out};
use crate::lid::{Mode, Model};

pub struct Handle {
    model: Model,
    names: Vec<Vec<u8>>, // NUL-terminated language codes
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinylid_load(data: *const u8, len: usize) -> *mut Handle {
    ffi_guard(core::ptr::null_mut(), || {
        let bytes = match unsafe { bytes_checked(data, len) } {
            Ok(Some(b)) => b,
            Ok(None) => {
                set_last_error("null tinylid model buffer");
                return core::ptr::null_mut();
            }
            Err(e) => {
                set_last_error(e);
                return core::ptr::null_mut();
            }
        };
        match Model::from_bytes(bytes) {
            Ok(model) => {
                let names = model.languages().iter().map(|l| l.bytes().chain([0]).collect()).collect();
                Box::into_raw(Box::new(Handle { model, names }))
            }
            Err(e) => {
                set_last_error(e);
                core::ptr::null_mut()
            }
        }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinylid_free(h: *mut Handle) {
    ffi_guard((), || {
        if !h.is_null() {
            drop(unsafe { Box::from_raw(h) });
        }
    });
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinylid_num_languages(h: *const Handle) -> u32 {
    ffi_guard(0, || unsafe { h.as_ref() }.map_or(0, |h| h.names.len() as u32))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinylid_language(h: *const Handle, i: u32) -> *const u8 {
    ffi_guard(core::ptr::null(), || {
        unsafe { h.as_ref() }.and_then(|h| h.names.get(i as usize)).map_or(core::ptr::null(), |n| n.as_ptr())
    })
}

/// Lets `tinylid_predict_parallel` use up to `threads` threads (see `Model::set_threads`). Call it before the model is
/// used from more than one thread. No effect without `std`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinylid_set_threads(h: *mut Handle, threads: u32) {
    ffi_guard((), || {
        let Some(h) = (unsafe { h.as_mut() }) else { return };
        #[cfg(feature = "std")]
        h.model.set_threads(threads as usize);
        #[cfg(not(feature = "std"))]
        let _ = (h, threads);
    });
}

/// `tinylid_predict_parallel`'s bigger steps through the host's parallel-for (`threads`: how many it runs at once), as
/// `tinyasr_set_parallel_for` (the same function types: one pool can serve both); NULL: one thread. Call it before
/// the model is used from more than one thread.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinylid_set_parallel_for(h: *mut Handle, f: Option<crate::ffi::ParallelFor>, user: *mut core::ffi::c_void, threads: u32) {
    ffi_guard((), || {
        let Some(h) = (unsafe { h.as_mut() }) else { return };
        #[cfg(feature = "std")]
        {
            let Some(f) = f else {
                h.model.set_threads(1);
                return;
            };
            h.model.set_parallel_for(threads as usize, crate::ffi::make_host_parallel_for(f, user));
        }
        #[cfg(not(feature = "std"))]
        let _ = (h, f, user, threads);
    });
}

/// Silero VAD (silero_vad.onnx) for `tinylid_speech` (see `Model::set_vad`). Call it before the model is used from
/// more than one thread. 0, or -1 when the data isn't a Silero VAD v5 / v6 (or a NULL pointer).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinylid_set_vad(h: *mut Handle, data: *const u8, len: usize) -> i32 {
    ffi_guard(-1, || {
        let Some(h) = (unsafe { h.as_mut() }) else {
            set_last_error("null tinylid handle");
            return -1;
        };
        let bytes = match unsafe { bytes_checked(data, len) } {
            Ok(Some(b)) => b,
            Ok(None) => {
                set_last_error("null VAD buffer");
                return -1;
            }
            Err(e) => {
                set_last_error(e);
                return -1;
            }
        };
        match h.model.set_vad(bytes) {
            Ok(()) => 0,
            Err(e) => {
                set_last_error(e);
                -1
            }
        }
    })
}

/// Only the speech in mono 16 kHz audio (see `Model::speech`), end to end in `out` (`n` floats at most): how many
/// samples, or -1 without `tinylid_set_vad` (or with a NULL pointer).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinylid_speech(h: *const Handle, audio: *const f32, n: usize, out: *mut f32) -> i64 {
    ffi_guard(-1, || {
        let Some(h) = (unsafe { h.as_ref() }) else {
            set_last_error("null tinylid handle");
            return -1;
        };
        let audio_slice = match unsafe { f32_slice(audio, n) } {
            Ok(s) => s,
            Err(e) => {
                set_last_error(e);
                return -1;
            }
        };
        if n > 0 {
            let byte_len = n * core::mem::size_of::<f32>();
            if !out.is_null() && (audio as usize).abs_diff(out as usize) < byte_len {
                set_last_error("audio and out buffers must not overlap");
                return -1;
            }
        }
        let out_slice = match unsafe { f32_slice_mut(out, n) } {
            Ok(s) => s,
            Err(e) => {
                set_last_error(e);
                return -1;
            }
        };
        let Some(ranges) = h.model.speech_ranges(audio_slice) else {
            set_last_error("VAD not configured on tinylid model");
            return -1;
        };
        let mut at = 0;
        for (s, e) in ranges {
            out_slice[at..at + e - s].copy_from_slice(&audio_slice[s..e]);
            at += e - s;
        }
        at as i64
    })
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
    ffi_guard(-1, || unsafe { predict(h, audio, n, sample_rate, exact, probs_out, false) })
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
    ffi_guard(-1, || unsafe { predict(h, audio, n, sample_rate, exact, probs_out, true) })
}

unsafe fn predict(h: *const Handle, audio: *const f32, n: usize, sample_rate: u32, exact: i32, probs_out: *mut f32, parallel: bool) -> i32 {
    let Some(h) = (unsafe { h.as_ref() }) else {
        set_last_error("null tinylid handle");
        return -1;
    };
    if !(sample_rate == crate::lid::SAMPLE_RATE || crate::lid::RATES.contains(&sample_rate)) {
        set_last_error("unsupported sample rate");
        return -1;
    }
    let audio = match unsafe { f32_slice(audio, n) } {
        Ok(s) => s,
        Err(e) => {
            set_last_error(e);
            return -1;
        }
    };
    if let Err(e) = validate_f32_out(probs_out, h.names.len()) {
        set_last_error(e);
        return -1;
    }
    let mode = if exact != 0 { Mode::Exact } else { Mode::Fast };
    let probs = if parallel {
        h.model.predict_resampled_parallel(audio, sample_rate, mode)
    } else {
        h.model.predict_resampled(audio, sample_rate, mode)
    };
    let probs_buf = match unsafe { f32_slice_mut(probs_out, h.names.len()) } {
        Ok(s) => s,
        Err(e) => {
            set_last_error(e);
            return -1;
        }
    };
    if probs.len() != probs_buf.len() {
        set_last_error("prediction output size mismatch");
        return -1;
    }
    probs_buf.copy_from_slice(&probs);
    0
}

/// `probs` (num_languages values from tinylid_predict) limited to the comma-separated codes in `langs`, as
/// `Model::restrict`: a language outside the list gives its probability to its most likely listed close language
/// (else to `other`). `out` holds num_languages values; `out` may equal `probs`. NULL or empty `langs`: a copy.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinylid_restrict(h: *const Handle, probs: *const f32, langs: *const core::ffi::c_char, out: *mut f32) -> i32 {
    ffi_guard(-1, || {
        let Some(h) = (unsafe { h.as_ref() }) else {
            set_last_error("null tinylid handle");
            return -1;
        };
        let n = h.names.len();
        let p = match unsafe { f32_slice(probs, n) } {
            Ok(s) => s.to_vec(),
            Err(e) => {
                set_last_error(e);
                return -1;
            }
        };
        let out_slice = match unsafe { f32_slice_mut(out, n) } {
            Ok(s) => s,
            Err(e) => {
                set_last_error(e);
                return -1;
            }
        };
        let list = if langs.is_null() { "" } else { unsafe { core::ffi::CStr::from_ptr(langs) }.to_str().unwrap_or("") };
        let allowed: Vec<&str> = list.split(',').map(str::trim).filter(|c| !c.is_empty()).collect();
        let r = h.model.restrict(&p, &allowed);
        out_slice.copy_from_slice(&r[..n]);
        0
    })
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
    ffi_guard(-1, || {
        if lang_out.is_null() || lang_len == 0 {
            set_last_error("null or zero-length lang_out");
            return -1;
        }
        unsafe { *lang_out = 0 };
        let Some(h) = (unsafe { h.as_ref() }) else {
            set_last_error("null tinylid handle");
            return -1;
        };
        let audio = match unsafe { f32_slice(audio, n) } {
            Ok(s) => s,
            Err(e) => {
                set_last_error(e);
                return -1;
            }
        };
        if !p_out.is_null() && !(p_out as usize).is_multiple_of(core::mem::align_of::<f32>()) {
            set_last_error("p_out pointer is not aligned for f32");
            return -1;
        }
        let list = if candidates.is_null() { Ok("") } else { unsafe { core::ffi::CStr::from_ptr(candidates) }.to_str() };
        let Ok(list) = list else {
            set_last_error("candidates is not valid UTF-8");
            return -1;
        };
        let list: Vec<&str> = list.split(',').map(str::trim).filter(|c| !c.is_empty()).collect();
        let Some((lang, p)) = h.model.detect(audio, &list) else { return 0 };
        if lang.len() >= lang_len {
            set_last_error("lang_out buffer too small");
            return -1;
        }
        unsafe {
            core::ptr::copy_nonoverlapping(lang.as_ptr(), lang_out as *mut u8, lang.len());
            *lang_out.add(lang.len()) = 0;
            if !p_out.is_null() {
                *p_out = p;
            }
        }
        1
    })
}

/// Whisper log-mel (n_mels x 3000, channel-major) of the first 30 s, for running Ear-style models.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinylid_log_mel(h: *const Handle, audio: *const f32, n: usize, sample_rate: u32, out: *mut f32) -> i32 {
    ffi_guard(-1, || {
        let Some(h) = (unsafe { h.as_ref() }) else {
            set_last_error("null tinylid handle");
            return -1;
        };
        if !(sample_rate == crate::lid::SAMPLE_RATE || crate::lid::RATES.contains(&sample_rate)) {
            set_last_error("unsupported sample rate");
            return -1;
        }
        let audio = match unsafe { f32_slice(audio, n) } {
            Ok(s) => s,
            Err(e) => {
                set_last_error(e);
                return -1;
            }
        };
        let out_len = h.model.n_mels * (crate::lid::MAX_SAMPLES / crate::lid::HOP);
        if let Err(e) = validate_f32_out(out, out_len) {
            set_last_error(e);
            return -1;
        }
        let audio = crate::lid::resample(crate::lid::first_30s(audio, sample_rate), sample_rate, crate::lid::SAMPLE_RATE);
        let mel = h.model.log_mel_30s(&audio);
        let out_slice = match unsafe { f32_slice_mut(out, out_len) } {
            Ok(s) => s,
            Err(e) => {
                set_last_error(e);
                return -1;
            }
        };
        if mel.len() != out_slice.len() {
            set_last_error("log-mel output size mismatch");
            return -1;
        }
        out_slice.copy_from_slice(&mel);
        0
    })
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
    if let (false, Some(l)) = (p.is_null(), layout(len)) {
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

    #[test]
    fn tinylid_ffi_rejects_null_and_oversized_lengths_safely() {
        let dummy_u8 = [0u8; 4];
        let dummy_f32 = [0.0f32; 4];
        let mut out_f32 = [0.0f32; 4];
        let mut lang_out = [b'x' as core::ffi::c_char; 16];
        let mut p = 0.0f32;
        unsafe {
            assert!(tinylid_load(core::ptr::null(), 0).is_null());
            assert!(tinylid_load(dummy_u8.as_ptr(), usize::MAX).is_null());
            assert!(tinylid_load(dummy_u8.as_ptr(), dummy_u8.len()).is_null());
            assert_eq!(tinylid_num_languages(core::ptr::null()), 0);
            assert!(tinylid_language(core::ptr::null(), 0).is_null());
            tinylid_set_threads(core::ptr::null_mut(), 2);
            tinylid_set_parallel_for(core::ptr::null_mut(), None, core::ptr::null_mut(), 2);
            assert_eq!(tinylid_set_vad(core::ptr::null_mut(), dummy_u8.as_ptr(), 4), -1);
            assert_eq!(tinylid_speech(core::ptr::null(), dummy_f32.as_ptr(), 4, out_f32.as_mut_ptr()), -1);
            assert_eq!(tinylid_predict(core::ptr::null(), dummy_f32.as_ptr(), 4, 16000, 0, out_f32.as_mut_ptr()), -1);
            assert_eq!(tinylid_predict_parallel(core::ptr::null(), dummy_f32.as_ptr(), 4, 16000, 0, out_f32.as_mut_ptr()), -1);
            assert_eq!(tinylid_restrict(core::ptr::null(), dummy_f32.as_ptr(), core::ptr::null(), out_f32.as_mut_ptr()), -1);
            assert_eq!(
                tinylid_detect(core::ptr::null(), dummy_f32.as_ptr(), 4, core::ptr::null(), lang_out.as_mut_ptr(), lang_out.len(), &mut p),
                -1
            );
            assert_eq!(lang_out[0], 0);
            assert_eq!(tinylid_detect(core::ptr::null(), dummy_f32.as_ptr(), 4, core::ptr::null(), core::ptr::null_mut(), 0, core::ptr::null_mut()), -1);
            assert_eq!(tinylid_log_mel(core::ptr::null(), dummy_f32.as_ptr(), 4, 16000, out_f32.as_mut_ptr()), -1);
            tinylid_free(core::ptr::null_mut());
        }
    }
}
