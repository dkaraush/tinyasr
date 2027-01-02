//! C ABI (include/tinyasr.h). Results are JSON text owned by the object they came from, valid until the next call
//! on it.
#![allow(unsafe_code)]

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;
use core::ffi::{c_char, CStr};

use crate::{Event, Files, Models, Options, Session, Transcription, Word};

const MAX_BYTES_LEN: usize = isize::MAX as usize;
const MAX_F32_LEN: usize = (isize::MAX as usize) / core::mem::size_of::<f32>();

#[cfg(feature = "std")]
std::thread_local! {
    static LAST_ERROR: core::cell::RefCell<Vec<u8>> = const { core::cell::RefCell::new(Vec::new()) };
}

#[cfg(feature = "std")]
pub(crate) fn clear_last_error() {
    let _ = LAST_ERROR.try_with(|slot| {
        if let Ok(mut buf) = slot.try_borrow_mut() {
            buf.clear();
        }
    });
}

pub(crate) fn set_last_error(msg: &str) {
    #[cfg(feature = "std")]
    let _ = LAST_ERROR.try_with(|slot| {
        if let Ok(mut buf) = slot.try_borrow_mut() {
            buf.clear();
            if buf.try_reserve(msg.len() + 1).is_ok() {
                for b in msg.bytes() {
                    buf.push(if b == 0 { b' ' } else { b });
                }
                buf.push(0);
            }
        }
    });
    #[cfg(not(feature = "std"))]
    let _ = msg;
}

#[cfg(feature = "std")]
fn panic_message(payload: Box<dyn core::any::Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        alloc::format!("tinyasr internal panic: {s}")
    } else if let Some(s) = payload.downcast_ref::<String>() {
        alloc::format!("tinyasr internal panic: {s}")
    } else {
        String::from("tinyasr internal panic")
    }
}

/// Runs an FFI entry point body, catching any Rust panic at the C ABI boundary (`std` builds)
/// and recording the panic message in thread-local `tinyasr_last_error()`.
#[cfg(feature = "std")]
pub(crate) fn ffi_guard<T, F: FnOnce() -> T>(default: T, f: F) -> T {
    clear_last_error();
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        Ok(v) => v,
        Err(payload) => {
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let msg = panic_message(payload);
                set_last_error(&msg);
            }));
            default
        }
    }
}

#[cfg(not(feature = "std"))]
#[inline]
pub(crate) fn ffi_guard<T, F: FnOnce() -> T>(_default: T, f: F) -> T {
    f()
}

/// Like [`ffi_guard`], also writing a caught panic message into the caller's `(err, err_len)` buffer.
///
/// # Safety
/// `err` must be null or point to at least `err_len` writable bytes.
#[cfg(feature = "std")]
unsafe fn ffi_guard_err<T, F: FnOnce() -> T>(default: T, err: *mut c_char, err_len: usize, f: F) -> T {
    clear_last_error();
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        Ok(v) => v,
        Err(payload) => {
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let msg = panic_message(payload);
                set_last_error(&msg);
                // SAFETY: err is null or has err_len writable bytes.
                unsafe { put_err(&msg, err, err_len) };
            }));
            default
        }
    }
}

#[cfg(not(feature = "std"))]
#[inline]
unsafe fn ffi_guard_err<T, F: FnOnce() -> T>(_default: T, _err: *mut c_char, _err_len: usize, f: F) -> T {
    f()
}

#[cfg(feature = "std")]
fn guard_handle_mut<T, F: FnOnce() -> T>(poisoned: &mut bool, default: T, f: F) -> T {
    if *poisoned {
        set_last_error("handle poisoned after previous panic");
        return default;
    }
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        Ok(v) => v,
        Err(payload) => {
            *poisoned = true;
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let msg = panic_message(payload);
                set_last_error(&msg);
            }));
            default
        }
    }
}

#[cfg(not(feature = "std"))]
#[inline]
fn guard_handle_mut<T, F: FnOnce() -> T>(_poisoned: &mut bool, _default: T, f: F) -> T {
    f()
}

pub struct CSession {
    m: &'static Models,
    s: Session<'static>,
    out: Vec<u8>,
    poisoned: bool,
}

pub struct CFile {
    m: &'static Models,
    f: Transcription<'static>,
    out: Vec<u8>,
    poisoned: bool,
}

/// # Safety: p is null or points to n readable bytes.
pub(crate) unsafe fn bytes_checked<'a>(p: *const u8, n: usize) -> Result<Option<&'a [u8]>, &'static str> {
    if p.is_null() {
        return Ok(None);
    }
    if n == 0 {
        return Ok(Some(&[]));
    }
    if n > MAX_BYTES_LEN || (p as usize).checked_add(n).is_none() {
        return Err("buffer length exceeds isize::MAX");
    }
    Ok(Some(unsafe { core::slice::from_raw_parts(p, n) }))
}

/// n samples at p; null with n = 0 returns an empty slice. Rejects null with n > 0, unaligned, or oversized buffers.
/// # Safety: p is null or points to n readable floats.
unsafe fn samples_checked<'a>(p: *const f32, n: usize) -> Result<&'a [f32], &'static str> {
    if p.is_null() {
        return if n == 0 { Ok(&[]) } else { Err("null audio buffer with non-zero length") };
    }
    if n == 0 {
        return Ok(&[]);
    }
    if n > MAX_F32_LEN {
        return Err("audio buffer length exceeds limit");
    }
    let byte_len = n * core::mem::size_of::<f32>();
    if (p as usize).checked_add(byte_len).is_none() {
        return Err("audio buffer overflows address space");
    }
    if !(p as usize).is_multiple_of(core::mem::align_of::<f32>()) {
        return Err("audio buffer is not aligned for f32");
    }
    Ok(unsafe { core::slice::from_raw_parts(p, n) })
}

/// Non-null checked `f32` input slice (used by `tinylid_*`, where NULL is an error even for `n == 0`).
/// # Safety: p is null or points to n readable floats.
pub(crate) unsafe fn f32_slice<'a>(p: *const f32, n: usize) -> Result<&'a [f32], &'static str> {
    if p.is_null() {
        return Err("null f32 input pointer");
    }
    if n == 0 {
        return Ok(&[]);
    }
    if n > MAX_F32_LEN {
        return Err("f32 input length exceeds limit");
    }
    let byte_len = n * core::mem::size_of::<f32>();
    if (p as usize).checked_add(byte_len).is_none() {
        return Err("f32 input buffer overflows address space");
    }
    if !(p as usize).is_multiple_of(core::mem::align_of::<f32>()) {
        return Err("f32 input pointer is not aligned");
    }
    Ok(unsafe { core::slice::from_raw_parts(p, n) })
}

/// Validate a writable `f32` output buffer pointer without constructing `&mut [f32]`.
///
/// Used before inference so callers reusing one buffer for input and output do not trigger
/// simultaneous live `&[f32]` + `&mut [f32]` aliasing UB.
pub(crate) fn validate_f32_out(p: *mut f32, n: usize) -> Result<(), &'static str> {
    if p.is_null() {
        return Err("null f32 output pointer");
    }
    if n == 0 {
        return Ok(());
    }
    if n > MAX_F32_LEN {
        return Err("f32 output length exceeds limit");
    }
    let byte_len = n * core::mem::size_of::<f32>();
    if (p as usize).checked_add(byte_len).is_none() {
        return Err("f32 output buffer overflows address space");
    }
    if !(p as usize).is_multiple_of(core::mem::align_of::<f32>()) {
        return Err("f32 output pointer is not aligned");
    }
    Ok(())
}

/// Non-null checked `f32` output slice.
/// # Safety: p is null or points to n writable floats.
pub(crate) unsafe fn f32_slice_mut<'a>(p: *mut f32, n: usize) -> Result<&'a mut [f32], &'static str> {
    validate_f32_out(p, n)?;
    if n == 0 {
        return Ok(&mut []);
    }
    Ok(unsafe { core::slice::from_raw_parts_mut(p, n) })
}

/// A string (null or not UTF-8: empty).
/// # Safety: p is null or a NUL-terminated string.
unsafe fn text<'a>(p: *const c_char) -> &'a str {
    if p.is_null() {
        return "";
    }
    unsafe { CStr::from_ptr(p) }.to_str().unwrap_or("")
}

/// The reason of a failure, NUL-terminated, cut to fit (at a character's start), sanitizing interior NULs.
/// # Safety: err is null or has err_len bytes.
unsafe fn put_err(e: &str, err: *mut c_char, err_len: usize) {
    if err.is_null() || err_len == 0 {
        return;
    }
    let mut n = e.len().min(err_len - 1);
    while !e.is_char_boundary(n) {
        n -= 1;
    }
    unsafe {
        for (i, b) in e.as_bytes()[..n].iter().enumerate() {
            *err.add(i) = (if *b == 0 { b' ' } else { *b }) as c_char;
        }
        *err.add(n) = 0;
    }
}

/// Records an error both in thread-local `tinyasr_last_error()` and in `(err, err_len)`.
/// # Safety: err is null or has err_len bytes.
unsafe fn report_err(e: &str, err: *mut c_char, err_len: usize) {
    set_last_error(e);
    unsafe { put_err(e, err, err_len) };
}

/// The model's NUL-terminated copy of a language code (lives as long as the models).
fn lang_str(m: &Models, code: &str) -> *const c_char {
    m.asr.langs.iter().find(|l| l.code.eq_ignore_ascii_case(code)).map_or(core::ptr::null(), |l| l.code0.as_ptr() as *const c_char)
}

fn put(out: &mut Vec<u8>, s: &str) -> *const c_char {
    out.clear();
    out.extend_from_slice(s.as_bytes());
    out.push(0);
    out.as_ptr() as *const c_char
}

fn push_u64(o: &mut String, mut n: u64) {
    let mut buf = [0u8; 20];
    let mut i = 20;
    loop {
        i -= 1;
        buf[i] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    for &b in &buf[i..] {
        o.push(b as char);
    }
}

fn push_fixed(o: &mut String, v: f32, dp: u32) {
    if !v.is_finite() {
        o.push_str(if dp == 3 { "0.000" } else { "0.00" });
        return;
    }
    let scale = if dp == 3 { 1000.0f64 } else { 100.0f64 };
    let mut n = v as f64 * scale;
    if n < 0.0 {
        o.push('-');
        n = -n;
    }
    let scaled = (n + 0.5) as u64;
    let div = if dp == 3 { 1000 } else { 100 };
    push_u64(o, scaled / div);
    o.push('.');
    let frac = scaled % div;
    if dp == 3 {
        o.push((b'0' + (frac / 100) as u8) as char);
        o.push((b'0' + ((frac / 10) % 10) as u8) as char);
        o.push((b'0' + (frac % 10) as u8) as char);
    } else {
        o.push((b'0' + (frac / 10) as u8) as char);
        o.push((b'0' + (frac % 10) as u8) as char);
    }
}

fn esc(s: &str, o: &mut String) {
    o.push('"');
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            c if (c as u32) < 0x20 => {
                const HEX: &[u8; 16] = b"0123456789abcdef";
                let v = c as usize;
                o.push_str("\\u00");
                o.push(HEX[(v >> 4) & 15] as char);
                o.push(HEX[v & 15] as char);
            }
            c => o.push(c),
        }
    }
    o.push('"');
}

fn words(ws: &[Word], o: &mut String) {
    o.push('[');
    for (i, w) in ws.iter().enumerate() {
        if i > 0 {
            o.push(',');
        }
        o.push_str("{\"text\":");
        esc(&w.text, o);
        o.push_str(",\"start\":");
        push_fixed(o, w.start, 2);
        o.push_str(",\"end\":");
        push_fixed(o, w.end, 2);
        o.push_str(if w.join { ",\"join\":true}" } else { "}" });
    }
    o.push(']');
}

/// Events as a JSON array: {"type": "commit", "words": [...]}, {"type": "partial", "open": [...], "tail": [...]},
/// {"type": "eou", "at": s, "p": P}; a word is {"text", "start", "end"} plus "join": true when it is written without a
/// space before it (Khmer syllables, Chinese characters).
pub fn events_json(ev: &[Event]) -> String {
    let mut o = String::from("[");
    for (i, e) in ev.iter().enumerate() {
        if i > 0 {
            o.push(',');
        }
        match e {
            Event::Commit(w) => {
                o.push_str("{\"type\":\"commit\",\"words\":");
                words(w, &mut o);
                o.push('}');
            }
            Event::Replace(w) => {
                o.push_str("{\"type\":\"replace\",\"words\":");
                words(w, &mut o);
                o.push('}');
            }
            Event::Partial { open, tail } => {
                o.push_str("{\"type\":\"partial\",\"open\":");
                words(open, &mut o);
                o.push_str(",\"tail\":");
                words(tail, &mut o);
                o.push('}');
            }
            Event::Eou { at, p } => {
                o.push_str("{\"type\":\"eou\",\"at\":");
                push_fixed(&mut o, *at, 2);
                o.push_str(",\"p\":");
                push_fixed(&mut o, *p, 3);
                o.push('}');
            }
        }
    }
    o.push(']');
    o
}

/// Version of the library (its API and the model files it reads).
#[unsafe(no_mangle)]
pub extern "C" fn tinyasr_version() -> u32 {
    ffi_guard(0, crate::version)
}

/// Last error or caught internal panic on the calling thread (UTF-8, NUL-terminated), valid until the next
/// `tinyasr_*` or `tinylid_*` call on the same thread, or NULL if the last call succeeded (or in `no_std` builds).
#[unsafe(no_mangle)]
pub extern "C" fn tinyasr_last_error() -> *const c_char {
    #[cfg(feature = "std")]
    {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            LAST_ERROR
                .try_with(|slot| match slot.try_borrow() {
                    Ok(buf) if buf.len() > 1 => buf.as_ptr() as *const c_char,
                    _ => core::ptr::null(),
                })
                .unwrap_or(core::ptr::null())
        }))
        .unwrap_or(core::ptr::null())
    }
    #[cfg(not(feature = "std"))]
    {
        core::ptr::null()
    }
}

/// Load the models from memory (copied; the caller may free them after). On failure
/// returns null and writes the reason (NUL-terminated, truncated) to `err` if not null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_load(
    asr: *const u8,
    asr_len: usize,
    vad: *const u8,
    vad_len: usize,
    err: *mut c_char,
    err_len: usize,
) -> *mut Models {
    unsafe {
        ffi_guard_err(core::ptr::null_mut(), err, err_len, || {
            let r = (|| {
                // SAFETY: the caller passes valid (pointer, length) pairs.
                let f = Files {
                    asr: bytes_checked(asr, asr_len)?.ok_or("no recognizer model")?,
                    vad: bytes_checked(vad, vad_len)?.ok_or("no VAD model")?,
                };
                Models::load(f)
            })();
            match r {
                Ok(m) => Box::into_raw(Box::new(m)),
                Err(e) => {
                    report_err(e, err, err_len);
                    core::ptr::null_mut()
                }
            }
        })
    }
}

/// Load the models directly from disk paths (std builds). The `.tzf` recognizer is streamed one tensor at a time so
/// the full raw file is never held in RAM alongside the packed model. On failure returns null and writes the reason
/// to `err` if not null.
#[cfg(feature = "std")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_load_file(
    asr_path: *const c_char,
    vad_path: *const c_char,
    err: *mut c_char,
    err_len: usize,
) -> *mut Models {
    unsafe {
        ffi_guard_err(core::ptr::null_mut(), err, err_len, || {
            let r = (|| {
                // SAFETY: caller passes null or NUL-terminated UTF-8 path strings.
                let asr = text(asr_path);
                let vad = text(vad_path);
                if asr.is_empty() {
                    return Err("no recognizer model");
                }
                if vad.is_empty() {
                    return Err("no VAD model");
                }
                Models::load_file(asr, vad)
            })();
            match r {
                Ok(m) => Box::into_raw(Box::new(m)),
                Err(e) => {
                    report_err(e, err, err_len);
                    core::ptr::null_mut()
                }
            }
        })
    }
}

/// Bind an optional `tinypar` model from a file path (std builds). Pass null or empty string to disable.
#[cfg(feature = "std")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_set_para_file(
    m: *mut Models,
    para_path: *const c_char,
    err: *mut c_char,
    err_len: usize,
) -> i32 {
    unsafe {
        ffi_guard_err(0, err, err_len, || {
            // SAFETY: m is null or came from tinyasr_load / tinyasr_load_file.
            let Some(m) = m.as_mut() else {
                report_err("null models", err, err_len);
                return 0;
            };
            // SAFETY: caller passes null or a NUL-terminated path string.
            let p = text(para_path);
            let path = if p.is_empty() { None } else { Some(std::path::Path::new(p)) };
            match m.set_para_file(path) {
                Ok(()) => 1,
                Err(e) => {
                    report_err(e, err, err_len);
                    0
                }
            }
        })
    }
}

/// Bind an optional `tinypar` paragraph / line-break model (.tpar, uncompressed, copied).
/// Pass null (or len 0) to disable paragraphing. Returns 1 on success, 0 on failure (reason in `err`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_set_para(
    m: *mut Models,
    para: *const u8,
    para_len: usize,
    err: *mut c_char,
    err_len: usize,
) -> i32 {
    unsafe {
        ffi_guard_err(0, err, err_len, || {
            // SAFETY: m is null or came from tinyasr_load, and no session or file uses it at the moment.
            let Some(m) = m.as_mut() else {
                report_err("null models", err, err_len);
                return 0;
            };
            // SAFETY: caller passes valid (pointer, length) pair or null.
            if para.is_null() && para_len > 0 {
                report_err("null para buffer with non-zero length", err, err_len);
                return 0;
            }
            let data = match bytes_checked(para, para_len) {
                Ok(b) => b.filter(|b| !b.is_empty()),
                Err(e) => {
                    report_err(e, err, err_len);
                    return 0;
                }
            };
            match m.set_para(data) {
                Ok(()) => 1,
                Err(e) => {
                    report_err(e, err, err_len);
                    0
                }
            }
        })
    }
}

/// Free models (after every session / file using them).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_free(m: *mut Models) {
    ffi_guard((), || {
        if !m.is_null() {
            // SAFETY: m came from tinyasr_load.
            drop(unsafe { Box::from_raw(m) });
        }
    });
}

/// Run the bigger steps on up to `threads` threads (0, 1: only the calling one). See `Models::set_threads`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_set_threads(m: *mut Models, threads: u32) {
    ffi_guard((), || {
        // SAFETY: m is null or came from tinyasr_load, and no session or file uses it at the moment.
        #[cfg(feature = "std")]
        if let Some(m) = unsafe { m.as_mut() } {
            m.set_threads(threads as usize);
        }
        #[cfg(not(feature = "std"))]
        let _ = (m, threads);
    });
}

/// A task of a parallel step: the host's parallel-for calls it with `ctx` and each index.
pub type Task = unsafe extern "C" fn(ctx: *mut core::ffi::c_void, i: usize);
/// The host's parallel-for: call `task(ctx, i)` for every i in 0..n (any threads, any order, possibly at the same time),
/// return when all have finished.
pub type ParallelFor = unsafe extern "C" fn(user: *mut core::ffi::c_void, n: usize, task: Task, ctx: *mut core::ffi::c_void);

/// The host's `user` pointer, handed back to its parallel-for from whichever thread runs a step.
#[cfg(feature = "std")]
struct User(*mut core::ffi::c_void);
// SAFETY: the host promises its parallel-for may be called from any thread (tinyasr.h / tinylid.h).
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

/// Wraps a host C `parallel_for` callback so panics inside worker tasks never unwind across C
/// frames and are re-raised once the host callback returns.
#[cfg(feature = "std")]
pub(crate) fn make_host_parallel_for(
    f: ParallelFor,
    user: *mut core::ffi::c_void,
) -> impl Fn(usize, &(dyn Fn(usize) + Sync)) + Send + Sync + 'static {
    use core::sync::atomic::{AtomicBool, Ordering};

    struct TrampCtx<'a> {
        task: &'a (dyn Fn(usize) + Sync),
        panicked: AtomicBool,
    }

    unsafe extern "C" fn tramp(ctx: *mut core::ffi::c_void, i: usize) {
        if ctx.is_null() {
            return;
        }
        // SAFETY: ctx points to the live `TrampCtx` on the caller's stack until `f` returns.
        let ctx = unsafe { &*(ctx as *const TrampCtx<'_>) };
        if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| (ctx.task)(i))).is_err() {
            ctx.panicked.store(true, Ordering::Release);
        }
    }

    let user = User(user);
    move |n, task: &(dyn Fn(usize) + Sync)| {
        let ctx = TrampCtx { task, panicked: AtomicBool::new(false) };
        let ctx_ptr = &ctx as *const TrampCtx<'_> as *mut core::ffi::c_void;
        // SAFETY: the host's function, with its pointer; it returns only when every task has run.
        unsafe { f(user.get(), n, tramp, ctx_ptr) };
        if ctx.panicked.load(Ordering::Acquire) {
            panic!("tinyasr: a parallel task panicked");
        }
    }
}

/// Run the bigger steps through the host's parallel-for (`threads`: how many it runs at once); NULL: one thread.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_set_parallel_for(m: *mut Models, f: Option<ParallelFor>, user: *mut core::ffi::c_void, threads: u32) {
    ffi_guard((), || {
        // SAFETY: m is null or came from tinyasr_load, and no session or file uses it at the moment.
        #[cfg(feature = "std")]
        if let Some(m) = unsafe { m.as_mut() } {
            let Some(f) = f else {
                m.set_threads(1);
                return;
            };
            m.set_parallel_for(threads as usize, make_host_parallel_for(f, user));
        }
        #[cfg(not(feature = "std"))]
        let _ = (m, f, user, threads);
    });
}

/// Streaming chunk of the recognizer (ms).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_chunk_ms(m: *const Models) -> u32 {
    ffi_guard(0, || {
        // SAFETY: m is null or came from tinyasr_load.
        unsafe { m.as_ref() }.map_or(0, |m| m.chunk_ms())
    })
}

/// How many languages the model has.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_lang_count(m: *const Models) -> u32 {
    ffi_guard(0, || {
        // SAFETY: m is null or came from tinyasr_load.
        unsafe { m.as_ref() }.map_or(0, |m| m.asr.langs.len() as u32)
    })
}

/// The code of the model's i-th language ("en", "uz_cyrillic", ...; valid while the models are loaded), or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_lang(m: *const Models, i: u32) -> *const c_char {
    ffi_guard(core::ptr::null(), || {
        // SAFETY: m is null or came from tinyasr_load.
        unsafe { m.as_ref() }
            .and_then(|m| m.asr.langs.get(i as usize))
            .map_or(core::ptr::null(), |l| l.code0.as_ptr() as *const c_char)
    })
}

/// A live session. `lang`: the one language to recognize in (see `Session::new`). Null with the
/// reason in `err` for no language (null or ""), a list, or a language the model lacks. `clock`: a monotonic clock in seconds, or null (re-decode time is then estimated).
/// `beam`: beam width of the full-context passes (0: the default, 4; 1: greedy). `low_cpu`: non-zero to save CPU on low/mid-range devices.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_session_new(
    m: *const Models,
    lang: *const c_char,
    clock: Option<extern "C" fn() -> f64>,
    beam: u32,
    low_cpu: i32,
    err: *mut c_char,
    err_len: usize,
) -> *mut CSession {
    unsafe {
        ffi_guard_err(core::ptr::null_mut(), err, err_len, || {
            // SAFETY: m is null or came from tinyasr_load and outlives the session (the caller's contract).
            let Some(m): Option<&'static Models> = m.as_ref() else {
                report_err("null models", err, err_len);
                return core::ptr::null_mut();
            };
            let mut opt = Options::default();
            if beam > 0 {
                opt.beam = beam as usize;
            }
            opt.low_cpu = low_cpu != 0;
            if let Some(c) = clock {
                opt.clock = Some(Box::new(c));
            }
            // SAFETY: lang is null or NUL-terminated; err is null or has err_len bytes.
            match Session::new(m, text(lang), opt) {
                Ok(s) => Box::into_raw(Box::new(CSession { m, s, out: Vec::new(), poisoned: false })),
                Err(e) => {
                    report_err(&e, err, err_len);
                    core::ptr::null_mut()
                }
            }
        })
    }
}

/// Feed n samples (16 kHz); returns the events (JSON array).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_session_push(s: *mut CSession, pcm: *const f32, n: usize) -> *const c_char {
    ffi_guard(core::ptr::null(), || {
        // SAFETY: s is null or came from tinyasr_session_new; pcm is null or points to n floats.
        let Some(s) = (unsafe { s.as_mut() }) else {
            return core::ptr::null();
        };
        let audio = match unsafe { samples_checked(pcm, n) } {
            Ok(a) => a,
            Err(e) => {
                set_last_error(e);
                return core::ptr::null();
            }
        };
        guard_handle_mut(&mut s.poisoned, core::ptr::null(), || {
            let e = events_json(&s.s.push(audio));
            put(&mut s.out, &e)
        })
    })
}

/// End of audio: the last events (everything final).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_session_finish(s: *mut CSession) -> *const c_char {
    ffi_guard(core::ptr::null(), || {
        // SAFETY: s is null or came from tinyasr_session_new.
        let Some(s) = (unsafe { s.as_mut() }) else {
            return core::ptr::null();
        };
        guard_handle_mut(&mut s.poisoned, core::ptr::null(), || {
            let e = events_json(&s.s.finish());
            put(&mut s.out, &e)
        })
    })
}

/// The session's language code (valid while the models are loaded).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_session_lang(s: *const CSession) -> *const c_char {
    ffi_guard(core::ptr::null(), || {
        // SAFETY: s is null or came from tinyasr_session_new.
        unsafe { s.as_ref() }.map_or(core::ptr::null(), |s| lang_str(s.m, s.s.lang()))
    })
}

/// Set context biasing for a live session's full-context re-decodes from raw text (any may be NULL/empty):
/// `title` (highest priority: chat/contact/channel name), `description` (chat description / user bio),
/// `caption` (media caption). Common 1-piece words are automatically filtered out using the model's BPE vocabulary.
/// `score <= 0` uses the default (`1.5`). Passing all NULL/empty clears biasing.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_session_set_context(
    s: *mut CSession,
    title: *const c_char,
    description: *const c_char,
    caption: *const c_char,
    score: f32,
) {
    ffi_guard((), || {
        // SAFETY: s is null or came from tinyasr_session_new; strings are null or NUL-terminated UTF-8.
        let Some(s) = (unsafe { s.as_mut() }) else {
            return;
        };
        let (t, d, c) = unsafe { (text(title), text(description), text(caption)) };
        let sources = [(t, 2.0f32), (c, 1.3f32), (d, 1.0f32)];
        guard_handle_mut(&mut s.poisoned, (), || {
            s.s.set_context(&sources, score);
        });
    });
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_session_free(s: *mut CSession) {
    ffi_guard((), || {
        if !s.is_null() {
            // SAFETY: s came from tinyasr_session_new.
            drop(unsafe { Box::from_raw(s) });
        }
    });
}

/// A recorded file, fed in chunks (16 kHz mono float) via `tinyasr_file_push` and ended with `tinyasr_file_finish`.
/// `lang` (exactly one), `beam` and `err` as for sessions.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_file_new(m: *const Models, lang: *const c_char, beam: u32, err: *mut c_char, err_len: usize) -> *mut CFile {
    unsafe {
        ffi_guard_err(core::ptr::null_mut(), err, err_len, || {
            // SAFETY: m is null or came from tinyasr_load and outlives the file.
            let Some(m): Option<&'static Models> = m.as_ref() else {
                report_err("null models", err, err_len);
                return core::ptr::null_mut();
            };
            let beam = if beam > 0 { beam as usize } else { crate::DEFAULT_BEAM };
            // SAFETY: lang is null or NUL-terminated; err is null or has err_len bytes.
            match Transcription::new(m, text(lang), beam) {
                Ok(f) => Box::into_raw(Box::new(CFile { m, f, out: Vec::new(), poisoned: false })),
                Err(e) => {
                    report_err(&e, err, err_len);
                    core::ptr::null_mut()
                }
            }
        })
    }
}

/// Set context biasing for a file transcription from raw text (any may be NULL/empty):
/// `title` (highest priority: chat/contact/channel name), `description` (chat description / user bio),
/// `caption` (video caption). Common 1-piece words are automatically filtered out using the model's BPE vocabulary.
/// `score <= 0` uses the default (`1.5`). Passing all NULL/empty clears biasing.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_file_set_context(
    f: *mut CFile,
    title: *const c_char,
    description: *const c_char,
    caption: *const c_char,
    score: f32,
) {
    ffi_guard((), || {
        // SAFETY: f is null or came from tinyasr_file_new; strings are null or NUL-terminated UTF-8.
        let Some(f) = (unsafe { f.as_mut() }) else {
            return;
        };
        let (t, d, c) = unsafe { (text(title), text(description), text(caption)) };
        let sources = [(t, 2.0f32), (c, 1.3f32), (d, 1.0f32)];
        guard_handle_mut(&mut f.poisoned, (), || {
            f.f.set_context(&sources, score);
        });
    });
}

/// Append `n` samples (16 kHz mono float) to the file transcription.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_file_push(f: *mut CFile, pcm: *const f32, n: usize) {
    ffi_guard((), || {
        // SAFETY: f is null or came from tinyasr_file_new; pcm is null or points to n floats.
        let Some(f) = (unsafe { f.as_mut() }) else {
            return;
        };
        match unsafe { samples_checked(pcm, n) } {
            Ok(audio) => guard_handle_mut(&mut f.poisoned, (), || f.f.push(audio)),
            Err(e) => set_last_error(e),
        }
    });
}

/// Signal end-of-audio so `tinyasr_file_next` flushes the remaining pieces.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_file_finish(f: *mut CFile) {
    ffi_guard((), || {
        // SAFETY: f is null or came from tinyasr_file_new.
        if let Some(f) = unsafe { f.as_mut() } {
            guard_handle_mut(&mut f.poisoned, (), || f.f.finish());
        }
    });
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_file_lang(f: *const CFile) -> *const c_char {
    ffi_guard(core::ptr::null(), || {
        // SAFETY: f is null or came from tinyasr_file_new.
        unsafe { f.as_ref() }.map_or(core::ptr::null(), |f| lang_str(f.m, f.f.lang()))
    })
}

/// The next piece's final words (JSON array of {"text", "start", "end"}), or null when more audio is needed
/// (before `tinyasr_file_finish`) or when all pieces have been emitted (after `tinyasr_file_finish`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_file_next(f: *mut CFile) -> *const c_char {
    ffi_guard(core::ptr::null(), || {
        // SAFETY: f is null or came from tinyasr_file_new.
        let Some(f) = (unsafe { f.as_mut() }) else {
            return core::ptr::null();
        };
        guard_handle_mut(&mut f.poisoned, core::ptr::null(), || match f.f.next() {
            Some(ws) => {
                let mut o = String::new();
                words(&ws, &mut o);
                put(&mut f.out, &o)
            }
            None => core::ptr::null(),
        })
    })
}

/// How far the file is recognized (0..1 of audio pushed so far); -1 for null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_file_progress(f: *const CFile) -> f32 {
    ffi_guard(-1.0, || {
        // SAFETY: f is null or came from tinyasr_file_new.
        let Some(f) = (unsafe { f.as_ref() }) else {
            return -1.0;
        };
        let f = &f.f;
        if f.duration() > 0.0 { (f.position() / f.duration()).min(1.0) } else { 1.0 }
    })
}

/// Current decoded position in seconds; -1 for null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_file_position(f: *const CFile) -> f32 {
    ffi_guard(-1.0, || {
        // SAFETY: f is null or came from tinyasr_file_new.
        unsafe { f.as_ref() }.map_or(-1.0, |f| f.f.position())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_file_free(f: *mut CFile) {
    ffi_guard((), || {
        if !f.is_null() {
            // SAFETY: f came from tinyasr_file_new.
            drop(unsafe { Box::from_raw(f) });
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn c_api_version_is_11() {
        assert_eq!(tinyasr_version(), 11);
    }

    #[test]
    fn events_json_formats_floats_and_escapes() {
        let ev = [
            Event::Commit(vec![Word { text: "hi\t\"\\\n".into(), start: 0.0, end: 1.236, join: true }]),
            Event::Eou { at: 12.344, p: 0.9876 },
        ];
        let got = events_json(&ev);
        assert_eq!(
            got,
            r#"[{"type":"commit","words":[{"text":"hi\u0009\"\\\n","start":0.00,"end":1.24,"join":true}]},{"type":"eou","at":12.34,"p":0.988}]"#
        );
    }

    #[cfg(feature = "std")]
    #[test]
    fn ffi_guard_catches_panic_and_records_last_error() {
        let v = ffi_guard(-1i32, || -> i32 {
            panic!("synthetic panic");
        });
        assert_eq!(v, -1);
        let err_ptr = tinyasr_last_error();
        assert!(!err_ptr.is_null());
        let err = unsafe { CStr::from_ptr(err_ptr) }.to_str().unwrap();
        assert!(err.contains("synthetic panic"), "unexpected last_error: {err}");

        // Next clean FFI call clears last_error.
        assert_eq!(tinyasr_version(), crate::version());
        assert!(tinyasr_last_error().is_null());
    }

    #[cfg(feature = "std")]
    #[test]
    fn ffi_guard_err_populates_caller_buffer_on_panic() {
        let mut buf = [0 as c_char; 128];
        let p: *mut Models = unsafe {
            ffi_guard_err(core::ptr::null_mut(), buf.as_mut_ptr(), buf.len(), || {
                panic!("boom in load");
            })
        };
        assert!(p.is_null());
        let err = unsafe { CStr::from_ptr(buf.as_ptr()) }.to_str().unwrap();
        assert!(err.contains("boom in load"), "unexpected err buf: {err}");
        let last = unsafe { CStr::from_ptr(tinyasr_last_error()) }.to_str().unwrap();
        assert_eq!(err, last);
    }

    #[cfg(feature = "std")]
    #[test]
    fn ffi_validation_unaligned_wraparound_poison_and_put_err_nul() {
        // Unaligned f32 pointer rejected
        let raw_bytes = [0u8; 16];
        let unaligned_ptr = unsafe { raw_bytes.as_ptr().add(1) } as *const f32;
        assert!(unsafe { samples_checked(unaligned_ptr, 2) }.is_err());
        assert!(unsafe { f32_slice(unaligned_ptr, 2) }.is_err());
        assert!(validate_f32_out(unaligned_ptr as *mut f32, 2).is_err());

        // Null pointer with non-zero length rejected
        assert!(unsafe { samples_checked(core::ptr::null(), 1) }.is_err());
        assert!(validate_f32_out(core::ptr::null_mut(), 0).is_err());

        // Address-space wraparound rejected
        let near_max = (usize::MAX - 3) as *const u8;
        assert!(unsafe { bytes_checked(near_max, 8) }.is_err());
        let near_max_f32 = ((usize::MAX - 3) & !(core::mem::align_of::<f32>() - 1)) as *mut f32;
        assert!(validate_f32_out(near_max_f32, 2).is_err());

        // put_err sanitizes interior NUL bytes
        let mut buf = [0 as c_char; 32];
        unsafe { put_err("a\0b", buf.as_mut_ptr(), buf.len()) };
        assert_eq!(unsafe { CStr::from_ptr(buf.as_ptr()) }.to_str().unwrap(), "a b");

        // guard_handle_mut poisons handle after first panic
        let mut poisoned = false;
        let r1 = guard_handle_mut(&mut poisoned, -1i32, || -> i32 {
            panic!("state corrupt");
        });
        assert_eq!(r1, -1);
        assert!(poisoned);
        let mut called = false;
        let r2 = guard_handle_mut(&mut poisoned, -2i32, || {
            called = true;
            42
        });
        assert_eq!(r2, -2);
        assert!(!called);
        let msg = unsafe { CStr::from_ptr(tinyasr_last_error()) }.to_str().unwrap();
        assert!(msg.contains("poisoned"), "unexpected poisoned msg: {msg}");
    }

    #[test]
    fn ffi_rejects_null_and_oversized_lengths_safely() {
        let dummy_u8 = [0u8; 4];
        let mut err = [0 as c_char; 128];
        unsafe {
            assert!(tinyasr_load(core::ptr::null(), 0, core::ptr::null(), 0, err.as_mut_ptr(), err.len()).is_null());
            assert!(tinyasr_load(dummy_u8.as_ptr(), usize::MAX, dummy_u8.as_ptr(), 4, err.as_mut_ptr(), err.len()).is_null());
            assert_eq!(tinyasr_set_para(core::ptr::null_mut(), dummy_u8.as_ptr(), usize::MAX, err.as_mut_ptr(), err.len()), 0);
            assert_eq!(tinyasr_chunk_ms(core::ptr::null()), 0);
            assert_eq!(tinyasr_lang_count(core::ptr::null()), 0);
            assert!(tinyasr_lang(core::ptr::null(), 0).is_null());
            assert!(tinyasr_session_new(core::ptr::null(), core::ptr::null(), None, 0, 0, err.as_mut_ptr(), err.len()).is_null());
            assert!(tinyasr_session_push(core::ptr::null_mut(), core::ptr::null(), usize::MAX).is_null());
            assert!(tinyasr_session_finish(core::ptr::null_mut()).is_null());
            assert!(tinyasr_session_lang(core::ptr::null()).is_null());
            assert!(tinyasr_file_new(core::ptr::null(), core::ptr::null(), 0, err.as_mut_ptr(), err.len()).is_null());
            tinyasr_file_push(core::ptr::null_mut(), core::ptr::null(), usize::MAX);
            tinyasr_file_finish(core::ptr::null_mut());
            assert!(tinyasr_file_lang(core::ptr::null()).is_null());
            assert!(tinyasr_file_next(core::ptr::null_mut()).is_null());
            assert_eq!(tinyasr_file_progress(core::ptr::null()), -1.0);
            assert_eq!(tinyasr_file_position(core::ptr::null()), -1.0);
            tinyasr_free(core::ptr::null_mut());
            tinyasr_session_free(core::ptr::null_mut());
            tinyasr_file_free(core::ptr::null_mut());
        }
    }
}
