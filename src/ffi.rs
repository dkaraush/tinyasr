//! C ABI (include/tinyasr.h). JSON results are owned by the object until its next call.
//! Structured results are borrowed during the callback.
#![allow(unsafe_code)]

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;
use core::ffi::{c_char, CStr};

use crate::{Event, Files, Models, Options, Session, Transcription, Word};

pub struct CSession {
    m: &'static Models,
    s: Session<'static>,
    out: Vec<u8>,
}

pub struct CFile {
    m: &'static Models,
    f: Transcription<'static>,
    out: Vec<u8>,
}

/// # Safety: p is null or points to n bytes.
unsafe fn bytes<'a>(p: *const u8, n: usize) -> Option<&'a [u8]> {
    if p.is_null() { None } else { Some(unsafe { core::slice::from_raw_parts(p, n) }) }
}

/// n samples at p; null (or n = 0): none.
/// # Safety: p is null or points to n floats.
unsafe fn samples<'a>(p: *const f32, n: usize) -> &'a [f32] {
    if p.is_null() || n == 0 { &[] } else { unsafe { core::slice::from_raw_parts(p, n) } }
}

/// A string (null or not UTF-8: empty).
/// # Safety: p is null or a NUL-terminated string.
unsafe fn text<'a>(p: *const c_char) -> &'a str {
    if p.is_null() {
        return "";
    }
    unsafe { CStr::from_ptr(p) }.to_str().unwrap_or("")
}

/// The reason of a failure, NUL-terminated, cut to fit (at a character's start).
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
        core::ptr::copy_nonoverlapping(e.as_ptr(), err as *mut u8, n);
        *err.add(n) = 0;
    }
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

/// Borrowed views for the duration of one C callback. Only the word descriptors are copied.
#[repr(C)]
pub struct CWord {
    text: *const c_char,
    length: usize,
    start: f32,
    end: f32,
    join: i32,
}

#[repr(u32)]
pub enum CEventKind {
    Commit = 1,
    Partial = 2,
    Replace = 3,
    Eou = 4,
}

#[repr(C)]
pub struct CEvent {
    kind: CEventKind,
    words: *const CWord,
    count: usize,
    open_count: usize,
    at: f32,
    p: f32,
}

pub type EventCallback = unsafe extern "C" fn(user: *mut core::ffi::c_void, event: *const CEvent);

unsafe fn emit_events(events: &[Event], emit: EventCallback, user: *mut core::ffi::c_void) {
    let mut words = Vec::new();
    for event in events {
        let (kind, first, tail, at, p): (_, &[Word], &[Word], _, _) = match event {
            Event::Commit(ws) => (CEventKind::Commit, ws, &[], 0.0, 0.0),
            Event::Partial { open, tail } => (CEventKind::Partial, open, tail, 0.0, 0.0),
            Event::Replace(ws) => (CEventKind::Replace, ws, &[], 0.0, 0.0),
            Event::Eou { at, p } => (CEventKind::Eou, &[], &[], *at, *p),
        };
        words.clear();
        words.extend(first.iter().chain(tail).map(|w| CWord {
            text: w.text.as_ptr().cast(),
            length: w.text.len(),
            start: w.start,
            end: w.end,
            join: w.join as i32,
        }));
        let e = CEvent {
            open_count: if matches!(kind, CEventKind::Partial) { first.len() } else { 0 },
            kind,
            words: if words.is_empty() { core::ptr::null() } else { words.as_ptr() },
            count: words.len(),
            at,
            p,
        };
        // SAFETY: the event, descriptors and source strings outlive the synchronous callback.
        unsafe { emit(user, &e) };
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_session_push_events(
    s: *mut CSession, pcm: *const f32, n: usize, emit: Option<EventCallback>, user: *mut core::ffi::c_void,
) {
    // SAFETY: same inputs as tinyasr_session_push, with the caller's callback and user pointer.
    if let (Some(s), Some(emit)) = (unsafe { s.as_mut() }, emit) {
        unsafe { emit_events(&s.s.push(samples(pcm, n)), emit, user) };
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_session_finish_events(
    s: *mut CSession, emit: Option<EventCallback>, user: *mut core::ffi::c_void,
) {
    // SAFETY: s is null or a live session. The caller supplies the callback and user pointer.
    if let (Some(s), Some(emit)) = (unsafe { s.as_mut() }, emit) {
        unsafe { emit_events(&s.s.finish(), emit, user) };
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_file_next_event(
    f: *mut CFile, emit: Option<EventCallback>, user: *mut core::ffi::c_void,
) -> i32 {
    // SAFETY: f is null or a live file. The caller supplies the callback and user pointer.
    if let (Some(f), Some(emit)) = (unsafe { f.as_mut() }, emit) {
        if let Some(ws) = f.f.next() {
            unsafe { emit_events(&[Event::Commit(ws)], emit, user) };
            return 1;
        }
    }
    0
}

/// Version of the library (its API and the model files it reads).
#[unsafe(no_mangle)]
pub extern "C" fn tinyasr_version() -> u32 {
    crate::version()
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
    let r = (|| {
        // SAFETY: the caller passes valid (pointer, length) pairs.
        let f = unsafe {
            Files {
                asr: bytes(asr, asr_len).ok_or("no recognizer model")?,
                vad: bytes(vad, vad_len).ok_or("no VAD model")?,
            }
        };
        Models::load(f)
    })();
    match r {
        Ok(m) => Box::into_raw(Box::new(m)),
        Err(e) => {
            // SAFETY: err is null or has err_len bytes.
            unsafe { put_err(e, err, err_len) };
            core::ptr::null_mut()
        }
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
    let r = (|| {
        // SAFETY: caller passes null or NUL-terminated UTF-8 path strings.
        let asr = unsafe { text(asr_path) };
        let vad = unsafe { text(vad_path) };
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
            // SAFETY: err is null or has err_len bytes.
            unsafe { put_err(e, err, err_len) };
            core::ptr::null_mut()
        }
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
    // SAFETY: m is null or came from tinyasr_load / tinyasr_load_file.
    let Some(m) = (unsafe { m.as_mut() }) else {
        return 0;
    };
    // SAFETY: caller passes null or a NUL-terminated path string.
    let p = unsafe { text(para_path) };
    let path = if p.is_empty() { None } else { Some(std::path::Path::new(p)) };
    match m.set_para_file(path) {
        Ok(()) => 1,
        Err(e) => {
            // SAFETY: err is null or has err_len bytes.
            unsafe { put_err(e, err, err_len) };
            0
        }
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
    // SAFETY: m is null or came from tinyasr_load, and no session or file uses it at the moment.
    let Some(m) = (unsafe { m.as_mut() }) else {
        return 0;
    };
    // SAFETY: caller passes valid (pointer, length) pair or null.
    let data = unsafe { bytes(para, para_len) }.filter(|b| !b.is_empty());
    match m.set_para(data) {
        Ok(()) => 1,
        Err(e) => {
            // SAFETY: err is null or has err_len bytes.
            unsafe { put_err(e, err, err_len) };
            0
        }
    }
}

/// Free models (after every session / file using them).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_free(m: *mut Models) {
    if !m.is_null() {
        // SAFETY: m came from tinyasr_load.
        drop(unsafe { Box::from_raw(m) });
    }
}

/// Run the bigger steps on up to `threads` threads (0, 1: only the calling one). See `Models::set_threads`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_set_threads(m: *mut Models, threads: u32) {
    // SAFETY: m is null or came from tinyasr_load, and no session or file uses it at the moment.
    #[cfg(feature = "std")]
    if let Some(m) = unsafe { m.as_mut() } {
        m.set_threads(threads as usize);
    }
    #[cfg(not(feature = "std"))]
    let _ = (m, threads);
}

/// A task of a parallel step: the host's parallel-for calls it with `ctx` and each index.
pub type Task = unsafe extern "C" fn(ctx: *mut core::ffi::c_void, i: usize);
/// The host's parallel-for: call `task(ctx, i)` for every i in 0..n (any threads, any order, possibly at the same time),
/// return when all have finished.
pub type ParallelFor = unsafe extern "C" fn(user: *mut core::ffi::c_void, n: usize, task: Task, ctx: *mut core::ffi::c_void);

/// The host's `user` pointer, handed back to its parallel-for from whichever thread runs a step.
#[cfg(feature = "std")]
struct User(*mut core::ffi::c_void);
// SAFETY: the host promises its parallel-for may be called from any thread (tinyasr.h).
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

/// Run the bigger steps through the host's parallel-for (`threads`: how many it runs at once); NULL: one thread.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_set_parallel_for(m: *mut Models, f: Option<ParallelFor>, user: *mut core::ffi::c_void, threads: u32) {
    // SAFETY: m is null or came from tinyasr_load, and no session or file uses it at the moment.
    #[cfg(feature = "std")]
    if let Some(m) = unsafe { m.as_mut() } {
        let Some(f) = f else {
            m.set_threads(1);
            return;
        };
        let user = User(user);
        m.set_parallel_for(threads as usize, move |n, task: &(dyn Fn(usize) + Sync)| {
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
    let _ = (m, f, user, threads);
}

/// Streaming chunk of the recognizer (ms).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_chunk_ms(m: *const Models) -> u32 {
    // SAFETY: m is null or came from tinyasr_load.
    unsafe { m.as_ref() }.map_or(0, |m| m.chunk_ms())
}

/// How many languages the model has.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_lang_count(m: *const Models) -> u32 {
    // SAFETY: m is null or came from tinyasr_load.
    unsafe { m.as_ref() }.map_or(0, |m| m.asr.langs.len() as u32)
}

/// The code of the model's i-th language ("en", "uz_cyrillic", ...; valid while the models are loaded), or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_lang(m: *const Models, i: u32) -> *const c_char {
    // SAFETY: m is null or came from tinyasr_load.
    unsafe { m.as_ref() }.and_then(|m| m.asr.langs.get(i as usize)).map_or(core::ptr::null(), |l| l.code0.as_ptr() as *const c_char)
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
    // SAFETY: m is null or came from tinyasr_load and outlives the session (the caller's contract).
    let Some(m): Option<&'static Models> = (unsafe { m.as_ref() }) else {
        return core::ptr::null_mut();
    };
    let mut opt = Options::default();
    if beam > 0 {
        opt.beam = beam as usize;
    }
    opt.low_cpu = low_cpu != 0;
    if let Some(c) = clock {
        opt.clock = Some(Box::new(move || c()));
    }
    // SAFETY: lang is null or NUL-terminated; err is null or has err_len bytes.
    match Session::new(m, unsafe { text(lang) }, opt) {
        Ok(s) => Box::into_raw(Box::new(CSession { m, s, out: Vec::new() })),
        Err(e) => {
            unsafe { put_err(&e, err, err_len) };
            core::ptr::null_mut()
        }
    }
}

/// Feed n samples (16 kHz); returns the events (JSON array).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_session_push(s: *mut CSession, pcm: *const f32, n: usize) -> *const c_char {
    // SAFETY: s is null or came from tinyasr_session_new; pcm is null or points to n floats.
    let Some(s) = (unsafe { s.as_mut() }) else {
        return core::ptr::null();
    };
    let e = events_json(&s.s.push(unsafe { samples(pcm, n) }));
    put(&mut s.out, &e)
}

/// End of audio: the last events (everything final).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_session_finish(s: *mut CSession) -> *const c_char {
    // SAFETY: s is null or came from tinyasr_session_new.
    let Some(s) = (unsafe { s.as_mut() }) else {
        return core::ptr::null();
    };
    let e = events_json(&s.s.finish());
    put(&mut s.out, &e)
}

/// The session's language code (valid while the models are loaded).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_session_lang(s: *const CSession) -> *const c_char {
    // SAFETY: s is null or came from tinyasr_session_new.
    unsafe { s.as_ref() }.map_or(core::ptr::null(), |s| lang_str(s.m, s.s.lang()))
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
    // SAFETY: s is null or came from tinyasr_session_new; strings are null or NUL-terminated UTF-8.
    let Some(s) = (unsafe { s.as_mut() }) else {
        return;
    };
    let (t, d, c) = unsafe { (text(title), text(description), text(caption)) };
    let sources = [(t, 2.0f32), (c, 1.3f32), (d, 1.0f32)];
    s.s.set_context(&sources, score);
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_session_free(s: *mut CSession) {
    if !s.is_null() {
        // SAFETY: s came from tinyasr_session_new.
        drop(unsafe { Box::from_raw(s) });
    }
}

/// A recorded file, fed in chunks (16 kHz mono float) via `tinyasr_file_push` and ended with `tinyasr_file_finish`.
/// `lang` (exactly one), `beam` and `err` as for sessions.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_file_new(m: *const Models, lang: *const c_char, beam: u32, err: *mut c_char, err_len: usize) -> *mut CFile {
    // SAFETY: m is null or came from tinyasr_load and outlives the file.
    let Some(m): Option<&'static Models> = (unsafe { m.as_ref() }) else {
        return core::ptr::null_mut();
    };
    let beam = if beam > 0 { beam as usize } else { crate::DEFAULT_BEAM };
    // SAFETY: lang is null or NUL-terminated; err is null or has err_len bytes.
    match Transcription::new(m, unsafe { text(lang) }, beam) {
        Ok(f) => Box::into_raw(Box::new(CFile { m, f, out: Vec::new() })),
        Err(e) => {
            unsafe { put_err(&e, err, err_len) };
            core::ptr::null_mut()
        }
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
    // SAFETY: f is null or came from tinyasr_file_new; strings are null or NUL-terminated UTF-8.
    let Some(f) = (unsafe { f.as_mut() }) else {
        return;
    };
    let (t, d, c) = unsafe { (text(title), text(description), text(caption)) };
    let sources = [(t, 2.0f32), (c, 1.3f32), (d, 1.0f32)];
    f.f.set_context(&sources, score);
}

/// Append `n` samples (16 kHz mono float) to the file transcription.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_file_push(f: *mut CFile, pcm: *const f32, n: usize) {
    // SAFETY: f is null or came from tinyasr_file_new; pcm is null or points to n floats.
    if let Some(f) = unsafe { f.as_mut() } {
        f.f.push(unsafe { samples(pcm, n) });
    }
}

/// Signal end-of-audio so `tinyasr_file_next` flushes the remaining pieces.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_file_finish(f: *mut CFile) {
    // SAFETY: f is null or came from tinyasr_file_new.
    if let Some(f) = unsafe { f.as_mut() } {
        f.f.finish();
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_file_lang(f: *const CFile) -> *const c_char {
    // SAFETY: f is null or came from tinyasr_file_new.
    unsafe { f.as_ref() }.map_or(core::ptr::null(), |f| lang_str(f.m, f.f.lang()))
}

/// The next piece's final words (JSON array of {"text", "start", "end"}), or null when more audio is needed
/// (before `tinyasr_file_finish`) or when all pieces have been emitted (after `tinyasr_file_finish`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_file_next(f: *mut CFile) -> *const c_char {
    // SAFETY: f is null or came from tinyasr_file_new.
    let Some(f) = (unsafe { f.as_mut() }) else {
        return core::ptr::null();
    };
    match f.f.next() {
        Some(ws) => {
            let mut o = String::new();
            words(&ws, &mut o);
            put(&mut f.out, &o)
        }
        None => core::ptr::null(),
    }
}

/// How far the file is recognized (0..1 of audio pushed so far); -1 for null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_file_progress(f: *const CFile) -> f32 {
    // SAFETY: f is null or came from tinyasr_file_new.
    let Some(f) = (unsafe { f.as_ref() }) else {
        return -1.0;
    };
    let f = &f.f;
    if f.duration() > 0.0 { (f.position() / f.duration()).min(1.0) } else { 1.0 }
}

/// Current decoded position in seconds; -1 for null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_file_position(f: *const CFile) -> f32 {
    // SAFETY: f is null or came from tinyasr_file_new.
    unsafe { f.as_ref() }.map_or(-1.0, |f| f.f.position())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_file_free(f: *mut CFile) {
    if !f.is_null() {
        // SAFETY: f came from tinyasr_file_new.
        drop(unsafe { Box::from_raw(f) });
    }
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

    #[test]
    fn callback_preserves_events() {
        unsafe extern "C" fn collect(user: *mut core::ffi::c_void, event: *const CEvent) {
            // SAFETY: user points to the output vector below. Copy the borrowed data during the call.
            let out = unsafe { &mut *user.cast::<Vec<Event>>() };
            let e = unsafe { &*event };
            let mut words = Vec::new();
            for i in 0..e.count {
                let w = unsafe { &*e.words.add(i) };
                let bytes = unsafe { core::slice::from_raw_parts(w.text.cast(), w.length) };
                words.push(Word {
                    text: String::from_utf8_lossy(bytes).into_owned(),
                    start: w.start,
                    end: w.end,
                    join: w.join != 0,
                });
            }
            out.push(match e.kind {
                CEventKind::Commit => Event::Commit(words),
                CEventKind::Replace => Event::Replace(words),
                CEventKind::Partial => Event::Partial { tail: words.split_off(e.open_count), open: words },
                CEventKind::Eou => Event::Eou { at: e.at, p: e.p },
            });
        }

        let a = Word { text: "a\0b".into(), start: 0.125, end: 0.375, join: false };
        let b = Word { text: "字".into(), start: 0.4, end: 0.9, join: true };
        let events = [
            Event::Partial { open: vec![a.clone()], tail: vec![b.clone()] },
            Event::Commit(vec![a.clone(), b.clone()]),
            Event::Partial { open: vec![], tail: vec![] },
            Event::Eou { at: 0.9375, p: 0.8765 },
            Event::Replace(vec![a, b]),
        ];
        let mut out = Vec::<Event>::new();
        unsafe { emit_events(&events, collect, (&mut out as *mut Vec<Event>).cast()) };
        assert_eq!(out, events);
    }
}
