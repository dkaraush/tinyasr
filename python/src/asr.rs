//! Python wrappers for tinyasr's recognizer: `TinyASR`, `Session`, `Transcription`,
//! plus `Word` and the four event classes.

use std::path::PathBuf;
use std::sync::Arc;

use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyList};

use tinyasr_core::{Event, Files, Models, Options, Session, Transcription, Word as CoreWord};

use crate::audio::{AudioError, audio_arg, audio_source, bytes_arg, decode_input};

fn err(e: impl Into<String>) -> PyErr {
    PyValueError::new_err(e.into())
}

/// Extends the lifetime of the `Models` behind an `Arc`.
///
/// SAFETY: the caller (`PySession` / `PyTranscription`) stores a clone of the same
/// `Arc` in `_models`, declared *after* the borrowing object so it is dropped last,
/// and `Models` lives on the heap (stable address) for as long as the `Arc` exists.
fn static_models(arc: &Arc<Models>) -> &'static Models {
    unsafe { &*(Arc::as_ptr(arc) as *const Models) }
}

/// Wrapper to let `Python::detach` close over a mutable pointer to a `!Send` value.
/// The closure runs synchronously on the same thread; it never crosses threads.
struct SendPtr<T>(*mut T);
// SAFETY: only wrapped around values used inside `Python::detach` on the same thread.
unsafe impl<T> Send for SendPtr<T> {}
impl<T> SendPtr<T> {
    fn get(self) -> *mut T {
        self.0
    }
}

#[pyclass(module = "tinyasr", name = "Word", frozen, get_all, eq)]
#[derive(Clone, PartialEq, Debug)]
pub struct PyWord {
    pub text: String,
    pub start: f32,
    pub end: f32,
    pub join: bool,
}

#[pymethods]
impl PyWord {
    #[new]
    fn new(text: String, start: f32, end: f32, join: bool) -> Self {
        PyWord {
            text,
            start,
            end,
            join,
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "Word(text={:?}, start={}, end={}, join={})",
            self.text, self.start, self.end, self.join
        )
    }
}

fn words_to_py(py: Python<'_>, ws: Vec<CoreWord>) -> PyResult<Vec<Py<PyWord>>> {
    ws.into_iter()
        .map(|w| {
            Py::new(
                py,
                PyWord {
                    text: w.text,
                    start: w.start,
                    end: w.end,
                    join: w.join,
                },
            )
        })
        .collect()
}

#[pyclass(module = "tinyasr", name = "Commit", frozen)]
pub struct PyCommit {
    words: Vec<Py<PyWord>>,
}

#[pymethods]
impl PyCommit {
    #[new]
    fn new(words: Vec<Py<PyWord>>) -> Self {
        PyCommit { words }
    }

    #[getter]
    fn r#type(&self) -> &'static str {
        "commit"
    }

    #[getter]
    fn words(&self, py: Python<'_>) -> Vec<Py<PyWord>> {
        self.words.iter().map(|w| w.clone_ref(py)).collect()
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let list = PyList::new(py, self.words.iter().map(|w| w.clone_ref(py)))?;
        Ok(format!("Commit(words={})", list.repr()?))
    }
}

#[pyclass(module = "tinyasr", name = "Replace", frozen)]
pub struct PyReplace {
    words: Vec<Py<PyWord>>,
}

#[pymethods]
impl PyReplace {
    #[new]
    fn new(words: Vec<Py<PyWord>>) -> Self {
        PyReplace { words }
    }

    #[getter]
    fn r#type(&self) -> &'static str {
        "replace"
    }

    #[getter]
    fn words(&self, py: Python<'_>) -> Vec<Py<PyWord>> {
        self.words.iter().map(|w| w.clone_ref(py)).collect()
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let list = PyList::new(py, self.words.iter().map(|w| w.clone_ref(py)))?;
        Ok(format!("Replace(words={})", list.repr()?))
    }
}

#[pyclass(module = "tinyasr", name = "Partial", frozen)]
pub struct PyPartial {
    open: Vec<Py<PyWord>>,
    tail: Vec<Py<PyWord>>,
}

#[pymethods]
impl PyPartial {
    #[new]
    fn new(open: Vec<Py<PyWord>>, tail: Vec<Py<PyWord>>) -> Self {
        PyPartial { open, tail }
    }

    #[getter]
    fn r#type(&self) -> &'static str {
        "partial"
    }

    #[getter]
    fn open(&self, py: Python<'_>) -> Vec<Py<PyWord>> {
        self.open.iter().map(|w| w.clone_ref(py)).collect()
    }

    #[getter]
    fn tail(&self, py: Python<'_>) -> Vec<Py<PyWord>> {
        self.tail.iter().map(|w| w.clone_ref(py)).collect()
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let open = PyList::new(py, self.open.iter().map(|w| w.clone_ref(py)))?;
        let tail = PyList::new(py, self.tail.iter().map(|w| w.clone_ref(py)))?;
        Ok(format!(
            "Partial(open={}, tail={})",
            open.repr()?,
            tail.repr()?
        ))
    }
}

#[pyclass(module = "tinyasr", name = "Eou", frozen, get_all)]
pub struct PyEou {
    at: f32,
    p: f32,
}

#[pymethods]
impl PyEou {
    #[new]
    fn new(at: f32, p: f32) -> Self {
        PyEou { at, p }
    }

    #[getter]
    fn r#type(&self) -> &'static str {
        "eou"
    }

    fn __repr__(&self) -> String {
        format!("Eou(at={}, p={})", self.at, self.p)
    }
}

fn event_to_py(py: Python<'_>, ev: Event) -> PyResult<Py<PyAny>> {
    match ev {
        Event::Commit(ws) => {
            let words = words_to_py(py, ws)?;
            Ok(Py::new(py, PyCommit { words })?.into_any())
        }
        Event::Replace(ws) => {
            let words = words_to_py(py, ws)?;
            Ok(Py::new(py, PyReplace { words })?.into_any())
        }
        Event::Partial { open, tail } => {
            let open = words_to_py(py, open)?;
            let tail = words_to_py(py, tail)?;
            Ok(Py::new(py, PyPartial { open, tail })?.into_any())
        }
        Event::Eou { at, p } => Ok(Py::new(py, PyEou { at, p })?.into_any()),
    }
}

fn events_to_py(py: Python<'_>, evs: Vec<Event>) -> PyResult<Vec<Py<PyAny>>> {
    evs.into_iter().map(|e| event_to_py(py, e)).collect()
}

fn same_lang(a: &str, b: &str) -> bool {
    a.len() == b.len()
        && a.bytes().zip(b.bytes()).all(|(a, b)| {
            a.eq_ignore_ascii_case(&b) || (matches!(a, b'-' | b'_') && matches!(b, b'-' | b'_'))
        })
}

fn lang_base(code: &str) -> &str {
    code.split(['-', '_']).next().unwrap_or(code)
}

fn find_lang(codes: &[String], lang: &str) -> Option<usize> {
    let want = lang.trim();
    if want.is_empty() || want.contains([',', ';', ' ', '|', '+']) {
        return None;
    }
    codes
        .iter()
        .position(|c| same_lang(c, want))
        .or_else(|| codes.iter().position(|c| same_lang(lang_base(c), want)))
        .or_else(|| {
            let base = lang_base(want);
            codes
                .iter()
                .position(|c| same_lang(c, base) || same_lang(lang_base(c), base))
        })
}

fn lang_err(codes: &[String], lang: &str) -> String {
    let available = codes.join(", ");
    let want = lang.trim();
    let what = if want.is_empty() {
        "no language given"
    } else if want.contains([',', ';', ' ', '|', '+']) {
        "several languages given"
    } else {
        "this model does not have the language given"
    };
    format!("{what}: tinyasr recognizes in exactly one, of this model's: {available}")
}

fn resolve_transcribe_lang(
    models: &Models,
    default: Option<&str>,
    lang: Option<&str>,
) -> PyResult<String> {
    let codes: Vec<String> = models.langs().into_iter().map(str::to_owned).collect();
    if let Some(want) = lang {
        return find_lang(&codes, want)
            .map(|i| codes[i].clone())
            .ok_or_else(|| PyValueError::new_err(lang_err(&codes, want)));
    }
    if let Some(pref) = default {
        if let Some(i) = find_lang(&codes, pref) {
            return Ok(codes[i].clone());
        }
    }
    if codes.len() == 1 {
        return Ok(codes[0].clone());
    }
    if let Some(first) = codes.first() {
        let base = lang_base(first);
        if codes.iter().all(|c| same_lang(lang_base(c), base)) {
            return Ok(first.clone());
        }
    }
    Err(PyValueError::new_err(format!(
        "model recognizes several languages ({}); pass lang='...' or set default_lang",
        codes.join(", ")
    )))
}

fn transcribe_samples(
    models: &Models,
    lang: &str,
    beam: usize,
    samples: &[f32],
) -> Result<Vec<CoreWord>, String> {
    let mut transcription = Transcription::new(models, lang, beam)?;
    let mut words = Vec::new();
    for chunk in samples.chunks(tinyasr_core::SAMPLE_RATE as usize) {
        transcription.push(chunk);
        while let Some(piece) = transcription.next() {
            words.extend(piece);
        }
    }
    transcription.finish();
    while let Some(piece) = transcription.next() {
        words.extend(piece);
    }
    Ok(words)
}

fn join_words(words: &[CoreWord]) -> String {
    let mut out = String::new();
    for w in words {
        if !out.is_empty() && !w.join {
            out.push(' ');
        }
        out.push_str(&w.text);
    }
    out
}

#[pyclass(module = "tinyasr", name = "TinyASR")]
pub struct PyTinyAsr {
    inner: Arc<Models>,
    default_lang: Option<String>,
}

#[pymethods]
impl PyTinyAsr {
    /// Load models from memory (`asr`: uncompressed .tzf, `vad`: silero_vad.onnx).
    #[staticmethod]
    fn from_bytes(
        py: Python<'_>,
        asr: &Bound<'_, PyAny>,
        vad: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let asr = bytes_arg(asr, py, "asr")?;
        let vad = bytes_arg(vad, py, "vad")?;
        let models = py
            .detach(|| {
                Models::load(Files {
                    asr: &asr,
                    vad: &vad,
                })
            })
            .map_err(err)?;
        Ok(PyTinyAsr {
            inner: Arc::new(models),
            default_lang: None,
        })
    }

    /// Load models directly from disk paths (streams the .tzf tensor by tensor).
    #[staticmethod]
    fn from_files(py: Python<'_>, asr_path: PathBuf, vad_path: PathBuf) -> PyResult<Self> {
        let models = py
            .detach(|| Models::load_file(&asr_path, &vad_path))
            .map_err(err)?;
        Ok(PyTinyAsr {
            inner: Arc::new(models),
            default_lang: None,
        })
    }

    /// Bind an optional `tinypar` paragraph model (.tpar bytes, or None to disable).
    #[pyo3(signature = (para=None))]
    fn set_para(&mut self, py: Python<'_>, para: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
        let data = match para {
            Some(obj) => Some(bytes_arg(obj, py, "para")?),
            None => None,
        };
        let models = Arc::get_mut(&mut self.inner).ok_or_else(|| {
            PyRuntimeError::new_err("cannot change models while sessions or transcriptions exist")
        })?;
        py.detach(|| models.set_para(data.as_deref())).map_err(err)
    }

    /// Bind an optional `tinypar` paragraph model from a path (None to disable).
    fn set_para_file(&mut self, py: Python<'_>, path: Option<PathBuf>) -> PyResult<()> {
        let models = Arc::get_mut(&mut self.inner).ok_or_else(|| {
            PyRuntimeError::new_err("cannot change models while sessions or transcriptions exist")
        })?;
        py.detach(|| models.set_para_file(path.as_deref()))
            .map_err(err)
    }

    /// Run bigger steps on up to `threads` threads (1 = only the calling thread).
    fn set_threads(&mut self, threads: usize) -> PyResult<()> {
        let models = Arc::get_mut(&mut self.inner).ok_or_else(|| {
            PyRuntimeError::new_err("cannot change threads while sessions or transcriptions exist")
        })?;
        models.set_threads(threads);
        Ok(())
    }

    /// Language codes of the recognizer, in the model's order.
    #[getter]
    fn languages(&self) -> Vec<String> {
        self.inner.langs().into_iter().map(str::to_owned).collect()
    }

    /// Streaming chunk size of the recognizer, in milliseconds.
    #[getter]
    fn chunk_ms(&self) -> u32 {
        self.inner.chunk_ms()
    }

    /// Language used by `transcribe` / `transcribe_words` when `lang` is omitted.
    #[getter]
    fn default_lang(&self) -> Option<String> {
        self.default_lang.clone()
    }

    #[setter]
    fn set_default_lang(&mut self, lang: Option<&str>) -> PyResult<()> {
        match lang {
            None => {
                self.default_lang = None;
                Ok(())
            }
            Some(want) => {
                let codes: Vec<String> =
                    self.inner.langs().into_iter().map(str::to_owned).collect();
                let Some(i) = find_lang(&codes, want) else {
                    return Err(PyValueError::new_err(lang_err(&codes, want)));
                };
                self.default_lang = Some(codes[i].clone());
                Ok(())
            }
        }
    }

    /// Transcribe an audio file path (WAV, MP3, M4A/MP4, WebM/MKV, OGG or FLAC),
    /// encoded audio bytes, or a 16 kHz float32 buffer in one call.
    ///
    /// `lang` defaults to `default_lang`; `beam=0` uses DEFAULT_BEAM.
    #[pyo3(signature = (audio, *, lang=None, beam=0))]
    fn transcribe(
        &self,
        py: Python<'_>,
        audio: &Bound<'_, PyAny>,
        lang: Option<&str>,
        beam: usize,
    ) -> PyResult<String> {
        let words = self.transcribe_core(py, audio, lang, beam)?;
        Ok(join_words(&words))
    }

    /// Like `transcribe`, but returns the recognized `Word` list.
    #[pyo3(signature = (audio, *, lang=None, beam=0))]
    fn transcribe_words(
        &self,
        py: Python<'_>,
        audio: &Bound<'_, PyAny>,
        lang: Option<&str>,
        beam: usize,
    ) -> PyResult<Vec<Py<PyWord>>> {
        let words = self.transcribe_core(py, audio, lang, beam)?;
        words_to_py(py, words)
    }

    /// Create a live streaming session for exactly one language.
    #[pyo3(signature = (lang, *, beam=0, low_cpu=false, clock=None))]
    fn session(
        &self,
        py: Python<'_>,
        lang: &str,
        beam: usize,
        low_cpu: bool,
        clock: Option<Py<PyAny>>,
    ) -> PyResult<PySession> {
        let arc = self.inner.clone();
        let models = static_models(&arc);
        let mut opt = Options::default();
        if beam > 0 {
            opt.beam = beam;
        }
        opt.low_cpu = low_cpu;
        if let Some(cb) = clock {
            if !cb.bind(py).is_callable() {
                return Err(PyTypeError::new_err("clock must be callable or None"));
            }
            opt.clock = Some(Box::new(move || {
                Python::attach(|py| {
                    cb.call0(py)
                        .ok()
                        .and_then(|v| v.bind(py).extract::<f64>().ok())
                        .unwrap_or(0.0)
                })
            }));
        }
        let session = Session::new(models, lang, opt).map_err(err)?;
        Ok(PySession {
            session,
            _models: arc,
        })
    }

    /// Create a chunked full-context transcription for exactly one language.
    #[pyo3(signature = (lang, *, beam=0))]
    fn transcription(&self, lang: &str, beam: usize) -> PyResult<PyTranscription> {
        let arc = self.inner.clone();
        let models = static_models(&arc);
        let beam = if beam == 0 {
            tinyasr_core::DEFAULT_BEAM
        } else {
            beam
        };
        let transcription = Transcription::new(models, lang, beam).map_err(err)?;
        Ok(PyTranscription {
            transcription,
            _models: arc,
        })
    }

    fn __repr__(&self) -> String {
        format!("TinyASR(languages={:?})", self.languages())
    }
}

impl PyTinyAsr {
    fn transcribe_core(
        &self,
        py: Python<'_>,
        audio: &Bound<'_, PyAny>,
        lang: Option<&str>,
        beam: usize,
    ) -> PyResult<Vec<CoreWord>> {
        let lang =
            resolve_transcribe_lang(self.inner.as_ref(), self.default_lang.as_deref(), lang)?;
        let input = audio_source(audio, py)?;
        let models = self.inner.clone();
        let beam = if beam == 0 {
            tinyasr_core::DEFAULT_BEAM
        } else {
            beam
        };
        py.detach(move || -> Result<Vec<CoreWord>, AudioError> {
            let samples = decode_input(input)?;
            transcribe_samples(&models, &lang, beam, &samples).map_err(AudioError::Core)
        })
        .map_err(AudioError::into_py)
    }
}

#[pyclass(module = "tinyasr", name = "Session", unsendable)]
pub struct PySession {
    // Declaration order matters: `session` borrows `_models` and must drop first.
    session: Session<'static>,
    _models: Arc<Models>,
}

#[pymethods]
impl PySession {
    #[getter]
    fn lang(&self) -> String {
        self.session.lang().to_owned()
    }

    /// Feed 16 kHz mono float32 audio; returns the events produced.
    fn push(&mut self, py: Python<'_>, pcm: &Bound<'_, PyAny>) -> PyResult<Vec<Py<PyAny>>> {
        let samples = audio_arg(pcm, py)?;
        let ptr = SendPtr(&mut self.session as *mut Session<'static>);
        let events = py.detach(move || {
            // SAFETY: runs synchronously on the current thread while `&mut self` is borrowed.
            let session = unsafe { &mut *ptr.get() };
            session.push(&samples)
        });
        events_to_py(py, events)
    }

    /// Signal end of audio: returns the final events (everything final).
    fn finish(&mut self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        let ptr = SendPtr(&mut self.session as *mut Session<'static>);
        let events = py.detach(move || {
            // SAFETY: runs synchronously on the current thread while `&mut self` is borrowed.
            let session = unsafe { &mut *ptr.get() };
            session.finish()
        });
        events_to_py(py, events)
    }

    /// Context biasing from raw text sources (title has highest priority, then caption, then description).
    #[pyo3(signature = (title=None, description=None, caption=None, score=0.0))]
    fn set_context(
        &mut self,
        title: Option<&str>,
        description: Option<&str>,
        caption: Option<&str>,
        score: f32,
    ) {
        let t = title.unwrap_or("");
        let d = description.unwrap_or("");
        let c = caption.unwrap_or("");
        let sources = [(t, 2.0f32), (c, 1.3f32), (d, 1.0f32)];
        self.session.set_context(&sources, score);
    }

    /// Context biasing from explicit hotword phrases (empty clears).
    #[pyo3(signature = (phrases, score=0.0))]
    fn set_context_phrases(&mut self, phrases: Vec<String>, score: f32) {
        let refs: Vec<&str> = phrases.iter().map(String::as_str).collect();
        self.session.set_context_phrases(&refs, score);
    }

    fn __repr__(&self) -> String {
        format!("Session(lang={:?})", self.lang())
    }
}

#[pyclass(module = "tinyasr", name = "Transcription", unsendable)]
pub struct PyTranscription {
    // Declaration order matters: `transcription` borrows `_models` and must drop first.
    transcription: Transcription<'static>,
    _models: Arc<Models>,
}

#[pymethods]
impl PyTranscription {
    #[getter]
    fn lang(&self) -> String {
        self.transcription.lang().to_owned()
    }

    /// Audio length fed so far, in seconds.
    #[getter]
    fn duration(&self) -> f32 {
        self.transcription.duration()
    }

    /// Decoded position, in seconds.
    #[getter]
    fn position(&self) -> f32 {
        self.transcription.position()
    }

    /// Fraction 0..1 of audio pushed so far already decoded.
    #[getter]
    fn progress(&self) -> f32 {
        let d = self.transcription.duration();
        if d > 0.0 {
            (self.transcription.position() / d).min(1.0)
        } else {
            1.0
        }
    }

    /// Append 16 kHz mono float32 audio.
    fn push(&mut self, py: Python<'_>, pcm: &Bound<'_, PyAny>) -> PyResult<()> {
        let samples = audio_arg(pcm, py)?;
        let ptr = SendPtr(&mut self.transcription as *mut Transcription<'static>);
        py.detach(move || {
            // SAFETY: runs synchronously on the current thread while `&mut self` is borrowed.
            let transcription = unsafe { &mut *ptr.get() };
            transcription.push(&samples);
        });
        Ok(())
    }

    /// Signal end of audio so remaining pieces can be drained.
    fn finish(&mut self, py: Python<'_>) {
        let ptr = SendPtr(&mut self.transcription as *mut Transcription<'static>);
        py.detach(move || {
            // SAFETY: runs synchronously on the current thread while `&mut self` is borrowed.
            let transcription = unsafe { &mut *ptr.get() };
            transcription.finish();
        });
    }

    /// Next decoded piece (list of Word), or None if nothing is ready yet / finished.
    fn next(&mut self, py: Python<'_>) -> PyResult<Option<Vec<Py<PyWord>>>> {
        let ptr = SendPtr(&mut self.transcription as *mut Transcription<'static>);
        let piece = py.detach(move || {
            // SAFETY: runs synchronously on the current thread while `&mut self` is borrowed.
            let transcription = unsafe { &mut *ptr.get() };
            transcription.next()
        });
        match piece {
            Some(ws) => Ok(Some(words_to_py(py, ws)?)),
            None => Ok(None),
        }
    }

    /// Context biasing from raw text sources (title has highest priority, then caption, then description).
    #[pyo3(signature = (title=None, description=None, caption=None, score=0.0))]
    fn set_context(
        &mut self,
        title: Option<&str>,
        description: Option<&str>,
        caption: Option<&str>,
        score: f32,
    ) {
        let t = title.unwrap_or("");
        let d = description.unwrap_or("");
        let c = caption.unwrap_or("");
        let sources = [(t, 2.0f32), (c, 1.3f32), (d, 1.0f32)];
        self.transcription.set_context(&sources, score);
    }

    /// Context biasing from explicit hotword phrases (empty clears).
    #[pyo3(signature = (phrases, score=0.0))]
    fn set_context_phrases(&mut self, phrases: Vec<String>, score: f32) {
        let refs: Vec<&str> = phrases.iter().map(String::as_str).collect();
        self.transcription.set_context_phrases(&refs, score);
    }

    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__(&mut self, py: Python<'_>) -> PyResult<Option<Vec<Py<PyWord>>>> {
        self.next(py)
    }

    fn __repr__(&self) -> String {
        format!(
            "Transcription(lang={:?}, position={}, duration={})",
            self.lang(),
            self.position(),
            self.duration()
        )
    }
}
