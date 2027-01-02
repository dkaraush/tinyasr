//! Python wrapper for tinylid (spoken language identification).

use std::path::PathBuf;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyIterator};

use tinyasr_core::lid::{self, Mode};

use crate::audio::{AudioError, audio_arg, audio_source, bytes_arg, decode_input, f32_array};

fn err(e: impl Into<String>) -> PyErr {
    PyValueError::new_err(e.into())
}

fn check_rate(rate: u32) -> PyResult<()> {
    if lid::RATES.contains(&rate) {
        Ok(())
    } else {
        Err(PyValueError::new_err(format!(
            "sample_rate {rate} out of range (supported: {}..={} Hz)",
            lid::RATES.start(),
            lid::RATES.end()
        )))
    }
}

fn probs_to_dict<'py>(
    py: Python<'py>,
    model: &lid::Model,
    probs: &[f32],
) -> PyResult<Bound<'py, PyDict>> {
    let langs = model.languages();
    if probs.len() != langs.len() {
        return Err(PyRuntimeError::new_err(
            "unexpected probability count from tinylid",
        ));
    }
    let d = PyDict::new(py);
    for (lang, p) in langs.iter().zip(probs.iter()) {
        d.set_item(lang, *p)?;
    }
    Ok(d)
}

/// Accepts a comma-separated string or any iterable of language codes.
fn lang_list(obj: &Bound<'_, PyAny>) -> PyResult<Vec<String>> {
    if let Ok(s) = obj.extract::<String>() {
        return Ok(s
            .split(',')
            .map(|c| c.trim().to_owned())
            .filter(|c| !c.is_empty())
            .collect());
    }
    let iter = PyIterator::from_object(obj)?;
    let mut out = Vec::new();
    for item in iter {
        out.push(item?.extract::<String>()?);
    }
    Ok(out)
}

#[pyclass(module = "tinyasr.lid", name = "Model")]
pub struct PyModel {
    model: lid::Model,
}

#[pymethods]
impl PyModel {
    /// Load a tinylid model (tinylid.bin) from memory.
    #[staticmethod]
    fn from_bytes(py: Python<'_>, data: &Bound<'_, PyAny>) -> PyResult<Self> {
        let data = bytes_arg(data, py, "tinylid model")?;
        let model = py.detach(|| lid::Model::from_bytes(&data)).map_err(err)?;
        Ok(PyModel { model })
    }

    /// Load a tinylid model (tinylid.bin) from a file path.
    #[staticmethod]
    fn from_file(py: Python<'_>, path: PathBuf) -> PyResult<Self> {
        let model = py.detach(|| lid::Model::from_file(&path)).map_err(err)?;
        Ok(PyModel { model })
    }

    /// Language codes of the model, in the model's order.
    #[getter]
    fn languages(&self) -> Vec<String> {
        self.model.languages().to_vec()
    }

    /// Whether a Silero VAD has been attached (`speech` and VAD-filtered `detect` work).
    #[getter]
    fn has_vad(&self) -> bool {
        self.model.has_vad()
    }

    /// Attach Silero VAD (silero_vad.onnx bytes) for speech-only detection.
    fn set_vad(&mut self, py: Python<'_>, data: &Bound<'_, PyAny>) -> PyResult<()> {
        let data = bytes_arg(data, py, "vad")?;
        py.detach(|| self.model.set_vad(&data)).map_err(err)
    }

    /// Attach Silero VAD from a file path.
    fn set_vad_file(&mut self, py: Python<'_>, path: PathBuf) -> PyResult<()> {
        let data =
            std::fs::read(&path).map_err(|e| PyValueError::new_err(format!("vad file: {e}")))?;
        py.detach(|| self.model.set_vad(&data)).map_err(err)
    }

    /// Use up to `threads` threads in `predict_parallel` / `detect`.
    fn set_threads(&mut self, threads: usize) {
        self.model.set_threads(threads);
    }

    /// Language probabilities for audio at `sample_rate` Hz: dict {code: probability}.
    #[pyo3(signature = (audio, *, sample_rate=16000, exact=false))]
    fn predict<'py>(
        &self,
        py: Python<'py>,
        audio: &Bound<'_, PyAny>,
        sample_rate: u32,
        exact: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let samples = audio_arg(audio, py)?;
        check_rate(sample_rate)?;
        let mode = if exact { Mode::Exact } else { Mode::Fast };
        let probs = py.detach(|| self.model.predict_resampled(&samples, sample_rate, mode));
        probs_to_dict(py, &self.model, &probs)
    }

    /// Like `predict`, using the threads allowed by `set_threads`.
    #[pyo3(signature = (audio, *, sample_rate=16000, exact=false))]
    fn predict_parallel<'py>(
        &self,
        py: Python<'py>,
        audio: &Bound<'_, PyAny>,
        sample_rate: u32,
        exact: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let samples = audio_arg(audio, py)?;
        check_rate(sample_rate)?;
        let mode = if exact { Mode::Exact } else { Mode::Fast };
        let probs = py.detach(|| {
            self.model
                .predict_resampled_parallel(&samples, sample_rate, mode)
        });
        probs_to_dict(py, &self.model, &probs)
    }

    /// Limit probabilities to the languages the host can use.
    ///
    /// `probs` is a {code: probability} dict (as returned by `predict`); `langs` is a
    /// comma-separated string or an iterable of codes. Returns a new dict in model order.
    fn restrict<'py>(
        &self,
        py: Python<'py>,
        probs: &Bound<'_, PyDict>,
        langs: &Bound<'_, PyAny>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let mut p = Vec::with_capacity(self.model.languages().len());
        for code in self.model.languages() {
            let v = probs.get_item(code)?.ok_or_else(|| {
                PyValueError::new_err(format!("missing language {code:?} in probs"))
            })?;
            p.push(v.extract::<f32>()?);
        }
        let allowed = lang_list(langs)?;
        let refs: Vec<&str> = allowed.iter().map(String::as_str).collect();
        let out = self.model.restrict(&p, &refs);
        probs_to_dict(py, &self.model, &out)
    }

    /// Identify which of `candidates` is spoken in 16 kHz mono audio.
    ///
    /// `audio` may be an audio file path (WAV, MP3, M4A/MP4, WebM/MKV, OGG or FLAC),
    /// encoded audio bytes, or a float32 buffer.
    /// `candidates`: comma-separated string or iterable of codes; None/empty means
    /// every language of the model. Returns (code, probability) or None.
    #[pyo3(signature = (audio, candidates=None))]
    fn detect(
        &self,
        py: Python<'_>,
        audio: &Bound<'_, PyAny>,
        candidates: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Option<(String, f32)>> {
        let input = audio_source(audio, py)?;
        let owned = match candidates {
            Some(c) => lang_list(c)?,
            None => Vec::new(),
        };
        let r = py
            .detach(move || -> Result<Option<(String, f32)>, AudioError> {
                let samples = decode_input(input)?;
                let refs: Vec<&str> = owned.iter().map(String::as_str).collect();
                Ok(self.model.detect(&samples, &refs))
            })
            .map_err(AudioError::into_py)?;
        Ok(r)
    }

    /// Keep only the speech (as Silero VAD hears it) from 16 kHz mono audio.
    fn speech<'py>(
        &self,
        py: Python<'py>,
        audio: &Bound<'_, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        if !self.model.has_vad() {
            return Err(PyRuntimeError::new_err(
                "no VAD set: call set_vad or set_vad_file first",
            ));
        }
        let samples = audio_arg(audio, py)?;
        let out = py
            .detach(|| self.model.speech(&samples))
            .ok_or_else(|| PyRuntimeError::new_err("no VAD set"))?;
        f32_array(py, &out)
    }

    /// Whisper log-mel of the first 30 s: flat array('f') of 80*3000 values (mel-major).
    #[pyo3(signature = (audio, *, sample_rate=16000))]
    fn log_mel<'py>(
        &self,
        py: Python<'py>,
        audio: &Bound<'_, PyAny>,
        sample_rate: u32,
    ) -> PyResult<Bound<'py, PyAny>> {
        let samples = audio_arg(audio, py)?;
        check_rate(sample_rate)?;
        let mel = py.detach(|| {
            let first = lid::first_30s(&samples, sample_rate);
            let resampled = lid::resample(first, sample_rate, lid::SAMPLE_RATE);
            self.model.log_mel_30s(&resampled)
        });
        f32_array(py, &mel)
    }

    fn __repr__(&self) -> String {
        format!(
            "lid.Model(languages={}, has_vad={})",
            self.model.languages().len(),
            self.has_vad()
        )
    }
}
