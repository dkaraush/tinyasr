//! Helpers for moving audio and model bytes between Python and tinyasr.

use std::path::PathBuf;

use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyFileNotFoundError, PyOSError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyString};

/// An audio argument accepted by `TinyASR.transcribe`: a file path, encoded audio bytes,
/// or raw 16 kHz f32 PCM.
pub enum AudioInput {
    Path(PathBuf),
    Bytes(Vec<u8>),
    Pcm(Vec<f32>),
}

/// Copies a Python bytes-like object into a `Vec<u8>`.
pub fn bytes_arg(obj: &Bound<'_, PyAny>, py: Python<'_>, what: &str) -> PyResult<Vec<u8>> {
    let buf = PyBuffer::<u8>::get(obj).map_err(|_| {
        PyTypeError::new_err(format!(
            "{what}: expected a bytes-like object (bytes, bytearray, memoryview)"
        ))
    })?;
    buf.to_vec(py)
        .map_err(|_| PyValueError::new_err(format!("{what}: could not read buffer")))
}

/// Copies a Python float32 buffer (numpy ndarray, array('f'), memoryview, ...) into a `Vec<f32>`.
pub fn audio_arg(obj: &Bound<'_, PyAny>, py: Python<'_>) -> PyResult<Vec<f32>> {
    let buf = PyBuffer::<f32>::get(obj).map_err(|_| {
        PyTypeError::new_err(
            "audio: expected a float32 buffer (numpy.ndarray dtype=float32, array('f'), memoryview)",
        )
    })?;
    buf.to_vec(py)
        .map_err(|_| PyValueError::new_err("audio: could not read float32 buffer"))
}

/// Interprets a path, encoded audio bytes-like object, or 16 kHz float32 buffer.
pub fn audio_source(obj: &Bound<'_, PyAny>, py: Python<'_>) -> PyResult<AudioInput> {
    if obj.is_instance_of::<PyString>() || obj.hasattr("__fspath__")? {
        let path = obj
            .extract::<PathBuf>()
            .map_err(|_| PyTypeError::new_err("audio: expected a path string or os.PathLike"))?;
        return Ok(AudioInput::Path(path));
    }
    if let Ok(buf) = PyBuffer::<f32>::get(obj) {
        if let Ok(samples) = buf.to_vec(py) {
            return Ok(AudioInput::Pcm(samples));
        }
    }
    if let Ok(buf) = PyBuffer::<u8>::get(obj) {
        if let Ok(data) = buf.to_vec(py) {
            return Ok(AudioInput::Bytes(data));
        }
    }
    Err(PyTypeError::new_err(
        "audio: expected an audio file path, encoded audio bytes, or a float32 16 kHz buffer",
    ))
}

/// Error raised while reading or decoding an `AudioInput`.
pub(crate) enum AudioError {
    Io { path: PathBuf, err: std::io::Error },
    Format(String),
    Core(String),
}

impl AudioError {
    pub(crate) fn into_py(self) -> PyErr {
        match self {
            AudioError::Io { path, err } if err.kind() == std::io::ErrorKind::NotFound => {
                PyFileNotFoundError::new_err(format!("audio file not found: {}", path.display()))
            }
            AudioError::Io { path, err } => {
                PyOSError::new_err(format!("cannot read audio file {}: {err}", path.display()))
            }
            AudioError::Format(msg) | AudioError::Core(msg) => PyValueError::new_err(msg),
        }
    }
}

fn decode_bytes(data: &[u8], extension: Option<&str>) -> Result<Vec<f32>, AudioError> {
    if data.len() >= 12 && &data[..4] == b"RIFF" && &data[8..12] == b"WAVE" {
        crate::wav::decode(data).map_err(AudioError::Format)
    } else {
        crate::formats::decode(data, extension).map_err(AudioError::Format)
    }
}

/// Turns a path, encoded audio bytes, or float32 PCM buffer into mono 16 kHz samples.
pub(crate) fn decode_input(input: AudioInput) -> Result<Vec<f32>, AudioError> {
    match input {
        AudioInput::Path(path) => {
            let data = match std::fs::read(&path) {
                Ok(data) => data,
                Err(err) => return Err(AudioError::Io { path, err }),
            };
            let extension = path.extension().and_then(|ext| ext.to_str());
            decode_bytes(&data, extension)
        }
        AudioInput::Bytes(data) => decode_bytes(&data, None),
        AudioInput::Pcm(samples) => Ok(samples),
    }
}

/// Builds a Python `array.array('f')` from samples (no numpy dependency).
pub fn f32_array<'py>(py: Python<'py>, data: &[f32]) -> PyResult<Bound<'py, PyAny>> {
    let module = py.import("array")?;
    let arr = module.getattr("array")?.call1(("f",))?;
    let mut raw = Vec::with_capacity(data.len() * 4);
    for x in data {
        raw.extend_from_slice(&x.to_ne_bytes());
    }
    arr.call_method1("frombytes", (PyBytes::new(py, &raw),))?;
    Ok(arr)
}
