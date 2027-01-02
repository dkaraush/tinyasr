//! Python bindings for tinyasr (PyO3, abi3-py311).

mod asr;
mod audio;
mod formats;
mod lid_impl;
mod wav;

use pyo3::prelude::*;

/// Library version (API / model format), same as `tinyasr_version()`.
#[pyfunction]
fn version() -> u32 {
    tinyasr_core::version()
}

/// Language identification (tinylid).
#[pymodule]
#[pyo3(submodule)]
mod lid {
    #[pymodule_export]
    use super::lid_impl::PyModel as Model;
}

/// On-device speech recognition with tinyasr.
#[pymodule]
mod tinyasr {
    use pyo3::prelude::*;

    #[pymodule_export]
    use super::version;

    #[pymodule_export]
    use super::lid;

    #[pymodule_export]
    use super::asr::{
        PyCommit as Commit, PyEou as Eou, PyPartial as Partial, PyReplace as Replace,
        PySession as Session, PyTinyAsr as TinyASR, PyTranscription as Transcription,
        PyWord as Word,
    };

    #[pymodule_export]
    const SAMPLE_RATE: u32 = tinyasr_core::SAMPLE_RATE;

    #[pymodule_export]
    const DEFAULT_BEAM: usize = tinyasr_core::DEFAULT_BEAM;

    #[pymodule_export]
    const DEFAULT_CONTEXT_SCORE: f32 = tinyasr_core::DEFAULT_CONTEXT_SCORE;

    /// Make `import tinyasr.lid` work in addition to `from tinyasr import lid`.
    #[pymodule_init]
    fn init(m: &Bound<'_, PyModule>) -> PyResult<()> {
        let py = m.py();
        let lid = m.getattr("lid")?;
        py.import("sys")?
            .getattr("modules")?
            .set_item("tinyasr.lid", lid)?;
        Ok(())
    }
}
