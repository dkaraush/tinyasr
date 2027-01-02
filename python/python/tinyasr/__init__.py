"""On-device speech recognition with tinyasr."""

from .tinyasr import (
    DEFAULT_BEAM,
    DEFAULT_CONTEXT_SCORE,
    SAMPLE_RATE,
    Commit,
    Eou,
    Partial,
    Replace,
    Session,
    TinyASR,
    Transcription,
    Word,
    lid,
    version,
)
from ._hub import lid_from_pretrained, tinyasr_from_pretrained

TinyASR.from_pretrained = staticmethod(tinyasr_from_pretrained)
lid.Model.from_pretrained = staticmethod(lid_from_pretrained)

__all__ = [
    "Commit",
    "DEFAULT_BEAM",
    "DEFAULT_CONTEXT_SCORE",
    "Eou",
    "Partial",
    "Replace",
    "SAMPLE_RATE",
    "Session",
    "TinyASR",
    "Transcription",
    "Word",
    "lid",
    "version",
]
