import array
import gc
import gzip
import importlib
import io
import shutil
import struct
import wave
from pathlib import Path

import numpy as np
import pytest

import tinyasr
from tinyasr import Commit, Eou, Partial, Replace, TinyASR, Word, lid

MODELS = Path(__file__).resolve().parents[2] / "models"
FIXTURES = Path(__file__).resolve().parent / "fixtures"


def wav_pcm16(samples, *, rate=16000, channels=1) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(struct.pack(f"<{len(samples)}h", *samples))
    return buf.getvalue()


def wav_ieee_float(samples, *, rate=16000) -> bytes:
    raw = struct.pack(f"<{len(samples)}f", *samples)
    fmt = struct.pack("<HHIIHH", 3, 1, rate, rate * 4, 4, 32)
    body = b"fmt " + struct.pack("<I", len(fmt)) + fmt
    body += b"data" + struct.pack("<I", len(raw)) + raw
    return b"RIFF" + struct.pack("<I", 4 + len(body)) + b"WAVE" + body


def wav_pcm24(samples, *, rate=16000) -> bytes:
    raw = b"".join(int(v).to_bytes(3, "little", signed=True) for v in samples)
    fmt = struct.pack("<HHIIHH", 1, 1, rate, rate * 3, 3, 24)
    body = b"fmt " + struct.pack("<I", len(fmt)) + fmt
    body += b"data" + struct.pack("<I", len(raw)) + raw
    return b"RIFF" + struct.pack("<I", 4 + len(body)) + b"WAVE" + body


@pytest.fixture(scope="session")
def model_files(tmp_path_factory):
    needed = [
        "tinylid.bin",
        "silero_vad.onnx",
        "en-km.tzf",
        "en-es-it-pt.tzf",
        "tinypar.tpar",
    ]
    out = tmp_path_factory.mktemp("models")
    for name in needed:
        gz = MODELS / f"{name}.gz"
        if not gz.exists():
            pytest.skip(f"missing model file {gz}")
        with gzip.open(gz, "rb") as src, open(out / name, "wb") as dst:
            shutil.copyfileobj(src, dst)
    return out


def test_module_and_types():
    assert tinyasr.version() == 10
    assert tinyasr.SAMPLE_RATE == 16000
    assert tinyasr.DEFAULT_BEAM == 4
    assert isinstance(tinyasr.DEFAULT_CONTEXT_SCORE, float)
    assert tinyasr.lid is importlib.import_module("tinyasr.lid")
    assert lid.Model.__module__ == "tinyasr.lid"
    assert TinyASR.__module__ == "tinyasr"

    w = Word("hola", 0.5, 1.0, False)
    assert (w.text, w.start, w.end, w.join) == ("hola", 0.5, 1.0, False)
    assert w == Word("hola", 0.5, 1.0, False)
    assert w != Word("hola", 0.5, 1.0, True)
    assert "hola" in repr(w)

    events = [
        (Commit([w]), "commit"),
        (Replace([w]), "replace"),
        (Partial([w], []), "partial"),
        (Eou(3.0, 0.9), "eou"),
    ]
    for ev, kind in events:
        assert ev.type == kind
        assert kind in repr(ev).lower()

    assert Commit([w]).words == [w]
    assert Partial([w], []).open == [w]
    assert Partial([w], []).tail == []
    assert Eou(3.0, 0.9).at == 3.0


def test_tinyasr_load_errors(model_files):
    with pytest.raises(ValueError):
        TinyASR.from_bytes(b"bad", b"bad")
    with pytest.raises(ValueError):
        TinyASR.from_files("/nonexistent.tzf", "/nonexistent.onnx")
    with pytest.raises(TypeError):
        TinyASR.from_bytes("not bytes", "not bytes")


def test_lid(model_files):
    m = lid.Model.from_file(str(model_files / "tinylid.bin"))
    assert m.languages
    assert len(m.languages) == len(set(m.languages))
    assert not m.has_vad
    assert len(lid.Model.from_bytes((model_files / "tinylid.bin").read_bytes()).languages) == len(
        m.languages
    )

    audio = np.zeros(16000, dtype=np.float32)
    probs = m.predict(audio)
    assert list(probs) == m.languages
    assert abs(sum(probs.values()) - 1.0) < 1e-4
    assert m.predict_parallel(audio, exact=True) == m.predict(audio, exact=True)

    restricted = m.restrict(probs, "en, km")
    assert list(restricted) == m.languages
    assert abs(sum(restricted.values()) - 1.0) < 1e-4
    assert m.restrict(probs, ["en", "km"]) == restricted

    lang, p = m.detect(audio, ["en", "km"])
    assert lang in {"en", "km"}
    assert 0.0 <= p <= 1.0
    lang_all, _ = m.detect(audio)
    assert lang_all in m.languages

    with pytest.raises(RuntimeError):
        m.speech(audio)

    m.set_vad((model_files / "silero_vad.onnx").read_bytes())
    assert m.has_vad
    speech = m.speech(audio)
    assert isinstance(speech, array.array)
    assert speech.typecode == "f"
    assert len(speech) <= len(audio)

    mel = m.log_mel(audio)
    assert isinstance(mel, array.array)
    assert len(mel) == 80 * 3000
    assert len(m.log_mel(np.zeros(8000, dtype=np.float32), sample_rate=8000)) == 80 * 3000

    with pytest.raises(ValueError):
        m.predict(audio, sample_rate=10)
    with pytest.raises(TypeError):
        m.predict([0.0, 0.0])
    with pytest.raises(ValueError):
        m.restrict({"en": 1.0}, "en")


def test_resolve_model_aliases():
    from tinyasr._hub import resolve_model

    assert resolve_model("es") == "en-es-it-pt"
    assert resolve_model("ES") == "en-es-it-pt"
    assert resolve_model("es-ES") == "en-es-it-pt"
    assert resolve_model("pt_BR") == "en-es-it-pt"
    assert resolve_model("fr") == "fr-de"
    assert resolve_model("fr-de") == "fr-de"
    assert resolve_model("en-km.tzf.gz") == "en-km"
    assert resolve_model("zh-CN") == "zh"
    assert resolve_model("en") == "en-ru-uk"
    assert resolve_model("nb") == "nl-sv-no-da-is-af"
    with pytest.raises(ValueError):
        resolve_model("xx")
    with pytest.raises(ValueError):
        resolve_model("")


def test_from_pretrained_local(tmp_path):
    asr = TinyASR.from_pretrained("es", models_dir=MODELS)
    assert asr.languages == ["en", "es", "it", "pt"]
    assert asr.default_lang == "es"

    asr = TinyASR.from_pretrained(MODELS / "en-km.tzf.gz")
    assert asr.languages == ["en", "km"]
    assert asr.default_lang == "en"

    asr = TinyASR.from_pretrained(
        "es-ES", models_dir=MODELS, para=False, default_lang="en"
    )
    assert asr.languages == ["en", "es", "it", "pt"]
    assert asr.default_lang == "en"

    m = lid.Model.from_pretrained(models_dir=MODELS)
    assert len(m.languages) == 79
    assert m.has_vad
    assert not lid.Model.from_pretrained(models_dir=MODELS, vad=False).has_vad

    with pytest.raises(ValueError):
        TinyASR.from_pretrained("xx", models_dir=MODELS)
    with pytest.raises(ValueError):
        TinyASR.from_pretrained("es", models_dir=MODELS, vad=False)
    with pytest.raises(FileNotFoundError):
        TinyASR.from_pretrained("es", models_dir=MODELS / "missing")
    with pytest.raises(FileNotFoundError):
        TinyASR.from_pretrained("es", cache_dir=tmp_path, local_files_only=True, para=False)


def test_from_pretrained_cache(model_files, tmp_path):
    cache = tmp_path / "cache"
    cached = cache / "TelegramMessenger--TinyASR" / "main"
    cached.mkdir(parents=True)
    shutil.copy(model_files / "en-km.tzf", cached / "en-km.tzf")
    shutil.copy(model_files / "silero_vad.onnx", cached / "silero_vad.onnx")

    asr = TinyASR.from_pretrained(
        "en-km", cache_dir=cache, local_files_only=True, para=False
    )
    assert asr.languages == ["en", "km"]


def test_tinyasr_transcribe(model_files, tmp_path):
    asr = TinyASR.from_pretrained("es", models_dir=MODELS, para=False)
    pcm = np.zeros(3200, dtype=np.float32)
    wav = wav_pcm16([0] * 3200)
    wav_path = tmp_path / "silence.wav"
    wav_path.write_bytes(wav)

    assert asr.transcribe(wav_path) == ""
    assert asr.transcribe(str(wav_path)) == ""
    assert asr.transcribe(wav) == ""
    assert asr.transcribe(wav_path, lang="es-ES") == ""
    assert asr.transcribe(wav_path, beam=1) == ""
    assert asr.transcribe_words(wav_path) == []
    assert asr.transcribe(pcm) == ""
    assert asr.transcribe(array.array("f", [0.0] * 3200)) == ""
    assert asr.transcribe(memoryview(pcm)) == ""
    assert asr.transcribe(wav_pcm16([0] * 1600, rate=8000, channels=2)) == ""
    assert asr.transcribe(wav_ieee_float([0.0] * 3200)) == ""
    assert asr.transcribe(wav_pcm24([0] * 3200)) == ""

    multi = TinyASR.from_files(
        str(model_files / "en-km.tzf"), str(model_files / "silero_vad.onnx")
    )
    assert multi.default_lang is None
    with pytest.raises(ValueError, match="default_lang"):
        multi.transcribe(pcm)
    assert multi.transcribe(pcm, lang="en-US") == ""
    multi.default_lang = "KM"
    assert multi.default_lang == "km"
    assert multi.transcribe(wav_path) == ""
    multi.default_lang = None
    with pytest.raises(ValueError):
        multi.default_lang = "xx"

    with pytest.raises(TypeError):
        multi.transcribe([0.0, 0.0], lang="en")
    with pytest.raises(FileNotFoundError):
        multi.transcribe(tmp_path / "missing.wav", lang="en")
    with pytest.raises(ValueError):
        multi.transcribe(b"not a wav", lang="en")
    with pytest.raises(ValueError):
        multi.transcribe(wav_pcm16([0] * 100, rate=100), lang="en")


def test_lid_detect_audio(model_files, tmp_path):
    m = lid.Model.from_bytes((model_files / "tinylid.bin").read_bytes())
    wav = wav_pcm16([0] * 16000)
    wav_path = tmp_path / "silence.wav"
    wav_path.write_bytes(wav)
    pcm = np.zeros(16000, dtype=np.float32)
    expected = m.detect(pcm, ("en", "es"))
    assert m.detect(wav_path, ("en", "es")) == expected
    assert m.detect(wav, ("en", "es")) == expected
    m.set_threads(4)
    for name in [
        "audio.mp3",
        "audio.m4a",
        "audio_opus.webm",
        "audio_vorbis.webm",
        "audio_opus.ogg",
        "audio_vorbis.ogg",
        "audio.flac",
    ]:
        path = FIXTURES / name
        result = m.detect(path, ("en", "es"))
        assert result is not None, name
        assert result[0] == "es", name
        assert m.detect(path.read_bytes(), ("en", "es")) == result, name
    with pytest.raises(FileNotFoundError):
        m.detect(tmp_path / "missing.wav")
    with pytest.raises(ValueError):
        m.detect(b"bad")


def test_tinyasr_compressed_formats(model_files, tmp_path):
    asr = TinyASR.from_files(
        str(model_files / "en-es-it-pt.tzf"), str(model_files / "silero_vad.onnx")
    )
    asr.set_threads(2)
    expected_phrases = ("Bro, yo creo que nadie", "500 metros", "contexto")

    def check_text(text, label):
        assert text, label
        for phrase in expected_phrases:
            assert phrase in text, (label, phrase, text)

    check_text(asr.transcribe(FIXTURES / "audio.wav", lang="es"), "audio.wav")

    names = [
        "audio.mp3",
        "audio.m4a",
        "audio_opus.webm",
        "audio_vorbis.webm",
        "audio_opus.ogg",
        "audio_vorbis.ogg",
        "audio.flac",
    ]
    texts = {}
    for name in names:
        path = FIXTURES / name
        texts[name] = asr.transcribe(path, lang="es")
        check_text(texts[name], name)
    for name in ["audio.mp3", "audio_opus.webm"]:
        path = FIXTURES / name
        assert asr.transcribe(path.read_bytes(), lang="es") == texts[name], name

    no_ext = tmp_path / "audio_blob"
    shutil.copyfile(FIXTURES / "audio.mp3", no_ext)
    check_text(asr.transcribe(no_ext, lang="es"), "no extension")

    with pytest.raises(ValueError):
        asr.transcribe((FIXTURES / "audio.m4a").read_bytes()[:40], lang="es")
    with pytest.raises(ValueError):
        asr.transcribe((FIXTURES / "audio_opus.webm").read_bytes()[:30], lang="es")
    with pytest.raises(FileNotFoundError):
        asr.transcribe(tmp_path / "missing.mp3", lang="es")


def test_tinyasr_session_and_transcription(model_files):
    asr = TinyASR.from_files(
        str(model_files / "en-km.tzf"), str(model_files / "silero_vad.onnx")
    )
    assert asr.languages == ["en", "km"]
    assert asr.chunk_ms == 320
    asr.set_para_file(str(model_files / "tinypar.tpar"))
    asr.set_threads(2)

    for bad in ["", "en,km", "xx"]:
        with pytest.raises(ValueError):
            asr.session(bad)

    with pytest.raises(TypeError):
        asr.session("en", clock=1)

    calls = []

    def clock():
        calls.append(1)
        return 0.0

    s = asr.session("en", beam=1, low_cpu=True, clock=clock)
    assert s.lang == "en"
    s.set_context(title="Test", description="bio", caption="caption")
    s.set_context_phrases(["tinyasr"])
    s.set_context()

    with pytest.raises(RuntimeError):
        asr.set_threads(4)

    audio = np.zeros(16000, dtype=np.float32)
    events = []
    for i in range(0, len(audio), 5120):
        events.extend(s.push(audio[i : i + 5120]))
    events.extend(s.finish())
    assert s.finish() == []
    assert calls
    assert all(
        isinstance(ev, (Commit, Replace, Partial, Eou)) for ev in events
    )

    del s
    gc.collect()
    asr.set_para(None)
    asr.set_threads(1)

    tr = asr.transcription("km", beam=1)
    assert tr.lang == "km"
    assert tr.next() is None
    tr.set_context(title="Test")
    tr.set_context_phrases(["tinyasr"])
    tr.set_context()
    tr.push(audio[:8000])
    assert tr.duration > 0
    assert tr.position >= 0
    assert 0.0 <= tr.progress <= 1.0
    tr.push(audio[8000:])
    tr.finish()
    pieces = list(tr)
    assert all(isinstance(p, list) and all(isinstance(w, Word) for w in p) for p in pieces)
    assert tr.next() is None
    assert tr.progress <= 1.0
