"""Hugging Face / local model resolution for ``from_pretrained``."""

from __future__ import annotations

import gzip
import os
import shutil
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

DEFAULT_REPO_ID = "TelegramMessenger/TinyASR"
DEFAULT_REVISION = "main"
DEFAULT_ENDPOINT = "https://huggingface.co"
DEFAULT_ALIAS = "en"

BUNDLES: dict[str, tuple[str, ...]] = {
    "am": ("am",),
    "ar": ("ar",),
    "be": ("be",),
    "bg-sr-hr-bs-sl-mk": ("bg", "sr", "hr", "bs", "sl", "mk"),
    "bn": ("bn",),
    "el": ("el",),
    "en-es-it-pt": ("en", "es", "it", "pt"),
    "en-fa": ("en", "fa"),
    "en-km": ("en", "km"),
    "en-ru-uk": ("en", "ru", "uk"),
    "fa": ("fa",),
    "fr-de": ("fr", "de"),
    "gu-bn-pa-si-or-as": ("gu", "bn", "pa", "si", "or", "as"),
    "he": ("he",),
    "hi-mr-ur": ("hi", "mr", "ur"),
    "hu-fi-et": ("hu", "fi", "et"),
    "id-ms": ("id", "ms"),
    "ja": ("ja",),
    "ka-hy": ("ka", "hy"),
    "kk-ky": ("kk", "ky"),
    "ko": ("ko",),
    "ku": ("ku",),
    "lt-lv": ("lt", "lv"),
    "mn": ("mn",),
    "my": ("my",),
    "nl-sv-no-da-is-af": ("nl", "sv", "no", "da", "is", "af"),
    "pl-cs-sk": ("pl", "cs", "sk"),
    "ro-sq": ("ro", "sq"),
    "ta-te-kn-ml": ("ta", "te", "kn", "ml"),
    "tg": ("tg",),
    "th-lo": ("th", "lo"),
    "tk": ("tk",),
    "tr-az": ("tr", "az"),
    "tt-ba": ("tt", "ba"),
    "uz": ("uz",),
    "vi": ("vi",),
    "yue": ("yue",),
    "zh": ("zh",),
}

_CODE_TO_BUNDLES: dict[str, list[str]] = {}
for _bundle, _codes in BUNDLES.items():
    for _code in _codes:
        _CODE_TO_BUNDLES.setdefault(_code, []).append(_bundle)

SUPPORTED_LANGUAGES: tuple[str, ...] = tuple(sorted(_CODE_TO_BUNDLES))

# "en" is the only code without a standalone model; prefer the benchmarked bundle.
_PREFERRED = {"en": ("en-ru-uk", "en-es-it-pt", "en-km", "en-fa")}
_CODE_ALIASES = {"nb": "no", "nn": "no", "iw": "he", "in": "id"}
_VAD_NAMES = ("silero_vad.onnx", "silero_vad.onnx.gz")
_PARA_NAMES = ("tinypar.tpar", "tinypar.tpar.gz")
_LID_NAMES = ("tinylid.bin", "tinylid.bin.gz")


def _pick_bundle(code: str) -> str | None:
    candidates = _CODE_TO_BUNDLES.get(code)
    if not candidates:
        return None
    if len(candidates) == 1:
        return candidates[0]
    for bundle in _PREFERRED.get(code, ()):
        if bundle in candidates:
            return bundle
    return candidates[0]


def resolve_model(name: str | os.PathLike[str]) -> str:
    """Resolve a language code, region code, or bundle name to a model stem."""
    raw = os.fspath(name).strip()
    if not raw:
        raise ValueError("model name is empty")
    norm = raw.lower().replace("_", "-")
    for suffix in (".tzf.gz", ".tzf"):
        if norm.endswith(suffix):
            norm = norm[: -len(suffix)]
            break
    if norm in BUNDLES:
        return norm
    code = _CODE_ALIASES.get(norm, norm)
    bundle = _pick_bundle(code)
    if bundle is not None:
        return bundle
    base = norm.split("-", 1)[0]
    code = _CODE_ALIASES.get(base, base)
    bundle = _pick_bundle(code)
    if bundle is not None:
        return bundle
    raise ValueError(
        f"unknown model or language {name!r}; use a language code such as 'es', "
        "a model name such as 'fr-de', or a path to a model file/directory"
    )


def _infer_default_lang(model: str | os.PathLike[str]) -> str | None:
    raw = os.fspath(model).strip()
    if not raw:
        return None
    path = Path(raw).expanduser()
    if path.is_dir():
        raw = DEFAULT_ALIAS
    elif path.is_file():
        raw = path.name
    norm = raw.lower().replace("_", "-")
    for suffix in (".tzf.gz", ".tzf"):
        if norm.endswith(suffix):
            norm = norm[: -len(suffix)]
            break
    code = norm.split("-", 1)[0]
    return _CODE_ALIASES.get(code, code)


def _default_cache_dir() -> Path:
    env = os.environ.get("TINYASR_CACHE_DIR")
    if env:
        return Path(env).expanduser()
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA")
        root = Path(base) if base else Path.home() / "AppData" / "Local"
    elif sys.platform == "darwin":
        root = Path.home() / "Library" / "Caches"
    else:
        root = Path(os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache"))
    return root / "tinyasr"


def _is_offline() -> bool:
    for key in ("TINYASR_OFFLINE", "HF_HUB_OFFLINE"):
        if os.environ.get(key, "").strip().lower() in {"1", "true", "yes"}:
            return True
    return False


class _Resolver:
    def __init__(
        self,
        *,
        models_dir: str | os.PathLike[str] | None,
        cache_dir: str | os.PathLike[str] | None,
        local_files_only: bool,
        revision: str,
        token: str | None,
        repo_id: str | None,
    ) -> None:
        if models_dir is not None:
            dirs = [Path(models_dir).expanduser()]
        else:
            env = os.environ.get("TINYASR_MODELS_DIR")
            dirs = [Path(env).expanduser()] if env else []
        for d in dirs:
            if not d.is_dir():
                raise FileNotFoundError(f"models directory not found: {d}")
        self.dirs = dirs
        self.cache_root = Path(cache_dir).expanduser() if cache_dir is not None else _default_cache_dir()
        self.local_files_only = local_files_only or _is_offline()
        self.revision = revision
        self.repo_id = repo_id or os.environ.get("TINYASR_HF_REPO") or DEFAULT_REPO_ID
        self.endpoint = (os.environ.get("HF_ENDPOINT") or DEFAULT_ENDPOINT).rstrip("/")
        self.token = token if token is not None else (
            os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        )
        self._temps: list[Path] = []

    def cleanup(self) -> None:
        for path in self._temps:
            try:
                path.unlink()
            except FileNotFoundError:
                pass
        self._temps.clear()

    def _temp_path(self, suffix: str = ".bin") -> Path:
        fd, name = tempfile.mkstemp(prefix="tinyasr-", suffix=suffix)
        os.close(fd)
        path = Path(name)
        self._temps.append(path)
        return path

    def _add_dir(self, path: Path) -> None:
        if path.is_dir() and path not in self.dirs:
            self.dirs.insert(0, path)

    def _find_local(self, names: tuple[str, ...], dirs: list[Path] | None = None) -> Path | None:
        for d in dirs if dirs is not None else self.dirs:
            for name in names:
                p = d / name
                if p.is_file():
                    return p
        return None

    def _materialize(self, path: Path, suffix: str = ".bin") -> Path:
        if not path.name.endswith(".gz"):
            return path
        tmp = self._temp_path(suffix)
        try:
            with gzip.open(path, "rb") as src, open(tmp, "wb") as dst:
                shutil.copyfileobj(src, dst)
        except (OSError, EOFError) as exc:
            raise ValueError(f"cannot decompress {path}: {exc}") from exc
        return tmp

    def _cache_file(self, name: str) -> Path:
        repo_slug = self.repo_id.replace("/", "--").replace("\\", "--")
        rev_slug = self.revision.replace("/", "_").replace("\\", "_")
        return self.cache_root / repo_slug / rev_slug / name

    def _download(self, remote_name: str, dest: Path) -> None:
        repo = urllib.parse.quote(self.repo_id, safe="/")
        rev = urllib.parse.quote(self.revision, safe="")
        file = urllib.parse.quote(remote_name, safe="/")
        url = f"{self.endpoint}/{repo}/resolve/{rev}/{file}"
        headers = {"User-Agent": "tinyasr-python"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        req = urllib.request.Request(url, headers=headers)
        dest.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".part", dir=dest.parent)
        tmp = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as out:
                with urllib.request.urlopen(req, timeout=60) as resp:
                    if remote_name.endswith(".gz"):
                        with gzip.GzipFile(fileobj=resp) as src:
                            shutil.copyfileobj(src, out)
                    else:
                        shutil.copyfileobj(resp, out)
            os.replace(tmp, dest)
        except Exception as exc:
            try:
                tmp.unlink()
            except FileNotFoundError:
                pass
            if isinstance(exc, urllib.error.HTTPError):
                raise RuntimeError(f"failed to download {url}: HTTP {exc.code} {exc.reason}") from exc
            if isinstance(exc, (urllib.error.URLError, TimeoutError, OSError)):
                raise RuntimeError(f"failed to download {url}: {exc}") from exc
            raise

    def _fetch_remote(self, remote_name: str, output_name: str) -> Path:
        dest = self._cache_file(output_name)
        if dest.is_file() and dest.stat().st_size > 0:
            return dest
        if self.local_files_only:
            raise FileNotFoundError(
                f"{output_name} is not available locally; pass models_dir=... or a local model "
                f"file, or allow downloads (cache: {dest})"
            )
        self._download(remote_name, dest)
        return dest

    def _resolve_asset(
        self,
        value: bool | bytes | bytearray | memoryview | str | os.PathLike[str],
        *,
        kind: str,
        names: tuple[str, ...],
        remote_name: str,
        suffix: str,
    ) -> Path:
        if value is True:
            local = self._find_local(names)
            if local is not None:
                return self._materialize(local, suffix)
            return self._fetch_remote(remote_name, names[0])
        if isinstance(value, (bytes, bytearray, memoryview)):
            tmp = self._temp_path(suffix)
            tmp.write_bytes(bytes(value))
            return tmp
        if isinstance(value, (str, os.PathLike)):
            p = Path(os.fspath(value)).expanduser()
            if not p.is_file():
                raise FileNotFoundError(f"{kind} file not found: {p}")
            return self._materialize(p, suffix)
        if value is False or value is None:
            raise ValueError(f"{kind} is required")
        raise TypeError(f"{kind} must be True, bytes, or a path")

    def resolve_asr(self, model: str | os.PathLike[str]) -> Path:
        if not isinstance(model, (str, os.PathLike)):
            raise TypeError("model must be a string or path")
        raw = os.fspath(model).strip()
        if not raw:
            raise ValueError("model name is empty")
        p = Path(raw).expanduser()
        if p.is_file():
            self._add_dir(p.parent)
            return self._materialize(p, ".tzf")
        if p.is_dir():
            stem = resolve_model(DEFAULT_ALIAS)
            return self._resolve_bundle(stem, [p])
        if os.sep in raw or (os.altsep and os.altsep in raw) or raw.startswith((".", "~")):
            raise FileNotFoundError(f"model file or directory not found: {p}")
        return self._resolve_bundle(resolve_model(raw))

    def _resolve_bundle(self, stem: str, extra_dirs: list[Path] | None = None) -> Path:
        dirs = list(extra_dirs or []) + self.dirs
        local = self._find_local((f"{stem}.tzf", f"{stem}.tzf.gz"), dirs)
        if local is not None:
            return self._materialize(local, ".tzf")
        return self._fetch_remote(f"models/{stem}.tzf.gz", f"{stem}.tzf")

    def resolve_vad(
        self,
        vad: bool | bytes | str | os.PathLike[str],
        *,
        required: bool,
    ) -> Path | None:
        if vad is False or vad is None:
            if required:
                raise ValueError("TinyASR requires a Silero VAD model (vad=True by default)")
            return None
        return self._resolve_asset(
            vad,
            kind="vad",
            names=_VAD_NAMES,
            remote_name="models/silero_vad.onnx.gz",
            suffix=".onnx",
        )

    def resolve_para(self, para: bool | bytes | str | os.PathLike[str]) -> Path | None:
        if para is False or para is None:
            return None
        return self._resolve_asset(
            para,
            kind="para",
            names=_PARA_NAMES,
            remote_name="models/tinypar.tpar.gz",
            suffix=".tpar",
        )

    def resolve_lid(self) -> Path:
        local = self._find_local(_LID_NAMES)
        if local is not None:
            return self._materialize(local, ".bin")
        return self._fetch_remote("models/tinylid.bin.gz", _LID_NAMES[0])


def tinyasr_from_pretrained(
    model: str | os.PathLike[str] = DEFAULT_ALIAS,
    *,
    vad: bool | bytes | str | os.PathLike[str] = True,
    para: bool | bytes | str | os.PathLike[str] = True,
    default_lang: str | None = None,
    models_dir: str | os.PathLike[str] | None = None,
    cache_dir: str | os.PathLike[str] | None = None,
    local_files_only: bool = False,
    revision: str = DEFAULT_REVISION,
    token: str | None = None,
    repo_id: str | None = None,
):
    """Load a recognizer by language alias, model name, or local path.

    ``model`` can be a language code (``"es"``, ``"en-US"``), a model/bundle name
    from the repository (``"fr-de"``, ``"en-es-it-pt"``), a path to a
    ``.tzf``/``.tzf.gz`` file, or a local models directory. Models are looked up
    in ``models_dir`` (or ``$TINYASR_MODELS_DIR``), then in the local cache, and
    otherwise downloaded from the TinyASR Hugging Face repository.

    The Silero VAD, and by default ``tinypar`` paragraph model, are resolved the
    same way and loaded automatically. Pass ``vad=...`` / ``para=...`` as a
    path/bytes to override them, or ``para=False`` to disable paragraphing.

    ``default_lang`` is used by ``transcribe`` when no ``lang`` is passed; when
    omitted it is inferred from ``model`` (e.g. ``"es"`` -> ``"es"``).
    """
    from .tinyasr import TinyASR

    resolver = _Resolver(
        models_dir=models_dir,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
        revision=revision,
        token=token,
        repo_id=repo_id,
    )
    try:
        asr_path = resolver.resolve_asr(model)
        vad_path = resolver.resolve_vad(vad, required=True)
        asr = TinyASR.from_files(str(asr_path), str(vad_path))
        para_path = resolver.resolve_para(para)
        if para_path is not None:
            asr.set_para_file(str(para_path))
        if default_lang is not None:
            asr.default_lang = default_lang
        else:
            inferred = _infer_default_lang(model)
            if inferred is not None:
                try:
                    asr.default_lang = inferred
                except ValueError:
                    pass
        return asr
    finally:
        resolver.cleanup()


def lid_from_pretrained(
    *,
    vad: bool | bytes | str | os.PathLike[str] = True,
    models_dir: str | os.PathLike[str] | None = None,
    cache_dir: str | os.PathLike[str] | None = None,
    local_files_only: bool = False,
    revision: str = DEFAULT_REVISION,
    token: str | None = None,
    repo_id: str | None = None,
):
    """Load the tinylid model (and Silero VAD when ``vad`` is truthy)."""
    from .tinyasr import lid

    resolver = _Resolver(
        models_dir=models_dir,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
        revision=revision,
        token=token,
        repo_id=repo_id,
    )
    try:
        lid_path = resolver.resolve_lid()
        model = lid.Model.from_file(str(lid_path))
        vad_path = resolver.resolve_vad(vad, required=False)
        if vad_path is not None:
            model.set_vad_file(str(vad_path))
        return model
    finally:
        resolver.cleanup()
