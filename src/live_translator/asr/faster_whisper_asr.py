"""Faster-Whisper multilingual high-accuracy ASR provider (CUDA GPU + CPU fallback)."""

from __future__ import annotations

import gc
import logging
import os
import sys
import threading
from pathlib import Path
from typing import Any

import numpy as np

from live_translator.asr.base import ASRProvider
from live_translator.asr.sensevoice import clean_transcript_text, normalize_lang_code
from live_translator.models.types import ASRResult

logger = logging.getLogger(__name__)

_DLL_HANDLES: list[Any] = []
_CUDA_DLLS_REGISTERED = False


def register_nvidia_dll_dirs() -> None:
    """Expose pip-installed nvidia-cublas-cu12 / nvidia-cudnn-cu12 DLLs on Windows."""
    global _CUDA_DLLS_REGISTERED
    if _CUDA_DLLS_REGISTERED or sys.platform != "win32":
        return
    _CUDA_DLLS_REGISTERED = True

    candidate_roots = [
        Path(sys.prefix) / "Lib" / "site-packages" / "nvidia",
        Path(sys.base_prefix) / "Lib" / "site-packages" / "nvidia",
    ]
    path_entries = os.environ.get("PATH", "").split(os.pathsep)
    added: list[str] = []

    for root in candidate_roots:
        if not root.is_dir():
            continue
        for sub in ("cublas", "cudnn", "cuda_nvrtc", "cuda_runtime"):
            bin_dir = root / sub / "bin"
            if bin_dir.is_dir():
                dir_str = str(bin_dir)
                try:
                    _DLL_HANDLES.append(os.add_dll_directory(dir_str))
                except OSError:
                    pass
                if dir_str not in path_entries:
                    added.append(dir_str)

    if added:
        os.environ["PATH"] = os.pathsep.join(added + path_entries)


class FasterWhisperASR(ASRProvider):
    """High-accuracy multilingual ASR powered by CTranslate2 / faster-whisper."""

    def __init__(
        self,
        model_size: str = "large-v3-turbo",
        download_root: Path | None = None,
        local_model_dir: Path | None = None,
        device: str = "auto",
        num_threads: int = 4,
        mirror: str = "hf_mirror",
    ) -> None:
        self._model_size = model_size.strip() or "large-v3-turbo"
        self._download_root = Path(download_root) if download_root else None
        self._local_model_dir = Path(local_model_dir) if local_model_dir else None
        self._device_pref = device.strip().lower() or "auto"
        self._num_threads = max(1, int(num_threads))
        self._mirror = mirror.strip().lower() or "hf_mirror"

        self._lock = threading.Lock()
        self._model: Any = None
        self._active_device: str = ""

    @property
    def is_loaded(self) -> bool:
        with self._lock:
            return self._model is not None

    @property
    def active_device(self) -> str:
        with self._lock:
            return self._active_device

    def _resolve_device_and_compute(self) -> list[tuple[str, str]]:
        register_nvidia_dll_dirs()
        cuda_available = False
        try:
            import ctranslate2  # type: ignore[import-untyped]

            cuda_available = int(ctranslate2.get_cuda_device_count()) > 0
        except Exception:
            cuda_available = False

        if self._device_pref == "cpu":
            return [("cpu", "int8")]
        if self._device_pref == "cuda":
            return [("cuda", "int8_float16"), ("cuda", "float16"), ("cpu", "int8")]
        if cuda_available:
            return [("cuda", "int8_float16"), ("cuda", "float16"), ("cpu", "int8")]
        return [("cpu", "int8")]

    def load(self, language: str = "auto") -> None:
        _ = language
        with self._lock:
            if self._model is not None:
                return
            self._load_unlocked()

    def _load_unlocked(self) -> None:
        register_nvidia_dll_dirs()

        # Keep any HF cache strictly inside project models dir & disable Rust hf-xet
        # to prevent Windows C:\Users\...\cache PermissionError (os error 5).
        os.environ["HF_HUB_DISABLE_XET"] = "1"
        os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
        if self._download_root is not None:
            hf_cache = self._download_root / "hf_cache"
            hf_cache.mkdir(parents=True, exist_ok=True)
            os.environ["HF_HOME"] = str(hf_cache)
            os.environ["HF_HUB_CACHE"] = str(hf_cache / "hub")
            os.environ["HF_XET_CACHE"] = str(hf_cache / "xet")

        if self._mirror == "hf_mirror":
            os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
        elif os.environ.get("HF_ENDPOINT") == "https://hf-mirror.com":
            os.environ["HF_ENDPOINT"] = "https://huggingface.co"

        try:
            from faster_whisper import WhisperModel  # type: ignore[import-untyped]
        except ImportError as exc:
            raise RuntimeError("未安装 faster-whisper，请先运行 `uv sync`。") from exc

        use_local = (
            self._local_model_dir is not None
            and (self._local_model_dir / "model.bin").is_file()
        )
        model_arg = str(self._local_model_dir) if use_local else self._model_size

        dl_root: str | None = None
        if not use_local and self._download_root is not None:
            whisper_dir = self._download_root / "faster-whisper"
            whisper_dir.mkdir(parents=True, exist_ok=True)
            dl_root = str(whisper_dir)

        last_err: Exception | None = None
        for dev, compute_type in self._resolve_device_and_compute():
            try:
                logger.info(
                    "Loading Faster-Whisper model=%s local=%s device=%s compute_type=%s",
                    model_arg,
                    use_local,
                    dev,
                    compute_type,
                )
                self._model = WhisperModel(
                    model_arg,
                    device=dev,
                    compute_type=compute_type,
                    cpu_threads=self._num_threads,
                    download_root=dl_root,
                    local_files_only=use_local,
                )
                self._active_device = f"{dev} ({compute_type})"
                return
            except Exception as exc:
                logger.warning(
                    "Faster-Whisper failed on %s (%s): %s", dev, compute_type, exc
                )
                last_err = exc

        raise RuntimeError(f"无法加载 Faster-Whisper 模型 ({self._model_size}): {last_err}")

    def transcribe(
        self,
        audio_16k: np.ndarray,
        language: str = "auto",
        is_final: bool = True,
    ) -> ASRResult:
        if audio_16k.size < 1600:
            return ASRResult(text="", detected_lang="", is_final=is_final)

        samples = np.asarray(audio_16k, dtype=np.float32)
        lang_code = normalize_lang_code(language)
        whisper_lang = None if (not lang_code or lang_code == "auto") else lang_code

        with self._lock:
            if self._model is None:
                self._load_unlocked()

            segments, info = self._model.transcribe(
                samples,
                language=whisper_lang,
                beam_size=3 if is_final else 1,
                best_of=1,
                temperature=0.0,
                vad_filter=False,
                condition_on_previous_text=False,
                without_timestamps=True,
                no_speech_threshold=0.6,
            )
            text_parts = [seg.text.strip() for seg in segments if seg.text and seg.text.strip()]
            detected = normalize_lang_code(str(getattr(info, "language", "") or ""))

        text = clean_transcript_text(" ".join(text_parts))
        return ASRResult(text=text, detected_lang=detected or (whisper_lang or ""), is_final=is_final)

    def unload(self) -> None:
        with self._lock:
            if self._model is not None:
                self._model = None
                self._active_device = ""
                gc.collect()
