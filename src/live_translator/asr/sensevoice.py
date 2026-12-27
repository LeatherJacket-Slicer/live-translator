"""SenseVoice-Small INT8 ONNX ASR provider powered by sherpa-onnx (CPU)."""

from __future__ import annotations

import logging
import re
import threading
from pathlib import Path
from typing import Any

import numpy as np

from live_translator.asr.base import ASRProvider
from live_translator.models.types import ASRResult

logger = logging.getLogger(__name__)

_TAG_PATTERN = re.compile(r"<\|[^|]*\|>")
_WHITESPACE_PATTERN = re.compile(r"\s+")
_PUNCT_ONLY_PATTERN = re.compile(
    r"^[\s.,!?;:\-—…~`\"'()\[\]{}，。！？；：、（）【】《》“”‘’·]+$"
)

VALID_SENSEVOICE_LANGS = {"auto", "zh", "en", "ja", "ko", "yue"}


def normalize_lang_code(raw: str) -> str:
    """Normalize sherpa-onnx/SenseVoice language strings such as '<|en|>' -> 'en'."""
    cleaned = raw.strip().lower()
    if cleaned.startswith("<|") and cleaned.endswith("|>"):
        cleaned = cleaned[2:-2]
    if cleaned in {"zh-cn", "zh_cn", "chinese"}:
        return "zh"
    if cleaned in {"en-us", "en-gb", "english"}:
        return "en"
    if cleaned in {"jp", "japanese"}:
        return "ja"
    if cleaned in {"kr", "korean"}:
        return "ko"
    return cleaned


def clean_transcript_text(raw: str) -> str:
    """Strip stray SenseVoice metadata tags and collapse whitespace."""
    if not raw:
        return ""
    text = _TAG_PATTERN.sub("", raw)
    text = _WHITESPACE_PATTERN.sub(" ", text).strip()
    if not text or _PUNCT_ONLY_PATTERN.match(text):
        return ""
    return text


class SenseVoiceASR(ASRProvider):
    """Fast CPU-based multilingual (zh/en/ja/ko/yue) ASR via sherpa-onnx."""

    def __init__(
        self,
        model_path: Path,
        tokens_path: Path,
        num_threads: int = 4,
    ) -> None:
        self._model_path = Path(model_path)
        self._tokens_path = Path(tokens_path)
        self._num_threads = max(1, int(num_threads))
        self._lock = threading.Lock()
        self._recognizer: Any = None
        self._loaded_language: str = ""

    @property
    def is_loaded(self) -> bool:
        with self._lock:
            return self._recognizer is not None

    def load(self, language: str = "auto") -> None:
        lang = self._sanitize_lang(language)
        with self._lock:
            if self._recognizer is not None and self._loaded_language == lang:
                return
            self._create_recognizer_unlocked(lang)

    def _create_recognizer_unlocked(self, language: str) -> None:
        if not self._model_path.is_file():
            raise FileNotFoundError(f"找不到 SenseVoice 模型文件: {self._model_path}")
        if not self._tokens_path.is_file():
            raise FileNotFoundError(f"找不到 SenseVoice 词表文件: {self._tokens_path}")

        try:
            import sherpa_onnx  # type: ignore[import-untyped]
        except ImportError as exc:
            raise RuntimeError("未安装 sherpa-onnx，请先运行 `uv sync`。") from exc

        logger.info("Loading SenseVoice-Small INT8 (lang=%s, threads=%d)", language, self._num_threads)
        # Sherpa-onnx uses "" for auto-detect in some versions and "auto" in others;
        # "" is universally treated as auto-detect by from_sense_voice.
        sv_lang = "" if language == "auto" else language
        self._recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=str(self._model_path),
            tokens=str(self._tokens_path),
            num_threads=self._num_threads,
            use_itn=True,
            language=sv_lang,
            provider="cpu",
        )
        self._loaded_language = language

    @staticmethod
    def _sanitize_lang(language: str) -> str:
        norm = normalize_lang_code(language)
        if norm in VALID_SENSEVOICE_LANGS:
            return norm
        return "auto"

    def transcribe(
        self,
        audio_16k: np.ndarray,
        language: str = "auto",
        is_final: bool = True,
    ) -> ASRResult:
        if audio_16k.size < 1600:  # < 100ms
            return ASRResult(text="", detected_lang="", is_final=is_final)

        lang = self._sanitize_lang(language)
        samples = np.asarray(audio_16k, dtype=np.float32)

        with self._lock:
            if self._recognizer is None or self._loaded_language != lang:
                self._create_recognizer_unlocked(lang)

            stream = self._recognizer.create_stream()
            stream.accept_waveform(16000, samples)
            self._recognizer.decode_stream(stream)
            result = stream.result

            raw_text = str(getattr(result, "text", "") or "")
            raw_lang = str(getattr(result, "lang", "") or "")

        text = clean_transcript_text(raw_text)
        detected = normalize_lang_code(raw_lang) if raw_lang else ("" if lang == "auto" else lang)
        return ASRResult(text=text, detected_lang=detected, is_final=is_final)

    def unload(self) -> None:
        with self._lock:
            self._recognizer = None
            self._loaded_language = ""
