"""Abstract interfaces for pluggable ASR and VAD engines."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from live_translator.models.types import ASRResult


class ASRProvider(ABC):
    """Base interface for local (SenseVoice, faster-whisper) or cloud ASR providers."""

    @abstractmethod
    def load(self, language: str = "auto") -> None:
        """Load model resources into memory."""

    @abstractmethod
    def transcribe(
        self,
        audio_16k: np.ndarray,
        language: str = "auto",
        is_final: bool = True,
    ) -> ASRResult:
        """Transcribe a 16kHz float32 mono speech segment."""

    @abstractmethod
    def unload(self) -> None:
        """Release model resources."""

    @property
    @abstractmethod
    def is_loaded(self) -> bool:
        """Whether the provider is ready for inference."""


class VADEngine(ABC):
    """Base interface for streaming Voice Activity Detection."""

    @abstractmethod
    def accept_waveform(self, samples_16k: np.ndarray) -> list[np.ndarray]:
        """Feed 16kHz float32 mono samples and return any newly completed speech segments."""

    @abstractmethod
    def is_speech_active(self) -> bool:
        """Return True while speech is currently ongoing."""

    @abstractmethod
    def get_active_speech(self) -> np.ndarray:
        """Return accumulated 16kHz speech samples for the currently active utterance."""

    @abstractmethod
    def flush(self) -> list[np.ndarray]:
        """Flush buffered audio and return any remaining speech segments."""

    @abstractmethod
    def reset(self) -> None:
        """Clear internal VAD state and buffers."""
