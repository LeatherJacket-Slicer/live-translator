"""Abstract AudioSource interface for extensible audio capture backends."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable

import numpy as np

from live_translator.models.types import AudioDeviceInfo

AudioCallback = Callable[[np.ndarray], None]
ErrorCallback = Callable[[str], None]


class AudioSource(ABC):
    """Base interface for audio capture sources outputting 16kHz mono float32 PCM.

    Designed so system WASAPI loopback (V1), microphone capture, and per-application
    WASAPI Process Loopback (future) share a single contract.
    """

    @abstractmethod
    def list_devices(self) -> list[AudioDeviceInfo]:
        """List available capture devices for this source."""

    @abstractmethod
    def start(
        self,
        device_name: str,
        on_audio_16k: AudioCallback,
        on_error: ErrorCallback | None = None,
    ) -> AudioDeviceInfo:
        """Start capturing audio and delivering 16kHz float32 mono chunks."""

    @abstractmethod
    def stop(self) -> None:
        """Stop capturing audio and release hardware handles."""

    @property
    @abstractmethod
    def is_running(self) -> bool:
        """Whether the capture stream is currently active."""
