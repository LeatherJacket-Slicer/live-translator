"""Silero VAD streaming wrapper backed by sherpa-onnx."""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

from live_translator.asr.base import VADEngine


class SileroVAD(VADEngine):
    """Streaming Silero VAD with pre-roll and active-speech buffer for interim ASR."""

    def __init__(
        self,
        model_path: Path,
        threshold: float = 0.5,
        min_silence_duration: float = 0.5,
        min_speech_duration: float = 0.25,
        max_speech_duration: float = 6.0,
        num_threads: int = 1,
        sample_rate: int = 16000,
    ) -> None:
        self._model_path = Path(model_path)
        if not self._model_path.is_file():
            raise FileNotFoundError(f"找不到 Silero VAD 模型文件: {self._model_path}")

        try:
            import sherpa_onnx  # type: ignore[import-untyped]
        except ImportError as exc:
            raise RuntimeError("未安装 sherpa-onnx，请先运行 `uv sync`。") from exc

        self._sample_rate = int(sample_rate)
        self._max_speech_duration = max(1.0, float(max_speech_duration))
        self._max_active_samples = int(self._max_speech_duration * self._sample_rate)

        config = sherpa_onnx.VadModelConfig()
        config.silero_vad.model = str(self._model_path)
        config.silero_vad.threshold = float(threshold)
        config.silero_vad.min_silence_duration = float(min_silence_duration)
        config.silero_vad.min_speech_duration = float(min_speech_duration)
        config.silero_vad.max_speech_duration = self._max_speech_duration
        config.sample_rate = self._sample_rate
        config.num_threads = max(1, int(num_threads))

        self._window_size: int = int(config.silero_vad.window_size) or 512
        self._vad: Any = sherpa_onnx.VoiceActivityDetector(config, buffer_size_in_seconds=30.0)

        self._pending = np.empty(0, dtype=np.float32)
        self._preroll: deque[np.ndarray] = deque(maxlen=6)  # ~192ms pre-roll (6 * 32ms)
        self._active_chunks: list[np.ndarray] = []
        self._active_len = 0
        self._was_speech = False

    def accept_waveform(self, samples_16k: np.ndarray) -> list[np.ndarray]:
        if samples_16k.size == 0:
            return []

        incoming = np.asarray(samples_16k, dtype=np.float32).reshape(-1)
        if self._pending.size > 0:
            buf = np.concatenate((self._pending, incoming))
        else:
            buf = incoming

        completed: list[np.ndarray] = []
        offset = 0
        w = self._window_size

        while offset + w <= buf.size:
            frame = buf[offset : offset + w]
            offset += w

            self._vad.accept_waveform(frame)
            is_speech = bool(self._vad.is_speech_detected())

            if is_speech:
                if not self._was_speech:
                    # Seed active speech buffer with short pre-roll so onset isn't clipped
                    self._active_chunks = list(self._preroll)
                    self._active_len = sum(c.size for c in self._active_chunks)
                self._append_active(frame)
            else:
                self._preroll.append(frame.copy())
                if self._was_speech and self._active_len > 0:
                    # Keep trailing frames briefly until VAD pops the finalized segment
                    self._append_active(frame)

            self._was_speech = is_speech

            emitted = False
            while not self._vad.empty():
                seg = np.asarray(self._vad.front.samples, dtype=np.float32)
                self._vad.pop()
                if seg.size > 0:
                    completed.append(seg)
                    emitted = True
                self._clear_active()

            # Hard cap safeguard: if continuous speech exceeds max_speech_duration without
            # sherpa-onnx emitting a segment, cut cleanly at the lowest-energy frame in the tail.
            if not emitted and is_speech and self._active_len >= self._max_active_samples:
                seg = self._force_cut_active()
                if seg.size > 0:
                    completed.append(seg)
                self._vad.reset()
                self._was_speech = False

        self._pending = buf[offset:].copy() if offset < buf.size else np.empty(0, dtype=np.float32)
        return completed

    def _force_cut_active(self) -> np.ndarray:
        """Cut active speech at the quietest frame in the last ~250ms and keep remainder as pre-roll."""
        if not self._active_chunks:
            return np.empty(0, dtype=np.float32)
        tail_frames = min(8, max(1, len(self._active_chunks) // 4))
        search_start = len(self._active_chunks) - tail_frames
        energies = [
            float(np.mean(c * c)) for c in self._active_chunks[search_start:]
        ]
        cut_idx = search_start + int(np.argmin(energies)) + 1
        head = self._active_chunks[:cut_idx]
        remainder = self._active_chunks[cut_idx:]
        self._active_chunks = list(remainder)
        self._active_len = sum(c.size for c in self._active_chunks)
        return np.concatenate(head) if head else np.empty(0, dtype=np.float32)

    def _append_active(self, frame: np.ndarray) -> None:
        self._active_chunks.append(frame.copy())
        self._active_len += frame.size

    def _clear_active(self) -> None:
        self._active_chunks.clear()
        self._active_len = 0

    def is_speech_active(self) -> bool:
        return bool(self._vad.is_speech_detected())

    def get_active_speech(self) -> np.ndarray:
        if not self._active_chunks:
            return np.empty(0, dtype=np.float32)
        return np.concatenate(self._active_chunks)

    def flush(self) -> list[np.ndarray]:
        if self._pending.size > 0:
            padded = np.pad(self._pending, (0, self._window_size - self._pending.size))
            self._vad.accept_waveform(padded)
            self._pending = np.empty(0, dtype=np.float32)

        self._vad.flush()
        completed: list[np.ndarray] = []
        while not self._vad.empty():
            seg = np.asarray(self._vad.front.samples, dtype=np.float32)
            self._vad.pop()
            if seg.size > 0:
                completed.append(seg)
        self._clear_active()
        self._was_speech = False
        return completed

    def reset(self) -> None:
        self._vad.reset()
        self._pending = np.empty(0, dtype=np.float32)
        self._preroll.clear()
        self._clear_active()
        self._was_speech = False
