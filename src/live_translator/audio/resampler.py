"""Streaming numpy-based channel downmixer and anti-aliased resampler to 16kHz mono."""

from __future__ import annotations

import math

import numpy as np


class AudioResampler:
    """Phase-continuous streaming resampler from arbitrary PCM rate/channels to 16kHz mono."""

    def __init__(
        self,
        src_rate: int,
        src_channels: int,
        target_rate: int = 16000,
    ) -> None:
        if src_rate <= 0 or target_rate <= 0:
            raise ValueError("Sample rates must be positive integers")
        if src_channels <= 0:
            raise ValueError("Channel count must be a positive integer")

        self.src_rate = int(src_rate)
        self.src_channels = int(src_channels)
        self.target_rate = int(target_rate)
        self._step = self.src_rate / self.target_rate

        self._kernel: np.ndarray | None = None
        self._filter_tail = np.empty(0, dtype=np.float32)
        if self.src_rate > self.target_rate:
            self._kernel = self._build_lowpass_kernel(self.src_rate, self.target_rate)

        self._resample_buf = np.empty(0, dtype=np.float32)
        self._phase = 0.0

    @staticmethod
    def _build_lowpass_kernel(src_rate: int, target_rate: int, taps: int = 15) -> np.ndarray:
        """Windowed-sinc low-pass FIR kernel to suppress aliasing before downsampling."""
        cutoff = 0.45 * (target_rate / src_rate)  # cycles per input sample (< 0.5)
        half = taps // 2
        n = np.arange(-half, half + 1, dtype=np.float64)
        sinc = 2.0 * cutoff * np.sinc(2.0 * cutoff * n)
        window = 0.54 - 0.46 * np.cos(2.0 * math.pi * np.arange(taps) / (taps - 1))
        kernel = sinc * window
        kernel /= kernel.sum()
        return kernel.astype(np.float32)

    def reset(self) -> None:
        self._filter_tail = np.empty(0, dtype=np.float32)
        self._resample_buf = np.empty(0, dtype=np.float32)
        self._phase = 0.0

    def process(self, interleaved: np.ndarray) -> np.ndarray:
        """Convert interleaved float32/int16 PCM chunk to 16kHz float32 mono."""
        if interleaved.size == 0:
            return np.empty(0, dtype=np.float32)

        if interleaved.dtype == np.int16:
            samples = interleaved.astype(np.float32) / 32768.0
        else:
            samples = np.asarray(interleaved, dtype=np.float32)

        if self.src_channels > 1:
            usable = (samples.size // self.src_channels) * self.src_channels
            if usable == 0:
                return np.empty(0, dtype=np.float32)
            mono = samples[:usable].reshape(-1, self.src_channels).mean(axis=1, dtype=np.float32)
        else:
            mono = samples.reshape(-1)

        if self.src_rate == self.target_rate:
            return np.clip(mono, -1.0, 1.0)

        if self._kernel is not None:
            if self._filter_tail.size > 0:
                padded = np.concatenate((self._filter_tail, mono))
                filtered = np.convolve(padded, self._kernel, mode="valid").astype(np.float32)
            else:
                # Pad leading edge on the very first chunk so initial latency is minimal
                lead = np.full(self._kernel.size - 1, mono[0], dtype=np.float32)
                padded = np.concatenate((lead, mono))
                filtered = np.convolve(padded, self._kernel, mode="valid").astype(np.float32)
            keep = self._kernel.size - 1
            self._filter_tail = padded[-keep:].copy()
        else:
            filtered = mono

        buf = (
            np.concatenate((self._resample_buf, filtered))
            if self._resample_buf.size > 0
            else filtered
        )

        # Need at least index + 1 < len(buf) for linear interpolation
        if buf.size < 2 or self._phase >= buf.size - 1:
            self._resample_buf = buf
            return np.empty(0, dtype=np.float32)

        available = (buf.size - 1) - self._phase
        count = int(math.floor(available / self._step)) + 1
        if count <= 0:
            self._resample_buf = buf
            return np.empty(0, dtype=np.float32)

        positions = self._phase + np.arange(count, dtype=np.float64) * self._step
        # Numerical safety clamp in case float rounding lands exactly on buf.size - 1
        valid_mask = positions < (buf.size - 1)
        if not np.all(valid_mask):
            positions = positions[valid_mask]
            count = positions.size
            if count == 0:
                self._resample_buf = buf
                return np.empty(0, dtype=np.float32)

        idx = positions.astype(np.int64)
        frac = (positions - idx).astype(np.float32)
        out = buf[idx] * (1.0 - frac) + buf[idx + 1] * frac

        next_pos = self._phase + count * self._step
        drop = int(math.floor(next_pos))
        self._phase = next_pos - drop
        self._resample_buf = buf[drop:].copy() if drop < buf.size else np.empty(0, dtype=np.float32)

        return np.clip(out.astype(np.float32, copy=False), -1.0, 1.0)
