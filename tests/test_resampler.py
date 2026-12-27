"""Tests for streaming audio channel downmixing and 16kHz resampling."""

from __future__ import annotations

import numpy as np

from live_translator.audio.resampler import AudioResampler


def test_48k_stereo_to_16k_mono_length_and_frequency() -> None:
    src_rate = 48000
    duration = 1.0
    freq = 440.0
    t = np.arange(int(src_rate * duration), dtype=np.float32) / src_rate
    sine = 0.5 * np.sin(2.0 * np.pi * freq * t)
    stereo = np.column_stack([sine, sine]).reshape(-1)

    resampler = AudioResampler(src_rate=src_rate, src_channels=2, target_rate=16000)
    # Feed in 50ms chunks to exercise streaming boundary continuity
    chunk_samples = int(src_rate * 0.05) * 2
    outputs = [
        resampler.process(stereo[i : i + chunk_samples])
        for i in range(0, stereo.size, chunk_samples)
    ]
    out = np.concatenate(outputs)

    assert out.dtype == np.float32
    assert abs(out.size - 16000) <= 10
    assert float(np.max(np.abs(out))) <= 1.0

    # Verify dominant frequency via FFT matches 440 Hz
    spectrum = np.abs(np.fft.rfft(out[500:-500]))
    freqs = np.fft.rfftfreq(out[500:-500].size, d=1.0 / 16000.0)
    peak_freq = float(freqs[int(np.argmax(spectrum))])
    assert abs(peak_freq - freq) < 5.0


def test_44100_stereo_fractional_ratio_streaming() -> None:
    src_rate = 44100
    resampler = AudioResampler(src_rate=src_rate, src_channels=2, target_rate=16000)

    total_out = 0
    for _ in range(20):  # 20 x 50ms = 1.0s
        chunk = np.zeros(int(src_rate * 0.05) * 2, dtype=np.float32)
        total_out += resampler.process(chunk).size

    assert abs(total_out - 16000) <= 15


def test_multichannel_and_int16_downmix() -> None:
    resampler = AudioResampler(src_rate=16000, src_channels=6, target_rate=16000)
    # 10 frames of 6 channels at +16384 (~0.5)
    pcm_i16 = np.full(10 * 6, 16384, dtype=np.int16)
    out = resampler.process(pcm_i16)
    assert out.shape == (10,)
    assert np.allclose(out, 0.5, atol=1e-3)
