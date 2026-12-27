"""Windows WASAPI Loopback audio capture via PyAudioWPatch."""

from __future__ import annotations

import logging
import threading
from typing import Any

import numpy as np

from live_translator.audio.base import AudioCallback, AudioSource, ErrorCallback
from live_translator.audio.resampler import AudioResampler
from live_translator.models.types import AudioDeviceInfo

logger = logging.getLogger(__name__)


class WasapiLoopbackSource(AudioSource):
    """Captures system playback audio on Windows without virtual audio cables."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pa: Any = None
        self._stream: Any = None
        self._running = False
        self._active_device: AudioDeviceInfo | None = None

    @staticmethod
    def _import_pyaudio() -> Any:
        try:
            import pyaudiowpatch as pyaudio  # type: ignore[import-untyped]
        except ImportError as exc:
            raise RuntimeError(
                "未安装 PyAudioWPatch，无法捕获 Windows 系统音频。请运行 `uv sync`。"
            ) from exc
        return pyaudio

    def list_devices(self) -> list[AudioDeviceInfo]:
        pyaudio = self._import_pyaudio()
        pa = pyaudio.PyAudio()
        try:
            default_speaker_name = ""
            try:
                wasapi_info = pa.get_host_api_info_by_type(pyaudio.paWASAPI)
                default_out = pa.get_device_info_by_index(wasapi_info["defaultOutputDevice"])
                default_speaker_name = str(default_out.get("name", ""))
            except Exception:
                logger.debug("Unable to resolve default WASAPI output device", exc_info=True)

            devices: list[AudioDeviceInfo] = []
            for dev in pa.get_loopback_device_info_generator():
                name = str(dev.get("name", ""))
                is_default = bool(
                    default_speaker_name
                    and (
                        name.startswith(default_speaker_name)
                        or default_speaker_name in name
                    )
                )
                devices.append(
                    AudioDeviceInfo(
                        index=int(dev["index"]),
                        name=name,
                        channels=max(1, int(dev.get("maxInputChannels", 2))),
                        sample_rate=max(8000, int(round(float(dev.get("defaultSampleRate", 48000))))),
                        is_loopback=True,
                        is_default=is_default,
                    )
                )

            devices.sort(key=lambda d: (not d.is_default, d.name.lower()))
            return devices
        finally:
            pa.terminate()

    def start(
        self,
        device_name: str,
        on_audio_16k: AudioCallback,
        on_error: ErrorCallback | None = None,
    ) -> AudioDeviceInfo:
        with self._lock:
            self._stop_unlocked()
            pyaudio = self._import_pyaudio()
            pa = pyaudio.PyAudio()
            try:
                target = self._resolve_device(pa, pyaudio, device_name)
                resampler = AudioResampler(
                    src_rate=target.sample_rate,
                    src_channels=target.channels,
                    target_rate=16000,
                )
                frames_per_buffer = max(512, int(target.sample_rate * 0.05))  # ~50ms chunks

                sample_dtype: np.dtype[Any] = np.dtype(np.float32)

                def _callback(
                    in_data: bytes | None,
                    _frame_count: int,
                    _time_info: dict[str, Any],
                    _status: int,
                ) -> tuple[None, int]:
                    if in_data:
                        try:
                            pcm = np.frombuffer(in_data, dtype=sample_dtype)
                            chunk_16k = resampler.process(pcm)
                            if chunk_16k.size > 0:
                                on_audio_16k(chunk_16k)
                        except Exception as exc:
                            logger.warning("Audio callback processing error: %s", exc)
                            if on_error:
                                on_error(f"音频处理异常: {exc}")
                    return (None, pyaudio.paContinue)

                try:
                    stream = pa.open(
                        format=pyaudio.paFloat32,
                        channels=target.channels,
                        rate=target.sample_rate,
                        input=True,
                        input_device_index=target.index,
                        frames_per_buffer=frames_per_buffer,
                        stream_callback=_callback,
                    )
                except OSError:
                    # Some Windows audio drivers expose WASAPI loopback as 16-bit PCM only
                    sample_dtype = np.dtype(np.int16)
                    stream = pa.open(
                        format=pyaudio.paInt16,
                        channels=target.channels,
                        rate=target.sample_rate,
                        input=True,
                        input_device_index=target.index,
                        frames_per_buffer=frames_per_buffer,
                        stream_callback=_callback,
                    )

                stream.start_stream()
                self._pa = pa
                self._stream = stream
                self._active_device = target
                self._running = True
                return target
            except Exception:
                pa.terminate()
                raise

    @staticmethod
    def _resolve_device(pa: Any, pyaudio: Any, device_name: str) -> AudioDeviceInfo:
        if device_name.strip():
            wanted = device_name.strip()
            for dev in pa.get_loopback_device_info_generator():
                if str(dev.get("name", "")) == wanted:
                    return AudioDeviceInfo(
                        index=int(dev["index"]),
                        name=wanted,
                        channels=max(1, int(dev.get("maxInputChannels", 2))),
                        sample_rate=max(8000, int(round(float(dev.get("defaultSampleRate", 48000))))),
                        is_loopback=True,
                        is_default=False,
                    )

        default_dev = pa.get_default_wasapi_loopback()
        return AudioDeviceInfo(
            index=int(default_dev["index"]),
            name=str(default_dev.get("name", "Default Loopback")),
            channels=max(1, int(default_dev.get("maxInputChannels", 2))),
            sample_rate=max(8000, int(round(float(default_dev.get("defaultSampleRate", 48000))))),
            is_loopback=True,
            is_default=True,
        )

    def stop(self) -> None:
        with self._lock:
            self._stop_unlocked()

    def _stop_unlocked(self) -> None:
        self._running = False
        self._active_device = None
        if self._stream is not None:
            try:
                if self._stream.is_active():
                    self._stream.stop_stream()
                self._stream.close()
            except Exception:
                logger.debug("Error closing WASAPI stream", exc_info=True)
            finally:
                self._stream = None
        if self._pa is not None:
            try:
                self._pa.terminate()
            except Exception:
                logger.debug("Error terminating PyAudio", exc_info=True)
            finally:
                self._pa = None

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._running
