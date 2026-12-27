"""Audio capture and resampling components."""

from live_translator.audio.base import AudioCallback, AudioSource
from live_translator.audio.resampler import AudioResampler
from live_translator.audio.wasapi_loopback import WasapiLoopbackSource

__all__ = [
    "AudioCallback",
    "AudioResampler",
    "AudioSource",
    "WasapiLoopbackSource",
]
