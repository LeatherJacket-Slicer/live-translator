"""End-to-end tests for TranslationPipeline using fake Audio, VAD, ASR, and Translator."""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import AsyncIterator

import numpy as np

from live_translator.asr.base import ASRProvider, VADEngine
from live_translator.asr.sensevoice import clean_transcript_text, normalize_lang_code
from live_translator.audio.base import AudioCallback, AudioSource, ErrorCallback
from live_translator.config.schema import AppConfig
from live_translator.models.types import ASRResult, AudioDeviceInfo, UtteranceRecord
from live_translator.pipeline.worker import PipelineCallbacks, TranslationPipeline
from live_translator.translate.base import TranslationContextItem, TranslatorProvider


class _FakeAudioSource(AudioSource):
    def __init__(self) -> None:
        self._cb: AudioCallback | None = None
        self._running = False

    def list_devices(self) -> list[AudioDeviceInfo]:
        return [AudioDeviceInfo(0, "Fake Speakers [Loopback]", 2, 48000, True, True)]

    def start(
        self,
        device_name: str,
        on_audio_16k: AudioCallback,
        on_error: ErrorCallback | None = None,
    ) -> AudioDeviceInfo:
        self._cb = on_audio_16k
        self._running = True
        return self.list_devices()[0]

    def stop(self) -> None:
        self._running = False
        self._cb = None

    @property
    def is_running(self) -> bool:
        return self._running

    def push(self, chunk: np.ndarray) -> None:
        if self._cb is not None:
            self._cb(chunk)


class _FakeVAD(VADEngine):
    """Treats non-zero audio as speech and finalizes after 3 consecutive silence chunks."""

    def __init__(self) -> None:
        self._buf: list[np.ndarray] = []
        self._active = False
        self._silent_frames = 0

    def accept_waveform(self, samples_16k: np.ndarray) -> list[np.ndarray]:
        energy = float(np.max(np.abs(samples_16k))) if samples_16k.size else 0.0
        if energy > 0.01:
            self._active = True
            self._silent_frames = 0
            self._buf.append(samples_16k.copy())
            return []
        if self._active:
            self._silent_frames += 1
            if self._silent_frames >= 3:
                seg = np.concatenate(self._buf)
                self._buf.clear()
                self._active = False
                self._silent_frames = 0
                return [seg]
        return []

    def is_speech_active(self) -> bool:
        return self._active

    def get_active_speech(self) -> np.ndarray:
        return np.concatenate(self._buf) if self._buf else np.empty(0, dtype=np.float32)

    def flush(self) -> list[np.ndarray]:
        if self._buf:
            seg = np.concatenate(self._buf)
            self._buf.clear()
            self._active = False
            return [seg]
        return []

    def reset(self) -> None:
        self._buf.clear()
        self._active = False
        self._silent_frames = 0


class _FakeASR(ASRProvider):
    def __init__(self, responses: list[ASRResult]) -> None:
        self._responses = list(responses)
        self._loaded = False

    def load(self, language: str = "auto") -> None:
        self._loaded = True

    def transcribe(
        self,
        audio_16k: np.ndarray,
        language: str = "auto",
        is_final: bool = True,
    ) -> ASRResult:
        if not is_final:
            return ASRResult(text="Good mor", detected_lang="en", is_final=False)
        if self._responses:
            return self._responses.pop(0)
        return ASRResult(text="", detected_lang="", is_final=True)

    def unload(self) -> None:
        self._loaded = False

    @property
    def is_loaded(self) -> bool:
        return self._loaded


class _FakeTranslator(TranslatorProvider):
    def __init__(self) -> None:
        self.received_contexts: list[list[TranslationContextItem]] = []

    async def stream_translate(
        self,
        text: str,
        source_lang: str,
        target_lang: str,
        context: list[TranslationContextItem],
    ) -> AsyncIterator[str]:
        self.received_contexts.append(list(context))
        await asyncio.sleep(0.02)
        yield f"[{target_lang}] "
        await asyncio.sleep(0.02)
        yield f"译:{text}"

    async def test_connection(self) -> tuple[bool, str]:
        return (True, "ok")

    async def close(self) -> None:
        return None


def test_sensevoice_clean_and_normalize() -> None:
    assert normalize_lang_code("<|en|>") == "en"
    assert normalize_lang_code("zh-CN") == "zh"
    assert clean_transcript_text("<|en|><|NEUTRAL|>  Hello   world! ") == "Hello world!"
    assert clean_transcript_text("<|BGM|> ... ") == ""


def test_pipeline_silence_injection_interim_and_context_window() -> None:
    cfg = AppConfig()
    cfg.asr.interim_interval_sec = 0.3
    cfg.translator.target_language = "zh-CN"
    cfg.translator.skip_same_language = True

    audio = _FakeAudioSource()
    vad = _FakeVAD()
    asr = _FakeASR(
        [
            ASRResult(text="Good morning everyone.", detected_lang="en", is_final=True),
            ASRResult(text="今天天气真好。", detected_lang="zh", is_final=True),
            ASRResult(text="Let's begin the meeting.", detected_lang="en", is_final=True),
        ]
    )
    translator = _FakeTranslator()

    interims: list[str] = []
    finalized: list[UtteranceRecord] = []
    deltas: dict[int, list[str]] = {}
    finished: dict[int, str] = {}
    done_event = threading.Event()

    def on_finished(uid: int, full: str) -> None:
        finished[uid] = full
        if len(finished) >= 2:  # utterances 1 and 3 translated; utterance 2 skipped
            done_event.set()

    callbacks = PipelineCallbacks(
        on_interim=lambda text, _lang: interims.append(text) if text else None,
        on_utterance_finalized=finalized.append,
        on_translation_delta=lambda uid, d: deltas.setdefault(uid, []).append(d),
        on_translation_finished=on_finished,
    )

    pipeline = TranslationPipeline(cfg, audio, vad, asr, translator, callbacks)
    pipeline.start()
    try:
        speech_chunk = np.full(8000, 0.25, dtype=np.float32)  # 0.5s speech

        # Utterance 1 (English): push speech, then STOP pushing so synthetic silence injection finalizes it!
        audio.push(speech_chunk)
        time.sleep(0.55)  # triggers interim + synthetic silence finalization

        # Utterance 2 (Chinese -> should be skipped since target is zh-CN)
        audio.push(speech_chunk)
        time.sleep(0.55)

        # Utterance 3 (English -> should receive Utterance 1 as context!)
        audio.push(speech_chunk)
        assert done_event.wait(timeout=3.0), f"Timed out waiting for translations: {finished}"
    finally:
        pipeline.stop()

    assert len(finalized) == 3
    assert finalized[0].source_text == "Good morning everyone."
    assert finalized[1].status == "skipped"
    assert finalized[2].source_text == "Let's begin the meeting."

    assert finished[1] == "[zh-CN] 译:Good morning everyone."
    assert finished[3] == "[zh-CN] 译:Let's begin the meeting."
    assert 2 not in finished
    assert deltas[1] == ["[zh-CN] ", "译:Good morning everyone."]

    # Verify rolling context passed utterance 1 into utterance 3
    assert len(translator.received_contexts) == 2
    assert translator.received_contexts[0] == []
    assert len(translator.received_contexts[1]) == 1
    assert translator.received_contexts[1][0].source_text == "Good morning everyone."
    assert translator.received_contexts[1][0].translated_text == "[zh-CN] 译:Good morning everyone."


def test_target_only_mode_skips_interim_asr() -> None:
    cfg = AppConfig()
    cfg.overlay.bilingual = False
    cfg.asr.interim_interval_sec = 0.3

    audio = _FakeAudioSource()
    vad = _FakeVAD()
    interim_calls: list[bool] = []

    class _CountingASR(_FakeASR):
        def transcribe(self, audio_16k: np.ndarray, language: str = "auto", is_final: bool = True) -> ASRResult:
            if not is_final:
                interim_calls.append(True)
            return super().transcribe(audio_16k, language=language, is_final=is_final)

    asr = _CountingASR([ASRResult(text="Hello.", detected_lang="en", is_final=True)])
    translator = _FakeTranslator()
    done = threading.Event()
    callbacks = PipelineCallbacks(on_translation_finished=lambda _u, _f: done.set())

    pipeline = TranslationPipeline(cfg, audio, vad, asr, translator, callbacks)
    pipeline.start()
    try:
        audio.push(np.full(8000, 0.25, dtype=np.float32))
        assert done.wait(timeout=3.0)
    finally:
        pipeline.stop()

    assert interim_calls == []
