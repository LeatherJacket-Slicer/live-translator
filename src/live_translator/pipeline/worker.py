"""Real-time audio -> VAD -> interim/final ASR -> async streaming translation pipeline."""

from __future__ import annotations

import asyncio
import logging
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable

import numpy as np

from live_translator.asr.base import ASRProvider, VADEngine
from live_translator.audio.base import AudioSource
from live_translator.config.schema import AppConfig
from live_translator.models.types import PipelineState, UtteranceRecord
from live_translator.translate.base import (
    TranslationContextItem,
    TranslatorError,
    TranslatorProvider,
)
from live_translator.translate.prompt import should_skip_translation

logger = logging.getLogger(__name__)

_SILENCE_100MS = np.zeros(1600, dtype=np.float32)


@dataclass
class PipelineCallbacks:
    on_interim: Callable[[str, str], None] = lambda _text, _lang: None
    on_utterance_finalized: Callable[[UtteranceRecord], None] = lambda _rec: None
    on_translation_delta: Callable[[int, str], None] = lambda _uid, _delta: None
    on_translation_finished: Callable[[int, str], None] = lambda _uid, _full: None
    on_translation_failed: Callable[[int, str], None] = lambda _uid, _err: None
    on_status_changed: Callable[[PipelineState, str], None] = lambda _st, _msg: None
    on_audio_level: Callable[[float], None] = lambda _rms: None


class TranslationPipeline:
    """Framework-agnostic real-time translation orchestrator.

    Separates the synchronous VAD+ASR worker thread from the async HTTP SSE
    translation event loop so speech recognition never blocks on network latency.
    """

    def __init__(
        self,
        config: AppConfig,
        audio_source: AudioSource,
        vad: VADEngine,
        asr: ASRProvider,
        translator: TranslatorProvider,
        callbacks: PipelineCallbacks | None = None,
    ) -> None:
        self._config = config
        self._audio_source = audio_source
        self._vad = vad
        self._asr = asr
        self._translator = translator
        self._cb = callbacks or PipelineCallbacks()

        self._audio_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=120)
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._state_lock = threading.Lock()
        self._running = False

        self._vad_thread: threading.Thread | None = None
        self._async_thread: threading.Thread | None = None
        self._async_loop: asyncio.AbstractEventLoop | None = None
        self._async_ready = threading.Event()
        self._semaphore: asyncio.Semaphore | None = None

        self._utterance_seq = 0
        self._context_lock = threading.Lock()
        self._context: deque[TranslationContextItem] = deque(
            maxlen=max(0, int(config.translator.context_turns))
        )
        self._last_level_ts = 0.0

    @property
    def is_running(self) -> bool:
        with self._state_lock:
            return self._running

    @property
    def is_paused(self) -> bool:
        return self._pause_event.is_set()

    def update_config(
        self,
        config: AppConfig,
        translator: TranslatorProvider | None = None,
    ) -> None:
        self._config = config
        if translator is not None:
            old = self._translator
            self._translator = translator
            if self._async_loop and self._async_loop.is_running():
                asyncio.run_coroutine_threadsafe(old.close(), self._async_loop)
        with self._context_lock:
            items = list(self._context)
            maxlen = max(0, int(config.translator.context_turns))
            self._context = deque(items[-maxlen:] if maxlen else [], maxlen=maxlen)

    def start(self) -> None:
        with self._state_lock:
            if self._running:
                if self._pause_event.is_set():
                    self._pause_event.clear()
                    self._cb.on_status_changed("running", "实时翻译运行中")
                return
            self._running = True

        self._stop_event.clear()
        self._pause_event.clear()
        self._drain_queue()
        self._vad.reset()

        self._cb.on_status_changed("starting", "正在加载本地语音模型...")
        try:
            self._asr.load(self._config.asr.source_language)

            self._async_ready.clear()
            self._async_thread = threading.Thread(
                target=self._run_async_loop,
                name="translator-async-loop",
                daemon=True,
            )
            self._async_thread.start()
            self._async_ready.wait(timeout=5.0)

            self._vad_thread = threading.Thread(
                target=self._vad_asr_loop,
                name="vad-asr-worker",
                daemon=True,
            )
            self._vad_thread.start()

            dev = self._audio_source.start(
                device_name=self._config.audio.device_name,
                on_audio_16k=self._on_audio_chunk,
                on_error=lambda msg: self._cb.on_status_changed("error", msg),
            )
            self._cb.on_status_changed("running", f"正在监听：{dev.name}")
        except Exception as exc:
            logger.exception("Failed to start translation pipeline")
            self.stop()
            self._cb.on_status_changed("error", f"启动失败：{exc}")
            raise

    def pause(self) -> None:
        if not self.is_running:
            return
        self._pause_event.set()
        self._cb.on_interim("", "")
        self._cb.on_audio_level(0.0)
        self._cb.on_status_changed("paused", "已暂停")

    def resume(self) -> None:
        if not self.is_running:
            self.start()
            return
        self._drain_queue()
        self._vad.reset()
        self._pause_event.clear()
        self._cb.on_status_changed("running", "实时翻译运行中")

    def stop(self) -> None:
        with self._state_lock:
            was_running = self._running
            self._running = False

        self._stop_event.set()
        try:
            self._audio_source.stop()
        except Exception:
            logger.debug("Error stopping audio source", exc_info=True)

        if self._vad_thread is not None and self._vad_thread.is_alive():
            self._vad_thread.join(timeout=1.5)
        self._vad_thread = None

        try:
            self._asr.unload()
        except Exception:
            logger.debug("Error unloading ASR provider", exc_info=True)

        if self._async_loop is not None and self._async_loop.is_running():
            try:
                fut = asyncio.run_coroutine_threadsafe(self._translator.close(), self._async_loop)
                fut.result(timeout=1.0)
            except Exception:
                pass
            self._async_loop.call_soon_threadsafe(self._async_loop.stop)

        if self._async_thread is not None and self._async_thread.is_alive():
            self._async_thread.join(timeout=1.5)
        self._async_thread = None
        self._async_loop = None

        if was_running:
            self._cb.on_interim("", "")
            self._cb.on_audio_level(0.0)
            self._cb.on_status_changed("idle", "已停止")

    def _drain_queue(self) -> None:
        while True:
            try:
                self._audio_queue.get_nowait()
            except queue.Empty:
                break

    def _on_audio_chunk(self, samples_16k: np.ndarray) -> None:
        if self._stop_event.is_set() or self._pause_event.is_set():
            return
        now = time.monotonic()
        if now - self._last_level_ts >= 0.08:
            self._last_level_ts = now
            rms = float(np.sqrt(np.mean(samples_16k * samples_16k))) if samples_16k.size else 0.0
            self._cb.on_audio_level(min(1.0, rms * 6.0))

        try:
            self._audio_queue.put_nowait(samples_16k)
        except queue.Full:
            # Drop the oldest frame to guarantee low real-time latency
            try:
                self._audio_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._audio_queue.put_nowait(samples_16k)
            except queue.Full:
                pass

    def _run_async_loop(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._async_loop = loop
        self._semaphore = asyncio.Semaphore(2)
        self._async_ready.set()
        try:
            loop.run_forever()
        finally:
            pending = asyncio.all_tasks(loop)
            for task in pending:
                task.cancel()
            if pending:
                loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
            loop.close()

    def _vad_asr_loop(self) -> None:
        last_interim_ts = 0.0
        last_interim_text = ""

        while not self._stop_event.is_set():
            if self._pause_event.is_set():
                time.sleep(0.05)
                continue

            segments: list[np.ndarray] = []
            try:
                first_chunk = self._audio_queue.get(timeout=0.1)
                # Batch-drain ALL queued chunks before running any ASR so VAD never falls behind real time!
                chunks = [first_chunk]
                while True:
                    try:
                        chunks.append(self._audio_queue.get_nowait())
                    except queue.Empty:
                        break
                merged = chunks[0] if len(chunks) == 1 else np.concatenate(chunks)
                segments = self._vad.accept_waveform(merged)
            except queue.Empty:
                # Windows WASAPI loopback pauses callbacks when playback goes silent.
                # Inject synthetic 100ms silence frames while speech is open so VAD can finalize cleanly.
                if self._vad.is_speech_active():
                    segments = self._vad.accept_waveform(_SILENCE_100MS)
                else:
                    self._cb.on_audio_level(0.0)
                    continue

            if segments:
                last_interim_text = ""
                self._cb.on_interim("", "")
                for seg in segments:
                    if self._stop_event.is_set():
                        break
                    self._handle_final_segment(seg)
                last_interim_ts = time.monotonic()
                continue

            # In target-only mode (bilingual=False), skip interim source-text ASR so GPU/CPU
            # stays 100% free for instant finalized translation with zero queueing delay.
            if not self._config.overlay.bilingual:
                continue

            # Periodic interim transcription only when queue is caught up
            now = time.monotonic()
            min_interval = 1.2 if self._config.asr.provider == "faster_whisper" else 0.4
            interval = max(min_interval, float(self._config.asr.interim_interval_sec))
            if (
                self._audio_queue.empty()
                and self._vad.is_speech_active()
                and (now - last_interim_ts >= interval)
            ):
                active = self._vad.get_active_speech()
                if active.size >= 8000:  # >= 0.5s of audio
                    last_interim_ts = now
                    try:
                        res = self._asr.transcribe(
                            active,
                            language=self._config.asr.source_language,
                            is_final=False,
                        )
                        if res.text and res.text != last_interim_text:
                            last_interim_text = res.text
                            self._cb.on_interim(res.text, res.detected_lang)
                    except Exception:
                        logger.debug("Interim ASR error", exc_info=True)

        # Do not run extra ASR/translation work when shutting down — exit immediately.

    def _handle_final_segment(self, seg_16k: np.ndarray) -> None:
        if seg_16k.size < 3200:  # < 200ms
            return
        t0 = time.monotonic()
        try:
            res = self._asr.transcribe(
                seg_16k,
                language=self._config.asr.source_language,
                is_final=True,
            )
        except Exception as exc:
            logger.warning("Final ASR failed: %s", exc)
            self._cb.on_status_changed("error", f"本地识别异常：{exc}")
            return
        asr_sec = time.monotonic() - t0

        if not res.text:
            return

        self._utterance_seq += 1
        uid = self._utterance_seq
        target_lang = self._config.translator.target_language
        src_lang = res.detected_lang or self._config.asr.source_language
        duration_sec = round(seg_16k.size / 16000.0, 2)

        skip = self._config.translator.skip_same_language and should_skip_translation(
            src_lang, target_lang
        )

        record = UtteranceRecord(
            id=uid,
            created_at=time.time(),
            duration_sec=duration_sec,
            source_lang=src_lang,
            target_lang=target_lang,
            source_text=res.text,
            translated_text="",
            status="skipped" if skip else "translating",
        )
        self._cb.on_utterance_finalized(record)

        if skip:
            logger.info("[perf] uid=%d seg=%.2fs asr=%.2fs skipped(same_lang)", uid, duration_sec, asr_sec)
            return

        loop = self._async_loop
        if loop is not None and loop.is_running():
            asyncio.run_coroutine_threadsafe(
                self._translate_utterance(uid, res.text, src_lang, target_lang, duration_sec, asr_sec),
                loop,
            )

    async def _translate_utterance(
        self,
        utterance_id: int,
        source_text: str,
        source_lang: str,
        target_lang: str,
        duration_sec: float = 0.0,
        asr_sec: float = 0.0,
    ) -> None:
        sem = self._semaphore
        if sem is None:
            return

        async with sem:
            with self._context_lock:
                ctx_snapshot = list(self._context)

            chunks: list[str] = []
            t_req = time.monotonic()
            ttft_sec: float | None = None
            try:
                async for delta in self._translator.stream_translate(
                    text=source_text,
                    source_lang=source_lang,
                    target_lang=target_lang,
                    context=ctx_snapshot,
                ):
                    if ttft_sec is None:
                        ttft_sec = time.monotonic() - t_req
                    chunks.append(delta)
                    self._cb.on_translation_delta(utterance_id, delta)

                full_text = "".join(chunks).strip()
                tr_sec = time.monotonic() - t_req
                logger.info(
                    "[perf] uid=%d seg=%.2fs asr=%.2fs ttft=%.2fs translate=%.2fs e2e=%.2fs",
                    utterance_id,
                    duration_sec,
                    asr_sec,
                    ttft_sec or tr_sec,
                    tr_sec,
                    asr_sec + (ttft_sec or tr_sec),
                )
                self._cb.on_translation_finished(utterance_id, full_text)
                if full_text:
                    with self._context_lock:
                        self._context.append(
                            TranslationContextItem(
                                source_text=source_text,
                                translated_text=full_text,
                            )
                        )
            except TranslatorError as exc:
                self._cb.on_translation_failed(utterance_id, str(exc))
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("Unexpected translation error: %s", exc)
                self._cb.on_translation_failed(utterance_id, f"翻译异常：{exc}")
