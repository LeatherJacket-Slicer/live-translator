"""Application entry point and PySide6 controller wiring."""

from __future__ import annotations

import logging
import os
import signal
import sys
import threading

from PySide6.QtCore import QObject, QThread, QTimer, Signal
from PySide6.QtNetwork import QLocalServer, QLocalSocket
from PySide6.QtWidgets import QApplication, QMessageBox

from live_translator.asr.base import ASRProvider
from live_translator.asr.faster_whisper_asr import FasterWhisperASR
from live_translator.asr.sensevoice import SenseVoiceASR
from live_translator.asr.vad import SileroVAD
from live_translator.audio.wasapi_loopback import WasapiLoopbackSource
from live_translator.config.schema import AppConfig, OverlayConfig, default_data_dir
from live_translator.config.store import ConfigStore
from live_translator.models.manager import ModelManager
from live_translator.models.types import PipelineState, UtteranceRecord
from live_translator.pipeline.history import TranscriptHistory
from live_translator.pipeline.worker import PipelineCallbacks, TranslationPipeline
from live_translator.platform.win32 import GlobalHotkeyManager
from live_translator.translate.openai_compat import OpenAICompatTranslator
from live_translator.ui.history_dialog import HistoryDialog
from live_translator.ui.model_dialog import ModelDownloadDialog
from live_translator.ui.overlay import SubtitleOverlayWindow
from live_translator.ui.settings_dialog import SettingsDialog
from live_translator.ui.tray import SystemTrayController, create_app_icon

logger = logging.getLogger(__name__)
_SINGLE_INSTANCE_KEY = "LiveTranslatorSingleInstanceSocket_v1"


class QtPipelineBridge(QObject):
    """Marshals background worker callbacks safely onto the Qt main UI thread."""

    interim_updated = Signal(str, str)
    utterance_finalized = Signal(object)
    translation_delta = Signal(int, str)
    translation_finished = Signal(int, str)
    translation_failed = Signal(int, str)
    status_changed = Signal(str, str)
    audio_level_updated = Signal(float)

    def as_callbacks(self) -> PipelineCallbacks:
        return PipelineCallbacks(
            on_interim=self.interim_updated.emit,
            on_utterance_finalized=self.utterance_finalized.emit,
            on_translation_delta=self.translation_delta.emit,
            on_translation_finished=self.translation_finished.emit,
            on_translation_failed=self.translation_failed.emit,
            on_status_changed=self.status_changed.emit,
            on_audio_level=self.audio_level_updated.emit,
        )


class _PipelineStartWorker(QThread):
    """Starts TranslationPipeline off the Qt main thread so loading large models never freezes UI."""

    finished_result = Signal(bool, str)

    def __init__(self, pipeline: TranslationPipeline, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._pipeline = pipeline

    def run(self) -> None:
        try:
            self._pipeline.start()
            self.finished_result.emit(True, "")
        except Exception as exc:
            logger.exception("Could not start pipeline")
            self.finished_result.emit(False, str(exc))


class AppController(QObject):
    """Owns app lifecycle, configuration, pipeline, overlay, tray, and hotkeys."""

    def __init__(self, app: QApplication, ipc_server: QLocalServer | None = None) -> None:
        super().__init__(app)
        self._app = app
        self._ipc_server = ipc_server
        self._shutting_down = False
        self._store = ConfigStore()
        self._config: AppConfig = self._store.load()
        # Never boot locked in click-through mode; click-through is per-session only
        self._config.overlay.click_through = False
        self._history = TranscriptHistory()
        self._audio_source = WasapiLoopbackSource()
        self._bridge = QtPipelineBridge(self)
        self._pipeline: TranslationPipeline | None = None
        self._start_worker: _PipelineStartWorker | None = None
        self._pipeline_state: PipelineState = "idle"
        self._history_dialog: HistoryDialog | None = None

        self._icon = create_app_icon()
        self._app.setWindowIcon(self._icon)

        self._overlay = SubtitleOverlayWindow(self._config)
        self._tray = SystemTrayController(self._icon, self)
        self._hotkeys = GlobalHotkeyManager(self)
        self._hotkeys.install(self._app)

        self._connect_signals()
        self._register_hotkeys()
        self._sync_tray_labels()

        self._tray.show()
        self._overlay.show()

        # Check local models shortly after UI paints so first launch feels instant
        QTimer.singleShot(250, self._check_models_on_startup)

    def _connect_signals(self) -> None:
        # Bridge -> Overlay & History
        self._bridge.interim_updated.connect(self._overlay.set_interim_text)
        self._bridge.utterance_finalized.connect(self._on_utterance_finalized)
        self._bridge.translation_delta.connect(self._on_translation_delta)
        self._bridge.translation_finished.connect(self._on_translation_finished)
        self._bridge.translation_failed.connect(self._on_translation_failed)
        self._bridge.status_changed.connect(self._on_status_changed)
        self._bridge.audio_level_updated.connect(self._overlay.set_audio_level)

        # Overlay actions
        self._overlay.toggle_running_requested.connect(self.toggle_running)
        self._overlay.source_language_changed.connect(self._on_quick_source_lang)
        self._overlay.target_language_changed.connect(self._on_quick_target_lang)
        self._overlay.bilingual_toggled.connect(self._on_quick_bilingual)
        self._overlay.click_through_toggled.connect(self.set_click_through)
        self._overlay.open_history_requested.connect(self.open_history)
        self._overlay.open_settings_requested.connect(self.open_settings)
        self._overlay.hide_requested.connect(self.hide_overlay)
        self._overlay.quit_requested.connect(self.shutdown)
        self._overlay.geometry_changed.connect(self._on_overlay_geometry)

        # Tray actions
        self._tray.toggle_running_requested.connect(self.toggle_running)
        self._tray.toggle_click_through_requested.connect(self.toggle_click_through)
        self._tray.toggle_visibility_requested.connect(self.toggle_visibility)
        self._tray.open_history_requested.connect(self.open_history)
        self._tray.open_settings_requested.connect(self.open_settings)
        self._tray.open_model_manager_requested.connect(self.open_model_manager)
        self._tray.quit_requested.connect(self.shutdown)

        # Global hotkeys
        self._hotkeys.hotkey_triggered.connect(self._on_hotkey)

    def _register_hotkeys(self) -> None:
        hk = self._config.hotkeys
        self._hotkeys.register_all(
            {
                "toggle_running": hk.toggle_running,
                "toggle_click_through": hk.toggle_click_through,
                "toggle_visibility": hk.toggle_visibility,
            }
        )

    def _on_hotkey(self, action: str) -> None:
        if action == "toggle_running":
            self.toggle_running()
        elif action == "toggle_click_through":
            self.toggle_click_through()
        elif action == "toggle_visibility":
            self.toggle_visibility()

    def _save_config_safe(self) -> bool:
        try:
            saved_click_through = self._config.overlay.click_through
            self._config.overlay.click_through = False
            try:
                self._store.save(self._config)
            finally:
                self._config.overlay.click_through = saved_click_through
            logger.info("Configuration saved to %s", self._store.path)
            return True
        except Exception as exc:
            logger.exception("Failed to save configuration to %s", self._store.path)
            QMessageBox.warning(
                None,
                "保存配置失败",
                f"无法写入配置文件：\n{self._store.path}\n\n错误：{exc}",
            )
            return False

    def _check_models_on_startup(self) -> None:
        mgr = ModelManager(self._config.resolved_model_dir())
        ready = (
            mgr.is_whisper_ready(self._config.asr.whisper_model)
            if self._config.asr.provider == "faster_whisper"
            else mgr.is_ready()
        )
        if not ready:
            label = (
                f"Faster-Whisper ({self._config.asr.whisper_model})"
                if self._config.asr.provider == "faster_whisper"
                else "SenseVoice-Small (~230MB)"
            )
            self._overlay.show_toast(f"请先下载本地语音模型：{label}")
            self.open_model_manager()
        else:
            translator = OpenAICompatTranslator(self._config.translator)
            err = translator.config_error()
            if err:
                self._overlay.show_toast(f"提示：{err}")

    def _ensure_models_ready(self) -> bool:
        mgr = ModelManager(self._config.resolved_model_dir())
        if self._config.asr.provider == "faster_whisper":
            if mgr.is_whisper_ready(self._config.asr.whisper_model):
                return True
        elif mgr.is_ready():
            return True
        return self.open_model_manager()

    def _build_asr_provider(self, mgr: ModelManager) -> ASRProvider:
        if self._config.asr.provider == "faster_whisper":
            return FasterWhisperASR(
                model_size=self._config.asr.whisper_model,
                download_root=mgr.paths.root_dir,
                local_model_dir=mgr.whisper_dir(self._config.asr.whisper_model),
                device=self._config.asr.whisper_device,
                num_threads=self._config.asr.num_threads,
                mirror=self._config.asr.whisper_mirror,
            )
        paths = mgr.paths
        return SenseVoiceASR(
            model_path=paths.sensevoice_model,
            tokens_path=paths.sensevoice_tokens,
            num_threads=self._config.asr.num_threads,
        )

    def _build_pipeline(self) -> TranslationPipeline:
        mgr = ModelManager(self._config.resolved_model_dir())
        paths = mgr.paths
        vad = SileroVAD(
            model_path=paths.silero_vad,
            threshold=self._config.asr.vad_threshold,
            min_silence_duration=self._config.asr.min_silence_duration,
            min_speech_duration=self._config.asr.min_speech_duration,
            max_speech_duration=self._config.asr.max_speech_duration,
            num_threads=1,
        )
        asr = self._build_asr_provider(mgr)
        translator = OpenAICompatTranslator(self._config.translator)
        return TranslationPipeline(
            config=self._config,
            audio_source=self._audio_source,
            vad=vad,
            asr=asr,
            translator=translator,
            callbacks=self._bridge.as_callbacks(),
        )

    def toggle_running(self) -> None:
        if self._start_worker is not None and self._start_worker.isRunning():
            return
        if self._pipeline is not None and self._pipeline.is_running:
            if self._pipeline.is_paused:
                self._pipeline.resume()
            else:
                self._pipeline.pause()
            self._sync_tray_labels()
            return

        if not self._ensure_models_ready():
            return

        try:
            self._pipeline = self._build_pipeline()
        except Exception as exc:
            logger.exception("Could not initialize pipeline")
            self._overlay.set_pipeline_status("error", f"初始化失败：{exc}")
            self._pipeline = None
            self._sync_tray_labels()
            return

        self._overlay.set_pipeline_status("starting", "正在加载本地语音模型…")
        self._start_worker = _PipelineStartWorker(self._pipeline, self)
        self._start_worker.finished_result.connect(self._on_pipeline_started)
        self._start_worker.start()

    def _on_pipeline_started(self, ok: bool, error_msg: str) -> None:
        if not ok:
            self._overlay.set_pipeline_status("error", f"启动失败：{error_msg}")
            self._pipeline = None
        self._sync_tray_labels()

    def _restart_pipeline_if_running(self) -> None:
        was_active = (
            self._pipeline is not None
            and self._pipeline.is_running
            and not self._pipeline.is_paused
        )
        if self._pipeline is not None:
            self._pipeline.stop()
            self._pipeline = None
        if was_active:
            self.toggle_running()

    def set_click_through(self, enabled: bool) -> None:
        self._config.overlay.click_through = enabled
        self._overlay.set_click_through(enabled, self._config.hotkeys.toggle_click_through)
        self._sync_tray_labels()

    def toggle_click_through(self) -> None:
        self.set_click_through(not self._config.overlay.click_through)

    def hide_overlay(self) -> None:
        self._overlay.hide()
        self._sync_tray_labels()
        self._tray.show_message(
            "Live Translator 已最小化到托盘",
            f"双击托盘图标或按 {self._config.hotkeys.toggle_visibility} 重新显示字幕窗",
        )

    def show_overlay(self) -> None:
        self._overlay.show()
        self._overlay.raise_()
        self._sync_tray_labels()

    def toggle_visibility(self) -> None:
        if self._overlay.isVisible():
            self._overlay.hide()
        else:
            self._overlay.show()
            self._overlay.raise_()
        self._sync_tray_labels()

    def open_history(self) -> None:
        if self._history_dialog is None:
            self._history_dialog = HistoryDialog(self._history)
        self._history_dialog.refresh()
        self._history_dialog.show()
        self._history_dialog.raise_()
        self._history_dialog.activateWindow()

    def open_model_manager(
        self,
        mode: str | None = None,
        whisper_model: str | None = None,
        default_mirror: str | None = None,
    ) -> bool:
        use_mode = mode or self._config.asr.provider
        use_wmodel = whisper_model or self._config.asr.whisper_model
        use_mirror = default_mirror or self._config.asr.whisper_mirror
        dlg = ModelDownloadDialog(
            self._config.resolved_model_dir(),
            mode=use_mode,
            whisper_model=use_wmodel,
            default_mirror=use_mirror,
        )
        accepted = dlg.exec() == ModelDownloadDialog.DialogCode.Accepted
        if dlg.selected_model_dir != self._config.resolved_model_dir():
            self._config.asr.model_dir = str(dlg.selected_model_dir)
            self._save_config_safe()
        mgr = ModelManager(self._config.resolved_model_dir())
        if use_mode == "faster_whisper":
            return accepted or mgr.is_whisper_ready(use_wmodel)
        return accepted or mgr.is_ready()

    def open_settings(self) -> None:
        old_device = self._config.audio.device_name
        old_vad = (
            self._config.asr.provider,
            self._config.asr.whisper_model,
            self._config.asr.whisper_device,
            self._config.asr.whisper_mirror,
            self._config.asr.min_silence_duration,
            self._config.asr.max_speech_duration,
            self._config.asr.num_threads,
            self._config.asr.model_dir,
        )

        dlg = SettingsDialog(self._config, self._audio_source.list_devices)
        dlg.overlay_preview_changed.connect(self._on_overlay_preview)
        dlg.open_model_manager_requested.connect(
            lambda provider, wmodel, wmirror: self._open_model_manager_from_settings(
                dlg, provider, wmodel, wmirror
            )
        )

        if dlg.exec() == SettingsDialog.DialogCode.Accepted:
            self._config = dlg.result_config()
            saved = self._save_config_safe()
            self._overlay.apply_overlay_config(self._config.overlay)
            self._overlay.sync_language_selectors(
                self._config.asr.source_language,
                self._config.translator.target_language,
            )
            self._register_hotkeys()
            self._sync_tray_labels()

            new_vad = (
                self._config.asr.provider,
                self._config.asr.whisper_model,
                self._config.asr.whisper_device,
                self._config.asr.whisper_mirror,
                self._config.asr.min_silence_duration,
                self._config.asr.max_speech_duration,
                self._config.asr.num_threads,
                self._config.asr.model_dir,
            )
            if self._config.audio.device_name != old_device or new_vad != old_vad:
                self._restart_pipeline_if_running()
            elif self._pipeline is not None:
                self._pipeline.update_config(
                    self._config,
                    translator=OpenAICompatTranslator(self._config.translator),
                )
            if saved:
                self._overlay.show_toast(f"设置已保存（翻译模型：{self._config.translator.model}）")
            if self._config.asr.provider == "faster_whisper":
                mgr = ModelManager(self._config.resolved_model_dir())
                if not mgr.is_whisper_ready(self._config.asr.whisper_model):
                    self.open_model_manager()

    def _open_model_manager_from_settings(
        self,
        dlg: SettingsDialog,
        provider: str,
        whisper_model: str,
        whisper_mirror: str,
    ) -> None:
        self.open_model_manager(
            mode=provider,
            whisper_model=whisper_model,
            default_mirror=whisper_mirror,
        )
        dlg.refresh_model_status(self._config.asr.model_dir)

    def _on_overlay_preview(self, preview: OverlayConfig) -> None:
        self._overlay.apply_overlay_config(preview)

    def _on_quick_source_lang(self, lang: str) -> None:
        self._config.asr.source_language = lang
        self._store.save(self._config)
        if self._pipeline is not None:
            self._pipeline.update_config(self._config)

    def _on_quick_target_lang(self, lang: str) -> None:
        self._config.translator.target_language = lang
        self._store.save(self._config)
        if self._pipeline is not None:
            self._pipeline.update_config(
                self._config,
                translator=OpenAICompatTranslator(self._config.translator),
            )

    def _on_quick_bilingual(self, bilingual: bool) -> None:
        self._config.overlay.bilingual = bilingual
        self._save_config_safe()
        self._overlay.apply_overlay_config(self._config.overlay)
        if self._pipeline is not None:
            self._pipeline.update_config(self._config)

    def _on_overlay_geometry(self, x: int, y: int, w: int, h: int) -> None:
        self._config.overlay.x = x
        self._config.overlay.y = y
        self._config.overlay.width = w
        self._config.overlay.height = h
        self._store.save(self._config)

    # --- Pipeline UI Updates ---

    def _on_utterance_finalized(self, record: UtteranceRecord) -> None:
        self._history.add(record)
        self._overlay.add_final_utterance(record)
        if self._history_dialog and self._history_dialog.isVisible():
            self._history_dialog.refresh()

    def _on_translation_delta(self, uid: int, delta: str) -> None:
        self._history.append_translation_delta(uid, delta)
        self._overlay.append_translation_delta(uid, delta)

    def _on_translation_finished(self, uid: int, full_text: str) -> None:
        self._history.set_translation_done(uid, full_text)
        self._overlay.finish_translation(uid, full_text)
        if self._history_dialog and self._history_dialog.isVisible():
            self._history_dialog.refresh()

    def _on_translation_failed(self, uid: int, error_msg: str) -> None:
        self._history.set_translation_error(uid, error_msg)
        self._overlay.fail_translation(uid, error_msg)
        if self._history_dialog and self._history_dialog.isVisible():
            self._history_dialog.refresh()

    def _on_status_changed(self, state: str, message: str) -> None:
        self._pipeline_state = state  # type: ignore[assignment]
        self._overlay.set_pipeline_status(self._pipeline_state, message)
        self._sync_tray_labels()

    def _sync_tray_labels(self) -> None:
        running = (
            self._pipeline is not None
            and self._pipeline.is_running
            and not self._pipeline.is_paused
        )
        hk = self._config.hotkeys
        self._tray.update_state(
            is_running=running,
            click_through=self._config.overlay.click_through,
            visible=self._overlay.isVisible(),
            run_hotkey=hk.toggle_running,
            lock_hotkey=hk.toggle_click_through,
            vis_hotkey=hk.toggle_visibility,
        )

    def shutdown(self) -> None:
        if self._shutting_down:
            return
        self._shutting_down = True
        logger.info("Shutting down Live Translator...")

        # Hide visual UI immediately so close feels instantaneous
        self._tray.hide()
        self._overlay.force_close()
        if self._history_dialog is not None:
            self._history_dialog.close()
            self._history_dialog = None

        # Safety watchdog: guarantee process exits cleanly even if CUDA/PortAudio C++
        # destructors hang during Windows interpreter teardown.
        watchdog = threading.Timer(2.0, lambda: os._exit(0))
        watchdog.daemon = True
        watchdog.start()

        self._hotkeys.unregister_all()
        if self._start_worker is not None and self._start_worker.isRunning():
            self._start_worker.wait(1000)
        if self._pipeline is not None:
            self._pipeline.stop()
            self._pipeline = None
        if self._ipc_server is not None:
            self._ipc_server.close()
            QLocalServer.removeServer(_SINGLE_INSTANCE_KEY)

        for handler in logging.getLogger().handlers:
            try:
                handler.flush()
            except Exception:
                pass
        self._app.quit()


def _notify_existing_instance() -> bool:
    sock = QLocalSocket()
    sock.connectToServer(_SINGLE_INSTANCE_KEY)
    if sock.waitForConnected(250):
        sock.write(b"SHOW")
        sock.flush()
        sock.waitForBytesWritten(250)
        sock.disconnectFromServer()
        return True
    return False


def _configure_logging() -> None:
    handlers: list[logging.Handler] = []
    if sys.stderr is not None:
        handlers.append(logging.StreamHandler(sys.stderr))
    try:
        log_dir = default_data_dir()
        log_dir.mkdir(parents=True, exist_ok=True)
        handlers.append(
            logging.FileHandler(log_dir / "live_translator.log", encoding="utf-8")
        )
    except OSError:
        pass
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=handlers or None,
    )


def main() -> int:
    _configure_logging()

    app = QApplication(sys.argv)
    app.setApplicationName("Live Translator")
    app.setQuitOnLastWindowClosed(False)

    if _notify_existing_instance():
        return 0

    QLocalServer.removeServer(_SINGLE_INSTANCE_KEY)
    ipc_server = QLocalServer(app)
    ipc_server.listen(_SINGLE_INSTANCE_KEY)

    controller = AppController(app, ipc_server=ipc_server)

    def _on_ipc_connection() -> None:
        conn = ipc_server.nextPendingConnection()
        if conn is not None:
            def _handle_ipc() -> None:
                data = bytes(conn.readAll()).strip().upper()
                if data == b"QUIT":
                    controller.shutdown()
                else:
                    controller.show_overlay()
            conn.readyRead.connect(_handle_ipc)

    ipc_server.newConnection.connect(_on_ipc_connection)

    # Allow Ctrl+C from terminal to exit cleanly
    signal.signal(signal.SIGINT, lambda *_: controller.shutdown())
    sig_timer = QTimer(app)
    sig_timer.start(250)
    sig_timer.timeout.connect(lambda: None)

    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
