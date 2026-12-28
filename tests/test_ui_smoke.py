"""Smoke tests for PySide6 overlay, settings, history, model dialog, and tray."""

from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtWidgets import QApplication

from live_translator.config.schema import AppConfig
from live_translator.models.types import AudioDeviceInfo, UtteranceRecord
from live_translator.pipeline.history import TranscriptHistory
from live_translator.ui.history_dialog import HistoryDialog
from live_translator.ui.model_dialog import ModelDownloadDialog
from live_translator.ui.overlay import SubtitleOverlayWindow
from live_translator.ui.settings_dialog import SettingsDialog
from live_translator.ui.tray import SystemTrayController, create_app_icon


def _ensure_qapp() -> QApplication:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    assert isinstance(app, QApplication)
    return app


def test_overlay_and_dialogs_smoke(tmp_path: Path) -> None:
    _ensure_qapp()
    cfg = AppConfig()
    overlay = SubtitleOverlayWindow(cfg)
    overlay.set_pipeline_status("running", "监听中")
    overlay.set_audio_level(0.6)
    overlay.set_interim_text("Hello world", "en")

    rec = UtteranceRecord(
        id=1,
        created_at=1_700_000_000.0,
        duration_sec=1.5,
        source_lang="en",
        target_lang="zh-CN",
        source_text="Hello world!",
    )
    overlay.add_final_utterance(rec)
    overlay.append_translation_delta(1, "你好，")
    overlay.finish_translation(1, "你好，世界！")
    overlay.set_click_through(True)
    overlay.set_click_through(False)

    history = TranscriptHistory()
    history.add(rec)
    history.set_translation_done(1, "你好，世界！")
    hist_dlg = HistoryDialog(history)
    hist_dlg.refresh()

    settings_dlg = SettingsDialog(
        cfg,
        lambda: [
            AudioDeviceInfo(
                0,
                "扬声器 (适用于 MIPI SoundWire® 音频的英特尔® 智音技术) [Loopback]",
                2,
                48000,
                True,
                True,
            )
        ],
    )
    assert settings_dlg.sizeHint().width() <= 660
    assert settings_dlg._has_unsaved_changes() is False
    settings_dlg._edt_api_key.setText("sk-demo-key")
    assert settings_dlg._has_unsaved_changes() is True
    settings_dlg._on_save()
    assert settings_dlg.result_config().translator.api_key == "sk-demo-key"

    model_dlg = ModelDownloadDialog(tmp_path / "models")
    whisper_dlg = ModelDownloadDialog(tmp_path / "models", mode="faster_whisper", whisper_model="large-v3-turbo")
    tray = SystemTrayController(create_app_icon())
    tray.update_state(is_running=True, click_through=False, visible=True)

    quit_hits: list[bool] = []
    overlay.quit_requested.connect(lambda: quit_hits.append(True))
    overlay._btn_quit.click()
    assert quit_hits == [True]

    overlay.force_close()
    hist_dlg.close()
    settings_dlg.close()
    model_dlg.close()
    whisper_dlg.close()
