"""PySide6 desktop UI components for Live Translator."""

from live_translator.ui.history_dialog import HistoryDialog
from live_translator.ui.model_dialog import ModelDownloadDialog
from live_translator.ui.overlay import SubtitleOverlayWindow
from live_translator.ui.settings_dialog import SettingsDialog
from live_translator.ui.tray import SystemTrayController, create_app_icon

__all__ = [
    "HistoryDialog",
    "ModelDownloadDialog",
    "SettingsDialog",
    "SubtitleOverlayWindow",
    "SystemTrayController",
    "create_app_icon",
]
