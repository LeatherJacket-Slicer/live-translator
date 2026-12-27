"""System tray icon and quick-control menu."""

from __future__ import annotations

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QAction, QColor, QFont, QIcon, QLinearGradient, QPainter, QPixmap
from PySide6.QtWidgets import QMenu, QSystemTrayIcon


def create_app_icon() -> QIcon:
    """Draw a crisp vector-like rounded gradient icon with a subtitle '译' glyph."""
    size = 64
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)

    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)

    grad = QLinearGradient(0, 0, size, size)
    grad.setColorAt(0.0, QColor("#38BDF8"))
    grad.setColorAt(1.0, QColor("#6366F1"))
    painter.setBrush(grad)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.drawRoundedRect(4, 4, size - 8, size - 8, 16, 16)

    painter.setPen(QColor("#FFFFFF"))
    font = QFont("Microsoft YaHei UI", 28, QFont.Weight.Bold)
    painter.setFont(font)
    painter.drawText(pixmap.rect(), Qt.AlignmentFlag.AlignCenter, "译")
    painter.end()

    return QIcon(pixmap)


class SystemTrayController(QObject):
    """Manages the Windows notification-area tray icon and context menu."""

    toggle_running_requested = Signal()
    toggle_click_through_requested = Signal()
    toggle_visibility_requested = Signal()
    open_history_requested = Signal()
    open_settings_requested = Signal()
    open_model_manager_requested = Signal()
    quit_requested = Signal()

    def __init__(self, icon: QIcon, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._tray = QSystemTrayIcon(icon, self)
        self._tray.setToolTip("Live Translator — 实时音频翻译")

        self._menu = QMenu()
        self._act_run = QAction("▶ 开始实时翻译", self._menu)
        self._act_run.triggered.connect(self.toggle_running_requested.emit)
        self._menu.addAction(self._act_run)

        self._act_lock = QAction("🔓 锁定鼠标穿透", self._menu)
        self._act_lock.triggered.connect(self.toggle_click_through_requested.emit)
        self._menu.addAction(self._act_lock)

        self._act_vis = QAction("👁 隐藏悬浮窗", self._menu)
        self._act_vis.triggered.connect(self.toggle_visibility_requested.emit)
        self._menu.addAction(self._act_vis)

        self._menu.addSeparator()

        act_history = QAction("📜 字幕历史记录...", self._menu)
        act_history.triggered.connect(self.open_history_requested.emit)
        self._menu.addAction(act_history)

        act_settings = QAction("⚙ 设置...", self._menu)
        act_settings.triggered.connect(self.open_settings_requested.emit)
        self._menu.addAction(act_settings)

        act_models = QAction("📦 本地模型管理...", self._menu)
        act_models.triggered.connect(self.open_model_manager_requested.emit)
        self._menu.addAction(act_models)

        self._menu.addSeparator()

        act_quit = QAction("退出", self._menu)
        act_quit.triggered.connect(self.quit_requested.emit)
        self._menu.addAction(act_quit)

        self._tray.setContextMenu(self._menu)
        self._tray.activated.connect(self._on_activated)

    def show(self) -> None:
        self._tray.show()

    def hide(self) -> None:
        self._tray.hide()

    def update_state(
        self,
        is_running: bool,
        click_through: bool,
        visible: bool,
        run_hotkey: str = "Ctrl+Alt+P",
        lock_hotkey: str = "Ctrl+Alt+L",
        vis_hotkey: str = "Ctrl+Alt+H",
    ) -> None:
        self._act_run.setText(
            f"⏸ 暂停实时翻译 ({run_hotkey})" if is_running else f"▶ 开始实时翻译 ({run_hotkey})"
        )
        self._act_lock.setText(
            f"🔒 解锁鼠标穿透 ({lock_hotkey})" if click_through else f"🔓 锁定鼠标穿透 ({lock_hotkey})"
        )
        self._act_vis.setText(
            f"👁 隐藏悬浮窗 ({vis_hotkey})" if visible else f"👁 显示悬浮窗 ({vis_hotkey})"
        )

    def show_message(self, title: str, message: str) -> None:
        self._tray.showMessage(title, message, QSystemTrayIcon.MessageIcon.Information, 2500)

    def _on_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason == QSystemTrayIcon.ActivationReason.DoubleClick:
            self.toggle_visibility_requested.emit()
