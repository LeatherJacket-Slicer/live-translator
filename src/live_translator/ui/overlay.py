"""Frameless translucent always-on-top subtitle floating overlay window."""

from __future__ import annotations

from dataclasses import replace

from PySide6.QtCore import QEvent, QPoint, QRect, Qt, QTimer, Signal
from PySide6.QtGui import QCloseEvent, QColor, QGuiApplication, QMouseEvent, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from live_translator.config.schema import (
    AppConfig,
    OverlayConfig,
    SOURCE_LANGUAGES,
    TARGET_LANGUAGES,
)
from live_translator.models.types import PipelineState, UtteranceRecord
from live_translator.platform.win32 import apply_overlay_styles

_EDGE_MARGIN = 8


class _AudioDot(QWidget):
    """Minimal pulsing status indicator showing live audio input energy."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedSize(12, 12)
        self._level = 0.0
        self._state: PipelineState = "idle"

    def set_level(self, level: float) -> None:
        self._level = max(0.0, min(1.0, level))
        self.update()

    def set_state(self, state: PipelineState) -> None:
        self._state = state
        if state != "running":
            self._level = 0.0
        self.update()

    def paintEvent(self, _event: object) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self._state == "running":
            base = QColor("#22C55E")
            if self._level > 0.05:
                glow = QColor("#4ADE80")
                glow.setAlpha(int(60 + 160 * self._level))
                painter.setBrush(glow)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.drawEllipse(0, 0, 12, 12)
            painter.setBrush(base)
        elif self._state == "starting":
            painter.setBrush(QColor("#38BDF8"))
        elif self._state == "error":
            painter.setBrush(QColor("#F87171"))
        else:
            painter.setBrush(QColor("#64748B"))

        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(3, 3, 6, 6)
        painter.end()


class _SubtitleItemWidget(QWidget):
    """Single finalized utterance block showing optional source text + translated text."""

    def __init__(
        self,
        record: UtteranceRecord,
        font_size: int,
        bilingual: bool,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.record = replace(record)
        self._font_size = font_size
        self._bilingual = bilingual

        layout = QVBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 4)
        layout.setSpacing(2)

        self._src_label = QLabel(self)
        self._src_label.setWordWrap(True)
        self._src_label.setTextFormat(Qt.TextFormat.PlainText)
        self._src_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self._tgt_label = QLabel(self)
        self._tgt_label.setWordWrap(True)
        self._tgt_label.setTextFormat(Qt.TextFormat.PlainText)
        self._tgt_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        layout.addWidget(self._src_label)
        layout.addWidget(self._tgt_label)
        self._refresh()

    def apply_style(self, font_size: int, bilingual: bool) -> None:
        self._font_size = font_size
        self._bilingual = bilingual
        self._refresh()

    def append_delta(self, delta: str) -> None:
        self.record.translated_text += delta
        self._refresh()

    def mark_done(self, full_text: str) -> None:
        self.record.translated_text = full_text
        self.record.status = "done"
        self.record.error_message = ""
        self._refresh()

    def mark_error(self, error_msg: str) -> None:
        self.record.status = "error"
        self.record.error_message = error_msg
        self._refresh()

    def _refresh(self) -> None:
        src_px = max(11, int(self._font_size * 0.74))
        tgt_px = max(13, int(self._font_size))

        self._src_label.setStyleSheet(
            f"color: rgba(210, 220, 238, 0.78); font-size: {src_px}px; "
            f"font-family: 'Microsoft YaHei UI', 'Segoe UI', sans-serif; background: transparent;"
        )
        self._src_label.setText(self.record.source_text)

        if self.record.status == "error":
            self._src_label.setVisible(True)
            self._tgt_label.setVisible(True)
            self._tgt_label.setStyleSheet(
                f"color: #FBBF24; font-size: {max(12, src_px)}px; "
                f"font-family: 'Microsoft YaHei UI', 'Segoe UI', sans-serif; background: transparent;"
            )
            self._tgt_label.setText(f"⚠ {self.record.error_message}")
            return

        if self.record.status == "skipped":
            self._src_label.setVisible(False)
            self._tgt_label.setVisible(True)
            self._tgt_label.setStyleSheet(
                f"color: #F8FAFC; font-size: {tgt_px}px; font-weight: 500; "
                f"font-family: 'Microsoft YaHei UI', 'Segoe UI', sans-serif; background: transparent;"
            )
            self._tgt_label.setText(self.record.source_text)
            return

        has_translation = bool(self.record.translated_text.strip())
        show_src = self._bilingual or not has_translation
        self._src_label.setVisible(show_src)
        self._tgt_label.setVisible(True)

        if has_translation:
            self._tgt_label.setStyleSheet(
                f"color: #FFFFFF; font-size: {tgt_px}px; font-weight: 600; "
                f"font-family: 'Microsoft YaHei UI', 'Segoe UI', sans-serif; background: transparent;"
            )
            self._tgt_label.setText(self.record.translated_text)
        else:
            self._tgt_label.setStyleSheet(
                f"color: rgba(148, 163, 184, 0.85); font-size: {max(12, src_px)}px; "
                f"font-style: italic; font-family: 'Microsoft YaHei UI', 'Segoe UI', sans-serif; "
                f"background: transparent;"
            )
            self._tgt_label.setText("正在翻译…")


class SubtitleOverlayWindow(QWidget):
    """Floating translucent subtitle popup with hover toolbar, drag/resize, and click-through."""

    toggle_running_requested = Signal()
    source_language_changed = Signal(str)
    target_language_changed = Signal(str)
    bilingual_toggled = Signal(bool)
    click_through_toggled = Signal(bool)
    open_history_requested = Signal()
    open_settings_requested = Signal()
    hide_requested = Signal()
    quit_requested = Signal()
    geometry_changed = Signal(int, int, int, int)

    def __init__(self, config: AppConfig, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._config = config
        self._overlay_cfg = config.overlay
        self._state: PipelineState = "idle"
        self._click_through = bool(config.overlay.click_through)
        self._allow_close = False
        self._items: list[_SubtitleItemWidget] = []
        self._items_by_id: dict[int, _SubtitleItemWidget] = {}

        # Drag / resize state
        self._drag_origin: QPoint | None = None
        self._resize_edges: str = ""
        self._resize_start_geom: QRect | None = None
        self._resize_start_pos: QPoint | None = None

        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setMouseTracking(True)
        self.setMinimumSize(420, 108)

        self._toolbar_hide_timer = QTimer(self)
        self._toolbar_hide_timer.setSingleShot(True)
        self._toolbar_hide_timer.setInterval(1200)
        self._toolbar_hide_timer.timeout.connect(self._auto_hide_toolbar)

        self._toast_timer = QTimer(self)
        self._toast_timer.setSingleShot(True)
        self._toast_timer.setInterval(2600)
        self._toast_timer.timeout.connect(self._hide_toast)

        self._geom_save_timer = QTimer(self)
        self._geom_save_timer.setSingleShot(True)
        self._geom_save_timer.setInterval(400)
        self._geom_save_timer.timeout.connect(self._emit_geometry)

        self._build_ui()
        self._apply_initial_geometry()
        self.apply_overlay_config(config.overlay)

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 10, 14, 12)
        root.setSpacing(6)

        # Hover toolbar
        self._toolbar = QWidget(self)
        self._toolbar.setObjectName("hoverToolbar")
        self._toolbar.setFixedHeight(30)
        tb = QHBoxLayout(self._toolbar)
        tb.setContentsMargins(0, 0, 0, 0)
        tb.setSpacing(6)

        self._audio_dot = _AudioDot(self._toolbar)
        tb.addWidget(self._audio_dot)

        self._btn_run = QPushButton("▶ 开始", self._toolbar)
        self._btn_run.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_run.clicked.connect(self.toggle_running_requested.emit)
        tb.addWidget(self._btn_run)

        self._cmb_src = QComboBox(self._toolbar)
        for code, label in SOURCE_LANGUAGES:
            self._cmb_src.addItem(label, code)
        self._set_combo_by_data(self._cmb_src, self._config.asr.source_language)
        self._cmb_src.currentIndexChanged.connect(self._on_src_changed)
        tb.addWidget(self._cmb_src)

        arrow = QLabel("→", self._toolbar)
        arrow.setStyleSheet("color: rgba(148, 163, 184, 0.9); font-size: 12px;")
        tb.addWidget(arrow)

        self._cmb_tgt = QComboBox(self._toolbar)
        for code, label in TARGET_LANGUAGES:
            self._cmb_tgt.addItem(label, code)
        self._set_combo_by_data(self._cmb_tgt, self._config.translator.target_language)
        self._cmb_tgt.currentIndexChanged.connect(self._on_tgt_changed)
        tb.addWidget(self._cmb_tgt)

        tb.addStretch(1)

        self._btn_bilingual = QPushButton("双语", self._toolbar)
        self._btn_bilingual.setCheckable(True)
        self._btn_bilingual.setChecked(self._overlay_cfg.bilingual)
        self._btn_bilingual.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_bilingual.clicked.connect(self._on_bilingual_clicked)
        tb.addWidget(self._btn_bilingual)

        self._btn_lock = QPushButton("🔓 穿透", self._toolbar)
        self._btn_lock.setToolTip("锁定鼠标穿透（游戏/视频防误触）")
        self._btn_lock.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_lock.clicked.connect(self._on_lock_clicked)
        tb.addWidget(self._btn_lock)

        self._btn_history = QPushButton("历史", self._toolbar)
        self._btn_history.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_history.clicked.connect(self.open_history_requested.emit)
        tb.addWidget(self._btn_history)

        self._btn_settings = QPushButton("设置", self._toolbar)
        self._btn_settings.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_settings.clicked.connect(self.open_settings_requested.emit)
        tb.addWidget(self._btn_settings)

        self._btn_hide = QPushButton("—", self._toolbar)
        self._btn_hide.setFixedWidth(26)
        self._btn_hide.setToolTip("最小化到系统托盘（按 Ctrl+Alt+H 呼出）")
        self._btn_hide.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_hide.clicked.connect(self.hide_requested.emit)
        tb.addWidget(self._btn_hide)

        self._btn_quit = QPushButton("✕", self._toolbar)
        self._btn_quit.setObjectName("quitButton")
        self._btn_quit.setFixedWidth(26)
        self._btn_quit.setToolTip("完全退出程序并释放内存")
        self._btn_quit.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_quit.clicked.connect(self.quit_requested.emit)
        tb.addWidget(self._btn_quit)

        self._toolbar.setStyleSheet(
            """
            QWidget#hoverToolbar { background: transparent; }
            QPushButton {
                background: rgba(255, 255, 255, 0.10);
                color: #E2E8F0;
                border: 1px solid rgba(255, 255, 255, 0.14);
                border-radius: 6px;
                padding: 3px 8px;
                font-size: 12px;
                font-family: 'Microsoft YaHei UI', 'Segoe UI', sans-serif;
            }
            QPushButton:hover {
                background: rgba(56, 189, 248, 0.28);
                border-color: rgba(56, 189, 248, 0.55);
                color: #FFFFFF;
            }
            QPushButton#quitButton:hover {
                background: rgba(239, 68, 68, 0.72);
                border-color: rgba(248, 113, 113, 0.85);
                color: #FFFFFF;
            }
            QPushButton:checked {
                background: rgba(56, 189, 248, 0.25);
                border-color: rgba(56, 189, 248, 0.55);
            }
            QComboBox {
                background: rgba(255, 255, 255, 0.10);
                color: #E2E8F0;
                border: 1px solid rgba(255, 255, 255, 0.14);
                border-radius: 6px;
                padding: 2px 6px;
                font-size: 12px;
                min-width: 78px;
            }
            QComboBox QAbstractItemView {
                background: #181B24;
                color: #F8FAFC;
                selection-background-color: #2563EB;
                border: 1px solid rgba(255, 255, 255, 0.18);
            }
            """
        )
        root.addWidget(self._toolbar)

        # Toast banner (for lock/unlock hint or status notices)
        self._toast_label = QLabel(self)
        self._toast_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._toast_label.setStyleSheet(
            "background: rgba(56, 189, 248, 0.22); color: #E0F2FE; "
            "border: 1px solid rgba(56, 189, 248, 0.45); border-radius: 6px; "
            "padding: 3px 10px; font-size: 12px; font-family: 'Microsoft YaHei UI', sans-serif;"
        )
        self._toast_label.setVisible(False)
        root.addWidget(self._toast_label)

        # Subtitle items container
        self._subtitle_box = QVBoxLayout()
        self._subtitle_box.setContentsMargins(0, 0, 0, 0)
        self._subtitle_box.setSpacing(4)
        root.addLayout(self._subtitle_box, stretch=1)

        # Placeholder shown before any speech arrives
        self._placeholder = QLabel("点击「▶ 开始」捕获设备播放的音频并实时翻译", self)
        self._placeholder.setWordWrap(True)
        self._placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._placeholder.setStyleSheet(
            "color: rgba(203, 213, 225, 0.72); font-size: 14px; "
            "font-family: 'Microsoft YaHei UI', 'Segoe UI', sans-serif; background: transparent;"
        )
        self._subtitle_box.addWidget(self._placeholder)

        # Live interim line
        self._interim_label = QLabel(self)
        self._interim_label.setWordWrap(True)
        self._interim_label.setTextFormat(Qt.TextFormat.PlainText)
        self._interim_label.setVisible(False)
        root.addWidget(self._interim_label)

    def _apply_initial_geometry(self) -> None:
        cfg = self._overlay_cfg
        w = max(420, int(cfg.width))
        h = max(108, int(cfg.height))
        screen = QGuiApplication.primaryScreen()
        if cfg.x >= 0 and cfg.y >= 0:
            x, y = cfg.x, cfg.y
        elif screen is not None:
            avail = screen.availableGeometry()
            x = avail.x() + (avail.width() - w) // 2
            y = avail.y() + avail.height() - h - 56
        else:
            x, y = 200, 600
        self.setGeometry(x, y, w, h)

    @staticmethod
    def _set_combo_by_data(combo: QComboBox, value: str) -> None:
        combo.blockSignals(True)
        for idx in range(combo.count()):
            if combo.itemData(idx) == value:
                combo.setCurrentIndex(idx)
                break
        combo.blockSignals(False)

    def sync_language_selectors(self, source_lang: str, target_lang: str) -> None:
        self._set_combo_by_data(self._cmb_src, source_lang)
        self._set_combo_by_data(self._cmb_tgt, target_lang)

    def apply_overlay_config(self, cfg: OverlayConfig) -> None:
        self._overlay_cfg = cfg
        self._btn_bilingual.setChecked(cfg.bilingual)
        self._btn_bilingual.setText("双语" if cfg.bilingual else "仅译")
        interim_px = max(11, int(cfg.font_size * 0.76))
        self._interim_label.setStyleSheet(
            f"color: rgba(125, 211, 252, 0.90); font-size: {interim_px}px; font-style: italic; "
            f"font-family: 'Microsoft YaHei UI', 'Segoe UI', sans-serif; background: transparent;"
        )
        for item in self._items:
            item.apply_style(cfg.font_size, cfg.bilingual)
        self._trim_visible_items()
        self.update()

    def set_click_through(self, enabled: bool, unlock_hotkey: str = "Ctrl+Alt+L") -> None:
        self._click_through = enabled
        self._btn_lock.setText("🔒 解锁" if enabled else "🔓 穿透")
        if enabled:
            self._toolbar.setVisible(False)
            self.show_toast(f"已锁定鼠标穿透 — 按 {unlock_hotkey} 或托盘菜单解锁")
        else:
            self._toolbar.setVisible(True)
            self.show_toast("已解锁悬浮窗，可拖动或调整大小")
        apply_overlay_styles(int(self.winId()), click_through=enabled, no_activate=True)
        self.update()

    def showEvent(self, event: QEvent) -> None:
        super().showEvent(event)
        apply_overlay_styles(int(self.winId()), click_through=self._click_through, no_activate=True)

    def force_close(self) -> None:
        self._allow_close = True
        self.close()

    def closeEvent(self, event: QCloseEvent) -> None:
        if not self._allow_close:
            event.ignore()
            self.quit_requested.emit()
            return
        super().closeEvent(event)

    def set_pipeline_status(self, state: PipelineState, message: str) -> None:
        self._state = state
        self._audio_dot.set_state(state)
        if state == "running":
            self._btn_run.setText("⏸ 暂停")
            if not self._items:
                self._placeholder.setText(message or "正在监听系统音频，等待语音输入…")
            if not self.underMouse() and not self._click_through:
                self._toolbar_hide_timer.start()
        elif state == "starting":
            self._btn_run.setText("… 启动中")
            self._placeholder.setText(message or "正在加载模型…")
        elif state == "paused":
            self._btn_run.setText("▶ 继续")
            if not self._click_through:
                self._toolbar.setVisible(True)
        elif state == "error":
            self._btn_run.setText("▶ 重试")
            self.show_toast(message)
            if not self._click_through:
                self._toolbar.setVisible(True)
        else:
            self._btn_run.setText("▶ 开始")
            if not self._click_through:
                self._toolbar.setVisible(True)

    def set_audio_level(self, rms: float) -> None:
        self._audio_dot.set_level(rms)

    def set_interim_text(self, text: str, _lang: str = "") -> None:
        cleaned = text.strip()
        if cleaned:
            self._placeholder.setVisible(False)
            self._interim_label.setText(f"● {cleaned}")
            self._interim_label.setVisible(True)
        else:
            self._interim_label.setVisible(False)
            self._interim_label.clear()

    def add_final_utterance(self, record: UtteranceRecord) -> None:
        self._placeholder.setVisible(False)
        widget = _SubtitleItemWidget(
            record=record,
            font_size=self._overlay_cfg.font_size,
            bilingual=self._overlay_cfg.bilingual,
            parent=self,
        )
        self._items.append(widget)
        self._items_by_id[record.id] = widget
        self._subtitle_box.addWidget(widget)
        self._trim_visible_items()

    def append_translation_delta(self, utterance_id: int, delta: str) -> None:
        widget = self._items_by_id.get(utterance_id)
        if widget is not None:
            widget.append_delta(delta)

    def finish_translation(self, utterance_id: int, full_text: str) -> None:
        widget = self._items_by_id.get(utterance_id)
        if widget is not None:
            widget.mark_done(full_text)

    def fail_translation(self, utterance_id: int, error_msg: str) -> None:
        widget = self._items_by_id.get(utterance_id)
        if widget is not None:
            widget.mark_error(error_msg)

    def clear_subtitles(self) -> None:
        for widget in self._items:
            self._subtitle_box.removeWidget(widget)
            widget.deleteLater()
        self._items.clear()
        self._items_by_id.clear()
        self._interim_label.setVisible(False)
        self._placeholder.setVisible(True)

    def show_toast(self, message: str) -> None:
        if not message:
            return
        self._toast_label.setText(message)
        self._toast_label.setVisible(True)
        self._toast_timer.start()

    def _hide_toast(self) -> None:
        self._toast_label.setVisible(False)

    def _trim_visible_items(self) -> None:
        limit = max(1, int(self._overlay_cfg.max_visible_items))
        while len(self._items) > limit:
            oldest = self._items.pop(0)
            self._items_by_id.pop(oldest.record.id, None)
            self._subtitle_box.removeWidget(oldest)
            oldest.deleteLater()

    def _auto_hide_toolbar(self) -> None:
        if self._state == "running" and not self.underMouse() and not self._cmb_src.view().isVisible() and not self._cmb_tgt.view().isVisible():
            self._toolbar.setVisible(False)

    def _on_src_changed(self, idx: int) -> None:
        code = self._cmb_src.itemData(idx)
        if isinstance(code, str):
            self.source_language_changed.emit(code)

    def _on_tgt_changed(self, idx: int) -> None:
        code = self._cmb_tgt.itemData(idx)
        if isinstance(code, str):
            self.target_language_changed.emit(code)

    def _on_bilingual_clicked(self, checked: bool) -> None:
        self._btn_bilingual.setText("双语" if checked else "仅译")
        self.bilingual_toggled.emit(checked)

    def _on_lock_clicked(self) -> None:
        self.click_through_toggled.emit(not self._click_through)

    def _emit_geometry(self) -> None:
        g = self.geometry()
        self.geometry_changed.emit(g.x(), g.y(), g.width(), g.height())

    # --- Painting ---

    def paintEvent(self, _event: object) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = self.rect().adjusted(1, 1, -1, -1)
        path = QPainterPath()
        path.addRoundedRect(rect, 14, 14)

        alpha = int(max(0.2, min(1.0, self._overlay_cfg.opacity)) * 255)
        bg = QColor(15, 18, 26, alpha)
        painter.fillPath(path, bg)

        border_alpha = 22 if self._click_through else 48
        pen = QPen(QColor(255, 255, 255, border_alpha), 1.0)
        painter.setPen(pen)
        painter.drawPath(path)
        painter.end()

    # --- Hover / Drag / Edge Resize ---

    def enterEvent(self, event: QEvent) -> None:
        if not self._click_through:
            self._toolbar_hide_timer.stop()
            self._toolbar.setVisible(True)
        super().enterEvent(event)

    def leaveEvent(self, event: QEvent) -> None:
        if not self._click_through and self._state == "running":
            self._toolbar_hide_timer.start()
        self.unsetCursor()
        super().leaveEvent(event)

    def _detect_edges(self, pos: QPoint) -> str:
        edges = ""
        if pos.y() <= _EDGE_MARGIN:
            edges += "T"
        elif pos.y() >= self.height() - _EDGE_MARGIN:
            edges += "B"
        if pos.x() <= _EDGE_MARGIN:
            edges += "L"
        elif pos.x() >= self.width() - _EDGE_MARGIN:
            edges += "R"
        return edges

    def _update_cursor_for_edges(self, edges: str) -> None:
        if edges in {"TL", "BR"}:
            self.setCursor(Qt.CursorShape.SizeFDiagCursor)
        elif edges in {"TR", "BL"}:
            self.setCursor(Qt.CursorShape.SizeBDiagCursor)
        elif edges in {"L", "R"}:
            self.setCursor(Qt.CursorShape.SizeHorCursor)
        elif edges in {"T", "B"}:
            self.setCursor(Qt.CursorShape.SizeVerCursor)
        else:
            self.unsetCursor()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if self._click_through or event.button() != Qt.MouseButton.LeftButton:
            return
        pos = event.position().toPoint()
        edges = self._detect_edges(pos)
        if edges:
            self._resize_edges = edges
            self._resize_start_geom = self.geometry()
            self._resize_start_pos = event.globalPosition().toPoint()
        else:
            self._drag_origin = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
        event.accept()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._click_through:
            return
        gpos = event.globalPosition().toPoint()
        if self._resize_edges and self._resize_start_geom and self._resize_start_pos:
            dx = gpos.x() - self._resize_start_pos.x()
            dy = gpos.y() - self._resize_start_pos.y()
            geom = QRect(self._resize_start_geom)
            min_w, min_h = self.minimumWidth(), self.minimumHeight()

            if "R" in self._resize_edges:
                geom.setRight(max(geom.left() + min_w, geom.right() + dx))
            if "B" in self._resize_edges:
                geom.setBottom(max(geom.top() + min_h, geom.bottom() + dy))
            if "L" in self._resize_edges:
                new_left = min(geom.right() - min_w, geom.left() + dx)
                geom.setLeft(new_left)
            if "T" in self._resize_edges:
                new_top = min(geom.bottom() - min_h, geom.top() + dy)
                geom.setTop(new_top)

            self.setGeometry(geom)
            self._geom_save_timer.start()
            event.accept()
            return

        if self._drag_origin is not None:
            self.move(gpos - self._drag_origin)
            self._geom_save_timer.start()
            event.accept()
            return

        self._update_cursor_for_edges(self._detect_edges(event.position().toPoint()))

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_origin = None
            self._resize_edges = ""
            self._resize_start_geom = None
            self._resize_start_pos = None
            self._geom_save_timer.start()
        super().mouseReleaseEvent(event)
