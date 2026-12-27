"""Searchable subtitle transcript history window with copy and TXT/MD/SRT export."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from live_translator.models.types import UtteranceRecord
from live_translator.pipeline.history import TranscriptHistory

_HISTORY_QSS = """
QDialog {
    background-color: #131620;
    color: #E2E8F0;
    font-family: 'Microsoft YaHei UI', 'Segoe UI', sans-serif;
    font-size: 13px;
}
QLineEdit {
    background: #0F121A;
    color: #F8FAFC;
    border: 1px solid #334155;
    border-radius: 6px;
    padding: 6px 10px;
}
QListWidget {
    background: #0F121A;
    color: #F8FAFC;
    border: 1px solid #2A3142;
    border-radius: 8px;
    padding: 6px;
}
QListWidget::item {
    padding: 8px 10px;
    border-bottom: 1px solid #1E2536;
}
QListWidget::item:selected {
    background: rgba(37, 99, 235, 0.35);
    border-radius: 6px;
}
QPushButton {
    background: #1E293B;
    color: #E2E8F0;
    border: 1px solid #334155;
    border-radius: 6px;
    padding: 6px 12px;
}
QPushButton:hover {
    background: #2563EB;
    border-color: #3B82F6;
    color: #FFFFFF;
}
"""


class HistoryDialog(QDialog):
    """Non-modal window displaying live-updating subtitle history."""

    def __init__(self, history: TranscriptHistory, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("字幕历史记录 — Live Translator")
        self.resize(680, 500)
        self.setStyleSheet(_HISTORY_QSS)
        self._history = history

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(10)

        top = QHBoxLayout()
        self._search = QLineEdit()
        self._search.setPlaceholderText("搜索原文或译文关键词…")
        self._search.textChanged.connect(self.refresh)
        top.addWidget(self._search, stretch=1)

        self._lbl_count = QLabel("0 条")
        self._lbl_count.setStyleSheet("color: #94A3B8;")
        top.addWidget(self._lbl_count)
        root.addLayout(top)

        self._list = QListWidget()
        self._list.setWordWrap(True)
        self._list.itemDoubleClicked.connect(self._copy_selected)
        root.addWidget(self._list, stretch=1)

        actions = QHBoxLayout()
        btn_copy_sel = QPushButton("复制选中")
        btn_copy_sel.clicked.connect(self._copy_selected)
        actions.addWidget(btn_copy_sel)

        btn_copy_all = QPushButton("复制全部")
        btn_copy_all.clicked.connect(self._copy_all)
        actions.addWidget(btn_copy_all)

        actions.addStretch(1)

        btn_exp_txt = QPushButton("导出 TXT")
        btn_exp_txt.clicked.connect(lambda: self._export("txt"))
        actions.addWidget(btn_exp_txt)

        btn_exp_md = QPushButton("导出 Markdown")
        btn_exp_md.clicked.connect(lambda: self._export("md"))
        actions.addWidget(btn_exp_md)

        btn_exp_srt = QPushButton("导出 SRT 字幕")
        btn_exp_srt.clicked.connect(lambda: self._export("srt"))
        actions.addWidget(btn_exp_srt)

        btn_clear = QPushButton("清空")
        btn_clear.clicked.connect(self._clear_history)
        actions.addWidget(btn_clear)
        root.addLayout(actions)

        self.refresh()

    def refresh(self) -> None:
        query = self._search.text()
        records = self._history.search(query)
        self._lbl_count.setText(f"{len(records)} 条")
        self._list.clear()
        for rec in records:
            item = QListWidgetItem(self._format_item(rec))
            item.setData(Qt.ItemDataRole.UserRole, rec)
            self._list.addItem(item)
        if self._list.count() > 0 and not query.strip():
            self._list.scrollToBottom()

    @staticmethod
    def _format_item(rec: UtteranceRecord) -> str:
        ts = dt.datetime.fromtimestamp(rec.created_at).strftime("%H:%M:%S")
        lang = f" [{rec.source_lang}]" if rec.source_lang else ""
        if rec.translated_text:
            return f"{ts}{lang}  {rec.source_text}\n译：{rec.translated_text}"
        if rec.status == "error":
            return f"{ts}{lang}  {rec.source_text}\n⚠ {rec.error_message}"
        return f"{ts}{lang}  {rec.source_text}"

    def _copy_selected(self) -> None:
        item = self._list.currentItem()
        if item is None:
            return
        QGuiApplication.clipboard().setText(item.text())

    def _copy_all(self) -> None:
        text = self._history.export_txt(bilingual=True)
        if text:
            QGuiApplication.clipboard().setText(text)

    def _export(self, fmt: str) -> None:
        filters = {
            "txt": ("文本文件 (*.txt)", "subtitles.txt"),
            "md": ("Markdown 文件 (*.md)", "subtitles.md"),
            "srt": ("SRT 字幕文件 (*.srt)", "subtitles.srt"),
        }
        flt, default_name = filters[fmt]
        path_str, _ = QFileDialog.getSaveFileName(self, "导出字幕历史", default_name, flt)
        if not path_str:
            return
        if fmt == "txt":
            content = self._history.export_txt(bilingual=True)
        elif fmt == "md":
            content = self._history.export_markdown()
        else:
            content = self._history.export_srt(bilingual=True)
        try:
            Path(path_str).write_text(content, encoding="utf-8")
            QMessageBox.information(self, "导出成功", f"已保存到：\n{path_str}")
        except OSError as exc:
            QMessageBox.warning(self, "导出失败", f"写入文件失败：{exc}")

    def _clear_history(self) -> None:
        self._history.clear()
        self.refresh()
