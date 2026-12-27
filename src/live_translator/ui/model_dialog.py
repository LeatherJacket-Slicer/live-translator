"""First-run and on-demand local ONNX model download dialog."""

from __future__ import annotations

import threading
from pathlib import Path

from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from live_translator.models.manager import (
    DOWNLOAD_MIRRORS,
    DownloadCancelledError,
    DownloadProgress,
    ModelManager,
)

_MODEL_QSS = """
QDialog {
    background-color: #131620;
    color: #E2E8F0;
    font-family: 'Microsoft YaHei UI', 'Segoe UI', sans-serif;
    font-size: 13px;
}
QComboBox {
    background: #0F121A;
    color: #F8FAFC;
    border: 1px solid #334155;
    border-radius: 6px;
    padding: 6px 8px;
}
QProgressBar {
    background: #0F121A;
    border: 1px solid #334155;
    border-radius: 6px;
    text-align: center;
    color: #F8FAFC;
    height: 20px;
}
QProgressBar::chunk {
    background: #2563EB;
    border-radius: 5px;
}
QPushButton {
    background: #1E293B;
    color: #E2E8F0;
    border: 1px solid #334155;
    border-radius: 6px;
    padding: 7px 14px;
}
QPushButton:hover {
    background: #2563EB;
    border-color: #3B82F6;
    color: #FFFFFF;
}
"""


class _DownloadWorker(QThread):
    progress_updated = Signal(object)
    completed = Signal(bool, str)

    def __init__(self, manager: ModelManager, mirror: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._manager = manager
        self._mirror = mirror
        self.cancel_event = threading.Event()

    def run(self) -> None:
        try:
            self._manager.download_all(
                mirror=self._mirror,
                progress_cb=self.progress_updated.emit,
                cancel_event=self.cancel_event,
            )
            self.completed.emit(True, "全部本地模型已下载并校验通过！")
        except DownloadCancelledError:
            self.completed.emit(False, "已取消下载。")
        except Exception as exc:
            self.completed.emit(False, f"下载失败：{exc}")


class ModelDownloadDialog(QDialog):
    """Guides users through downloading SenseVoice-Small INT8 + Silero VAD models."""

    def __init__(self, model_dir: Path, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("本地语音模型下载 — Live Translator")
        self.resize(520, 290)
        self.setStyleSheet(_MODEL_QSS)

        self._model_dir = Path(model_dir)
        self._worker: _DownloadWorker | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(12)

        intro = QLabel(
            "Live Translator 使用本地 SenseVoice-Small INT8 (~230MB) 与 Silero VAD (~1.8MB) "
            "进行离线语音识别，仅占用 CPU、不消耗显卡显存。"
        )
        intro.setWordWrap(True)
        root.addWidget(intro)

        form = QFormLayout()
        form.setSpacing(8)

        self._cmb_mirror = QComboBox()
        for key, label in DOWNLOAD_MIRRORS:
            self._cmb_mirror.addItem(label, key)
        form.addRow("下载源：", self._cmb_mirror)

        dir_row = QHBoxLayout()
        self._lbl_dir = QLabel(str(self._model_dir))
        self._lbl_dir.setWordWrap(True)
        self._lbl_dir.setStyleSheet("color: #94A3B8; font-size: 12px;")
        self._btn_pick_dir = QPushButton("选择目录…")
        self._btn_pick_dir.clicked.connect(self._pick_dir)
        dir_row.addWidget(self._lbl_dir, stretch=1)
        dir_row.addWidget(self._btn_pick_dir)
        form.addRow("模型目录：", dir_row)
        root.addLayout(form)

        self._progress = QProgressBar()
        self._progress.setRange(0, 100)
        self._progress.setValue(0)
        root.addWidget(self._progress)

        self._lbl_status = QLabel()
        self._lbl_status.setWordWrap(True)
        root.addWidget(self._lbl_status)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        self._btn_start = QPushButton("开始下载")
        self._btn_start.clicked.connect(self._start_download)
        btn_row.addWidget(self._btn_start)

        self._btn_close = QPushButton("关闭")
        self._btn_close.clicked.connect(self._on_close)
        btn_row.addWidget(self._btn_close)
        root.addLayout(btn_row)

        self._refresh_status()

    @property
    def selected_model_dir(self) -> Path:
        return self._model_dir

    def _refresh_status(self) -> None:
        mgr = ModelManager(self._model_dir)
        if mgr.is_ready():
            self._progress.setValue(100)
            self._lbl_status.setStyleSheet("color: #4ADE80;")
            self._lbl_status.setText("当前目录的本地模型文件已完整就绪，可以直接使用。")
            self._btn_start.setText("重新校验/补全")
        else:
            self._progress.setValue(0)
            self._lbl_status.setStyleSheet("color: #FBBF24;")
            self._lbl_status.setText("待下载：" + "、".join(mgr.missing_files()))
            self._btn_start.setText("开始下载")

    def _pick_dir(self) -> None:
        chosen = QFileDialog.getExistingDirectory(self, "选择模型存放目录", str(self._model_dir))
        if chosen:
            self._model_dir = Path(chosen)
            self._lbl_dir.setText(str(self._model_dir))
            self._refresh_status()

    def _start_download(self) -> None:
        if self._worker and self._worker.isRunning():
            return
        mgr = ModelManager(self._model_dir)
        if mgr.is_ready():
            self.accept()
            return

        mirror = str(self._cmb_mirror.currentData() or "hf_mirror")
        self._btn_start.setEnabled(False)
        self._btn_pick_dir.setEnabled(False)
        self._cmb_mirror.setEnabled(False)
        self._btn_close.setText("取消下载")
        self._lbl_status.setStyleSheet("color: #38BDF8;")
        self._lbl_status.setText("正在连接下载源…")

        self._worker = _DownloadWorker(mgr, mirror, self)
        self._worker.progress_updated.connect(self._on_progress)
        self._worker.completed.connect(self._on_completed)
        self._worker.start()

    def _on_progress(self, prog: DownloadProgress) -> None:
        if prog.stage == "extracting":
            self._progress.setRange(0, 0)
            self._lbl_status.setText(prog.file_name)
            return

        self._progress.setRange(0, 100)
        pct = int(round(prog.fraction * 100))
        self._progress.setValue(pct)
        dl_mb = prog.downloaded_bytes / (1024 * 1024)
        tot_mb = prog.total_bytes / (1024 * 1024) if prog.total_bytes else 0.0
        spd_mb = prog.speed_bps / (1024 * 1024)
        if tot_mb > 0:
            self._lbl_status.setText(
                f"[{prog.file_index}/{prog.file_count}] {prog.file_name} — "
                f"{dl_mb:.1f} / {tot_mb:.1f} MB ({spd_mb:.2f} MB/s)"
            )
        else:
            self._lbl_status.setText(
                f"[{prog.file_index}/{prog.file_count}] {prog.file_name} — "
                f"{dl_mb:.1f} MB ({spd_mb:.2f} MB/s)"
            )

    def _on_completed(self, ok: bool, message: str) -> None:
        self._progress.setRange(0, 100)
        self._btn_start.setEnabled(True)
        self._btn_pick_dir.setEnabled(True)
        self._cmb_mirror.setEnabled(True)
        self._btn_close.setText("关闭")
        if ok:
            self._progress.setValue(100)
            self._lbl_status.setStyleSheet("color: #4ADE80;")
            self._lbl_status.setText(message)
            self.accept()
        else:
            self._lbl_status.setStyleSheet("color: #F87171;")
            self._lbl_status.setText(message)

    def _on_close(self) -> None:
        if self._worker and self._worker.isRunning():
            self._worker.cancel_event.set()
            self._lbl_status.setText("正在取消…")
            return
        self.reject()

    def closeEvent(self, event: object) -> None:
        if self._worker and self._worker.isRunning():
            self._worker.cancel_event.set()
            self._worker.wait(2000)
        super().closeEvent(event)  # type: ignore[arg-type]
