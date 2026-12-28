"""Tabbed Settings dialog with provider presets, connection test, audio devices, and live overlay preview."""

from __future__ import annotations

import asyncio
import copy
from typing import Callable

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from live_translator.config.schema import (
    ASR_PROVIDERS,
    AppConfig,
    HotkeyConfig,
    OverlayConfig,
    SOURCE_LANGUAGES,
    TARGET_LANGUAGES,
    TRANSLATOR_PRESETS,
    TranslatorConfig,
    WHISPER_DEVICES,
    WHISPER_MODELS,
)
from live_translator.models.manager import ModelManager
from live_translator.models.types import AudioDeviceInfo
from live_translator.translate.openai_compat import OpenAICompatTranslator

_DIALOG_QSS = """
QDialog {
    background-color: #131620;
    color: #E2E8F0;
    font-family: 'Microsoft YaHei UI', 'Segoe UI', sans-serif;
    font-size: 13px;
}
QTabWidget::pane {
    border: 1px solid #2A3142;
    border-radius: 8px;
    background: #181C28;
    padding: 10px;
}
QTabBar::tab {
    background: #1B2030;
    color: #94A3B8;
    padding: 8px 16px;
    margin-right: 4px;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
}
QTabBar::tab:selected {
    background: #2563EB;
    color: #FFFFFF;
    font-weight: 600;
}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {
    background: #0F121A;
    color: #F8FAFC;
    border: 1px solid #334155;
    border-radius: 6px;
    padding: 6px 8px;
}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {
    border-color: #38BDF8;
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
QCheckBox {
    spacing: 8px;
}
QLabel {
    color: #CBD5E1;
}
"""


class _ConnectionTestWorker(QThread):
    finished_result = Signal(bool, str)

    def __init__(self, cfg: TranslatorConfig, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._cfg = cfg

    def run(self) -> None:
        async def _probe() -> tuple[bool, str]:
            translator = OpenAICompatTranslator(self._cfg)
            try:
                return await translator.test_connection()
            finally:
                await translator.close()

        try:
            ok, msg = asyncio.run(_probe())
        except Exception as exc:
            ok, msg = False, f"测试失败：{exc}"
        self.finished_result.emit(ok, msg)


class SettingsDialog(QDialog):
    """Multi-tab configuration dialog with live overlay appearance preview."""

    overlay_preview_changed = Signal(OverlayConfig)
    open_model_manager_requested = Signal(str, str, str)

    def __init__(
        self,
        config: AppConfig,
        list_devices_fn: Callable[[], list[AudioDeviceInfo]],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("设置 — Live Translator")
        self.setMinimumSize(580, 520)
        self.resize(620, 560)
        self.setStyleSheet(_DIALOG_QSS)

        self._orig_config = copy.deepcopy(config)
        self._config = copy.deepcopy(config)
        self._list_devices_fn = list_devices_fn
        self._test_worker: _ConnectionTestWorker | None = None
        self._saving_or_discarding = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(10)

        self._tabs = QTabWidget(self)
        self._tabs.addTab(self._wrap_scroll(self._build_translator_tab()), "翻译服务")
        self._tabs.addTab(self._wrap_scroll(self._build_audio_asr_tab()), "音频与识别")
        self._tabs.addTab(self._wrap_scroll(self._build_overlay_tab()), "悬浮窗外观")
        self._tabs.addTab(self._wrap_scroll(self._build_hotkeys_tab()), "全局快捷键")
        layout.addWidget(self._tabs, stretch=1)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel,
            parent=self,
        )
        btn_save = buttons.button(QDialogButtonBox.StandardButton.Save)
        btn_save.setText("保存并生效")
        btn_save.setStyleSheet(
            "QPushButton { background: #2563EB; border-color: #3B82F6; color: #FFFFFF; "
            "font-weight: 600; padding: 7px 18px; } "
            "QPushButton:hover { background: #1D4ED8; }"
        )
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("取消")
        buttons.accepted.connect(self._on_save)
        buttons.rejected.connect(self._on_cancel)
        layout.addWidget(buttons)

        self._refresh_devices()
        self._refresh_model_status()
        self._on_asr_provider_changed()

    @staticmethod
    def _wrap_scroll(content: QWidget) -> QScrollArea:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setStyleSheet("QScrollArea { background: transparent; } QScrollArea > QWidget > QWidget { background: transparent; }")
        scroll.setWidget(content)
        return scroll

    # --- Tab 1: Translator ---

    def _build_translator_tab(self) -> QWidget:
        tab = QWidget()
        form = QFormLayout(tab)
        form.setSpacing(10)

        self._cmb_preset = QComboBox()
        for preset in TRANSLATOR_PRESETS.values():
            self._cmb_preset.addItem(preset.name, preset.id)
        self._set_combo_data(self._cmb_preset, self._config.translator.preset_id)
        self._cmb_preset.currentIndexChanged.connect(self._on_preset_changed)
        form.addRow("服务商预设：", self._cmb_preset)

        self._lbl_preset_hint = QLabel()
        self._lbl_preset_hint.setStyleSheet("color: #94A3B8; font-size: 12px;")
        self._lbl_preset_hint.setWordWrap(True)
        form.addRow("", self._lbl_preset_hint)

        self._edt_base_url = QLineEdit(self._config.translator.base_url)
        self._edt_base_url.setPlaceholderText("https://api.deepseek.com/v1")
        form.addRow("Base URL：", self._edt_base_url)

        key_row = QHBoxLayout()
        self._edt_api_key = QLineEdit(self._config.translator.api_key)
        self._edt_api_key.setEchoMode(QLineEdit.EchoMode.Password)
        self._edt_api_key.setPlaceholderText("sk-...（本地 Ollama 可留空）")
        self._btn_show_key = QPushButton("显示")
        self._btn_show_key.setFixedWidth(56)
        self._btn_show_key.setCheckable(True)
        self._btn_show_key.toggled.connect(self._toggle_key_visibility)
        key_row.addWidget(self._edt_api_key, stretch=1)
        key_row.addWidget(self._btn_show_key)
        form.addRow("API Key：", key_row)

        self._edt_model = QLineEdit(self._config.translator.model)
        self._edt_model.setPlaceholderText("deepseek-chat / qwen-turbo / qwen2.5:7b")
        form.addRow("模型名称：", self._edt_model)

        self._cmb_target_lang = QComboBox()
        for code, label in TARGET_LANGUAGES:
            self._cmb_target_lang.addItem(label, code)
        self._set_combo_data(self._cmb_target_lang, self._config.translator.target_language)
        form.addRow("目标语言：", self._cmb_target_lang)

        self._chk_skip_same = QCheckBox("识别到的源语言与目标语言一致时跳过翻译")
        self._chk_skip_same.setChecked(self._config.translator.skip_same_language)
        form.addRow("", self._chk_skip_same)

        self._spn_context = QSpinBox()
        self._spn_context.setRange(0, 8)
        self._spn_context.setValue(self._config.translator.context_turns)
        self._spn_context.setSuffix(" 句")
        form.addRow("上下文记忆：", self._spn_context)

        self._edt_extra_prompt = QLineEdit(self._config.translator.extra_instruction)
        self._edt_extra_prompt.setPlaceholderText("可选，如：游戏/二次元语境，保持口语化")
        form.addRow("补充翻译提示：", self._edt_extra_prompt)

        test_row = QHBoxLayout()
        self._btn_test = QPushButton("测试连接")
        self._btn_test.clicked.connect(self._on_test_connection)
        self._lbl_test_result = QLabel("")
        self._lbl_test_result.setWordWrap(True)
        test_row.addWidget(self._btn_test)
        test_row.addWidget(self._lbl_test_result, stretch=1)
        form.addRow("连通性验证：", test_row)

        self._update_preset_hint()
        return tab

    # --- Tab 2: Audio & ASR ---

    def _build_audio_asr_tab(self) -> QWidget:
        tab = QWidget()
        form = QFormLayout(tab)
        form.setSpacing(10)

        dev_row = QHBoxLayout()
        self._cmb_device = QComboBox()
        self._cmb_device.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self._cmb_device.setMinimumContentsLength(24)
        self._btn_refresh_dev = QPushButton("刷新")
        self._btn_refresh_dev.setFixedWidth(60)
        self._btn_refresh_dev.clicked.connect(self._refresh_devices)
        dev_row.addWidget(self._cmb_device, stretch=1)
        dev_row.addWidget(self._btn_refresh_dev)
        form.addRow("播放音频设备：", dev_row)

        self._cmb_asr_provider = QComboBox()
        for code, label in ASR_PROVIDERS:
            self._cmb_asr_provider.addItem(label, code)
        self._set_combo_data(self._cmb_asr_provider, self._config.asr.provider)
        self._cmb_asr_provider.currentIndexChanged.connect(self._on_asr_provider_changed)
        form.addRow("语音识别引擎：", self._cmb_asr_provider)

        self._cmb_whisper_model = QComboBox()
        for code, label in WHISPER_MODELS:
            self._cmb_whisper_model.addItem(label, code)
        self._set_combo_data(self._cmb_whisper_model, self._config.asr.whisper_model)
        self._cmb_whisper_model.currentIndexChanged.connect(lambda _i: self._refresh_model_status())
        self._lbl_whisper_model = QLabel("Whisper 模型：")
        form.addRow(self._lbl_whisper_model, self._cmb_whisper_model)

        self._cmb_whisper_device = QComboBox()
        for code, label in WHISPER_DEVICES:
            self._cmb_whisper_device.addItem(label, code)
        self._set_combo_data(self._cmb_whisper_device, self._config.asr.whisper_device)
        self._lbl_whisper_device = QLabel("推理设备：")
        form.addRow(self._lbl_whisper_device, self._cmb_whisper_device)

        self._cmb_whisper_mirror = QComboBox()
        self._cmb_whisper_mirror.addItem("国内镜像 (hf-mirror.com，推荐)", "hf_mirror")
        self._cmb_whisper_mirror.addItem("HuggingFace 官方源", "huggingface")
        self._set_combo_data(self._cmb_whisper_mirror, self._config.asr.whisper_mirror)
        self._lbl_whisper_mirror = QLabel("Whisper 下载源：")
        form.addRow(self._lbl_whisper_mirror, self._cmb_whisper_mirror)

        self._lbl_asr_tip = QLabel()
        self._lbl_asr_tip.setStyleSheet("color: #94A3B8; font-size: 12px;")
        self._lbl_asr_tip.setWordWrap(True)
        form.addRow("", self._lbl_asr_tip)

        self._cmb_source_lang = QComboBox()
        for code, label in SOURCE_LANGUAGES:
            self._cmb_source_lang.addItem(label, code)
        self._set_combo_data(self._cmb_source_lang, self._config.asr.source_language)
        form.addRow("识别源语言：", self._cmb_source_lang)

        self._spn_silence = QDoubleSpinBox()
        self._spn_silence.setRange(0.2, 2.0)
        self._spn_silence.setSingleStep(0.1)
        self._spn_silence.setValue(self._config.asr.min_silence_duration)
        self._spn_silence.setSuffix(" 秒")
        form.addRow("断句停顿阈值：", self._spn_silence)

        self._spn_max_speech = QDoubleSpinBox()
        self._spn_max_speech.setRange(2.0, 15.0)
        self._spn_max_speech.setSingleStep(0.5)
        self._spn_max_speech.setValue(self._config.asr.max_speech_duration)
        self._spn_max_speech.setSuffix(" 秒")
        form.addRow("长句强制切分：", self._spn_max_speech)

        self._spn_interim = QDoubleSpinBox()
        self._spn_interim.setRange(0.4, 2.0)
        self._spn_interim.setSingleStep(0.1)
        self._spn_interim.setValue(self._config.asr.interim_interval_sec)
        self._spn_interim.setSuffix(" 秒")
        form.addRow("实时原文刷新：", self._spn_interim)

        self._spn_threads = QSpinBox()
        self._spn_threads.setRange(1, 16)
        self._spn_threads.setValue(self._config.asr.num_threads)
        self._spn_threads.setSuffix(" 线程")
        form.addRow("CPU 推理线程：", self._spn_threads)

        model_row = QHBoxLayout()
        self._lbl_model_status = QLabel()
        self._lbl_model_status.setWordWrap(True)
        self._btn_manage_models = QPushButton("下载 / 管理模型")
        self._btn_manage_models.clicked.connect(self._emit_open_model_manager)
        model_row.addWidget(self._lbl_model_status, stretch=1)
        model_row.addWidget(self._btn_manage_models)
        form.addRow("本地 ASR 模型：", model_row)

        return tab

    # --- Tab 3: Overlay ---

    def _build_overlay_tab(self) -> QWidget:
        tab = QWidget()
        form = QFormLayout(tab)
        form.setSpacing(12)

        op_row = QHBoxLayout()
        self._sld_opacity = QSlider(Qt.Orientation.Horizontal)
        self._sld_opacity.setRange(25, 100)
        self._sld_opacity.setValue(int(round(self._config.overlay.opacity * 100)))
        self._lbl_opacity = QLabel(f"{self._sld_opacity.value()}%")
        self._lbl_opacity.setFixedWidth(44)
        self._sld_opacity.valueChanged.connect(self._on_overlay_preview)
        op_row.addWidget(self._sld_opacity, stretch=1)
        op_row.addWidget(self._lbl_opacity)
        form.addRow("背景不透明度：", op_row)

        fs_row = QHBoxLayout()
        self._sld_font = QSlider(Qt.Orientation.Horizontal)
        self._sld_font.setRange(12, 34)
        self._sld_font.setValue(self._config.overlay.font_size)
        self._lbl_font = QLabel(f"{self._sld_font.value()} px")
        self._lbl_font.setFixedWidth(44)
        self._sld_font.valueChanged.connect(self._on_overlay_preview)
        fs_row.addWidget(self._sld_font, stretch=1)
        fs_row.addWidget(self._lbl_font)
        form.addRow("译文字号：", fs_row)

        self._spn_visible = QSpinBox()
        self._spn_visible.setRange(1, 6)
        self._spn_visible.setValue(self._config.overlay.max_visible_items)
        self._spn_visible.setSuffix(" 条")
        self._spn_visible.valueChanged.connect(self._on_overlay_preview)
        form.addRow("同屏最大条数：", self._spn_visible)

        self._chk_bilingual = QCheckBox("同时显示原文与译文（双语模式）")
        self._chk_bilingual.setChecked(self._config.overlay.bilingual)
        self._chk_bilingual.toggled.connect(self._on_overlay_preview)
        form.addRow("", self._chk_bilingual)

        return tab

    # --- Tab 4: Hotkeys ---

    def _build_hotkeys_tab(self) -> QWidget:
        tab = QWidget()
        form = QFormLayout(tab)
        form.setSpacing(10)

        self._edt_hk_run = QLineEdit(self._config.hotkeys.toggle_running)
        form.addRow("开始 / 暂停翻译：", self._edt_hk_run)

        self._edt_hk_lock = QLineEdit(self._config.hotkeys.toggle_click_through)
        form.addRow("锁定 / 解锁穿透：", self._edt_hk_lock)

        self._edt_hk_vis = QLineEdit(self._config.hotkeys.toggle_visibility)
        form.addRow("显示 / 隐藏浮窗：", self._edt_hk_vis)

        hint = QLabel("格式示例：Ctrl+Alt+P、Ctrl+Shift+L、Alt+F9（保存后立即重新注册全局热键）")
        hint.setStyleSheet("color: #94A3B8; font-size: 12px;")
        hint.setWordWrap(True)
        form.addRow("", hint)

        btn_reset = QPushButton("恢复默认快捷键")
        btn_reset.clicked.connect(self._reset_hotkeys)
        form.addRow("", btn_reset)
        return tab

    # --- Helpers ---

    @staticmethod
    def _set_combo_data(combo: QComboBox, value: str) -> None:
        combo.blockSignals(True)
        for idx in range(combo.count()):
            if combo.itemData(idx) == value:
                combo.setCurrentIndex(idx)
                break
        combo.blockSignals(False)

    def _update_preset_hint(self) -> None:
        pid = str(self._cmb_preset.currentData() or "custom")
        preset = TRANSLATOR_PRESETS.get(pid)
        self._lbl_preset_hint.setText(preset.hint if preset else "")

    def _on_preset_changed(self, _idx: int) -> None:
        pid = str(self._cmb_preset.currentData() or "custom")
        preset = TRANSLATOR_PRESETS.get(pid)
        if preset and pid != "custom":
            self._edt_base_url.setText(preset.base_url)
            self._edt_model.setText(preset.default_model)
        self._update_preset_hint()

    def _toggle_key_visibility(self, checked: bool) -> None:
        self._edt_api_key.setEchoMode(
            QLineEdit.EchoMode.Normal if checked else QLineEdit.EchoMode.Password
        )
        self._btn_show_key.setText("隐藏" if checked else "显示")

    def _on_test_connection(self) -> None:
        if self._test_worker and self._test_worker.isRunning():
            return
        cfg = self._collect_translator_config()
        self._btn_test.setEnabled(False)
        self._lbl_test_result.setStyleSheet("color: #38BDF8;")
        self._lbl_test_result.setText("正在请求测试翻译…")

        self._test_worker = _ConnectionTestWorker(cfg, self)
        self._test_worker.finished_result.connect(self._on_test_finished)
        self._test_worker.start()

    def _on_test_finished(self, ok: bool, msg: str) -> None:
        self._btn_test.setEnabled(True)
        self._lbl_test_result.setStyleSheet("color: #4ADE80;" if ok else "color: #F87171;")
        if ok:
            self._lbl_test_result.setText(f"{msg}\n（别忘了点击右下角「保存并生效」）")
        else:
            self._lbl_test_result.setText(msg)

    def _refresh_devices(self) -> None:
        current = self._config.audio.device_name
        self._cmb_device.clear()
        self._cmb_device.addItem("跟随系统默认播放设备（推荐）", "")
        try:
            devices = self._list_devices_fn()
            for dev in devices:
                suffix = " [默认]" if dev.is_default else ""
                self._cmb_device.addItem(f"{dev.name}{suffix}", dev.name)
        except Exception as exc:
            self._cmb_device.addItem(f"(枚举设备失败: {exc})", "")
        self._set_combo_data(self._cmb_device, current)

    def _on_asr_provider_changed(self, _idx: int = 0) -> None:
        is_whisper = str(self._cmb_asr_provider.currentData() or "sensevoice") == "faster_whisper"
        for w in (
            self._lbl_whisper_model,
            self._cmb_whisper_model,
            self._lbl_whisper_device,
            self._cmb_whisper_device,
            self._lbl_whisper_mirror,
            self._cmb_whisper_mirror,
        ):
            w.setVisible(is_whisper)
        if is_whisper:
            self._lbl_asr_tip.setText(
                "Faster-Whisper 首次启动会自动下载对应模型（约 0.5~1.6GB）到 models/faster-whisper，日/韩/多语种与嘈杂音频精度明显优于 SenseVoice-Small。"
            )
        else:
            self._lbl_asr_tip.setText(
                "SenseVoice-Small 仅占 CPU 不占显存；识别日/韩/中文时，建议在上方手动选定源语言或切换为 Faster-Whisper GPU 模式。"
            )
        self._refresh_model_status()

    def _emit_open_model_manager(self) -> None:
        provider = str(self._cmb_asr_provider.currentData() or "sensevoice")
        wmodel = str(self._cmb_whisper_model.currentData() or "large-v3-turbo")
        wmirror = str(self._cmb_whisper_mirror.currentData() or "hf_mirror")
        self.open_model_manager_requested.emit(provider, wmodel, wmirror)

    def _refresh_model_status(self) -> None:
        mgr = ModelManager(self._config.resolved_model_dir())
        provider = str(self._cmb_asr_provider.currentData() or "sensevoice")
        if provider == "faster_whisper":
            wmodel = str(self._cmb_whisper_model.currentData() or "large-v3-turbo")
            if mgr.is_whisper_ready(wmodel):
                self._lbl_model_status.setStyleSheet("color: #4ADE80;")
                self._lbl_model_status.setText(
                    f"已就绪（Faster-Whisper {wmodel} + Silero VAD）\n{mgr.whisper_dir(wmodel)}"
                )
            else:
                self._lbl_model_status.setStyleSheet("color: #FBBF24;")
                self._lbl_model_status.setText("尚未下载（点击右侧按钮立即下载）：\n" + "、".join(mgr.missing_whisper_files(wmodel)))
            return

        if mgr.is_ready():
            self._lbl_model_status.setStyleSheet("color: #4ADE80;")
            self._lbl_model_status.setText(f"已就绪（SenseVoice-Small INT8 + Silero VAD）\n{mgr.paths.root_dir}")
        else:
            self._lbl_model_status.setStyleSheet("color: #FBBF24;")
            self._lbl_model_status.setText("缺失：" + "、".join(mgr.missing_files()))

    def refresh_model_status(self, model_dir: str = "") -> None:
        if model_dir:
            self._config.asr.model_dir = model_dir
        self._refresh_model_status()

    def _on_overlay_preview(self) -> None:
        self._lbl_opacity.setText(f"{self._sld_opacity.value()}%")
        self._lbl_font.setText(f"{self._sld_font.value()} px")
        preview = copy.deepcopy(self._config.overlay)
        preview.opacity = self._sld_opacity.value() / 100.0
        preview.font_size = self._sld_font.value()
        preview.max_visible_items = self._spn_visible.value()
        preview.bilingual = self._chk_bilingual.isChecked()
        self.overlay_preview_changed.emit(preview)

    def _reset_hotkeys(self) -> None:
        defaults = HotkeyConfig()
        self._edt_hk_run.setText(defaults.toggle_running)
        self._edt_hk_lock.setText(defaults.toggle_click_through)
        self._edt_hk_vis.setText(defaults.toggle_visibility)

    def _collect_translator_config(self) -> TranslatorConfig:
        return TranslatorConfig(
            provider="openai_compat",
            preset_id=str(self._cmb_preset.currentData() or "custom"),
            base_url=self._edt_base_url.text().strip(),
            api_key=self._edt_api_key.text().strip(),
            model=self._edt_model.text().strip(),
            target_language=str(self._cmb_target_lang.currentData() or "zh-CN"),
            skip_same_language=self._chk_skip_same.isChecked(),
            context_turns=self._spn_context.value(),
            timeout_sec=self._config.translator.timeout_sec,
            extra_instruction=self._edt_extra_prompt.text().strip(),
        )

    def _apply_form_to_config(self) -> AppConfig:
        cfg = copy.deepcopy(self._config)
        cfg.translator = self._collect_translator_config()
        cfg.audio.device_name = str(self._cmb_device.currentData() or "")
        cfg.asr.provider = str(self._cmb_asr_provider.currentData() or "sensevoice")
        cfg.asr.whisper_model = str(self._cmb_whisper_model.currentData() or "large-v3-turbo")
        cfg.asr.whisper_device = str(self._cmb_whisper_device.currentData() or "auto")
        cfg.asr.whisper_mirror = str(self._cmb_whisper_mirror.currentData() or "hf_mirror")
        cfg.asr.source_language = str(self._cmb_source_lang.currentData() or "auto")
        cfg.asr.min_silence_duration = float(self._spn_silence.value())
        cfg.asr.max_speech_duration = float(self._spn_max_speech.value())
        cfg.asr.interim_interval_sec = float(self._spn_interim.value())
        cfg.asr.num_threads = int(self._spn_threads.value())

        cfg.overlay.opacity = self._sld_opacity.value() / 100.0
        cfg.overlay.font_size = self._sld_font.value()
        cfg.overlay.max_visible_items = self._spn_visible.value()
        cfg.overlay.bilingual = self._chk_bilingual.isChecked()

        cfg.hotkeys.toggle_running = self._edt_hk_run.text().strip() or "Ctrl+Alt+P"
        cfg.hotkeys.toggle_click_through = self._edt_hk_lock.text().strip() or "Ctrl+Alt+L"
        cfg.hotkeys.toggle_visibility = self._edt_hk_vis.text().strip() or "Ctrl+Alt+H"
        return cfg

    def _has_unsaved_changes(self) -> bool:
        return self._apply_form_to_config().to_dict() != self._orig_config.to_dict()

    def _on_save(self) -> None:
        self._config = self._apply_form_to_config()
        self._saving_or_discarding = True
        self.accept()

    def _on_cancel(self) -> None:
        self._saving_or_discarding = True
        self.overlay_preview_changed.emit(self._orig_config.overlay)
        self.reject()

    def closeEvent(self, event: QCloseEvent) -> None:
        if not self._saving_or_discarding and self._has_unsaved_changes():
            reply = QMessageBox.question(
                self,
                "保存设置",
                "检测到你有尚未保存的配置修改（如 API Key 或模型），是否保存并生效？",
                QMessageBox.StandardButton.Save
                | QMessageBox.StandardButton.Discard
                | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Save,
            )
            if reply == QMessageBox.StandardButton.Save:
                self._on_save()
                event.accept()
                return
            if reply == QMessageBox.StandardButton.Cancel:
                event.ignore()
                return
            self.overlay_preview_changed.emit(self._orig_config.overlay)
        super().closeEvent(event)

    def result_config(self) -> AppConfig:
        return self._config
