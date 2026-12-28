"""Strongly-typed application configuration schema and provider presets."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

SOURCE_LANGUAGES: list[tuple[str, str]] = [
    ("auto", "自动检测"),
    ("en", "英语 (EN)"),
    ("ja", "日语 (JA)"),
    ("ko", "韩语 (KO)"),
    ("zh", "中文 (ZH)"),
    ("yue", "粤语 (YUE)"),
]

TARGET_LANGUAGES: list[tuple[str, str]] = [
    ("zh-CN", "简体中文"),
    ("zh-TW", "繁體中文"),
    ("en", "English"),
    ("ja", "日本語"),
    ("ko", "한국어"),
]

TARGET_LANG_LABELS: dict[str, str] = dict(TARGET_LANGUAGES)
SOURCE_LANG_LABELS: dict[str, str] = dict(SOURCE_LANGUAGES)


@dataclass(frozen=True)
class TranslatorPreset:
    id: str
    name: str
    base_url: str
    default_model: str
    requires_api_key: bool = True
    hint: str = ""


TRANSLATOR_PRESETS: dict[str, TranslatorPreset] = {
    "deepseek": TranslatorPreset(
        id="deepseek",
        name="DeepSeek",
        base_url="https://api.deepseek.com/v1",
        default_model="deepseek-chat",
        requires_api_key=True,
        hint="性价比高，中英日韩口语翻译自然流畅",
    ),
    "dashscope": TranslatorPreset(
        id="dashscope",
        name="阿里云百炼 (Qwen)",
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        default_model="qwen-turbo",
        requires_api_key=True,
        hint="国内直连延迟极低，qwen-turbo 响应迅速",
    ),
    "siliconflow": TranslatorPreset(
        id="siliconflow",
        name="硅基流动 (SiliconFlow)",
        base_url="https://api.siliconflow.cn/v1",
        default_model="Qwen/Qwen2.5-7B-Instruct",
        requires_api_key=True,
        hint="国内高速节点，支持多种开源高速模型",
    ),
    "openai": TranslatorPreset(
        id="openai",
        name="OpenAI",
        base_url="https://api.openai.com/v1",
        default_model="gpt-4o-mini",
        requires_api_key=True,
        hint="多语种理解能力强，需代理或海外网络",
    ),
    "ollama": TranslatorPreset(
        id="ollama",
        name="本地 Ollama (离线)",
        base_url="http://127.0.0.1:11434/v1",
        default_model="qwen2.5:7b",
        requires_api_key=False,
        hint="完全离线免 API Key，需本机已运行 Ollama 服务",
    ),
    "custom": TranslatorPreset(
        id="custom",
        name="自定义 OpenAI 兼容接口",
        base_url="https://api.openai.com/v1",
        default_model="gpt-4o-mini",
        requires_api_key=True,
        hint="兼容任意 OpenAI Chat Completions 接口或中转站",
    ),
}


def default_data_dir() -> Path:
    """Return the default per-user application data directory."""
    appdata = os.environ.get("APPDATA")
    if appdata:
        return Path(appdata) / "LiveTranslator"
    return Path.home() / ".live_translator"


@dataclass
class AudioConfig:
    source_type: str = "wasapi_loopback"  # extensible: microphone, wasapi_process
    device_name: str = ""  # empty means follow Windows default playback device


@dataclass
class ASRConfig:
    provider: str = "sensevoice"  # extensible: faster_whisper, cloud
    source_language: str = "auto"
    model_dir: str = ""  # empty means default_data_dir() / "models"
    num_threads: int = 4
    vad_threshold: float = 0.5
    min_silence_duration: float = 0.5
    min_speech_duration: float = 0.25
    max_speech_duration: float = 6.0
    interim_interval_sec: float = 0.8


@dataclass
class TranslatorConfig:
    provider: str = "openai_compat"
    preset_id: str = "deepseek"
    base_url: str = "https://api.deepseek.com/v1"
    api_key: str = ""
    model: str = "deepseek-chat"
    target_language: str = "zh-CN"
    skip_same_language: bool = True
    context_turns: int = 3
    timeout_sec: float = 15.0
    extra_instruction: str = ""


@dataclass
class OverlayConfig:
    x: int = -1  # -1 means auto-center bottom on primary screen
    y: int = -1
    width: int = 760
    height: int = 165
    opacity: float = 0.84
    font_size: int = 18
    bilingual: bool = True
    max_visible_items: int = 3
    click_through: bool = False


@dataclass
class HotkeyConfig:
    toggle_running: str = "Ctrl+Alt+P"
    toggle_click_through: str = "Ctrl+Alt+L"
    toggle_visibility: str = "Ctrl+Alt+H"


def _filter_dataclass_kwargs(cls: type, data: Any) -> dict[str, Any]:
    if not isinstance(data, dict):
        return {}
    valid = {f.name for f in fields(cls)}
    return {k: v for k, v in data.items() if k in valid}


@dataclass
class AppConfig:
    audio: AudioConfig = field(default_factory=AudioConfig)
    asr: ASRConfig = field(default_factory=ASRConfig)
    translator: TranslatorConfig = field(default_factory=TranslatorConfig)
    overlay: OverlayConfig = field(default_factory=OverlayConfig)
    hotkeys: HotkeyConfig = field(default_factory=HotkeyConfig)

    def resolved_model_dir(self) -> Path:
        if self.asr.model_dir.strip():
            return Path(self.asr.model_dir.strip())
        default_dir = default_data_dir() / "models"
        if (default_dir / "silero_vad.onnx").is_file():
            return default_dir
        project_models = Path(__file__).resolve().parents[3] / "models"
        if (project_models / "silero_vad.onnx").is_file():
            return project_models
        cwd_models = Path.cwd() / "models"
        if (cwd_models / "silero_vad.onnx").is_file():
            return cwd_models
        return default_dir

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> AppConfig:
        if not isinstance(data, dict):
            return cls()
        return cls(
            audio=AudioConfig(**_filter_dataclass_kwargs(AudioConfig, data.get("audio"))),
            asr=ASRConfig(**_filter_dataclass_kwargs(ASRConfig, data.get("asr"))),
            translator=TranslatorConfig(
                **_filter_dataclass_kwargs(TranslatorConfig, data.get("translator"))
            ),
            overlay=OverlayConfig(
                **_filter_dataclass_kwargs(OverlayConfig, data.get("overlay"))
            ),
            hotkeys=HotkeyConfig(
                **_filter_dataclass_kwargs(HotkeyConfig, data.get("hotkeys"))
            ),
        )
