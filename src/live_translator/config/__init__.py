"""Configuration schema and persistent storage."""

from live_translator.config.schema import (
    ASRConfig,
    AppConfig,
    AudioConfig,
    HotkeyConfig,
    OverlayConfig,
    SOURCE_LANGUAGES,
    TARGET_LANGUAGES,
    TRANSLATOR_PRESETS,
    TranslatorConfig,
    TranslatorPreset,
    default_data_dir,
)
from live_translator.config.store import ConfigStore

__all__ = [
    "ASRConfig",
    "AppConfig",
    "AudioConfig",
    "ConfigStore",
    "HotkeyConfig",
    "OverlayConfig",
    "SOURCE_LANGUAGES",
    "TARGET_LANGUAGES",
    "TRANSLATOR_PRESETS",
    "TranslatorConfig",
    "TranslatorPreset",
    "default_data_dir",
]
