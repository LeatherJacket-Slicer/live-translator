"""Tests for config schema, atomic persistence, presets, and hotkey parsing."""

from __future__ import annotations

import json
from pathlib import Path

from live_translator.config.schema import AppConfig, TRANSLATOR_PRESETS
from live_translator.config.store import ConfigStore
from live_translator.platform.win32 import MOD_ALT, MOD_CONTROL, MOD_NOREPEAT, parse_hotkey


def test_config_roundtrip_and_unknown_field_tolerance(tmp_path: Path) -> None:
    cfg_path = tmp_path / "nested" / "config.json"
    store = ConfigStore(cfg_path)

    cfg = AppConfig()
    cfg.translator.preset_id = "dashscope"
    cfg.translator.base_url = TRANSLATOR_PRESETS["dashscope"].base_url
    cfg.translator.api_key = "sk-test-123"
    cfg.translator.target_language = "ja"
    cfg.overlay.font_size = 22
    cfg.overlay.bilingual = False
    store.save(cfg)

    # Inject an extra unknown key to verify forward compatibility
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    raw["translator"]["future_unknown_flag"] = True
    cfg_path.write_text(json.dumps(raw), encoding="utf-8")

    loaded = store.load()
    assert loaded.translator.preset_id == "dashscope"
    assert loaded.translator.api_key == "sk-test-123"
    assert loaded.translator.target_language == "ja"
    assert loaded.overlay.font_size == 22
    assert loaded.overlay.bilingual is False


def test_corrupted_config_falls_back_to_defaults(tmp_path: Path) -> None:
    cfg_path = tmp_path / "broken.json"
    cfg_path.write_text("{not valid json", encoding="utf-8")
    loaded = ConfigStore(cfg_path).load()
    assert loaded.translator.target_language == "zh-CN"
    assert loaded.asr.source_language == "auto"


def test_presets_have_valid_urls_and_models() -> None:
    assert {"deepseek", "dashscope", "siliconflow", "openai", "ollama", "custom"} <= set(
        TRANSLATOR_PRESETS.keys()
    )
    for preset in TRANSLATOR_PRESETS.values():
        assert preset.base_url.startswith("http")
        assert preset.default_model


def test_parse_hotkey() -> None:
    parsed = parse_hotkey("Ctrl+Alt+L")
    assert parsed == (MOD_NOREPEAT | MOD_CONTROL | MOD_ALT, ord("L"))
    assert parse_hotkey("Ctrl+F9") is not None
    assert parse_hotkey("Ctrl+Alt") is None
    assert parse_hotkey("") is None
