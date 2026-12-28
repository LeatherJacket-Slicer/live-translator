"""Atomic JSON configuration persistence."""

from __future__ import annotations

import json
import os
from pathlib import Path

from live_translator.config.schema import AppConfig, default_data_dir, legacy_appdata_dir


class ConfigStore:
    """Loads and atomically saves AppConfig JSON files."""

    def __init__(self, path: Path | None = None) -> None:
        self._explicit = path is not None
        if path is not None:
            self._path = Path(path)
        else:
            env_path = os.environ.get("LIVE_TRANSLATOR_CONFIG")
            if env_path:
                self._path = Path(env_path)
                self._explicit = True
            else:
                self._path = default_data_dir() / "config.json"

    @property
    def path(self) -> Path:
        return self._path

    def load(self) -> AppConfig:
        source = self._path
        if not source.exists() and not self._explicit:
            legacy = legacy_appdata_dir() / "config.json"
            if legacy.is_file():
                source = legacy
        if not source.exists():
            return AppConfig()
        try:
            raw = source.read_text(encoding="utf-8")
            data = json.loads(raw)
            return AppConfig.from_dict(data)
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            return AppConfig()

    def save(self, config: AppConfig) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self._path.with_suffix(".json.tmp")
        payload = json.dumps(config.to_dict(), ensure_ascii=False, indent=2)
        with tmp_path.open("w", encoding="utf-8") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, self._path)
