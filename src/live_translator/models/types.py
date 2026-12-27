"""Shared domain types exchanged between audio, ASR, translation, and UI."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

PipelineState = Literal["idle", "starting", "running", "paused", "error"]
UtteranceStatus = Literal["translating", "done", "skipped", "error"]


@dataclass(frozen=True)
class AudioDeviceInfo:
    index: int
    name: str
    channels: int
    sample_rate: int
    is_loopback: bool = True
    is_default: bool = False


@dataclass(frozen=True)
class ASRResult:
    text: str
    detected_lang: str = ""
    is_final: bool = True


@dataclass
class UtteranceRecord:
    id: int
    created_at: float
    duration_sec: float
    source_lang: str
    target_lang: str
    source_text: str
    translated_text: str = ""
    status: UtteranceStatus = "translating"
    error_message: str = ""
