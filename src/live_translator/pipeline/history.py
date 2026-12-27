"""In-memory subtitle transcript history and TXT / Markdown / SRT export."""

from __future__ import annotations

import datetime as dt
import threading
from dataclasses import replace

from live_translator.models.types import UtteranceRecord


def _format_srt_timestamp(seconds: float) -> str:
    total_ms = max(0, int(round(seconds * 1000)))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def _format_clock(ts: float) -> str:
    return dt.datetime.fromtimestamp(ts).strftime("%H:%M:%S")


class TranscriptHistory:
    """Thread-safe ring buffer of finalized utterances with live translation updates."""

    def __init__(self, max_items: int = 2000) -> None:
        self._lock = threading.Lock()
        self._max_items = max(10, int(max_items))
        self._records: list[UtteranceRecord] = []
        self._index: dict[int, UtteranceRecord] = {}
        self._session_start: float | None = None

    def add(self, record: UtteranceRecord) -> UtteranceRecord:
        with self._lock:
            copied = replace(record)
            if self._session_start is None:
                self._session_start = copied.created_at
            self._records.append(copied)
            self._index[copied.id] = copied
            while len(self._records) > self._max_items:
                removed = self._records.pop(0)
                self._index.pop(removed.id, None)
            return replace(copied)

    def append_translation_delta(self, utterance_id: int, delta: str) -> UtteranceRecord | None:
        with self._lock:
            rec = self._index.get(utterance_id)
            if rec is None:
                return None
            rec.translated_text += delta
            return replace(rec)

    def set_translation_done(self, utterance_id: int, full_text: str) -> UtteranceRecord | None:
        with self._lock:
            rec = self._index.get(utterance_id)
            if rec is None:
                return None
            rec.translated_text = full_text
            rec.status = "done"
            rec.error_message = ""
            return replace(rec)

    def set_translation_error(self, utterance_id: int, error_msg: str) -> UtteranceRecord | None:
        with self._lock:
            rec = self._index.get(utterance_id)
            if rec is None:
                return None
            rec.status = "error"
            rec.error_message = error_msg
            return replace(rec)

    def list_all(self) -> list[UtteranceRecord]:
        with self._lock:
            return [replace(r) for r in self._records]

    def search(self, query: str) -> list[UtteranceRecord]:
        needle = query.strip().lower()
        with self._lock:
            if not needle:
                return [replace(r) for r in self._records]
            return [
                replace(r)
                for r in self._records
                if needle in r.source_text.lower() or needle in r.translated_text.lower()
            ]

    def clear(self) -> None:
        with self._lock:
            self._records.clear()
            self._index.clear()
            self._session_start = None

    def export_txt(self, bilingual: bool = True) -> str:
        records = self.list_all()
        lines: list[str] = []
        for rec in records:
            clock = _format_clock(rec.created_at)
            if bilingual:
                lines.append(f"[{clock}] {rec.source_text}")
                if rec.translated_text:
                    lines.append(f"           {rec.translated_text}")
            else:
                lines.append(f"[{clock}] {rec.translated_text or rec.source_text}")
        return "\n".join(lines) + ("\n" if lines else "")

    def export_markdown(self) -> str:
        records = self.list_all()
        lines = ["# Live Translator 字幕记录", ""]
        for rec in records:
            clock = _format_clock(rec.created_at)
            lang_tag = f"`{rec.source_lang}` → `{rec.target_lang}`" if rec.source_lang else ""
            lines.append(f"### {clock} {lang_tag}".strip())
            lines.append(f"- **原文**：{rec.source_text}")
            if rec.translated_text:
                lines.append(f"- **译文**：{rec.translated_text}")
            elif rec.status == "skipped":
                lines.append("- **译文**：*(与目标语言相同，已跳过)*")
            elif rec.error_message:
                lines.append(f"- **错误**：{rec.error_message}")
            lines.append("")
        return "\n".join(lines)

    def export_srt(self, bilingual: bool = True) -> str:
        with self._lock:
            records = [replace(r) for r in self._records]
            origin = self._session_start or (records[0].created_at if records else 0.0)

        blocks: list[str] = []
        for idx, rec in enumerate(records, start=1):
            end_offset = max(0.0, rec.created_at - origin)
            duration = max(0.8, rec.duration_sec)
            start_offset = max(0.0, end_offset - duration)
            if end_offset <= start_offset:
                end_offset = start_offset + duration

            header = f"{idx}\n{_format_srt_timestamp(start_offset)} --> {_format_srt_timestamp(end_offset)}"
            if bilingual and rec.translated_text:
                body = f"{rec.translated_text}\n{rec.source_text}"
            else:
                body = rec.translated_text or rec.source_text
            blocks.append(f"{header}\n{body}")
        return "\n\n".join(blocks) + ("\n" if blocks else "")
