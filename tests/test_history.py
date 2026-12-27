"""Tests for TranscriptHistory storage, search, and TXT/Markdown/SRT export."""

from __future__ import annotations

from live_translator.models.types import UtteranceRecord
from live_translator.pipeline.history import TranscriptHistory


def test_history_updates_search_and_exports() -> None:
    history = TranscriptHistory(max_items=10)
    base_ts = 1_700_000_000.0

    history.add(
        UtteranceRecord(
            id=1,
            created_at=base_ts + 2.0,
            duration_sec=2.0,
            source_lang="en",
            target_lang="zh-CN",
            source_text="Welcome to the stream!",
        )
    )
    history.append_translation_delta(1, "欢迎来到")
    history.append_translation_delta(1, "直播间！")
    history.set_translation_done(1, "欢迎来到直播间！")

    history.add(
        UtteranceRecord(
            id=2,
            created_at=base_ts + 5.5,
            duration_sec=1.5,
            source_lang="ja",
            target_lang="zh-CN",
            source_text="こんにちは",
            translated_text="你好",
            status="done",
        )
    )

    assert len(history.search("直播间")) == 1
    assert len(history.search("こんにちは")) == 1

    txt = history.export_txt(bilingual=True)
    assert "Welcome to the stream!" in txt
    assert "欢迎来到直播间！" in txt

    md = history.export_markdown()
    assert "# Live Translator 字幕记录" in md
    assert "`en` → `zh-CN`" in md

    srt = history.export_srt(bilingual=True)
    assert "1\n00:00:00,000 --> 00:00:02,000\n欢迎来到直播间！\nWelcome to the stream!" in srt
    assert "2\n00:00:02,000 --> 00:00:03,500\n你好\nこんにちは" in srt
