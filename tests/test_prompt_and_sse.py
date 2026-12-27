"""Tests for subtitle translation prompts, language skipping, and OpenAI SSE streaming."""

from __future__ import annotations

import json

import httpx
import pytest

from live_translator.config.schema import TranslatorConfig
from live_translator.translate.base import TranslationContextItem, TranslatorError
from live_translator.translate.openai_compat import (
    OpenAICompatTranslator,
    build_chat_completions_url,
    parse_sse_content_delta,
)
from live_translator.translate.prompt import (
    build_translation_messages,
    should_skip_translation,
)


def test_should_skip_translation() -> None:
    assert should_skip_translation("zh", "zh-CN") is True
    assert should_skip_translation("en", "en") is True
    assert should_skip_translation("ja", "ja") is True
    assert should_skip_translation("en", "zh-CN") is False
    assert should_skip_translation("yue", "zh-CN") is False
    assert should_skip_translation("auto", "zh-CN") is False


def test_build_translation_messages_includes_context() -> None:
    msgs = build_translation_messages(
        text="Let's push the payload now!",
        source_lang="en",
        target_lang="zh-CN",
        context=[TranslationContextItem("Watch out on the left.", "小心左边。")],
        extra_instruction="FPS 游戏语境",
    )
    assert len(msgs) == 2
    assert "FPS 游戏语境" in msgs[0]["content"]
    assert "Watch out on the left." in msgs[1]["content"]
    assert "小心左边。" in msgs[1]["content"]
    assert "Let's push the payload now!" in msgs[1]["content"]


def test_config_error_messages_are_specific() -> None:
    assert "Base URL" in (OpenAICompatTranslator(TranslatorConfig(base_url="", model="m", api_key="k")).config_error() or "")
    assert "模型名称" in (OpenAICompatTranslator(TranslatorConfig(base_url="https://a/v1", model="", api_key="k")).config_error() or "")
    assert "API Key" in (OpenAICompatTranslator(TranslatorConfig(base_url="https://a/v1", model="m", api_key="")).config_error() or "")
    assert OpenAICompatTranslator(TranslatorConfig(base_url="https://a/v1", model="m", api_key="sk-1")).config_error() is None


def test_url_builder_and_sse_parser() -> None:
    assert build_chat_completions_url("https://api.deepseek.com/v1/") == (
        "https://api.deepseek.com/v1/chat/completions"
    )
    assert build_chat_completions_url("http://127.0.0.1:11434/v1/chat/completions") == (
        "http://127.0.0.1:11434/v1/chat/completions"
    )

    assert parse_sse_content_delta(": keep-alive") == (False, "")
    assert parse_sse_content_delta("data: [DONE]") == (True, "")
    chunk = json.dumps({"choices": [{"delta": {"content": "你好"}}]}, ensure_ascii=False)
    assert parse_sse_content_delta(f"data: {chunk}") == (False, "你好")


@pytest.mark.asyncio
async def test_openai_compat_sse_streaming() -> None:
    sse_body = (
        'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n'
        'data: {"choices":[{"delta":{"content":"你好，"}}]}\n\n'
        'data: {"choices":[{"delta":{"content":"世界！"}}]}\n\n'
        "data: [DONE]\n\n"
    ).encode("utf-8")

    captured_headers: dict[str, str] = {}

    async def handler(request: httpx.Request) -> httpx.Response:
        captured_headers.update(dict(request.headers))
        return httpx.Response(200, content=sse_body, headers={"content-type": "text/event-stream"})

    cfg = TranslatorConfig(
        base_url="https://api.example.com/v1",
        api_key="sk-secret",
        model="demo-model",
        target_language="zh-CN",
    )
    translator = OpenAICompatTranslator(cfg, transport=httpx.MockTransport(handler))
    try:
        deltas: list[str] = []
        async for d in translator.stream_translate("Hello world!", "en", "zh-CN", []):
            deltas.append(d)
        assert deltas == ["你好，", "世界！"]
        assert captured_headers.get("authorization") == "Bearer sk-secret"
    finally:
        await translator.close()


@pytest.mark.asyncio
async def test_openai_compat_http_error_mapping() -> None:
    async def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": {"message": "Invalid API key"}})

    cfg = TranslatorConfig(
        base_url="https://api.example.com/v1",
        api_key="bad-key",
        model="demo-model",
    )
    translator = OpenAICompatTranslator(cfg, transport=httpx.MockTransport(handler))
    try:
        with pytest.raises(TranslatorError, match="401"):
            async for _ in translator.stream_translate("Hi", "en", "zh-CN", []):
                pass
    finally:
        await translator.close()


@pytest.mark.asyncio
async def test_ollama_local_endpoint_works_without_api_key() -> None:
    sse_body = 'data: {"choices":[{"delta":{"content":"测试通过"}}]}\n\ndata: [DONE]\n\n'.encode(
        "utf-8"
    )

    async def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=sse_body)

    cfg = TranslatorConfig(
        preset_id="ollama",
        base_url="http://127.0.0.1:11434/v1",
        api_key="",
        model="qwen2.5:7b",
    )
    translator = OpenAICompatTranslator(cfg, transport=httpx.MockTransport(handler))
    try:
        assert translator.is_configured() is True
        ok, msg = await translator.test_connection()
        assert ok is True
        assert "测试通过" in msg
    finally:
        await translator.close()
