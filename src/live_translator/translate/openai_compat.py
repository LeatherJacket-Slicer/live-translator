"""OpenAI-compatible SSE streaming translator (DeepSeek, Qwen, SiliconFlow, OpenAI, Ollama)."""

from __future__ import annotations

import json
import urllib.parse
from collections.abc import AsyncIterator
from typing import Any

import httpx

from live_translator.config.schema import TranslatorConfig
from live_translator.translate.base import (
    TranslationContextItem,
    TranslatorError,
    TranslatorProvider,
)
from live_translator.translate.prompt import build_translation_messages


def is_local_endpoint(base_url: str) -> bool:
    """Return True if the configured endpoint points to localhost/loopback (e.g. Ollama)."""
    try:
        host = (urllib.parse.urlparse(base_url).hostname or "").lower()
    except ValueError:
        return False
    return host in {"localhost", "127.0.0.1", "::1", "0.0.0.0"}


def build_chat_completions_url(base_url: str) -> str:
    cleaned = base_url.strip().rstrip("/")
    if not cleaned:
        raise TranslatorError("未配置翻译接口 Base URL")
    if cleaned.endswith("/chat/completions"):
        return cleaned
    return f"{cleaned}/chat/completions"


def parse_sse_content_delta(line: str) -> tuple[bool, str]:
    """Parse a single SSE line. Returns (is_done, content_delta)."""
    stripped = line.strip()
    if not stripped or stripped.startswith(":"):
        return (False, "")
    if not stripped.startswith("data:"):
        return (False, "")
    payload = stripped[5:].strip()
    if payload == "[DONE]":
        return (True, "")
    try:
        data = json.loads(payload)
    except json.JSONDecodeError:
        return (False, "")

    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        return (False, "")
    delta = choices[0].get("delta")
    if isinstance(delta, dict):
        content = delta.get("content")
        if isinstance(content, str) and content:
            return (False, content)
    return (False, "")


class OpenAICompatTranslator(TranslatorProvider):
    """Streaming translator supporting any OpenAI Chat Completions compatible API."""

    def __init__(
        self,
        config: TranslatorConfig,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._config = config
        self._transport = transport
        self._client: httpx.AsyncClient | None = None

    def config_error(self) -> str | None:
        if not self._config.base_url.strip():
            return "未配置翻译接口 Base URL，请在「设置 → 翻译服务」中填写"
        if not self._config.model.strip():
            return "未配置翻译模型名称，请在「设置 → 翻译服务」中填写"
        if not self._config.api_key.strip() and not is_local_endpoint(self._config.base_url):
            return "尚未配置翻译 API Key，请在「设置 → 翻译服务」中填写并点击「保存并生效」"
        return None

    def is_configured(self) -> bool:
        return self.config_error() is None

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            timeout = httpx.Timeout(
                connect=10.0,
                read=max(5.0, float(self._config.timeout_sec)),
                write=10.0,
                pool=10.0,
            )
            self._client = httpx.AsyncClient(
                timeout=timeout,
                transport=self._transport,
                follow_redirects=True,
            )
        return self._client

    def _build_headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        }
        api_key = self._config.api_key.strip()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        elif is_local_endpoint(self._config.base_url):
            headers["Authorization"] = "Bearer ollama"
        return headers

    @staticmethod
    def _format_http_error(status_code: int, body_text: str) -> str:
        detail = body_text.strip()
        try:
            parsed = json.loads(detail)
            if isinstance(parsed, dict):
                err = parsed.get("error")
                if isinstance(err, dict) and err.get("message"):
                    detail = str(err["message"])
                elif isinstance(err, str):
                    detail = err
        except json.JSONDecodeError:
            pass
        detail = detail[:160]

        if status_code in (401, 403):
            return f"API Key 无效或无权限 ({status_code})"
        if status_code == 404:
            return f"接口或模型不存在 (404): {detail}" if detail else "接口或模型不存在 (404)"
        if status_code == 429:
            return "翻译接口限流或余额不足 (429)"
        if status_code >= 500:
            return f"翻译服务暂时不可用 ({status_code})"
        return f"翻译请求失败 ({status_code}): {detail}" if detail else f"翻译请求失败 ({status_code})"

    async def stream_translate(
        self,
        text: str,
        source_lang: str,
        target_lang: str,
        context: list[TranslationContextItem],
    ) -> AsyncIterator[str]:
        err = self.config_error()
        if err is not None:
            raise TranslatorError(err)

        url = build_chat_completions_url(self._config.base_url)
        messages = build_translation_messages(
            text=text,
            source_lang=source_lang,
            target_lang=target_lang,
            context=context,
            extra_instruction=self._config.extra_instruction,
        )
        payload: dict[str, Any] = {
            "model": self._config.model.strip(),
            "messages": messages,
            "stream": True,
            "temperature": 0.1,
            "max_tokens": 160,
        }

        client = self._get_client()
        try:
            async with client.stream(
                "POST",
                url,
                headers=self._build_headers(),
                json=payload,
            ) as resp:
                if resp.status_code >= 400:
                    raw = (await resp.aread()).decode("utf-8", errors="replace")
                    raise TranslatorError(self._format_http_error(resp.status_code, raw))

                async for line in resp.aiter_lines():
                    is_done, delta = parse_sse_content_delta(line)
                    if delta:
                        yield delta
                    if is_done:
                        break
        except TranslatorError:
            raise
        except httpx.TimeoutException as exc:
            raise TranslatorError("翻译请求超时，请检查网络或模型响应速度") from exc
        except httpx.ConnectError as exc:
            raise TranslatorError("无法连接翻译服务，请检查 Base URL、网络或本地 Ollama") from exc
        except httpx.HTTPError as exc:
            raise TranslatorError(f"翻译网络异常: {exc}") from exc

    async def test_connection(self) -> tuple[bool, str]:
        try:
            chunks: list[str] = []
            async for delta in self.stream_translate(
                text="Hello, real-time translation is ready.",
                source_lang="en",
                target_lang=self._config.target_language,
                context=[],
            ):
                chunks.append(delta)
            result = "".join(chunks).strip()
            if not result:
                return (False, "接口返回成功，但未收到译文内容，请检查模型配置")
            return (True, f"连接成功！测试译文：{result}")
        except TranslatorError as exc:
            return (False, str(exc))
        except Exception as exc:
            return (False, f"测试失败: {exc}")

    async def close(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
        self._client = None
