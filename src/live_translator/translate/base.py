"""Abstract interface for pluggable translation providers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass


class TranslatorError(RuntimeError):
    """Human-readable translation error surfaced cleanly to the UI."""


@dataclass(frozen=True)
class TranslationContextItem:
    source_text: str
    translated_text: str


class TranslatorProvider(ABC):
    """Base interface for streaming text translation backends."""

    @abstractmethod
    def stream_translate(
        self,
        text: str,
        source_lang: str,
        target_lang: str,
        context: list[TranslationContextItem],
    ) -> AsyncIterator[str]:
        """Yield incremental translated text chunks for the given source utterance."""

    @abstractmethod
    async def test_connection(self) -> tuple[bool, str]:
        """Verify credentials and model availability."""

    @abstractmethod
    async def close(self) -> None:
        """Close underlying network resources."""
