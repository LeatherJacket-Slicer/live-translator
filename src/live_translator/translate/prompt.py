"""Prompt construction and language matching helpers for real-time subtitle translation."""

from __future__ import annotations

from live_translator.config.schema import TARGET_LANG_LABELS
from live_translator.translate.base import TranslationContextItem

_TARGET_NAME_EN: dict[str, str] = {
    "zh-CN": "Simplified Chinese",
    "zh-TW": "Traditional Chinese",
    "en": "English",
    "ja": "Japanese",
    "ko": "Korean",
}


def should_skip_translation(detected_lang: str, target_lang: str) -> bool:
    """Return True when detected ASR language already matches the chosen target language."""
    src = detected_lang.strip().lower()
    tgt = target_lang.strip().lower()
    if not src or src == "auto":
        return False
    if src == "zh" and tgt in {"zh", "zh-cn", "zh-tw"}:
        return True
    if src == "en" and tgt.startswith("en"):
        return True
    if src == "ja" and tgt.startswith("ja"):
        return True
    if src == "ko" and tgt.startswith("ko"):
        return True
    return False


def build_translation_messages(
    text: str,
    source_lang: str,
    target_lang: str,
    context: list[TranslationContextItem],
    extra_instruction: str = "",
) -> list[dict[str, str]]:
    """Build concise, high-precision OpenAI chat messages for live subtitle translation."""
    tgt_en = _TARGET_NAME_EN.get(target_lang, TARGET_LANG_LABELS.get(target_lang, target_lang))
    system_parts = [
        f"You are a professional real-time subtitle translator translating spoken audio into {tgt_en}.",
        "Rules:",
        "1. Output ONLY the translated subtitle text. No explanations, no prefixes, no quotes, no markdown.",
        "2. Keep the translation concise, natural, and faithful to spoken tone and context.",
        "3. Fix obvious speech-recognition homophone typos using context when clear.",
        "4. Preserve proper nouns, code terms, and brand names naturally.",
    ]
    if extra_instruction.strip():
        system_parts.append(f"5. Additional user preference: {extra_instruction.strip()}")

    user_lines: list[str] = []
    if context:
        user_lines.append("Recent context (for coherence only, DO NOT re-translate):")
        for item in context:
            user_lines.append(f"- Source: {item.source_text}")
            if item.translated_text:
                user_lines.append(f"  Translation: {item.translated_text}")
        user_lines.append("")

    lang_hint = f" (detected source language: {source_lang})" if source_lang and source_lang != "auto" else ""
    user_lines.append(f"Translate ONLY this spoken line into {tgt_en}{lang_hint}:")
    user_lines.append(text.strip())

    return [
        {"role": "system", "content": "\n".join(system_parts)},
        {"role": "user", "content": "\n".join(user_lines)},
    ]
