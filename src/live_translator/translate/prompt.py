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
    """Build compact, low-latency OpenAI chat messages for live subtitle translation."""
    tgt_en = _TARGET_NAME_EN.get(target_lang, TARGET_LANG_LABELS.get(target_lang, target_lang))
    system_text = (
        f"Real-time subtitle translator to {tgt_en}. "
        "Output ONLY the concise, natural spoken translation. No notes, quotes, or explanations. "
        "Fix obvious ASR typos from context."
    )
    if extra_instruction.strip():
        system_text += f" Preference: {extra_instruction.strip()}"

    user_lines: list[str] = []
    if context:
        user_lines.append("Context (reference only, do not re-translate):")
        for item in context:
            if item.translated_text:
                user_lines.append(f"{item.source_text} => {item.translated_text}")
            else:
                user_lines.append(item.source_text)
        user_lines.append("")

    lang_hint = f" [{source_lang}]" if source_lang and source_lang != "auto" else ""
    user_lines.append(f"Translate{lang_hint}: {text.strip()}")

    return [
        {"role": "system", "content": system_text},
        {"role": "user", "content": "\n".join(user_lines)},
    ]
