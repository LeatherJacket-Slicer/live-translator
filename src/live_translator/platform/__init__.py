"""Windows-specific desktop overlay and global hotkey helpers."""

from live_translator.platform.win32 import (
    GlobalHotkeyManager,
    apply_overlay_styles,
    parse_hotkey,
)

__all__ = [
    "GlobalHotkeyManager",
    "apply_overlay_styles",
    "parse_hotkey",
]
