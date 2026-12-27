"""Win32 extended window styles (click-through, no-activate) and RegisterHotKey support."""

from __future__ import annotations

import ctypes
import logging
import sys
from ctypes import wintypes
from typing import Any

from PySide6.QtCore import QAbstractNativeEventFilter, QObject, Signal

logger = logging.getLogger(__name__)

IS_WINDOWS = sys.platform == "win32"

GWL_EXSTYLE = -20
WS_EX_TRANSPARENT = 0x00000020
WS_EX_LAYERED = 0x00080000
WS_EX_NOACTIVATE = 0x08000000

HWND_TOPMOST = -1
SWP_NOSIZE = 0x0001
SWP_NOMOVE = 0x0002
SWP_NOACTIVATE = 0x0010
SWP_FRAMECHANGED = 0x0020

WM_HOTKEY = 0x0312
MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_WIN = 0x0008
MOD_NOREPEAT = 0x4000

_SPECIAL_VKS: dict[str, int] = {
    "SPACE": 0x20,
    "TAB": 0x09,
    "RETURN": 0x0D,
    "ENTER": 0x0D,
    "ESC": 0x1B,
    "ESCAPE": 0x1B,
    "UP": 0x26,
    "DOWN": 0x28,
    "LEFT": 0x25,
    "RIGHT": 0x27,
    "HOME": 0x24,
    "END": 0x23,
    "PGUP": 0x21,
    "PGDOWN": 0x22,
    "INSERT": 0x2D,
    "DELETE": 0x2E,
    **{f"F{i}": 0x6F + i for i in range(1, 13)},
}


def parse_hotkey(spec: str) -> tuple[int, int] | None:
    """Parse a human-readable hotkey like 'Ctrl+Alt+L' into Win32 (modifiers, vk)."""
    if not spec or not spec.strip():
        return None
    parts = [p.strip().upper() for p in spec.split("+") if p.strip()]
    if not parts:
        return None

    modifiers = MOD_NOREPEAT
    key_token = ""
    for token in parts:
        if token in {"CTRL", "CONTROL"}:
            modifiers |= MOD_CONTROL
        elif token == "ALT":
            modifiers |= MOD_ALT
        elif token == "SHIFT":
            modifiers |= MOD_SHIFT
        elif token in {"WIN", "META", "SUPER"}:
            modifiers |= MOD_WIN
        else:
            key_token = token

    if not key_token:
        return None

    if len(key_token) == 1 and ("A" <= key_token <= "Z" or "0" <= key_token <= "9"):
        return (modifiers, ord(key_token))
    if key_token in _SPECIAL_VKS:
        return (modifiers, _SPECIAL_VKS[key_token])
    return None


def apply_overlay_styles(hwnd: int, click_through: bool, no_activate: bool = True) -> None:
    """Apply WS_EX_NOACTIVATE and optional WS_EX_TRANSPARENT on a Windows HWND."""
    if not IS_WINDOWS or not hwnd:
        return
    try:
        user32 = ctypes.windll.user32
        is_64 = ctypes.sizeof(ctypes.c_void_p) == 8
        get_long = user32.GetWindowLongPtrW if is_64 else user32.GetWindowLongW
        set_long = user32.SetWindowLongPtrW if is_64 else user32.SetWindowLongW
        get_long.argtypes = [wintypes.HWND, ctypes.c_int]
        get_long.restype = ctypes.c_ssize_t
        set_long.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_ssize_t]
        set_long.restype = ctypes.c_ssize_t

        ex_style = int(get_long(hwnd, GWL_EXSTYLE))
        ex_style |= WS_EX_LAYERED
        if no_activate:
            ex_style |= WS_EX_NOACTIVATE
        else:
            ex_style &= ~WS_EX_NOACTIVATE

        if click_through:
            ex_style |= WS_EX_TRANSPARENT
        else:
            ex_style &= ~WS_EX_TRANSPARENT

        set_long(hwnd, GWL_EXSTYLE, ex_style)
        user32.SetWindowPos(
            wintypes.HWND(hwnd),
            wintypes.HWND(HWND_TOPMOST),
            0,
            0,
            0,
            0,
            SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_FRAMECHANGED,
        )
    except Exception:
        logger.debug("Failed to apply Win32 overlay styles", exc_info=True)


class _HotkeyNativeFilter(QAbstractNativeEventFilter):
    def __init__(self, on_hotkey_id: Any) -> None:
        super().__init__()
        self._on_hotkey_id = on_hotkey_id

    def nativeEventFilter(self, event_type: Any, message: Any) -> tuple[bool, int]:
        if not IS_WINDOWS:
            return (False, 0)
        try:
            etype = bytes(event_type)
            if etype != b"windows_generic_MSG":
                return (False, 0)
            msg = wintypes.MSG.from_address(int(message))
            if msg.message == WM_HOTKEY:
                self._on_hotkey_id(int(msg.wParam))
                return (True, 0)
        except Exception:
            logger.debug("Error processing native hotkey event", exc_info=True)
        return (False, 0)


class GlobalHotkeyManager(QObject):
    """Registers Windows system-wide hotkeys using RegisterHotKey."""

    hotkey_triggered = Signal(str)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._id_to_action: dict[int, str] = {}
        self._next_id = 100
        self._filter = _HotkeyNativeFilter(self._handle_hotkey_id)
        self._installed = False

    def install(self, app: Any) -> None:
        if IS_WINDOWS and not self._installed and app is not None:
            app.installNativeEventFilter(self._filter)
            self._installed = True

    def register_all(self, bindings: dict[str, str]) -> dict[str, bool]:
        self.unregister_all()
        results: dict[str, bool] = {}
        if not IS_WINDOWS:
            return {action: False for action in bindings}

        user32 = ctypes.windll.user32
        for action, spec in bindings.items():
            parsed = parse_hotkey(spec)
            if parsed is None:
                results[action] = False
                continue
            modifiers, vk = parsed
            hk_id = self._next_id
            self._next_id += 1
            ok = bool(user32.RegisterHotKey(None, hk_id, modifiers, vk))
            if ok:
                self._id_to_action[hk_id] = action
            else:
                logger.warning("Failed to register global hotkey %s -> %s", action, spec)
            results[action] = ok
        return results

    def unregister_all(self) -> None:
        if not IS_WINDOWS:
            self._id_to_action.clear()
            return
        user32 = ctypes.windll.user32
        for hk_id in list(self._id_to_action):
            try:
                user32.UnregisterHotKey(None, hk_id)
            except Exception:
                pass
        self._id_to_action.clear()

    def _handle_hotkey_id(self, hk_id: int) -> None:
        action = self._id_to_action.get(hk_id)
        if action:
            self.hotkey_triggered.emit(action)
