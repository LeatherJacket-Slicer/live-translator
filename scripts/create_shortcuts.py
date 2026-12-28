"""Generate Windows .ico icon and create Desktop + Start Menu shortcuts (no taskbar pin, no autostart)."""

from __future__ import annotations

import base64
import ctypes
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path

from PySide6.QtCore import QBuffer, QIODevice, Qt
from PySide6.QtGui import QColor, QFont, QGuiApplication, QLinearGradient, QPainter, QPixmap


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = PROJECT_ROOT / "assets"
ICON_PATH = ASSETS_DIR / "live_translator.ico"
GUI_EXE = PROJECT_ROOT / ".venv" / "Scripts" / "live-translator-gui.exe"


def _render_icon_png(size: int) -> bytes:
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)

    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setRenderHint(QPainter.RenderHint.TextAntialiasing)

    margin = max(1, round(size * 0.06))
    radius = max(4, round(size * 0.24))
    grad = QLinearGradient(0, 0, size, size)
    grad.setColorAt(0.0, QColor("#38BDF8"))
    grad.setColorAt(1.0, QColor("#6366F1"))
    painter.setBrush(grad)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.drawRoundedRect(margin, margin, size - 2 * margin, size - 2 * margin, radius, radius)

    painter.setPen(QColor("#FFFFFF"))
    font = QFont("Microsoft YaHei UI")
    font.setPixelSize(max(10, round(size * 0.56)))
    font.setWeight(QFont.Weight.Bold)
    painter.setFont(font)
    painter.drawText(pixmap.rect(), Qt.AlignmentFlag.AlignCenter, "译")
    painter.end()

    buf = QBuffer()
    buf.open(QIODevice.OpenModeFlag.WriteOnly)
    pixmap.save(buf, "PNG")
    return bytes(buf.data())


def generate_ico(output_path: Path) -> Path:
    """Create a crisp multi-resolution PNG-encoded Windows .ico file."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QGuiApplication.instance() or QGuiApplication([])
    _ = app

    sizes = [16, 32, 48, 64, 128, 256]
    images = [(sz, _render_icon_png(sz)) for sz in sizes]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    header = struct.pack("<HHH", 0, 1, len(images))
    entries: list[bytes] = []
    offset = 6 + 16 * len(images)

    for sz, png_data in images:
        dim = 0 if sz >= 256 else sz
        entries.append(
            struct.pack("<BBBBHHII", dim, dim, 0, 0, 1, 32, len(png_data), offset)
        )
        offset += len(png_data)

    payload = header + b"".join(entries) + b"".join(data for _, data in images)
    output_path.write_bytes(payload)
    return output_path


def _ps_escape(text: str) -> str:
    return text.replace("'", "''")


def _win32_known_folder(csidl: int) -> Path:
    buf = ctypes.create_unicode_buffer(260)
    res = ctypes.windll.shell32.SHGetFolderPathW(None, csidl, None, 0, buf)
    if res != 0 or not buf.value:
        raise OSError(f"SHGetFolderPathW failed for CSIDL={csidl:#x} (hr={res:#x})")
    return Path(buf.value)


def create_windows_shortcuts() -> tuple[list[tuple[str, Path]], list[tuple[str, str]]]:
    if sys.platform != "win32":
        raise RuntimeError("Windows shortcuts can only be created on Windows.")
    if not GUI_EXE.is_file():
        raise FileNotFoundError(
            f"找不到 GUI 启动器 {GUI_EXE}，请先运行 `uv sync` 生成入口。"
        )

    icon = generate_ico(ICON_PATH)
    project_lnk = PROJECT_ROOT / "Live Translator.lnk"

    # Create the .lnk inside the project directory first (avoids WScript.Shell COM ANSI bugs on Unicode user paths)
    ps_script = f"""
$ErrorActionPreference = 'Stop'
$shell = New-Object -ComObject WScript.Shell
$shortcut = $shell.CreateShortcut('{_ps_escape(str(project_lnk))}')
$shortcut.TargetPath = '{_ps_escape(str(GUI_EXE))}'
$shortcut.WorkingDirectory = '{_ps_escape(str(PROJECT_ROOT))}'
$shortcut.IconLocation = '{_ps_escape(str(icon))},0'
$shortcut.Description = 'Live Translator - Windows Real-Time Audio Translator'
$shortcut.Save()
"""
    encoded = base64.b64encode(ps_script.encode("utf-16le")).decode("ascii")
    proc = subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-EncodedCommand", encoded],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0 or not project_lnk.is_file():
        raise RuntimeError(f"创建快捷方式失败:\n{proc.stderr or proc.stdout}")

    created: list[tuple[str, Path]] = [("Project", project_lnk)]
    failed: list[tuple[str, str]] = []

    # CSIDL_PROGRAMS = 0x0002 (Start Menu Programs), CSIDL_DESKTOPDIRECTORY = 0x0010 (Desktop)
    for name, csidl in (("StartMenu", 0x0002), ("Desktop", 0x0010)):
        try:
            dest_dir = _win32_known_folder(csidl)
            dest_lnk = dest_dir / "Live Translator.lnk"
            shutil.copy2(project_lnk, dest_lnk)
            created.append((name, dest_lnk))
        except Exception as exc:
            failed.append((name, str(exc)))

    return created, failed


def main() -> int:
    created, failed = create_windows_shortcuts()
    print(f"Icon generated: {ICON_PATH}")
    for name, path in created:
        print(f"[OK] {name}: {path}")
    for name, reason in failed:
        print(f"[SKIPPED] {name}: {reason}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
