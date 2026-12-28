"""Generate standard Windows 32-bit DIB/PNG .ico icon and signed pythonw shortcut (no taskbar pin, no autostart)."""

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
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontDatabase,
    QGuiApplication,
    QImage,
    QLinearGradient,
    QPainter,
    QPen,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = PROJECT_ROOT / "assets"
ICON_PATH = ASSETS_DIR / "app_icon.ico"
PYTHONW_EXE = PROJECT_ROOT / ".venv" / "Scripts" / "pythonw.exe"

_FONT_FAMILY: str | None = None


def _resolve_cjk_font_family() -> str:
    global _FONT_FAMILY
    if _FONT_FAMILY is not None:
        return _FONT_FAMILY

    font_candidates = [
        Path(r"C:\Windows\Fonts\msyhbd.ttc"),
        Path(r"C:\Windows\Fonts\msyh.ttc"),
        Path(r"C:\Windows\Fonts\simhei.ttf"),
    ]
    for fp in font_candidates:
        if fp.is_file():
            font_id = QFontDatabase.addApplicationFont(str(fp))
            if font_id >= 0:
                families = QFontDatabase.applicationFontFamilies(font_id)
                if families:
                    _FONT_FAMILY = families[0]
                    return _FONT_FAMILY
    _FONT_FAMILY = "Microsoft YaHei UI"
    return _FONT_FAMILY


def _render_icon_image(size: int) -> QImage:
    """Render a crisp gradient rounded-square icon with loaded Windows CJK font."""
    image = QImage(size, size, QImage.Format.Format_ARGB32)
    image.fill(Qt.GlobalColor.transparent)

    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setRenderHint(QPainter.RenderHint.TextAntialiasing)

    margin = max(1, round(size * 0.05))
    radius = max(3, round(size * 0.24))
    grad = QLinearGradient(0, 0, size, size)
    grad.setColorAt(0.0, QColor("#38BDF8"))
    grad.setColorAt(1.0, QColor("#6366F1"))
    painter.setBrush(grad)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.drawRoundedRect(margin, margin, size - 2 * margin, size - 2 * margin, radius, radius)

    # Subtle inner top highlight ring
    if size >= 32:
        pen = QPen(QColor(255, 255, 255, 55), max(1.0, size * 0.02))
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        inset = margin + max(1, round(size * 0.02))
        painter.drawRoundedRect(
            inset, inset, size - 2 * inset, size - 2 * inset, max(2, radius - 1), max(2, radius - 1)
        )

    painter.setPen(QColor("#FFFFFF"))
    family = _resolve_cjk_font_family()
    font = QFont(family)
    font.setPixelSize(max(9, round(size * 0.56)))
    font.setWeight(QFont.Weight.Bold)
    painter.setFont(font)
    painter.drawText(image.rect(), Qt.AlignmentFlag.AlignCenter, "译")
    painter.end()
    return image


def _encode_dib_frame(image: QImage) -> bytes:
    """Encode a QImage (ARGB32) as a standard Windows 32-bit BGRA bottom-up DIB + 1-bit AND mask."""
    argb = image.convertToFormat(QImage.Format.Format_ARGB32)
    w = argb.width()
    h = argb.height()
    bpl = argb.bytesPerLine()
    raw = bytes(argb.constBits())

    xor_rows = bytearray()
    row_bytes = w * 4
    for y in range(h - 1, -1, -1):
        start = y * bpl
        xor_rows.extend(raw[start : start + row_bytes])

    and_row_bytes = ((w + 31) // 32) * 4
    and_mask = bytes(and_row_bytes * h)

    bmp_header = struct.pack(
        "<IiiHHIIiiII",
        40,  # biSize
        w,  # biWidth
        h * 2,  # biHeight (XOR + AND)
        1,  # biPlanes
        32,  # biBitCount
        0,  # biCompression = BI_RGB
        len(xor_rows) + len(and_mask),  # biSizeImage
        0,
        0,
        0,
        0,
    )
    return bmp_header + bytes(xor_rows) + and_mask


def _encode_png_frame(image: QImage) -> bytes:
    buf = QBuffer()
    buf.open(QIODevice.OpenModeFlag.WriteOnly)
    image.save(buf, "PNG")
    return bytes(buf.data())


def generate_ico(output_path: Path) -> Path:
    """Create a multi-resolution Windows .ico (32-bit DIB for <=128px, PNG for 256px)."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QGuiApplication.instance() or QGuiApplication([])
    _ = app

    frames: list[tuple[int, bytes]] = []
    for sz in (16, 32, 48, 64, 128):
        frames.append((sz, _encode_dib_frame(_render_icon_image(sz))))
    frames.append((256, _encode_png_frame(_render_icon_image(256))))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    header = struct.pack("<HHH", 0, 1, len(frames))
    entries: list[bytes] = []
    offset = 6 + 16 * len(frames)

    for sz, frame_data in frames:
        dim = 0 if sz >= 256 else sz
        entries.append(
            struct.pack("<BBBBHHII", dim, dim, 0, 0, 1, 32, len(frame_data), offset)
        )
        offset += len(frame_data)

    payload = header + b"".join(entries) + b"".join(data for _, data in frames)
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


def _refresh_explorer_icons(paths: list[Path] | None = None) -> None:
    try:
        for p in paths or []:
            ctypes.windll.shell32.SHChangeNotify(0x00002000, 0x0005, str(p), None)
        ctypes.windll.shell32.SHChangeNotify(0x08000000, 0x0000, None, None)
        subprocess.run(
            ["ie4uinit.exe", "-show"],
            capture_output=True,
            timeout=5,
        )
    except Exception:
        pass


def create_windows_shortcuts() -> tuple[list[tuple[str, Path]], list[tuple[str, str]]]:
    if sys.platform != "win32":
        raise RuntimeError("Windows shortcuts can only be created on Windows.")
    if not PYTHONW_EXE.is_file():
        raise FileNotFoundError(
            f"找不到已签名的 pythonw.exe：{PYTHONW_EXE}，请先运行 `uv sync`。"
        )

    icon = generate_ico(ICON_PATH)
    project_lnk = PROJECT_ROOT / "Live Translator.lnk"

    # Target the officially PSF-signed pythonw.exe directly to avoid Windows unsigned-exe warnings
    ps_script = f"""
$ErrorActionPreference = 'Stop'
$shell = New-Object -ComObject WScript.Shell
$shortcut = $shell.CreateShortcut('{_ps_escape(str(project_lnk))}')
$shortcut.TargetPath = '{_ps_escape(str(PYTHONW_EXE))}'
$shortcut.Arguments = '-m live_translator.main'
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

    for name, csidl in (("StartMenu", 0x0002), ("Desktop", 0x0010)):
        try:
            dest_dir = _win32_known_folder(csidl)
            dest_lnk = dest_dir / "Live Translator.lnk"
            shutil.copy2(project_lnk, dest_lnk)
            created.append((name, dest_lnk))
        except Exception as exc:
            failed.append((name, str(exc)))

    _refresh_explorer_icons([p for _, p in created])
    return created, failed


def main() -> int:
    created, failed = create_windows_shortcuts()
    print(f"Icon generated: {ICON_PATH} ({ICON_PATH.stat().st_size} bytes)")
    for name, path in created:
        print(f"[OK] {name}: {path}")
    for name, reason in failed:
        print(f"[SKIPPED] {name}: {reason}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
