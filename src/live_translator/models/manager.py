"""Model downloader and integrity checker for SenseVoice-Small INT8 + Silero VAD."""

from __future__ import annotations

import os
import shutil
import tarfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import httpx

SENSEVOICE_REPO = "csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2025-09-09"
SENSEVOICE_GITHUB_ARCHIVE = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
    "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2025-09-09.tar.bz2"
)
VAD_REPO = "csukuangfj/vad"
VAD_GITHUB_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx"
)

WHISPER_REPOS: dict[str, tuple[str, list[tuple[str, int]]]] = {
    "large-v3-turbo": (
        "dropbox-dash/faster-whisper-large-v3-turbo",
        [
            ("config.json", 50),
            ("preprocessor_config.json", 50),
            ("tokenizer.json", 10_000),
            ("vocabulary.json", 10_000),
            ("model.bin", 100 * 1024 * 1024),
        ],
    ),
    "medium": (
        "Systran/faster-whisper-medium",
        [
            ("config.json", 50),
            ("tokenizer.json", 10_000),
            ("vocabulary.txt", 10_000),
            ("model.bin", 100 * 1024 * 1024),
        ],
    ),
    "small": (
        "Systran/faster-whisper-small",
        [
            ("config.json", 50),
            ("tokenizer.json", 10_000),
            ("vocabulary.txt", 10_000),
            ("model.bin", 50 * 1024 * 1024),
        ],
    ),
}

DOWNLOAD_MIRRORS: list[tuple[str, str]] = [
    ("hf_mirror", "国内镜像 (hf-mirror.com，推荐)"),
    ("huggingface", "HuggingFace 官方源"),
    ("github", "GitHub Releases 官方源"),
]

MIN_SENSEVOICE_MODEL_BYTES = 10 * 1024 * 1024  # ~228MB real file; guard against HTML error pages
MIN_TOKENS_BYTES = 1024
MIN_VAD_BYTES = 100 * 1024  # ~1.8MB real file


@dataclass(frozen=True)
class ModelPaths:
    root_dir: Path
    sensevoice_model: Path
    sensevoice_tokens: Path
    silero_vad: Path


@dataclass(frozen=True)
class DownloadProgress:
    stage: str
    file_name: str
    downloaded_bytes: int
    total_bytes: int
    speed_bps: float
    file_index: int
    file_count: int

    @property
    def fraction(self) -> float:
        if self.total_bytes <= 0:
            return 0.0
        return min(1.0, self.downloaded_bytes / self.total_bytes)


class DownloadCancelledError(RuntimeError):
    """Raised when the user cancels model download."""


class ModelManager:
    """Checks, downloads, and resolves paths for local ONNX models."""

    def __init__(self, root_dir: Path) -> None:
        self._root_dir = Path(root_dir)

    @property
    def paths(self) -> ModelPaths:
        sv_dir = self._root_dir / "sensevoice-small-int8"
        return ModelPaths(
            root_dir=self._root_dir,
            sensevoice_model=sv_dir / "model.int8.onnx",
            sensevoice_tokens=sv_dir / "tokens.txt",
            silero_vad=self._root_dir / "silero_vad.onnx",
        )

    def is_ready(self) -> bool:
        return len(self.missing_files()) == 0

    def missing_files(self) -> list[str]:
        p = self.paths
        missing: list[str] = []
        if not self._valid_file(p.sensevoice_model, MIN_SENSEVOICE_MODEL_BYTES):
            missing.append("SenseVoice-Small 模型 (model.int8.onnx)")
        if not self._valid_file(p.sensevoice_tokens, MIN_TOKENS_BYTES):
            missing.append("SenseVoice 词表 (tokens.txt)")
        if not self._valid_file(p.silero_vad, MIN_VAD_BYTES):
            missing.append("Silero VAD 模型 (silero_vad.onnx)")
        return missing

    def whisper_dir(self, model_size: str) -> Path:
        return self._root_dir / "faster-whisper" / (model_size.strip() or "large-v3-turbo")

    def missing_whisper_files(self, model_size: str) -> list[str]:
        p = self.paths
        missing: list[str] = []
        if not self._valid_file(p.silero_vad, MIN_VAD_BYTES):
            missing.append("Silero VAD 模型 (silero_vad.onnx)")
        spec = WHISPER_REPOS.get(model_size)
        if spec is None:
            missing.append(f"未知 Whisper 模型 ({model_size})")
            return missing
        wdir = self.whisper_dir(model_size)
        _, file_specs = spec
        for fname, min_bytes in file_specs:
            if not self._valid_file(wdir / fname, min_bytes):
                missing.append(f"Faster-Whisper {model_size} ({fname})")
        return missing

    def is_whisper_ready(self, model_size: str) -> bool:
        return len(self.missing_whisper_files(model_size)) == 0

    def download_whisper(
        self,
        model_size: str,
        mirror: str = "hf_mirror",
        progress_cb: Callable[[DownloadProgress], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> Path:
        spec = WHISPER_REPOS.get(model_size)
        if spec is None:
            raise ValueError(f"不支持的 Faster-Whisper 模型规格: {model_size}")
        repo_id, file_specs = spec

        p = self.paths
        wdir = self.whisper_dir(model_size)
        p.root_dir.mkdir(parents=True, exist_ok=True)
        wdir.mkdir(parents=True, exist_ok=True)

        host = "https://huggingface.co" if mirror == "huggingface" else "https://hf-mirror.com"
        tasks: list[tuple[str, str, Path, int]] = []
        if not self._valid_file(p.silero_vad, MIN_VAD_BYTES):
            vad_url = (
                VAD_GITHUB_URL
                if mirror == "github"
                else f"{host}/{VAD_REPO}/resolve/main/silero_vad.onnx"
            )
            tasks.append(("silero_vad.onnx", vad_url, p.silero_vad, MIN_VAD_BYTES))

        for fname, min_bytes in file_specs:
            dest = wdir / fname
            if not self._valid_file(dest, min_bytes):
                url = f"{host}/{repo_id}/resolve/main/{fname}"
                tasks.append((f"{model_size}/{fname}", url, dest, min_bytes))

        total_files = len(tasks)
        for idx, (label, url, dest, _min_size) in enumerate(tasks, start=1):
            self._download_file(
                url=url,
                dest=dest,
                label=label,
                file_index=idx,
                file_count=total_files,
                progress_cb=progress_cb,
                cancel_event=cancel_event,
            )

        if not self.is_whisper_ready(model_size):
            raise RuntimeError(
                f"Whisper 模型校验未通过，缺失: {', '.join(self.missing_whisper_files(model_size))}"
            )
        return wdir

    @staticmethod
    def _valid_file(path: Path, min_bytes: int) -> bool:
        try:
            return path.is_file() and path.stat().st_size >= min_bytes
        except OSError:
            return False

    def download_all(
        self,
        mirror: str = "hf_mirror",
        progress_cb: Callable[[DownloadProgress], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> ModelPaths:
        p = self.paths
        p.root_dir.mkdir(parents=True, exist_ok=True)
        p.sensevoice_model.parent.mkdir(parents=True, exist_ok=True)

        if mirror == "github":
            self._download_from_github(progress_cb, cancel_event)
        else:
            host = "https://hf-mirror.com" if mirror == "hf_mirror" else "https://huggingface.co"
            tasks = [
                (
                    "silero_vad.onnx",
                    f"{host}/{VAD_REPO}/resolve/main/silero_vad.onnx",
                    p.silero_vad,
                    MIN_VAD_BYTES,
                ),
                (
                    "tokens.txt",
                    f"{host}/{SENSEVOICE_REPO}/resolve/main/tokens.txt",
                    p.sensevoice_tokens,
                    MIN_TOKENS_BYTES,
                ),
                (
                    "model.int8.onnx",
                    f"{host}/{SENSEVOICE_REPO}/resolve/main/model.int8.onnx",
                    p.sensevoice_model,
                    MIN_SENSEVOICE_MODEL_BYTES,
                ),
            ]
            total_files = len(tasks)
            for idx, (label, url, dest, min_size) in enumerate(tasks, start=1):
                if self._valid_file(dest, min_size):
                    continue
                self._download_file(
                    url=url,
                    dest=dest,
                    label=label,
                    file_index=idx,
                    file_count=total_files,
                    progress_cb=progress_cb,
                    cancel_event=cancel_event,
                )

        if not self.is_ready():
            raise RuntimeError(f"模型文件校验未通过，缺失: {', '.join(self.missing_files())}")
        return p

    def _download_from_github(
        self,
        progress_cb: Callable[[DownloadProgress], None] | None,
        cancel_event: threading.Event | None,
    ) -> None:
        p = self.paths
        if not self._valid_file(p.silero_vad, MIN_VAD_BYTES):
            self._download_file(
                url=VAD_GITHUB_URL,
                dest=p.silero_vad,
                label="silero_vad.onnx",
                file_index=1,
                file_count=2,
                progress_cb=progress_cb,
                cancel_event=cancel_event,
            )

        if not (
            self._valid_file(p.sensevoice_model, MIN_SENSEVOICE_MODEL_BYTES)
            and self._valid_file(p.sensevoice_tokens, MIN_TOKENS_BYTES)
        ):
            archive_path = p.root_dir / "sensevoice-small-int8.tar.bz2"
            try:
                self._download_file(
                    url=SENSEVOICE_GITHUB_ARCHIVE,
                    dest=archive_path,
                    label="sensevoice-small-int8.tar.bz2",
                    file_index=2,
                    file_count=2,
                    progress_cb=progress_cb,
                    cancel_event=cancel_event,
                )
                if progress_cb:
                    progress_cb(
                        DownloadProgress(
                            stage="extracting",
                            file_name="正在解压 SenseVoice-Small 模型...",
                            downloaded_bytes=1,
                            total_bytes=1,
                            speed_bps=0.0,
                            file_index=2,
                            file_count=2,
                        )
                    )
                self._extract_sensevoice_archive(archive_path, p.sensevoice_model.parent)
            finally:
                if archive_path.exists():
                    archive_path.unlink(missing_ok=True)

    @staticmethod
    def _extract_sensevoice_archive(archive_path: Path, target_dir: Path) -> None:
        target_dir.mkdir(parents=True, exist_ok=True)
        wanted = {"model.int8.onnx", "tokens.txt"}
        with tarfile.open(archive_path, mode="r:bz2") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                base = Path(member.name).name
                if base not in wanted:
                    continue
                src = tf.extractfile(member)
                if src is None:
                    continue
                out_path = target_dir / base
                tmp_path = out_path.with_suffix(out_path.suffix + ".part")
                with src, tmp_path.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                os.replace(tmp_path, out_path)

    @staticmethod
    def _download_file(
        url: str,
        dest: Path,
        label: str,
        file_index: int,
        file_count: int,
        progress_cb: Callable[[DownloadProgress], None] | None,
        cancel_event: threading.Event | None,
    ) -> None:
        part_path = dest.with_suffix(dest.suffix + ".part")
        timeout = httpx.Timeout(connect=20.0, read=60.0, write=30.0, pool=20.0)
        max_attempts = 4
        last_exc: Exception | None = None

        for attempt in range(1, max_attempts + 1):
            if cancel_event is not None and cancel_event.is_set():
                raise DownloadCancelledError("已取消模型下载")
            try:
                with httpx.Client(follow_redirects=True, timeout=timeout) as client:
                    with client.stream("GET", url) as resp:
                        if resp.status_code in {429, 502, 503, 504} and attempt < max_attempts:
                            time.sleep(1.5 * attempt)
                            continue
                        resp.raise_for_status()
                        total = int(resp.headers.get("content-length") or 0)
                        downloaded = 0
                        start_ts = time.monotonic()
                        last_report = 0.0
                        with part_path.open("wb") as fh:
                            for chunk in resp.iter_bytes(chunk_size=128 * 1024):
                                if cancel_event is not None and cancel_event.is_set():
                                    raise DownloadCancelledError("已取消模型下载")
                                if not chunk:
                                    continue
                                fh.write(chunk)
                                downloaded += len(chunk)
                                now = time.monotonic()
                                if progress_cb and (
                                    now - last_report >= 0.1 or downloaded == total
                                ):
                                    elapsed = max(now - start_ts, 1e-3)
                                    progress_cb(
                                        DownloadProgress(
                                            stage="downloading",
                                            file_name=label,
                                            downloaded_bytes=downloaded,
                                            total_bytes=total,
                                            speed_bps=downloaded / elapsed,
                                            file_index=file_index,
                                            file_count=file_count,
                                        )
                                    )
                                    last_report = now
                os.replace(part_path, dest)
                return
            except DownloadCancelledError:
                part_path.unlink(missing_ok=True)
                raise
            except (httpx.HTTPError, OSError) as exc:
                part_path.unlink(missing_ok=True)
                last_exc = exc
                if attempt < max_attempts:
                    time.sleep(1.5 * attempt)
                    continue
                raise

        if last_exc is not None:
            raise last_exc
