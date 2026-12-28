# AGENTS.md

Operational guide for agents working on **Live Translator** (Windows real-time system-audio speech recognition & streaming LLM translation overlay in Python + PySide6).

## Commands & Verification

Run from repo root (`pyproject.toml` pins `[tool.uv] required-environments` to `win32`/`AMD64` so `uv sync` skips Linux-only NVIDIA wheels):

- Sync dependencies: `uv sync`
- Run full test suite (headless-safe): `uv run pytest -v`
- Launch app (console logs): `uv run live-translator` or `uv run python -m live_translator.main`
- Regenerate icon + shortcuts: `uv run python scripts/create_shortcuts.py`
- Inspect live latency breakdown: read `[perf]` lines (`seg`, `asr`, `ttft`, `translate`, `e2e`) in `data/live_translator.log`

Completion bar before finishing any code change: `uv run pytest -v` passes with zero warnings, and `git status` confirms no files under `data/`, `models/`, `.venv/`, or `*.lnk` are staged.

## Architecture & Context Pointers

Single-process desktop app with a strict three-thread boundary:
1. **Qt UI thread** (`src/live_translator/main.py`, `ui/`) — receives background updates exclusively through `QtPipelineBridge` signals.
2. **Audio/VAD/ASR thread** (`pipeline/worker.py`) — synchronous WASAPI callback feeds `_audio_queue`; `_vad_asr_loop` runs Silero VAD and local ASR.
3. **AsyncIO translation thread** (`pipeline/worker.py`) — dedicated event loop streams OpenAI-compatible SSE responses (`asyncio.Semaphore(2)`) so network latency never stalls ASR.

Consult these files by branch of work:
- **App lifecycle, IPC, startup/shutdown, signal wiring**: `src/live_translator/main.py`
- **Config schema, presets, language lists, path resolution**: `src/live_translator/config/schema.py` and `store.py`
- **Real-time pipeline scheduling & latency**: `src/live_translator/pipeline/worker.py`
- **Audio capture / adding microphone or per-app capture**: implement `AudioSource` (`src/live_translator/audio/base.py`); reference `wasapi_loopback.py` and `resampler.py`
- **VAD segmentation**: `src/live_translator/asr/vad.py`
- **Local ASR / adding a new engine**: implement `ASRProvider` (`src/live_translator/asr/base.py`); reference `sensevoice.py` (CPU INT8) and `faster_whisper_asr.py` (CUDA `int8_float16` + CPU fallback)
- **Model downloads & integrity checks**: `src/live_translator/models/manager.py` and `ui/model_dialog.py`
- **Translation SSE client & prompts**: implement `TranslatorProvider` (`src/live_translator/translate/base.py`); reference `openai_compat.py` and `prompt.py`
- **Win32 overlay flags & global hotkeys**: `src/live_translator/platform/win32.py`
- **Overlay UI, settings, history, tray**: `src/live_translator/ui/{overlay,settings_dialog,history_dialog,tray}.py`
- **Design rationale & roadmap**: `docs/implementation_plan.md`

## Hard Invariants & Windows Gotchas

### Storage & Permissions
- Keep all writable runtime state inside the repo (`data/config.json`, `data/live_translator.log`, `models/`) via `default_data_dir()` and `AppConfig.resolved_model_dir()`. Windows folder restrictions can deny writes to `%APPDATA%` or `%USERPROFILE%\.cache` (`PermissionError` / `os error 5`).
- Keep `HF_HUB_DISABLE_XET=1` and point `HF_HOME` / `HF_HUB_CACHE` / `HF_XET_CACHE` inside `models/hf_cache` (`faster_whisper_asr.py`). Download Faster-Whisper weights through `ModelManager.download_whisper()` (pure `httpx` with retry on `429/502/503/504`) and load with `local_files_only=True`.
- Call `register_nvidia_dll_dirs()` before importing or instantiating `ctranslate2`/`faster_whisper` so pip-installed `nvidia-cublas-cu12` and `nvidia-cudnn-cu12` DLLs resolve on Windows.

### Real-Time Latency Pipeline
- Batch-drain every available chunk from `_audio_queue` per `_vad_asr_loop` iteration before invoking ASR. Reading one 50 ms chunk per loop starves the queue during synchronous inference and compounds multi-second lag.
- Preserve synthetic 100 ms silence injection on `queue.Empty` while speech is active: Windows WASAPI Loopback stops firing callbacks when playback pauses, so VAD needs synthetic silence to finalize utterances.
- Skip interim ASR when `overlay.bilingual` is `False` (target-only mode) so GPU/CPU remains free for finalized translation.
- Preserve `SileroVAD`'s hard `max_speech_duration` lowest-energy valley cut (`_force_cut_active`) so continuous speech without pauses still emits segments promptly.
- Load heavy models off the UI thread via `_PipelineStartWorker` (`QThread`) so clicking Start never freezes Qt.

### Clean Exit & Single Instance
- Keep overlay `—` bound to `hide_overlay` (minimize to tray) and `✕` bound to `AppController.shutdown()` (full exit).
- Keep `TranslationPipeline.stop()` fast: skip extra `vad.flush()`/ASR work during teardown and call `asr.unload()`.
- Keep the 2-second daemon `os._exit(0)` watchdog in `AppController.shutdown()` so hanging CUDA/PortAudio C++ destructors never leave zombie `pythonw.exe` processes.
- Single-instance enforcement uses `QLocalServer("LiveTranslatorSingleInstanceSocket_v1")` accepting `SHOW` (raise window) and `QUIT` (trigger `shutdown()`, used by automated lifecycle tests).

### Overlay, Hotkeys & Shortcuts
- Reset `overlay.click_through = False` on startup and before saving config so the user can never boot locked in click-through mode.
- Apply `WS_EX_LAYERED | WS_EX_NOACTIVATE` (plus `WS_EX_TRANSPARENT` when locked) via `apply_overlay_styles()` so the overlay stays topmost without stealing focus from games or video players.
- Target PSF-signed `.venv\Scripts\pythonw.exe` with `-m live_translator.main` in `scripts/create_shortcuts.py` (avoids Windows security warnings triggered by unsigned `live-translator-gui.exe`). Keep shortcuts free of taskbar pinning and auto-start entries.
- Generate `assets/app_icon.ico` with 32-bit BGRA bottom-up DIB frames (16–128 px) + 256 px PNG using a loaded Windows CJK font (`msyhbd.ttc` / `msyh.ttc` / `simhei.ttf`) so the `译` glyph renders crisply in Explorer.

## Privacy & Git Hygiene

Keep secrets, user runtime data, models, and environment artifacts out of version control (enforced by `.gitignore`):
- Never commit `data/`, `config.json`, `.env*`, `*.log`, `models/`, `*.onnx`, `*.bin`, `.venv/`, or `*.lnk`.
- `pyproject.toml` and `uv.lock` declare dependencies and stay tracked; installed packages live in gitignored `.venv/`.
