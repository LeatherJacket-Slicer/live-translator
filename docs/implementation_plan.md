# Windows 实时系统音频翻译悬浮小工具实现计划

## Goal Description

在 `d:\daily-use\projects\translation` 构建一个轻量、低延迟的 Windows 实时音频翻译桌面小工具（**Live Translator**）。它通过 Windows WASAPI Loopback 捕获设备正在播放的系统音频，在本地 CPU 上用轻量 ONNX 模型进行语音活动检测（Silero VAD）与多语种语音识别（SenseVoice-Small INT8，覆盖英/日/韩/中，零显卡显存占用），再通过可配置的 OpenAI 兼容流式接口（支持 DeepSeek、阿里云百炼 Qwen、硅基流动、OpenAI、本地 Ollama 等）附带上下文进行自然翻译，并在桌面置顶的半透明悬浮字幕窗中实时展示。

### 已对齐的核心需求与约束
- **场景与音频源**：优先做好 Windows 系统全局播放音频实时字幕（支持切换播放设备）；音频采集层通过抽象接口 `AudioSource` 预留「指定单应用音频（WASAPI Process Loopback）」与「麦克风输入」扩展点。
- **语言能力**：支持中/英/日/韩自动检测或手动指定源语言，目标语言可自由切换（默认简体中文）。
- **引擎策略**：混合可插拔架构：
  - 默认本地 ASR：`sherpa-onnx` + `SenseVoice-Small (int8 ONNX)`（CPU 推理，约 230MB，不占 RTX 3060 6GB 显存）；通过 `ASRProvider` 抽象预留 `faster-whisper (CUDA)` 与云端实时 ASR 扩展。
  - 默认翻译：纯 OpenAI 兼容协议（异步 SSE 流式输出 + 前 2~3 句上下文记忆），内置常用平台预设与连通性测试。
- **技术栈与环境**：纯 Python 3.13（`uv` 管理环境）+ `PySide6`（Qt6）单进程应用。
- **字幕刷新节奏**：说话中定期刷新增量原文（约每 0.8s），在 Silero VAD 检测到短停顿（约 0.5s）或超过单句上限时长（约 6s）后智能断句定稿，随后触发流式译文推送，兼顾跟手感、低闪烁与低 Token 成本。
- **悬浮窗与交互**：无边框半透明圆角置顶字幕条（默认双语、可切换仅译文、可拖拽移动与边缘缩放）+ 鼠标移入显示悬停工具栏 + Windows 级鼠标穿透与防抢焦点（`WS_EX_TRANSPARENT` + `WS_EX_NOACTIVATE`）+ 全局快捷键 + 系统托盘 + 独立设置窗口与历史记录/导出窗口。

## Default Hotkeys
- `Ctrl + Alt + P`：开始 / 暂停实时识别
- `Ctrl + Alt + L`：锁定 / 解锁鼠标穿透（游戏/全屏场景防误触）
- `Ctrl + Alt + H`：显示 / 隐藏悬浮字幕窗

## Architecture Overview

1. **配置与模型管理 (`config/`, `models/`)**：强类型配置、原子持久化、OpenAI 兼容服务商预设、多镜像模型下载器（`hf-mirror.com` / HuggingFace / GitHub Releases）。
2. **音频采集与重采样 (`audio/`)**：`AudioSource` 抽象、`PyAudioWPatch` WASAPI Loopback 回调采集、纯 `numpy` 抗混叠 16kHz 单声道重采样、100ms 静音补帧器。
3. **本地 VAD 与 ASR (`asr/`)**：`ASRProvider` 抽象、`sherpa-onnx` Silero VAD + 活跃语音缓冲、SenseVoice-Small INT8（自动 ITN 标点 + 标签清理）。
4. **上下文流式翻译 (`translate/`)**：`TranslatorProvider` 抽象、`httpx.AsyncClient` SSE 流式客户端、最近 3 组上下文滑动窗口、实时字幕专用 System Prompt。
5. **实时流水线与历史 (`pipeline/`)**：VAD+ASR 线程与 AsyncIO 翻译线程解耦、单调 `utterance_id` 并发有序渲染、TXT/Markdown/SRT 导出。
6. **Windows 集成与 UI (`platform/`, `ui/`)**：Win32 `WS_EX_NOACTIVATE` + `WS_EX_TRANSPARENT` + `RegisterHotKey`、PySide6 悬浮字幕窗、设置窗、历史窗、模型下载窗与系统托盘。

## Verification Plan
- `uv run pytest -v`：自动化测试覆盖重采样、配置、SSE 流式翻译、全流水线状态机与历史导出。
- 实机冒烟测试：`PyAudioWPatch` Loopback 设备探测、本地模型加载验证与 UI 启动检查。
