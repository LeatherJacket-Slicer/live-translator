# Live Translator

Windows 实时系统音频识别与翻译悬浮小工具。

> 给 AI 编码代理的架构说明与开发约定请见 [AGENTS.md](AGENTS.md)。

## 特性
- **系统音频直采**：基于 Windows WASAPI Loopback（`PyAudioWPatch`），无需虚拟声卡即可识别设备播放的音频，内置无声补帧逻辑解决停播卡句问题。
- **双本地 ASR 引擎**：
  - **SenseVoice-Small INT8**（`sherpa-onnx`，CPU 推理，约 230MB，0 显存占用，适合游戏/轻量场景）。
  - **Faster-Whisper**（`large-v3-turbo` / `medium` / `small`，支持 NVIDIA GPU CUDA `int8_float16` 加速与 CPU 回退，多语种高精度）。
  - 配合 **Silero VAD** 智能断句与连续讲话强制能量谷底切分，兼顾低延迟与完整性。
- **OpenAI 兼容流式翻译**：基于 `httpx` SSE 流式输出，内置 DeepSeek、阿里云百炼 Qwen、硅基流动、OpenAI、本地 Ollama 预设，支持自定义接口与最近 N 句上下文连贯翻译。
- **极简悬浮字幕窗**：无边框半透明置顶圆角窗，支持双语/纯译文切换、拖拽缩放、Windows 级鼠标穿透与防抢焦点（`WS_EX_NOACTIVATE` + `WS_EX_TRANSPARENT`）、全局快捷键、系统托盘（`—` 最小化到托盘，`✕` 彻底退出）与历史记录导出（TXT / Markdown / SRT）。
- **便携目录存储**：运行配置、日志与本地模型默认保存在项目目录下的 `data/` 与 `models/`（均已加入 `.gitignore`），避免 Windows 用户目录权限拦截。

## 快速启动
```powershell
uv sync
uv run live-translator
```

首次启动后会提示下载所选本地语音模型（支持国内 `hf-mirror.com`、HuggingFace 与 GitHub Releases 源），并在「设置 → 翻译服务」中配置 API Key 或本地 Ollama。

### 桌面与开始菜单快捷方式（无黑框启动）
```powershell
uv run python scripts/create_shortcuts.py
```
运行后会生成自定义图标 `assets/app_icon.ico`，并在项目目录、开始菜单与桌面创建 `Live Translator.lnk` 快捷方式（直接调用官方签名的 `.venv\Scripts\pythonw.exe -m live_translator.main`，双击无命令行黑框，不固定任务栏、不设置开机自启）。

## 默认全局快捷键
- `Ctrl + Alt + P`：开始 / 暂停识别
- `Ctrl + Alt + L`：锁定 / 解锁鼠标穿透
- `Ctrl + Alt + H`：显示 / 隐藏悬浮窗

## 开发测试
```powershell
uv run pytest -v
```
