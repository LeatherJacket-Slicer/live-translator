# Live Translator

Windows 实时系统音频识别与翻译悬浮小工具。

## 特性
- **系统音频直采**：基于 Windows WASAPI Loopback（`PyAudioWPatch`），无需虚拟声卡即可识别设备播放的音频，内置无声补帧逻辑解决停播卡句问题。
- **本地轻量 ASR**：默认使用 `sherpa-onnx` + `SenseVoice-Small INT8` + `Silero VAD` 在 CPU 上极速推理（覆盖中/英/日/韩，零显卡显存占用，游戏场景无压力）。
- **OpenAI 兼容流式翻译**：内置 DeepSeek、阿里云百炼 Qwen、硅基流动、OpenAI、本地 Ollama 预设，支持自定义接口与前 2~3 句上下文连贯翻译。
- **极简悬浮字幕窗**：无边框半透明置顶圆角窗，支持双语/纯译文切换、拖拽缩放、Windows 级鼠标穿透与防抢焦点（`WS_EX_NOACTIVATE` + `WS_EX_TRANSPARENT`）、全局快捷键与历史导出（TXT / Markdown / SRT）。

## 快速启动
```powershell
uv sync
uv run live-translator
```

### 桌面与开始菜单快捷方式（无黑框启动）
```powershell
uv run python scripts/create_shortcuts.py
```
运行后会在桌面和开始菜单创建 `Live Translator` 快捷方式（基于 `live-translator-gui.exe`，双击无命令行窗口直接启动）。

## 默认全局快捷键
- `Ctrl + Alt + P`：开始 / 暂停识别
- `Ctrl + Alt + L`：锁定 / 解锁鼠标穿透
- `Ctrl + Alt + H`：显示 / 隐藏悬浮窗

## 开发测试
```powershell
uv run pytest -v
```
