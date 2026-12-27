# SR GUI

<p align="center">
  <strong>简体中文</strong> |
  <a href="README.en.md">English</a> |
  <a href="README.ja.md">日本語</a> |
  <a href="README.ko.md">한국어</a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-BSD%203--Clause-blue.svg" alt="License: BSD 3-Clause"></a>
  <img src="https://img.shields.io/badge/Python-%3E%3D3.10-3776AB.svg" alt="Python >= 3.10">
  <img src="https://img.shields.io/badge/Platform-Windows%20%7C%20macOS%20%7C%20Linux-lightgrey.svg" alt="Platform">
  <img src="https://img.shields.io/badge/UI-PySide6%20(Qt%206)-41CD52.svg" alt="PySide6">
</p>

基于 [sr-vulkan](https://github.com/MoeCodeLab/sr-ncnn-vulkan)（ncnn + Vulkan）与 PySide6 构建的跨平台（Windows / macOS / Linux）离线桌面超分辨率应用，支持图片与视频批量超分、前后效果对比、视频播放以及模型管理。

## 核心功能

- **批量图片超分**：支持文件或文件夹拖拽导入、任务队列管理（暂停 / 恢复 / 取消 / 失败重试）、并发度与冲突策略配置；支持主流及动图格式（PNG、JPG/JPEG、WebP、AVIF、GIF、APNG、JPEG XL、TIFF、BMP、HEIC/HEIF、PSD 等）。
- **视频超分**：基于 FFmpeg 管线实现批量视频超分，提供进度与剩余时间预估、暂停/续传、VFR 检测确认以及音轨/字幕处理。
- **前后对比与视频播放**：支持分屏滑块、同步缩放和平移的交互式对比画布，支持单图快速试跑与动图同步播放；内置视频播放与双视频对比页，支持通过 `libmpv` 实现硬件加速播放（未配置时自动回退至 FFmpeg 管线）。
- **模型管理与按需下载**：内置对 `waifu2x`、`realcugan`、`realsr`、`realesrgan` 引擎的支持；支持在应用内同步模型清单、按需下载单个模型，亦支持注册、编辑与自定义 `.param` / `.bin` 模型。
- **现代桌面体验**：支持跟随系统 / 浅色 / 深色主题、12 种界面语言（含系统语言自动检测与阿拉伯语 RTL 布局）、启动环境健康诊断以及网络代理配置。

## 快速开始

### 下载预编译版本

前往 [GitHub Releases](https://github.com/MoeCodeLab/sr-ncnn-vulkan-GUI/releases) 下载对应平台的安装包：

| 平台 | 分发格式 |
| :--- | :--- |
| Windows (x64) | `.7z` 便携压缩包 |
| macOS (Apple Silicon + Intel) | Universal2 `.dmg` 镜像 |
| Linux (x64, glibc 2.39+) | `.AppImage` |
| Ubuntu (amd64) | `.deb` 安装包 |

### 外部依赖说明（未内置）

为保持安装包精简并遵循开源协议，本应用**不内置**模型权重、FFmpeg 或 libmpv：

- **模型权重**：可直接在应用内的 **模型管理** 页面同步清单并按需下载，也可手动从 [MoeCodeLab/sr-ncnn-vulkan-models](https://github.com/MoeCodeLab/sr-ncnn-vulkan-models) 下载后，在 **设置** 中配置模型目录（`models_dir`）。
- **FFmpeg / FFprobe（可选）**：仅在进行视频超分或使用 FFmpeg 管线预览/对比视频时需要（图片超分与图片对比不依赖 FFmpeg）。可在 [ffmpeg.org](https://ffmpeg.org) 获取，并在 **设置** 中指定 `ffmpeg_dir` 或将其加入系统 `PATH`。
- **libmpv（可选）**：用于单视频高帧率硬件加速播放，可在 [mpv Releases](https://github.com/mpv-player/mpv/releases) 获取或在系统包管理器中安装，并在 **设置** 中配置 `libmpv_path`（未配置时自动回退到 FFmpeg 播放）。

## 从源码运行与开发

环境要求：**Python >= 3.10** 及支持 Vulkan 的显卡驱动。

```bash
# 克隆仓库
git clone https://github.com/MoeCodeLab/sr-ncnn-vulkan-GUI.git
cd sr-ncnn-vulkan-GUI

# 安装项目及开发依赖
pip install -e ".[dev]"

# 启动应用
sr-gui
# 或
python -m sr_gui
```

## 测试与代码检查

```bash
# 运行测试套件
pytest -v tests/

# 代码规范与格式检查
ruff check src tests scripts
ruff format --check src tests scripts

# 静态类型检查
mypy src/sr_gui
```

## 打包构建

```bash
python scripts/build_package.py
```

构建脚本会编译 Qt 多语言翻译文件，并通过 PyInstaller 生成 `--onedir --windowed` 应用包（自动排除模型权重与 FFmpeg 二进制文件）。

## 开源协议与第三方声明

- 本项目采用 **BSD 3-Clause** 协议开源，详见 [LICENSE](LICENSE)。
- 动态链接或使用的第三方开源组件（包括 PySide6 / Qt 6、sr-vulkan-plugin-heif / libheif、sr-vulkan 等）的许可与合规说明，详见 [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)。
