"""Localized formatting helpers for ``DependencyCheckResult`` codes."""

from __future__ import annotations

from PySide6.QtWidgets import QApplication

from sr_gui.domain.models import DependencyCheckResult

HEALTH_I18N_CONTEXT = "HealthStatusText"

_SUMMARY_TEMPLATES: dict[str, str] = {
    "models_ready": "内置 {0}/{1} · 自定义 {2} 就绪",
    "models_nested": "检测到嵌套模型目录",
    "models_missing": "未发现可用模型",
    "ffmpeg_missing": "未检测到 FFmpeg",
    "ffmpeg_no_ffprobe": "缺少 ffprobe",
    "ffmpeg_ready": "FFmpeg {0} ({1})",
    "device_failed": "计算引擎初始化失败",
    "device_uninitialized": "引擎初始化中",
    "device_llvmpipe": "软件 Vulkan ({0})",
    "device_cpu": "CPU 模式 ({0} 线程)",
    "device_gpu": "{0}",
    "libmpv_ready": "libmpv 就绪（单视频 4K120 硬件直出）",
    "libmpv_invalid": "libmpv 加载失败",
    "libmpv_optional": "未检测到 libmpv（单视频将使用 FFmpeg 预览）",
}

_HINT_TEMPLATES: dict[str, str] = {
    "models_nested": "请将模型目录指向 {0}",
    "models_missing": "请下载官方模型包或在设置中指定模型目录",
    "ffmpeg_missing": "请在设置中配置 FFmpeg 目录以启用视频超分",
    "ffmpeg_no_ffprobe": "请在 FFmpeg 同目录提供 ffprobe 以启用分段视频超分",
    "device_failed": "请重启应用或在设置中切换为 CPU 模式",
    "device_llvmpipe": "GPU 加速不可用，已回退至 llvmpipe 软件渲染",
    "device_cpu": "当前使用 CPU 后端进行推理",
    "libmpv_invalid": "请检查设置中的 libmpv 库路径，或留空以自动探测（{0}）",
    "libmpv_optional": "可选：配置 libmpv 后可开启单视频 4K@120fps 硬件播放",
}


def _tr(text: str) -> str:
    return QApplication.translate(HEALTH_I18N_CONTEXT, text)


def format_dependency_summary(dep: DependencyCheckResult) -> str:
    """Return a localized summary string for ``dep``."""
    template = _SUMMARY_TEMPLATES.get(dep.code)
    if not template:
        return dep.summary
    localized = _tr(template)
    if dep.params:
        try:
            return localized.format(*dep.params)
        except (IndexError, ValueError):
            return dep.summary
    return localized


def format_dependency_hint(dep: DependencyCheckResult) -> str:
    """Return a localized actionable hint for ``dep`` (without raw URLs)."""
    template = _HINT_TEMPLATES.get(dep.code)
    if not template:
        return dep.hint
    localized = _tr(template)
    if dep.params:
        try:
            return localized.format(*dep.params)
        except (IndexError, ValueError):
            return dep.hint
    return localized
