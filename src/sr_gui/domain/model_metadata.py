"""Curated metadata and rule-based classification for built-in and custom models."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from sr_gui.domain.models import HealthStatus, ModelSpec

SERIES_GROUP_ORDER: tuple[str, ...] = (
    "JaNai Auto",
    "IllustrationJaNai",
    "MangaJaNai",
    "AnimeJaNai",
    "Waifu2x",
    "Real-CUGAN",
    "Real-ESRGAN",
    "RealSR",
    "APISR",
    "Ani4K",
    "ClearReality",
    "Nomos",
    "OpenModelDB",
    "Custom",
)

_SERIES_GROUP_RANK: dict[str, int] = {name: idx for idx, name in enumerate(SERIES_GROUP_ORDER)}

DENOISE_RANK_ORDER: dict[str, int] = {
    "none": 0,
    "very_light": 1,
    "conservative": 1,
    "light": 2,
    "medium": 3,
    "strong": 4,
    "very_strong": 5,
}

SPEED_RANK_ORDER: dict[str, int] = {
    "S": 1,
    "A": 2,
    "B": 3,
    "C": 4,
    "D": 5,
}


@dataclass(frozen=True)
class ModelDisplayInfo:
    """Rich display, filtering, and sorting metadata derived for a ``ModelSpec``."""

    friendly_name: str
    series: str
    series_group: str
    denoise_code: str = ""
    denoise_rank: int = 9
    speed_tier: str = ""
    speed_rank: int = 9
    recommended: bool = False
    description: str = ""


def _entry(
    friendly_name: str,
    series: str,
    series_group: str,
    denoise_code: str,
    speed_tier: str,
    description: str,
    *,
    recommended: bool = False,
) -> ModelDisplayInfo:
    return ModelDisplayInfo(
        friendly_name=friendly_name,
        series=series,
        series_group=series_group,
        denoise_code=denoise_code,
        denoise_rank=DENOISE_RANK_ORDER.get(denoise_code, 9),
        speed_tier=speed_tier,
        speed_rank=SPEED_RANK_ORDER.get(speed_tier, 9),
        recommended=recommended,
        description=description,
    )


# Curated metadata for built-in sr-vulkan models (keyed by ModelSpec.name.upper()).
BUILTIN_MODEL_METADATA: dict[str, ModelDisplayInfo] = {
    # ---- Auto Routers ----
    "JANAI_AUTO_ESRGAN_UP2X": _entry(
        "JaNai Auto 2x",
        "JaNai Auto",
        "JaNai Auto",
        "medium",
        "D",
        "彩图/灰度自动分流路由器：彩页走 IllustrationJaNai V1 2x，"
        "黑白页走 MangaJaNai Auto 2x，适合整本彩黑混合漫画。",
        recommended=True,
    ),
    "JANAI_AUTO_ESRGAN_UP4X": _entry(
        "JaNai Auto 4x",
        "JaNai Auto",
        "JaNai Auto",
        "medium",
        "D",
        "4 倍彩图/灰度自动分流路由器：彩页走 IllustrationJaNai V1 4x，"
        "黑白页走 MangaJaNai Auto 4x，适合整卷漫画高倍率全自动超分。",
        recommended=True,
    ),
    "MANGAJANAI_AUTO_UP2X": _entry(
        "MangaJaNai Auto 2x",
        "JaNai Auto",
        "JaNai Auto",
        "medium",
        "D",
        "高度分桶路由器，按原图高度自动匹配最合适的 2 倍 "
        "MangaJaNai（1200p–2048p）模型，省去手动选档位。",
        recommended=True,
    ),
    "MANGAJANAI_AUTO_UP4X": _entry(
        "MangaJaNai Auto 4x",
        "JaNai Auto",
        "JaNai Auto",
        "medium",
        "D",
        "高度分桶路由器，按原图高度自动匹配最合适的 4 倍 "
        "MangaJaNai（1200p–2048p）模型，适合批量处理不同尺寸黑白漫画。",
        recommended=True,
    ),
    # ---- IllustrationJaNai ----
    "ILLUSTRATIONJANAI_V3DETAIL_SPAN_S_UP2X": _entry(
        "IllustrationJaNai V3 Detail 2x",
        "IllustrationJaNai",
        "IllustrationJaNai",
        "light",
        "A",
        "V3 新一代轻量 SPAN 插画细节版，适合中等以上画质的插画与立绘；"
        "强化细微纹理与抗锯齿，兼具高速与高还原度。",
        recommended=True,
    ),
    "ILLUSTRATIONJANAI_V3DENOISE_SPAN_S_UP2X": _entry(
        "IllustrationJaNai V3 Denoise 2x",
        "IllustrationJaNai",
        "IllustrationJaNai",
        "strong",
        "A",
        "V3 新一代轻量 SPAN 插画降噪版，专攻高压缩/噪点多/彩色网点图；"
        "体积小却兼顾强降噪、精准色彩与高速度。",
        recommended=True,
    ),
    "ILLUSTRATIONJANAI_V1_ESRGAN_UP2X": _entry(
        "IllustrationJaNai V1 2x",
        "IllustrationJaNai",
        "IllustrationJaNai",
        "medium",
        "D",
        "彩色插画、彩漫页与封面专用 2 倍 ESRGAN 模型；"
        "色彩保真、笔触细腻，对线条锯齿与压缩噪点清理效果优异。",
    ),
    "ILLUSTRATIONJANAI_V1_ESRGAN_UP4X": _entry(
        "IllustrationJaNai V1 4x",
        "IllustrationJaNai",
        "IllustrationJaNai",
        "medium",
        "D",
        "彩色插画与彩漫专用 4 倍 ESRGAN 模型，适合低清彩页、封面与壁纸高倍重建；"
        "画面精致通透、边缘锐利干净。",
        recommended=True,
    ),
    # ---- Waifu2x CUnet ----
    "WAIFU2X_CUNET_UP1X_DENOISE0X": _entry(
        "Waifu2x CUnet 1x D0",
        "Waifu2x CUnet",
        "Waifu2x",
        "very_light",
        "B",
        "原分辨率极轻度降噪不放大，适合高质量但有轻微 JPEG 压缩痕迹的二次元图；"
        "线条与纹理保留度高。",
    ),
    "WAIFU2X_CUNET_UP1X_DENOISE1X": _entry(
        "Waifu2x CUnet 1x D1",
        "Waifu2x CUnet",
        "Waifu2x",
        "light",
        "B",
        "原分辨率轻度降噪，适合常规网图插画与轻压缩漫画页；去除色块噪点同时保持线条清晰。",
    ),
    "WAIFU2X_CUNET_UP1X_DENOISE2X": _entry(
        "Waifu2x CUnet 1x D2",
        "Waifu2x CUnet",
        "Waifu2x",
        "medium",
        "B",
        "原分辨率中度降噪，适合多次转发或中等压缩失真的二次元图；去块效应与平滑色面表现稳健。",
    ),
    "WAIFU2X_CUNET_UP1X_DENOISE3X": _entry(
        "Waifu2x CUnet 1x D3",
        "Waifu2x CUnet",
        "Waifu2x",
        "strong",
        "B",
        "原分辨率强力降噪，适合重度 JPEG 失真或噪点明显的低质图源；"
        "可大幅抹除蚊式噪点并维持边缘整洁。",
    ),
    "WAIFU2X_CUNET_UP2X": _entry(
        "Waifu2x CUnet 2x",
        "Waifu2x CUnet",
        "Waifu2x",
        "none",
        "B",
        "专为干净无损 PNG/CG 设计的 2 倍超分，不引入降噪涂抹；画风还原忠实稳定。",
    ),
    "WAIFU2X_CUNET_UP2X_DENOISE0X": _entry(
        "Waifu2x CUnet 2x D0",
        "Waifu2x CUnet",
        "Waifu2x",
        "very_light",
        "B",
        "2 倍放大附带极轻度降噪，适合高码率二次元插画；几乎无涂抹感，同时抑制细微压缩伪影。",
    ),
    "WAIFU2X_CUNET_UP2X_DENOISE1X": _entry(
        "Waifu2x CUnet 2x D1",
        "Waifu2x CUnet",
        "Waifu2x",
        "light",
        "B",
        "2 倍放大配轻度降噪，Waifu2x CUnet 经典通用档位；线条与渐变过渡自然，不易产生虚假纹理。",
    ),
    "WAIFU2X_CUNET_UP2X_DENOISE2X": _entry(
        "Waifu2x CUnet 2x D2",
        "Waifu2x CUnet",
        "Waifu2x",
        "medium",
        "B",
        "2 倍放大配中度降噪，适合常见网络二次元图片和压缩漫画；降噪与边缘锐利度平衡出色。",
    ),
    "WAIFU2X_CUNET_UP2X_DENOISE3X": _entry(
        "Waifu2x CUnet 2x D3",
        "Waifu2x CUnet",
        "Waifu2x",
        "strong",
        "B",
        "2 倍放大配强力降噪，适合严重压缩的旧动漫截图与低清同人图；"
        "能强效抚平色块噪点且极少出现伪影。",
        recommended=True,
    ),
    # ---- Waifu2x UpConv-7 Anime ----
    "WAIFU2X_ANIME_UP2X": _entry(
        "Waifu2x Anime 2x",
        "Waifu2x UpConv-7 Anime",
        "Waifu2x",
        "none",
        "S",
        "经典 7 层轻量动漫 2 倍模型，无降噪；结构极简、推理速度极快且显存占用极低。",
    ),
    "WAIFU2X_ANIME_UP2X_DENOISE0X": _entry(
        "Waifu2x Anime 2x D0",
        "Waifu2x UpConv-7 Anime",
        "Waifu2x",
        "very_light",
        "S",
        "极速轻量动漫 2 倍超分加极轻降噪，适合对速度敏感的高质二次元图与低配设备。",
    ),
    "WAIFU2X_ANIME_UP2X_DENOISE1X": _entry(
        "Waifu2x Anime 2x D1",
        "Waifu2x UpConv-7 Anime",
        "Waifu2x",
        "light",
        "S",
        "极速轻量动漫 2 倍超分加轻度降噪，适合批量快速预览与低算力开销场景。",
    ),
    "WAIFU2X_ANIME_UP2X_DENOISE2X": _entry(
        "Waifu2x Anime 2x D2",
        "Waifu2x UpConv-7 Anime",
        "Waifu2x",
        "medium",
        "S",
        "极速轻量动漫 2 倍超分加中度降噪，适合批量清理网络二次元图片；比 CUnet 更快。",
    ),
    "WAIFU2X_ANIME_UP2X_DENOISE3X": _entry(
        "Waifu2x Anime 2x D3",
        "Waifu2x UpConv-7 Anime",
        "Waifu2x",
        "strong",
        "S",
        "极速轻量动漫 2 倍超分加强力降噪，适合快速批处理高噪点旧图，吞吐极高。",
        recommended=True,
    ),
    # ---- Waifu2x UpConv-7 Photo ----
    "WAIFU2X_PHOTO_UP2X": _entry(
        "Waifu2x Photo 2x",
        "Waifu2x UpConv-7 Photo",
        "Waifu2x",
        "none",
        "S",
        "面向干净写实照片的轻量 2 倍模型，无降噪；不臆造过度纹理，速度快、显存开销极小。",
    ),
    "WAIFU2X_PHOTO_UP2X_DENOISE0X": _entry(
        "Waifu2x Photo 2x D0",
        "Waifu2x UpConv-7 Photo",
        "Waifu2x",
        "very_light",
        "S",
        "轻量写实照片 2 倍超分加极轻降噪，保留真实颗粒感且无塑料感。",
    ),
    "WAIFU2X_PHOTO_UP2X_DENOISE1X": _entry(
        "Waifu2x Photo 2x D1",
        "Waifu2x UpConv-7 Photo",
        "Waifu2x",
        "light",
        "S",
        "轻量写实照片 2 倍超分加轻度降噪，适合手机照与轻压缩照片快速放大。",
    ),
    "WAIFU2X_PHOTO_UP2X_DENOISE2X": _entry(
        "Waifu2x Photo 2x D2",
        "Waifu2x UpConv-7 Photo",
        "Waifu2x",
        "medium",
        "S",
        "轻量写实照片 2 倍超分加中度降噪，适合暗光噪点照或网络压缩图，无 GAN 幻觉伪影。",
    ),
    "WAIFU2X_PHOTO_UP2X_DENOISE3X": _entry(
        "Waifu2x Photo 2x D3",
        "Waifu2x UpConv-7 Photo",
        "Waifu2x",
        "strong",
        "S",
        "轻量写实照片 2 倍超分加强力降噪，适合高 ISO 噪点或严重压缩的老照片。",
    ),
    # ---- Real-CUGAN Pro / SE / NOSE ----
    "REALCUGAN_PRO_UP2X": _entry(
        "Real-CUGAN Pro 2x",
        "Real-CUGAN Pro",
        "Real-CUGAN",
        "none",
        "B",
        "改进版 Pro 2 倍无降噪模型，适合高清二次元插画与蓝光截图；相比 SE 减少振铃与过锐化。",
    ),
    "REALCUGAN_PRO_UP2X_CONSERVATIVE": _entry(
        "Real-CUGAN Pro 2x 保守",
        "Real-CUGAN Pro",
        "Real-CUGAN",
        "conservative",
        "B",
        "Pro 2 倍保守模式，专为保留画风笔触、网点与背景细节设计；抑噪温和、色彩还原忠实。",
        recommended=True,
    ),
    "REALCUGAN_PRO_UP2X_DENOISE3X": _entry(
        "Real-CUGAN Pro 2x D3",
        "Real-CUGAN Pro",
        "Real-CUGAN",
        "strong",
        "B",
        "Pro 2 倍强降噪模型，适合压缩感明显的网络番剧截图与低清插画；强力去伪影且边缘自然。",
        recommended=True,
    ),
    "REALCUGAN_PRO_UP3X": _entry(
        "Real-CUGAN Pro 3x",
        "Real-CUGAN Pro",
        "Real-CUGAN",
        "none",
        "B",
        "Pro 3 倍无降噪模型，原生 3x 倍率免去 4x 再缩小，适合高质二次元图一步拉升分辨率。",
    ),
    "REALCUGAN_PRO_UP3X_CONSERVATIVE": _entry(
        "Real-CUGAN Pro 3x 保守",
        "Real-CUGAN Pro",
        "Real-CUGAN",
        "conservative",
        "B",
        "Pro 3 倍保守模式，兼顾较高倍率与原生细节保留；极少出现涂抹或假线条。",
    ),
    "REALCUGAN_PRO_UP3X_DENOISE3X": _entry(
        "Real-CUGAN Pro 3x D3",
        "Real-CUGAN Pro",
        "Real-CUGAN",
        "strong",
        "B",
        "Pro 3 倍强降噪模型，适合画质较差的二次元图源大幅放大；画面通透、避免过度油画感。",
    ),
    "REALCUGAN_SE_UP2X": _entry(
        "Real-CUGAN SE 2x",
        "Real-CUGAN SE",
        "Real-CUGAN",
        "none",
        "B",
        "经典 Real-CUGAN SE 2 倍无降噪模型，适合干净动漫图与 CG；锐度高、线条立体感强。",
    ),
    "REALCUGAN_SE_UP2X_CONSERVATIVE": _entry(
        "Real-CUGAN SE 2x 保守",
        "Real-CUGAN SE",
        "Real-CUGAN",
        "conservative",
        "B",
        "SE 2 倍保守版，降低锐化与抹平强度以保全细微纹理和渐变。",
    ),
    "REALCUGAN_SE_UP2X_DENOISE1X": _entry(
        "Real-CUGAN SE 2x D1",
        "Real-CUGAN SE",
        "Real-CUGAN",
        "light",
        "B",
        "SE 2 倍 1 级轻度降噪，适合轻度 JPEG 压缩的动漫图；便于按图源微调降噪强度。",
    ),
    "REALCUGAN_SE_UP2X_DENOISE2X": _entry(
        "Real-CUGAN SE 2x D2",
        "Real-CUGAN SE",
        "Real-CUGAN",
        "medium",
        "B",
        "SE 2 倍 2 级中度降噪，适合常见网络二次元图与中等压缩漫画；去噪干净、速度均衡。",
    ),
    "REALCUGAN_SE_UP2X_DENOISE3X": _entry(
        "Real-CUGAN SE 2x D3",
        "Real-CUGAN SE",
        "Real-CUGAN",
        "strong",
        "B",
        "SE 2 倍 3 级强力降噪，适合重度压缩或噪点严重的二次元图；线条重塑能力强。",
        recommended=True,
    ),
    "REALCUGAN_SE_UP3X": _entry(
        "Real-CUGAN SE 3x",
        "Real-CUGAN SE",
        "Real-CUGAN",
        "none",
        "B",
        "SE 3 倍无降噪模型，适合中等分辨率高清动漫图放大；速度显著快于 4x RRDB 系列。",
    ),
    "REALCUGAN_SE_UP3X_CONSERVATIVE": _entry(
        "Real-CUGAN SE 3x 保守",
        "Real-CUGAN SE",
        "Real-CUGAN",
        "conservative",
        "B",
        "SE 3 倍保守版，3 倍放大时最大程度保真原画纹理与柔和过渡。",
    ),
    "REALCUGAN_SE_UP3X_DENOISE3X": _entry(
        "Real-CUGAN SE 3x D3",
        "Real-CUGAN SE",
        "Real-CUGAN",
        "strong",
        "B",
        "SE 3 倍强降噪版，适合低清压缩动漫图一步拉升，有效清除块状噪点。",
    ),
    "REALCUGAN_SE_UP4X": _entry(
        "Real-CUGAN SE 4x",
        "Real-CUGAN SE",
        "Real-CUGAN",
        "none",
        "B",
        "SE 4 倍无降噪模型，适合小尺寸清晰二次元图标与插画；比 ESRGAN 4x 更快更省显存。",
    ),
    "REALCUGAN_SE_UP4X_CONSERVATIVE": _entry(
        "Real-CUGAN SE 4x 保守",
        "Real-CUGAN SE",
        "Real-CUGAN",
        "conservative",
        "B",
        "SE 4 倍保守版，在高倍率放大下抑制过度涂抹与伪影生成，保留原图颗粒与画风。",
    ),
    "REALCUGAN_SE_UP4X_DENOISE3X": _entry(
        "Real-CUGAN SE 4x D3",
        "Real-CUGAN SE",
        "Real-CUGAN",
        "strong",
        "B",
        "SE 4 倍强降噪版，适合低分辨率压缩动漫图大幅放大，输出锐利整洁。",
    ),
    "REALCUGAN_NOSE_UP2X_DENOISE": _entry(
        "Real-CUGAN NOSE 2x",
        "Real-CUGAN NOSE",
        "Real-CUGAN",
        "none",
        "B",
        "去除 SE 全局通道注意力的 2 倍无降噪变体；分块推理无色差接缝、线条更锋利且更快。",
    ),
    # ---- RealSR ----
    "REALSR_DF2K_UP4X": _entry(
        "RealSR DF2K 4x",
        "RealSR",
        "RealSR",
        "medium",
        "D",
        "NTIRE 2020 冠军架构 DF2K 真实退化 4 倍模型，主打写实摄影与风景，稳健去模糊。",
    ),
    # ---- Real-ESRGAN ----
    "REALESRGAN_ANIMAVIDEOV3_UP2X": _entry(
        "AnimeVideoV3 2x",
        "Real-ESRGAN",
        "Real-ESRGAN",
        "medium",
        "A",
        "轻量紧凑 SRVGGNet 动漫视频 2 倍模型；速度快、线条干净且帧间时间一致性好。",
        recommended=True,
    ),
    "REALESRGAN_ANIMAVIDEOV3_UP3X": _entry(
        "AnimeVideoV3 3x",
        "Real-ESRGAN",
        "Real-ESRGAN",
        "medium",
        "A",
        "轻量紧凑动漫视频 3 倍模型，适合标清/720p 动画素材快速放大，显存占用低。",
    ),
    "REALESRGAN_ANIMAVIDEOV3_UP4X": _entry(
        "AnimeVideoV3 4x",
        "Real-ESRGAN",
        "Real-ESRGAN",
        "medium",
        "A",
        "轻量紧凑动漫视频 4 倍模型，以极小体积实现低清动画高倍流畅推理。",
    ),
    "REALESRGAN_X4PLUS_UP4X": _entry(
        "Real-ESRGAN x4plus",
        "Real-ESRGAN",
        "Real-ESRGAN",
        "strong",
        "D",
        "经典通用写实 4 倍盲超分基准模型，对未知模糊与重度 JPEG 退化适应面极广。",
    ),
    "REALESRGAN_X4PLUSANIME_UP4X": _entry(
        "Real-ESRGAN x4plus Anime",
        "Real-ESRGAN",
        "Real-ESRGAN",
        "medium",
        "C",
        "6-Block RRDB 动漫专用 4 倍模型，体积小、推理较快、线条锐利干净，兼顾插画与彩漫。",
        recommended=True,
    ),
    # ---- APISR ----
    "APISR_RRDB_UP2X": _entry(
        "APISR RRDB 2x",
        "APISR",
        "APISR",
        "strong",
        "C",
        "CVPR 2024 真实低质/重压缩动画修复 2 倍模型；擅长重建断线、抑振铃并减少涂抹感。",
        recommended=True,
    ),
    "APISR_RRDB_UP4X": _entry(
        "APISR RRDB 4x",
        "APISR",
        "APISR",
        "strong",
        "C",
        "APISR 4 倍版，专为低分辨率、重压缩的网络动漫与老番截图提供强力边缘与色块修复。",
    ),
    # ---- ClearReality ----
    "CLEAR_REALITY_V1_UP4X": _entry(
        "ClearReality V1 4x",
        "ClearReality",
        "ClearReality",
        "light",
        "A",
        "基于 SPAN 架构的高口碑轻量 4 倍写实模型，适合清晰或轻压缩照片与人像，锐利自然且飞快。",
        recommended=True,
    ),
    "CLEAR_REALITY_V1_SOFT_UP4X": _entry(
        "ClearReality V1 Soft 4x",
        "ClearReality",
        "ClearReality",
        "light",
        "A",
        "ClearReality V1 柔和版，减少高频过锐，适合人像近景、皮肤过渡与自然风光。",
    ),
    # ---- Ani4K ----
    "ANI4KV2_G6I2_COMPACT_UP2X": _entry(
        "Ani4K v2 Compact 2x",
        "Ani4K",
        "Ani4K",
        "light",
        "A",
        "面向现代蓝光/流媒体动画的 2 倍 Compact 模型，擅长保留景深虚化与原片质感。",
        recommended=True,
    ),
    "ANI4KV2_G6I2_ULTRACOMPACT_UP2X": _entry(
        "Ani4K v2 UltraCompact 2x",
        "Ani4K",
        "Ani4K",
        "light",
        "S",
        "Ani4K v2 超轻量 2 倍版，延迟极低，适合实时处理或大批量动画帧高速超分。",
    ),
    # ---- Nomos ----
    "NOMOS8K_SPAN_OTF_WEAK_UP4X": _entry(
        "Nomos8k SPAN Weak 4x",
        "Nomos",
        "Nomos",
        "light",
        "A",
        "Nomos8k 轻量 SPAN 4 倍弱退化版，适合较干净的摄影原图与高质网图，极少假纹理。",
    ),
    "NOMOS8K_SPAN_OTF_MEDIUM_UP4X": _entry(
        "Nomos8k SPAN Medium 4x",
        "Nomos",
        "Nomos",
        "medium",
        "A",
        "Nomos8k 轻量 SPAN 4 倍中退化均衡版，在速度、去压缩块与自然皮肤/布料质感间表现出色。",
        recommended=True,
    ),
    "NOMOS8K_SPAN_OTF_STRONG_UP4X": _entry(
        "Nomos8k SPAN Strong 4x",
        "Nomos",
        "Nomos",
        "very_strong",
        "A",
        "Nomos8k 轻量 SPAN 4 倍强退化版，专治高压缩、重噪点、糊片等恶劣实拍网图。",
    ),
    "NOMOS8K_SC_UP4X": _entry(
        "Nomos8k SC 4x",
        "Nomos",
        "Nomos",
        "light",
        "D",
        "经典 ESRGAN 架构的 Nomos8k 4 倍摄影模型，细节丰富扎实、少油画感。",
    ),
    "NOMOS_WEBPHOTO_ESRGAN_UP4X": _entry(
        "Nomos WebPhoto 4x",
        "Nomos",
        "Nomos",
        "strong",
        "D",
        "专攻真实互联网压缩照片（JPEG/WebP/二次缩放）的 4 倍 ESRGAN 模型，纹理复原自然。",
        recommended=True,
    ),
    "NOMOS2_REALPLKSR_DYSAMPLE_UP4X": _entry(
        "Nomos2 RealPLKSR 4x",
        "Nomos",
        "Nomos",
        "medium",
        "B",
        "基于 RealPLKSR + DySample 架构的新一代 4 倍写实模型；"
        "规避棋盘格伪影，兼顾纹理、景深与高效推理。",
        recommended=True,
    ),
    # ---- AnimeJaNai ----
    "ANIMEJANAI_HD_V3_COMPACT_UP2X": _entry(
        "AnimeJaNai HD V3 Compact 2x",
        "AnimeJaNai",
        "AnimeJaNai",
        "light",
        "A",
        "面向 720p/1080p 现代高清动画的 V3 标准平衡版；修正模糊与色带，线条自然忠实。",
        recommended=True,
    ),
    "ANIMEJANAI_HD_V3_ULTRACOMPACT_UP2X": _entry(
        "AnimeJaNai HD V3 Ultra 2x",
        "AnimeJaNai",
        "AnimeJaNai",
        "light",
        "S",
        "HD V3 超轻量 2 倍加速版，画质接近 Compact 且更快，适合大规模动画帧批处理。",
    ),
    "ANIMEJANAI_HD_V3_SUPERULTRACOMPACT_UP2X": _entry(
        "AnimeJaNai HD V3 SuperUltra 2x",
        "AnimeJaNai",
        "AnimeJaNai",
        "light",
        "S",
        "极致超小（0.09 MB）动漫 2 倍模型，速度登顶，适合核显或低开销高速批处理。",
    ),
    "ANIMEJANAI_HD_V3SHARP1_COMPACT_UP2X": _entry(
        "AnimeJaNai HD V3Sharp1 Compact 2x",
        "AnimeJaNai",
        "AnimeJaNai",
        "light",
        "A",
        "HD V3 锐化增强版，面向偏软或略模糊的高清番剧；线条轮廓更利落紧致。",
    ),
    "ANIMEJANAI_HD_V3SHARP1_ULTRACOMPACT_UP2X": _entry(
        "AnimeJaNai HD V3Sharp1 Ultra 2x",
        "AnimeJaNai",
        "AnimeJaNai",
        "light",
        "S",
        "HD V3Sharp1 超轻量 2 倍版，兼顾较锐线条与高吞吐推理速度。",
    ),
    "ANIMEJANAI_HD_V3SHARP1_SUPERULTRACOMPACT_UP2X": _entry(
        "AnimeJaNai HD V3Sharp1 SuperUltra 2x",
        "AnimeJaNai",
        "AnimeJaNai",
        "light",
        "S",
        "0.09 MB 极致轻量锐利版，以最低硬件消耗实现偏锐利风格的高清动漫 2 倍超分。",
    ),
    "ANIMEJANAI_SD_V1BETA34_COMPACT_UP2X": _entry(
        "AnimeJaNai SD V1beta34 2x",
        "AnimeJaNai",
        "AnimeJaNai",
        "strong",
        "A",
        "面向 480p/DVD 等标清低质老番训练的 2 倍 Compact 模型，强效抚平模糊与压缩噪点。",
    ),
    # ---- MangaJaNai (2x & 4x) ----
    "MANGAJANAI_1200P_V1_ESRGAN_UP2X": _entry(
        "MangaJaNai 1200p 2x",
        "MangaJaNai",
        "MangaJaNai",
        "medium",
        "D",
        "专为高度约 1200p（≤1250px）的黑白漫画页定制的 2 倍模型，精准保留网点与锐利墨线。",
    ),
    "MANGAJANAI_1300P_V1_ESRGAN_UP2X": _entry(
        "MangaJaNai 1300p 2x",
        "MangaJaNai",
        "MangaJaNai",
        "medium",
        "D",
        "针对高度约 1300p 黑白漫画优化的 2 倍模型，匹配网点频率并减少摩尔纹。",
    ),
    "MANGAJANAI_1400P_V1_ESRGAN_UP2X": _entry(
        "MangaJaNai 1400p 2x",
        "MangaJaNai",
        "MangaJaNai",
        "medium",
        "D",
        "针对高度约 1400p 黑白漫画页优化的 2 倍模型，清理污点同时保持网点均匀细腻。",
    ),
    "MANGAJANAI_1500P_V1_ESRGAN_UP2X": _entry(
        "MangaJaNai 1500p 2x",
        "MangaJaNai",
        "MangaJaNai",
        "medium",
        "D",
        "针对高度约 1500p 电子单行本优化的 2 倍模型，网点还原精准、黑白反差扎实。",
    ),
    "MANGAJANAI_1600P_V1_ESRGAN_UP2X": _entry(
        "MangaJaNai 1600p 2x",
        "MangaJaNai",
        "MangaJaNai",
        "medium",
        "D",
        "针对高度约 1600p 高清漫画源优化的 2 倍模型，抑制摩尔纹并精细化密集排线。",
    ),
    "MANGAJANAI_1920P_V1_ESRGAN_UP2X": _entry(
        "MangaJaNai 1920p 2x",
        "MangaJaNai",
        "MangaJaNai",
        "medium",
        "D",
        "针对高度约 1920p 准高清黑白漫画优化的 2 倍模型，保留高频细网点与手绘笔触。",
    ),
    "MANGAJANAI_2048P_V1_ESRGAN_UP2X": _entry(
        "MangaJaNai 2048p 2x",
        "MangaJaNai",
        "MangaJaNai",
        "medium",
        "D",
        "针对高度 ≥2048p 高分辨率黑白漫画优化的 2 倍模型，精修超细网点与墨线质感。",
    ),
    "MANGAJANAI_1200P_V1_ESRGAN_UP4X": _entry(
        "MangaJaNai 1200p 4x",
        "MangaJaNai",
        "MangaJaNai",
        "medium",
        "D",
        "专为高度约 1200p 黑白漫画页定制的 4 倍模型，大倍率下仍保持网点规整不粘连。",
    ),
    "MANGAJANAI_1300P_V1_ESRGAN_UP4X": _entry(
        "MangaJaNai 1300p 4x",
        "MangaJaNai",
        "MangaJaNai",
        "medium",
        "D",
        "针对高度约 1300p 黑白漫画定制的 4 倍模型，精准重建网点颗粒与平滑墨线。",
    ),
    "MANGAJANAI_1400P_V1_ESRGAN_UP4X": _entry(
        "MangaJaNai 1400p 4x",
        "MangaJaNai",
        "MangaJaNai",
        "medium",
        "D",
        "针对高度约 1400p 黑白漫画定制的 4 倍模型，去压缩杂讯彻底，适合高清归档。",
    ),
    "MANGAJANAI_1500P_V1_ESRGAN_UP4X": _entry(
        "MangaJaNai 1500p 4x",
        "MangaJaNai",
        "MangaJaNai",
        "medium",
        "D",
        "针对高度约 1500p 主流电子漫画定制的 4 倍模型，高倍输出不糊网点、不粘连笔画。",
    ),
    "MANGAJANAI_1600P_V1_ESRGAN_UP4X": _entry(
        "MangaJaNai 1600p 4x",
        "MangaJaNai",
        "MangaJaNai",
        "medium",
        "D",
        "针对高度约 1600p 黑白漫画定制的 4 倍模型，维持锐利干脆线稿与高保真网点结构。",
    ),
    "MANGAJANAI_1920P_V1_ESRGAN_UP4X": _entry(
        "MangaJaNai 1920p 4x",
        "MangaJaNai",
        "MangaJaNai",
        "medium",
        "D",
        "针对高度约 1920p 黑白漫画定制的 4 倍模型，细节锐度与纯净度出众，适合精品收藏源。",
    ),
    "MANGAJANAI_2048P_V1_ESRGAN_UP4X": _entry(
        "MangaJaNai 2048p 4x",
        "MangaJaNai",
        "MangaJaNai",
        "medium",
        "D",
        "针对高度 ≥2048p 高清黑白漫画定制的 4 倍模型，用于超高倍率精细输出。",
    ),
    # ---- OpenModelDB / Other / NMKD ----
    "MODERN_SPANIMATION_V2_UP2X": _entry(
        "ModernSpanimation V2 2x",
        "ModernSpanimation",
        "OpenModelDB",
        "medium",
        "A",
        "基于 SPAN 架构的现代动画 2 倍超分模型；体积小、速度快，线条流畅干净且色彩还原高。",
        recommended=True,
    ),
    "ANIMESHARP_UP4X": _entry(
        "AnimeSharp 4x",
        "AnimeSharp",
        "OpenModelDB",
        "light",
        "D",
        "高口碑动漫与文字锐化 4 倍 ESRGAN 模型，轮廓锋利清晰，适合老游戏 CG 与低清立绘。",
        recommended=True,
    ),
    "ANIMESHARP_V4_RCAN_UP2X": _entry(
        "AnimeSharp V4 RCAN 2x",
        "AnimeSharp",
        "OpenModelDB",
        "light",
        "B",
        "基于 RCAN 架构的新一代 2 倍动漫锐化模型，去除 JPEG/视频压缩痕迹，边缘细腻伪影少。",
        recommended=True,
    ),
    "MANGA109_ATTEMPT_UP4X": _entry(
        "Manga109Attempt 4x",
        "Manga109Attempt",
        "OpenModelDB",
        "very_light",
        "D",
        "基于 Manga109 的早期经典漫画 4 倍模型，线条干净利落，适合干净扫描线稿。",
    ),
    "ULTRASHARP_UP4X": _entry(
        "UltraSharp 4x",
        "UltraSharp",
        "OpenModelDB",
        "light",
        "D",
        "社区知名 4 倍通用锐化 ESRGAN 模型，材质、发丝与织物微细节突出，画面通透锐利。",
        recommended=True,
    ),
    "ULTRASHARP_V2_LITE_UP4X": _entry(
        "UltraSharp V2 Lite 4x",
        "UltraSharp",
        "OpenModelDB",
        "light",
        "A",
        "UltraSharp V2 轻量加速版（RealPLKSR），兼顾照片、插画与 AI 绘图的通用 4 倍放大，"
        "速度远快于初代。",
        recommended=True,
    ),
    "REMACRI_UP4X": _entry(
        "Remacri 4x",
        "Remacri",
        "OpenModelDB",
        "medium",
        "D",
        "多模型插值合成的经典 4 倍通用写实模型，纹理自然柔和，不易过锐化或产生塑料感。",
    ),
    "NMKD_SIAX_UP4X": _entry(
        "NMKD Siax 4x",
        "NMKD",
        "OpenModelDB",
        "medium",
        "D",
        "NMKD 经典全能 4 倍 ESRGAN 模型，对照片、游戏截图与混合图文均有稳定自然表现。",
    ),
    "NMKD_SUPERSCALE_SP_UP4X": _entry(
        "NMKD Superscale SP 4x",
        "NMKD",
        "OpenModelDB",
        "very_light",
        "D",
        "专为清晰实拍图与渲染图打造的 4 倍模型，高保真细节锐化，极少过度涂抹。",
    ),
}


def _infer_series_from_spec(spec: ModelSpec) -> tuple[str, str]:
    """Infer ``(series, series_group)`` for custom or newly added built-in models."""
    if not spec.is_builtin:
        return ("Custom", "Custom")
    upper = spec.name.strip().upper()
    dir_lower = spec.model_dir.strip().replace("\\", "/").lower()
    if (
        spec.is_auto_route
        or upper.startswith("JANAI_AUTO_")
        or upper.startswith("MANGAJANAI_AUTO_")
    ):
        return ("JaNai Auto", "JaNai Auto")
    if "ILLUSTRATIONJANAI" in upper or "/illustration" in dir_lower:
        return ("IllustrationJaNai", "IllustrationJaNai")
    if "MANGAJANAI" in upper or "/manga" in dir_lower:
        return ("MangaJaNai", "MangaJaNai")
    if "ANIMEJANAI" in upper or "janai/anime" in dir_lower:
        return ("AnimeJaNai", "AnimeJaNai")
    if upper.startswith("WAIFU2X_") or spec.engine == "waifu2x":
        return ("Waifu2x", "Waifu2x")
    if upper.startswith("REALCUGAN_") or spec.engine == "realcugan":
        return ("Real-CUGAN", "Real-CUGAN")
    if upper.startswith("REALSR_") or spec.engine == "realsr":
        return ("RealSR", "RealSR")
    if "APISR" in upper or "apisr" in dir_lower:
        return ("APISR", "APISR")
    if "ANI4K" in upper or "ani4k" in dir_lower:
        return ("Ani4K", "Ani4K")
    if "CLEAR_REALITY" in upper or "clearreality" in dir_lower:
        return ("ClearReality", "ClearReality")
    if "NOMOS" in upper or "nomos" in dir_lower:
        return ("Nomos", "Nomos")
    if upper.startswith("REALESRGAN_"):
        return ("Real-ESRGAN", "Real-ESRGAN")
    return ("OpenModelDB", "OpenModelDB")


def describe_model(spec: ModelSpec) -> ModelDisplayInfo:
    """Return curated or rule-inferred display metadata for ``spec``."""
    if spec.is_builtin:
        meta = BUILTIN_MODEL_METADATA.get(spec.name.strip().upper())
        if meta is not None:
            return meta
    series, series_group = _infer_series_from_spec(spec)
    denoise_code = ""
    if spec.noise == 0:
        denoise_code = "very_light"
    elif spec.noise == 1:
        denoise_code = "light"
    elif spec.noise == 2:
        denoise_code = "medium"
    elif spec.noise >= 3:
        denoise_code = "strong"
    return ModelDisplayInfo(
        friendly_name=spec.display_name or spec.name,
        series=series,
        series_group=series_group,
        denoise_code=denoise_code,
        denoise_rank=DENOISE_RANK_ORDER.get(denoise_code, 9),
        speed_tier="",
        speed_rank=9,
        recommended=False,
        description="",
    )


def series_group_sort_key(group: str) -> tuple[int, str]:
    """Return canonical sort key for a series group identifier."""
    return (_SERIES_GROUP_RANK.get(group, len(SERIES_GROUP_ORDER)), group.lower())


def pick_default_model_key(models: Sequence[ModelSpec]) -> str:
    """Choose the best initial logical model key from ``models``.

    Preference order:
    1. Ready + recommended
    2. Ready
    3. Recommended
    4. First available entry
    """
    if not models:
        return ""
    best_key = ""
    best_priority = 99
    for spec in models:
        info = describe_model(spec)
        is_ready = spec.readiness == HealthStatus.OK
        if is_ready and info.recommended:
            priority = 0
        elif is_ready:
            priority = 1
        elif info.recommended:
            priority = 2
        else:
            priority = 3
        if priority < best_priority:
            best_priority = priority
            best_key = str(spec.key)
            if best_priority == 0:
                break
    return best_key
