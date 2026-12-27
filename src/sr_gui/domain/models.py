"""Pure domain models for engines, model catalogs, health checks, and updates."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Literal, Protocol

EngineType = Literal["waifu2x", "realcugan", "realsr", "realesrgan"]
VALID_ENGINES: tuple[EngineType, ...] = ("waifu2x", "realcugan", "realsr", "realesrgan")

VALID_MODEL_TAGS: tuple[str, ...] = (
    "anime",
    "manga",
    "illustration",
    "photo",
    "grayscale",
    "video",
    "fast",
    "denoise",
    "auto",
)


def normalize_model_tags(raw_tags: Any) -> tuple[str, ...]:
    """Normalize an iterable of tag strings into deduplicated lowercase slugs."""
    if not raw_tags or isinstance(raw_tags, (str, bytes)):
        return ()
    order_map = {tag: idx for idx, tag in enumerate(VALID_MODEL_TAGS)}
    seen: set[str] = set()
    cleaned: list[str] = []
    for item in raw_tags:
        slug = str(item or "").strip().lower()
        if not slug or slug in seen:
            continue
        seen.add(slug)
        cleaned.append(slug)
    cleaned.sort(key=lambda t: (order_map.get(t, len(order_map)), t))
    return tuple(cleaned)


def infer_builtin_model_tags(
    name: str,
    model_dir: str = "",
    engine: str = "",
    *,
    noise: int = -1,
    is_auto_route: bool = False,
) -> tuple[str, ...]:
    """Infer offline fallback scenario tags aligned with ``sr-vulkan/MODELS.md``."""
    upper = name.strip().upper()
    dir_lower = model_dir.strip().replace("\\", "/").lower()
    tags: list[str] = []

    def _add(*items: str) -> None:
        for tag in items:
            if tag not in tags:
                tags.append(tag)

    if upper.startswith("JANAI_AUTO_"):
        _add("manga", "illustration")
    elif "MANGAJANAI" in upper or "MANGA109" in upper or "/manga" in dir_lower:
        _add("manga", "grayscale")
    elif "ILLUSTRATIONJANAI" in upper or "/illustration" in dir_lower:
        _add("illustration")
        if "SPAN" in upper:
            _add("fast")
        if "DENOISE" in upper:
            _add("denoise")
    elif "ANIMEJANAI" in upper:
        _add("anime", "video", "fast")
        if "_SD_" in upper:
            _add("denoise")
    elif "ANIMAVIDEOV3" in upper or "ANI4K" in upper or "MODERN_SPANIMATION" in upper:
        _add("anime", "video", "fast")
    elif "WAIFU2X_PHOTO" in upper or "upconv_7_photo" in dir_lower:
        _add("photo", "fast")
        if "DENOISE" in upper or noise >= 0:
            _add("denoise")
    elif "WAIFU2X_ANIME" in upper or "upconv_7_anime" in dir_lower:
        _add("anime", "fast")
        if "DENOISE" in upper or noise >= 0:
            _add("denoise")
    elif upper.startswith("WAIFU2X_"):
        _add("anime")
        if "UP1X" not in upper:
            _add("illustration")
        if "DENOISE" in upper or noise >= 0:
            _add("denoise")
    elif upper.startswith("REALCUGAN_NOSE") or "models-nose" in dir_lower:
        _add("anime", "illustration", "fast")
    elif upper.startswith("REALCUGAN_"):
        _add("anime", "illustration")
        if "DENOISE" in upper or noise >= 1:
            _add("denoise")
    elif upper.startswith("REALSR_"):
        _add("photo")
    elif "X4PLUSANIME" in upper or "APISR" in upper:
        _add("anime", "illustration", "denoise")
    elif "ANIMESHARP" in upper:
        _add("anime", "illustration")
    elif "CLEAR_REALITY" in upper or "clearreality" in dir_lower:
        _add("photo", "fast")
    elif "ULTRASHARP_V2_LITE" in upper:
        _add("photo", "fast")
    elif "ULTRASHARP" in upper:
        _add("photo", "illustration")
    elif "X4PLUS" in upper:
        _add("photo", "denoise")
    elif "NOMOS" in upper or "nomos" in dir_lower:
        _add("photo")
        if "SPAN" in upper:
            _add("fast")
        if "STRONG" in upper or "WEBPHOTO" in upper:
            _add("denoise")
    elif "REMACRI" in upper or "NMKD" in upper or "/photo" in dir_lower:
        _add("photo")
    elif engine.lower() in ("waifu2x", "realcugan"):
        _add("anime")
    elif engine.lower() == "realsr":
        _add("photo")

    if is_auto_route:
        _add("auto")

    return normalize_model_tags(tags)


class HealthStatus(str, Enum):
    """Readiness state for dependencies and model entries."""

    OK = "ok"
    WARN = "warn"
    MISSING = "missing"


@dataclass(frozen=True)
class LogicalModelKey:
    """Stable logical identifier persisted in tasks and settings."""

    kind: Literal["builtin", "custom"]
    identifier: str

    def __post_init__(self) -> None:
        if self.kind not in ("builtin", "custom"):
            raise ValueError(f"Invalid logical model key kind: {self.kind!r}")
        if not self.identifier or ":" in self.identifier:
            raise ValueError(f"Invalid logical model identifier: {self.identifier!r}")

    @classmethod
    def builtin(cls, name: str) -> LogicalModelKey:
        """Create a key for a built-in model name (without ``MODEL_`` prefix)."""
        return cls(kind="builtin", identifier=name)

    @classmethod
    def custom(cls, model_id: str) -> LogicalModelKey:
        """Create a key for a custom registered model UUID."""
        return cls(kind="custom", identifier=model_id)

    @classmethod
    def parse(cls, raw: str) -> LogicalModelKey:
        """Parse a serialized ``builtin:<name>`` or ``custom:<uuid>`` key."""
        if ":" not in raw:
            raise ValueError(f"Malformed logical model key: {raw!r}")
        kind, identifier = raw.split(":", 1)
        if kind not in ("builtin", "custom"):
            raise ValueError(f"Unknown logical model key kind: {kind!r}")
        return cls(kind=kind, identifier=identifier)  # type: ignore[arg-type]

    @property
    def is_builtin(self) -> bool:
        """Return True if this key refers to a built-in model."""
        return self.kind == "builtin"

    @property
    def is_custom(self) -> bool:
        """Return True if this key refers to a custom model."""
        return self.kind == "custom"

    @property
    def cpp_model_name(self) -> str:
        """Return the collision-free name registered in C++ ``sr-vulkan``."""
        if self.kind == "custom":
            return f"custom_{self.identifier}"
        return self.identifier

    def __str__(self) -> str:
        return f"{self.kind}:{self.identifier}"


@dataclass(frozen=True)
class ModelSpec:
    """Unified metadata for a built-in or custom super-resolution model."""

    key: LogicalModelKey
    name: str
    display_name: str
    engine: EngineType
    model_dir: str
    file_name: str
    scale: int
    noise: int = -1
    prepadding: int = -1
    is_builtin: bool = True
    is_auto_route: bool = False
    route_targets: tuple[str, ...] = ()
    index: int = -1
    tta_index: int = -1
    readiness: HealthStatus = HealthStatus.MISSING
    tags: tuple[str, ...] = ()


@dataclass(frozen=True)
class CustomModelSpec:
    """User-registered custom ncnn model persisted in ``custom_models.json``."""

    id: str
    display_name: str
    model_dir: str
    file_name: str
    engine: EngineType
    scale: int
    prepadding: int = -1
    noise: int = -1
    tags: tuple[str, ...] = ()

    @property
    def key(self) -> LogicalModelKey:
        """Return the stable ``custom:<id>`` logical key."""
        return LogicalModelKey.custom(self.id)

    @property
    def cpp_model_name(self) -> str:
        """Return the immutable C++ registration name ``custom_<id>``."""
        return f"custom_{self.id}"

    def to_dict(self) -> dict[str, Any]:
        """Serialize this spec into a JSON-compatible dictionary."""
        data: dict[str, Any] = {
            "id": self.id,
            "display_name": self.display_name,
            "model_dir": self.model_dir,
            "file_name": self.file_name,
            "engine": self.engine,
            "scale": self.scale,
            "prepadding": self.prepadding,
            "noise": self.noise,
        }
        if self.tags:
            data["tags"] = list(self.tags)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CustomModelSpec:
        """Deserialize a custom model specification from a dictionary."""
        engine_raw = str(data.get("engine", "realesrgan")).lower()
        if engine_raw not in VALID_ENGINES:
            raise ValueError(f"Unsupported engine: {engine_raw!r}")
        return cls(
            id=str(data["id"]),
            display_name=str(data.get("display_name", data["id"])),
            model_dir=str(data.get("model_dir", "")),
            file_name=str(data.get("file_name", "")),
            engine=engine_raw,  # type: ignore[arg-type]
            scale=int(data.get("scale", 4)),
            prepadding=int(data.get("prepadding", -1)),
            noise=int(data.get("noise", -1)),
            tags=normalize_model_tags(data.get("tags")),
        )


@dataclass(frozen=True)
class EngineInitConfig:
    """Parameters used when initializing the ``sr-vulkan`` engine."""

    gpu_id: int = 0
    cpu_num: int = 0
    models_dir: str = ""
    webp_quality: int = 90
    avif_quality: int = 80
    avif_speed: int = 6
    jpeg_quality: int = 85
    jxl_quality: int = 90
    gif_quality: int = 90
    auto_transform: bool = True
    realcugan_syncgap: int = 3
    model_cache_size: int = 1


@dataclass(frozen=True)
class DeviceBackendInfo:
    """Information about the active inference backend after initialization."""

    gpu_id: int
    device_name: str
    is_cpu: bool
    is_llvmpipe: bool
    available_gpus: tuple[str, ...] = ()
    cpu_threads: int = 0
    cpu_cores: int = 0


@dataclass(frozen=True)
class DependencyCheckResult:
    """Outcome of checking a single runtime dependency."""

    name: str
    status: HealthStatus
    summary: str
    details: str = ""
    hint: str = ""
    code: str = ""
    params: tuple[str, ...] = ()


@dataclass(frozen=True)
class EnvironmentHealthReport:
    """Aggregated startup/runtime environment health diagnostics."""

    models: DependencyCheckResult
    ffmpeg: DependencyCheckResult
    device: DependencyCheckResult
    image_sr_ready: bool
    video_sr_ready: bool
    libmpv: DependencyCheckResult | None = None


@dataclass(frozen=True)
class ReleaseInfo:
    """Metadata describing a published GitHub release."""

    tag_name: str
    version: str
    html_url: str
    body: str = ""
    published_at: str = ""
    etag: str = ""


@dataclass(frozen=True)
class HttpResponse:
    """Transport-agnostic HTTP response used by ``UpdateChecker``."""

    status_code: int
    body: bytes = b""
    headers: dict[str, str] = field(default_factory=dict)
    error: str = ""


class HttpTransport(Protocol):
    """Abstract async/sync HTTP GET transport injected by the UI layer."""

    def get(
        self,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        timeout_s: float = 10.0,
    ) -> HttpResponse:
        """Perform an HTTP GET request and return a structured response."""


@dataclass(frozen=True)
class HttpDownloadResponse:
    """Outcome of streaming an HTTP response body directly to disk."""

    status_code: int
    bytes_written: int = 0
    headers: dict[str, str] = field(default_factory=dict)
    error: str = ""
    cancelled: bool = False


class FileDownloadTransport(HttpTransport, Protocol):
    """HTTP transport supporting both in-memory GET and streaming file download."""

    def download_file(
        self,
        url: str,
        dest_path: Path,
        *,
        headers: dict[str, str] | None = None,
        timeout_s: float = 30.0,
        on_progress: Callable[[int, int], None] | None = None,
        is_cancelled: Callable[[], bool] | None = None,
    ) -> HttpDownloadResponse:
        """Stream a remote resource to ``dest_path`` with progress and cancel hooks."""


ModelRemoteState = Literal[
    "unknown",
    "not_downloaded",
    "ready",
    "update_available",
    "downloading",
]


@dataclass(frozen=True)
class RemoteModelFile:
    """Metadata describing a single downloadable model weight file."""

    repo_path: str
    local_path: str
    size: int
    sha256: str


@dataclass(frozen=True)
class RemoteModelRegistration:
    """Registration metadata for auto-registering non-built-in remote models."""

    display_name: str
    engine: EngineType
    scale: int
    prepadding: int = -1
    noise: int = -1
    min_sr_vulkan_version: str = ""
    tags: tuple[str, ...] = ()


@dataclass(frozen=True)
class RemoteModelEntry:
    """Manifest entry describing a downloadable model pair."""

    stem: str
    version: int
    total_size: int
    files: tuple[RemoteModelFile, ...]
    tags: tuple[str, ...] = ()
    register: RemoteModelRegistration | None = None


@dataclass(frozen=True)
class ModelManifest:
    """Parsed official model catalog manifest with version and checksum metadata."""

    schema_version: int
    catalog_version: str
    generated_at: str
    models_root: str
    models: dict[str, RemoteModelEntry]
    etag: str = ""


@dataclass(frozen=True)
class ManifestSyncResult:
    """Result of synchronizing the remote model manifest."""

    ok: bool
    manifest: ModelManifest | None = None
    from_cache: bool = False
    error: str = ""


@dataclass(frozen=True)
class ModelDownloadProgress:
    """Progress snapshot emitted while downloading a model (or auto-route targets)."""

    model_key: str
    display_name: str
    file_index: int
    file_count: int
    current_file: str
    bytes_received: int
    bytes_total: int


@dataclass(frozen=True)
class ModelDownloadResult:
    """Final outcome of downloading or updating a built-in model."""

    model_key: str
    display_name: str
    status: Literal["completed", "cancelled", "error"]
    downloaded_files: int = 0
    bytes_downloaded: int = 0
    error: str = ""
    error_code: str = ""


@dataclass(frozen=True)
class SmokeTestResult:
    """Result produced by the isolated CPU custom-model smoke test subprocess."""

    ok: bool
    error_code: str = ""
    error: str = ""
    elapsed_ms: float = 0.0
