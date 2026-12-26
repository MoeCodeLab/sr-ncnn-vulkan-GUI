"""Infrastructure layer exports (zero PySide6 imports)."""

from .image_decode_proxy import AnimatedFrameSequence, ImageDecodeProxy
from .job_repository import JobRepository, RecoveryReport
from .logging_setup import redact_proxy_credentials, setup_logging
from .paths import AppPaths
from .process_guard import ProcessGuard

__all__ = [
    "AnimatedFrameSequence",
    "AppPaths",
    "ImageDecodeProxy",
    "JobRepository",
    "ProcessGuard",
    "RecoveryReport",
    "redact_proxy_credentials",
    "setup_logging",
]
