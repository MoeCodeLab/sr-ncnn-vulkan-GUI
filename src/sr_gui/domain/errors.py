"""Domain exception hierarchy for sr-ncnn-vulkan-GUI."""

from __future__ import annotations


class DomainError(Exception):
    """Base error for domain-level and translated infrastructure failures."""

    def __init__(self, message: str, *, code: str = "") -> None:
        super().__init__(message)
        self.code = code


class FfprobeMissingError(DomainError):
    """Raised when ``ffprobe`` is required but unavailable."""

    def __init__(self, message: str = "ffprobe is required but was not found") -> None:
        super().__init__(message, code="ffprobe_missing")


class VfrConfirmError(DomainError):
    """Raised when a VFR video requires explicit user confirmation before CFR conversion."""

    def __init__(self, message: str = "VFR to CFR confirmation required") -> None:
        super().__init__(message, code="vfr_confirm_required")


class SubtitleIncompatibleError(DomainError):
    """Raised when container subtitle streams are incompatible with the target output."""

    def __init__(self, message: str = "Incompatible subtitle stream") -> None:
        super().__init__(message, code="subtitle_incompatible")


class ManifestChangedError(DomainError):
    """Raised when a segmented video manifest does not match source or parameters."""

    def __init__(self, message: str = "Video segment manifest mismatch") -> None:
        super().__init__(message, code="manifest_changed")


class OutputConflictError(DomainError):
    """Raised when a video output path is already occupied and overwrite is not authorized."""

    def __init__(self, message: str = "Output path already exists") -> None:
        super().__init__(message, code="output_conflict")


class TaskAbortedError(DomainError):
    """Raised when an active task operation (such as probing) is aborted by pause/cancel."""

    def __init__(self, message: str = "Task operation aborted") -> None:
        super().__init__(message, code="task_aborted")


class EngineNotReadyError(DomainError):
    """Raised when an operation requires an initialized, ready engine."""

    def __init__(self, message: str = "Engine is not ready") -> None:
        super().__init__(message, code="engine_not_ready")


class EngineBusyError(DomainError):
    """Raised when an idle-only operation is attempted while the engine holds a lease."""

    def __init__(self, message: str = "Engine is currently busy") -> None:
        super().__init__(message, code="engine_busy")


class DeviceLostError(DomainError):
    """Raised when the Vulkan GPU device is lost (e.g. driver TDR reset) during inference."""

    def __init__(self, message: str = "Vulkan GPU device lost") -> None:
        super().__init__(message, code="device_lost")


class UnsupportedDatabaseVersionError(DomainError):
    """Raised when opening a SQLite database with a schema version newer than supported."""

    def __init__(self, version: int, max_supported: int) -> None:
        super().__init__(
            f"Unsupported database schema version {version} (max supported: {max_supported})",
            code="unsupported_db_version",
        )
        self.version = version
        self.max_supported = max_supported
