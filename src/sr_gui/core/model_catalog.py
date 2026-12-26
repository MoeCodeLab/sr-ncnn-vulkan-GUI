"""Model catalog service, readiness checker, and custom model lifecycle manager."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

from sr_gui.core.config_store import ConfigStore
from sr_gui.domain.errors import DomainError, EngineNotReadyError
from sr_gui.domain.jobs import ImageTaskStatus, VideoTaskStatus
from sr_gui.domain.models import (
    CustomModelSpec,
    HealthStatus,
    LogicalModelKey,
    ModelSpec,
    SmokeTestResult,
    infer_builtin_model_tags,
)
from sr_gui.infra.job_repository import JobRepository
from sr_gui.infra.model_smoke_test import CustomModelSmokeTester
from sr_gui.infra.sr_adapter import SrEngineAdapter

logger = logging.getLogger("sr_gui.core.model_catalog")

_ACTIVE_IMAGE_STATUSES = frozenset(
    {
        ImageTaskStatus.SCANNING,
        ImageTaskStatus.RUNNING,
        ImageTaskStatus.PAUSING,
        ImageTaskStatus.CANCELLING,
    }
)
_ACTIVE_VIDEO_STATUSES = frozenset(
    {
        VideoTaskStatus.PROBING,
        VideoTaskStatus.RUNNING,
        VideoTaskStatus.PAUSING,
        VideoTaskStatus.CONCATENATING,
        VideoTaskStatus.CANCELLING,
    }
)


@dataclass(frozen=True)
class ModelCatalogSnapshot:
    """Point-in-time snapshot of built-in and custom model readiness."""

    models: tuple[ModelSpec, ...]
    ready_builtin_count: int
    total_builtin_count: int
    ready_custom_count: int
    nested_dir_hint: str = ""
    models_dir_valid: bool = False


def _model_files_exist(base_dir: Path, model_dir: str, file_name: str) -> bool:
    if not file_name:
        return False
    target_dir = Path(model_dir) if Path(model_dir).is_absolute() else base_dir / model_dir
    param_path = target_dir / f"{file_name}.param"
    bin_path = target_dir / f"{file_name}.bin"
    return param_path.is_file() and bin_path.is_file()


def _dir_contains_models(directory: Path, known_subdirs: set[str]) -> bool:
    try:
        entries = list(directory.iterdir())
    except OSError:
        return False
    for entry in entries:
        if entry.is_file() and entry.suffix.lower() == ".param":
            return True
        if entry.is_dir() and entry.name in known_subdirs:
            return True
    return False


def detect_nested_models_dir(models_dir: Path, known_subdirs: set[str]) -> str:
    """Detect a single nested wrapper directory such as ``sr-ncnn-vulkan-models-main``."""
    if not models_dir.is_dir():
        return ""
    if _dir_contains_models(models_dir, known_subdirs):
        return ""
    try:
        child_dirs = [entry for entry in models_dir.iterdir() if entry.is_dir()]
    except OSError:
        return ""
    if len(child_dirs) == 1 and _dir_contains_models(child_dirs[0], known_subdirs):
        return str(child_dirs[0])
    return ""


class ModelCatalogService:
    """Catalog service uniting upstream built-ins and validated custom models."""

    def __init__(
        self,
        config_store: ConfigStore,
        engine_adapter: SrEngineAdapter,
        repository: JobRepository,
        smoke_tester: CustomModelSmokeTester,
    ) -> None:
        self._config_store = config_store
        self._engine_adapter = engine_adapter
        self._repository = repository
        self._smoke_tester = smoke_tester
        self._remote_tags_provider: Callable[[ModelSpec], tuple[str, ...]] | None = None
        self._lock = threading.RLock()
        self._snapshot = ModelCatalogSnapshot(
            models=(),
            ready_builtin_count=0,
            total_builtin_count=0,
            ready_custom_count=0,
        )

    def set_remote_tags_provider(
        self,
        provider: Callable[[ModelSpec], tuple[str, ...]] | None,
    ) -> None:
        """Register an optional callback supplying manifest-sourced tags for models."""
        with self._lock:
            self._remote_tags_provider = provider

    def _safe_runtime_models(self) -> list[ModelSpec]:
        try:
            return self._engine_adapter.get_model_list()
        except EngineNotReadyError:
            return []

    def _evaluate_route_readiness(
        self,
        name: str,
        by_name: dict[str, ModelSpec],
        base_dir: Path,
        *,
        models_dir_ok: bool,
        visited: set[str],
    ) -> HealthStatus:
        if name in visited:
            return HealthStatus.MISSING
        visited.add(name)
        spec = by_name.get(name)
        if spec is None:
            return HealthStatus.MISSING
        if not spec.is_auto_route:
            if not models_dir_ok:
                return HealthStatus.MISSING
            exists = _model_files_exist(base_dir, spec.model_dir, spec.file_name)
            return HealthStatus.OK if exists else HealthStatus.MISSING

        if not spec.route_targets:
            return HealthStatus.MISSING
        target_statuses = [
            self._evaluate_route_readiness(
                target,
                by_name,
                base_dir,
                models_dir_ok=models_dir_ok,
                visited=visited.copy(),
            )
            for target in spec.route_targets
        ]
        if all(status == HealthStatus.OK for status in target_statuses):
            return HealthStatus.OK
        if any(status in (HealthStatus.OK, HealthStatus.WARN) for status in target_statuses):
            return HealthStatus.WARN
        return HealthStatus.MISSING

    def refresh(self) -> ModelCatalogSnapshot:
        """Refresh the model catalog snapshot from upstream metadata and disk."""
        settings = self._config_store.get_settings()
        models_dir_str = settings.models_dir.strip()
        models_dir = Path(models_dir_str) if models_dir_str else None
        models_dir_valid = bool(models_dir is not None and models_dir.is_dir())

        runtime_models = self._safe_runtime_models()
        builtin_raw = [m for m in runtime_models if m.is_builtin]
        runtime_custom_by_key = {str(m.key): m for m in runtime_models if not m.is_builtin}

        known_subdirs = {m.model_dir for m in builtin_raw if m.model_dir} | {
            "waifu2x",
            "realcugan",
            "realsr",
            "realesrgan",
        }
        nested_hint = (
            detect_nested_models_dir(models_dir, known_subdirs)
            if models_dir is not None and models_dir_valid
            else ""
        )

        by_name = {m.name: m for m in builtin_raw}
        base_dir = models_dir if models_dir is not None else Path(".")

        with self._lock:
            tag_provider = self._remote_tags_provider

        evaluated: list[ModelSpec] = []
        ready_builtin = 0
        for raw in builtin_raw:
            readiness = self._evaluate_route_readiness(
                raw.name,
                by_name,
                base_dir,
                models_dir_ok=models_dir_valid,
                visited=set(),
            )
            if readiness == HealthStatus.OK:
                ready_builtin += 1
            remote_tags = tag_provider(raw) if tag_provider is not None else ()
            tags = (
                remote_tags
                or raw.tags
                or infer_builtin_model_tags(
                    raw.name,
                    raw.model_dir,
                    raw.engine,
                    noise=raw.noise,
                    is_auto_route=raw.is_auto_route,
                )
            )
            evaluated.append(replace(raw, readiness=readiness, tags=tags))

        ready_custom = 0
        for custom in self._config_store.get_custom_models():
            key_str = str(custom.key)
            rt = runtime_custom_by_key.get(key_str)
            exists = _model_files_exist(Path(custom.model_dir), "", custom.file_name)
            readiness = HealthStatus.OK if exists else HealthStatus.MISSING
            if readiness == HealthStatus.OK:
                ready_custom += 1
            custom_spec = ModelSpec(
                key=custom.key,
                name=custom.cpp_model_name,
                display_name=custom.display_name,
                engine=custom.engine,
                model_dir=custom.model_dir,
                file_name=custom.file_name,
                scale=custom.scale,
                noise=custom.noise,
                prepadding=custom.prepadding,
                is_builtin=False,
                is_auto_route=False,
                route_targets=(),
                index=rt.index if rt is not None else -1,
                tta_index=rt.tta_index if rt is not None else -1,
                readiness=readiness,
                tags=custom.tags,
            )
            remote_custom_tags = tag_provider(custom_spec) if tag_provider is not None else ()
            if remote_custom_tags:
                custom_spec = replace(custom_spec, tags=remote_custom_tags)
            evaluated.append(custom_spec)

        snapshot = ModelCatalogSnapshot(
            models=tuple(evaluated),
            ready_builtin_count=ready_builtin,
            total_builtin_count=len(builtin_raw),
            ready_custom_count=ready_custom,
            nested_dir_hint=nested_hint,
            models_dir_valid=models_dir_valid,
        )
        with self._lock:
            self._snapshot = snapshot
        return snapshot

    @property
    def snapshot(self) -> ModelCatalogSnapshot:
        """Return the last computed catalog snapshot."""
        with self._lock:
            return self._snapshot

    def list_models(
        self,
        *,
        for_video: bool = False,
        engine: str | None = None,
        only_ready: bool = False,
    ) -> list[ModelSpec]:
        """List models filtered for UI selectors or task execution."""
        with self._lock:
            models = list(self._snapshot.models)
        result: list[ModelSpec] = []
        for spec in models:
            if for_video and spec.is_auto_route:
                continue
            if engine is not None and spec.engine != engine:
                continue
            if only_ready and spec.readiness == HealthStatus.MISSING:
                continue
            result.append(spec)
        return result

    def group_models(self, *, for_video: bool = False) -> dict[str, list[ModelSpec]]:
        """Group catalog entries by authoritative upstream metadata and ``Custom``."""
        groups: dict[str, list[ModelSpec]] = {}
        for spec in self.list_models(for_video=for_video):
            if not spec.is_builtin:
                group_name = "Custom"
            elif spec.model_dir:
                group_name = f"{spec.engine}/{spec.model_dir}"
            else:
                group_name = spec.engine
            groups.setdefault(group_name, []).append(spec)
        return groups

    def get_model(self, model_key: str | LogicalModelKey) -> ModelSpec | None:
        """Look up a ``ModelSpec`` by logical key."""
        target = str(model_key)
        with self._lock:
            for spec in self._snapshot.models:
                if str(spec.key) == target:
                    return spec
        return None

    def resolve_model_index(self, model_key: str | LogicalModelKey, *, tta: bool = False) -> int:
        """Resolve ``(model_key, tta)`` to a runtime ``sr-vulkan`` model index."""
        spec = self.get_model(model_key)
        if spec is None:
            raise DomainError(f"Model not found: {model_key}", code="model_not_found")
        if spec.readiness == HealthStatus.MISSING:
            raise DomainError(
                f"Model files are missing for {spec.display_name}",
                code="model_missing_files",
            )
        if spec.index <= 0:
            raise DomainError(
                f"Model {spec.display_name} is not registered in the engine",
                code="model_not_registered",
            )
        if tta:
            return spec.tta_index if spec.tta_index > 0 else spec.index + 1
        return spec.index

    def _validate_custom_files(self, spec: CustomModelSpec) -> None:
        if not _model_files_exist(Path(spec.model_dir), "", spec.file_name):
            raise DomainError(
                f"Missing {spec.file_name}.param or {spec.file_name}.bin in {spec.model_dir}",
                code="model_missing_files",
            )

    def register_custom_model(
        self,
        spec: CustomModelSpec,
        *,
        timeout_s: float = 30.0,
    ) -> tuple[CustomModelSpec, SmokeTestResult]:
        """Validate a custom model via CPU smoke test, hot-register, and persist it."""
        self._validate_custom_files(spec)
        smoke = self._smoke_tester.run(spec, timeout_s=timeout_s)
        if not smoke.ok:
            return spec, smoke

        self._engine_adapter.register_custom_model(spec)
        existing = self._config_store.get_custom_models()
        existing = [m for m in existing if m.id != spec.id]
        existing.append(spec)
        self._config_store.save_custom_models(existing)
        self.refresh()
        return spec, smoke

    def update_custom_model(
        self,
        spec: CustomModelSpec,
        *,
        timeout_s: float = 30.0,
    ) -> tuple[CustomModelSpec, SmokeTestResult]:
        """Re-validate an edited custom model and update registry on success."""
        self._validate_custom_files(spec)
        smoke = self._smoke_tester.run(spec, timeout_s=timeout_s)
        if not smoke.ok:
            return spec, smoke

        self._engine_adapter.register_custom_model(spec)
        existing = self._config_store.get_custom_models()
        replaced: list[CustomModelSpec] = []
        found = False
        for item in existing:
            if item.id == spec.id:
                replaced.append(spec)
                found = True
            else:
                replaced.append(item)
        if not found:
            replaced.append(spec)
        self._config_store.save_custom_models(replaced)
        self.refresh()
        return spec, smoke

    def delete_custom_model(self, model_id: str) -> None:
        """Delete a custom model unless referenced by an actively running task."""
        target_key = str(LogicalModelKey.custom(model_id))
        for img_task in self._repository.list_image_tasks():
            if img_task.model_key == target_key and img_task.status in _ACTIVE_IMAGE_STATUSES:
                raise DomainError(
                    f"Cannot delete custom model while image task {img_task.name!r} is running",
                    code="model_in_use",
                )
        for vid_task in self._repository.list_video_tasks():
            if vid_task.model_key == target_key and vid_task.status in _ACTIVE_VIDEO_STATUSES:
                raise DomainError(
                    f"Cannot delete custom model while video task {vid_task.name!r} is running",
                    code="model_in_use",
                )

        existing = self._config_store.get_custom_models()
        remaining = [m for m in existing if m.id != model_id]
        if len(remaining) == len(existing):
            raise DomainError(f"Custom model not found: {model_id}", code="model_not_found")

        spec = self.get_model(target_key)
        if spec is not None and spec.index > 0:
            try:
                self._engine_adapter.unregister_custom_model(spec.index)
            except EngineNotReadyError:
                pass

        self._config_store.save_custom_models(remaining)
        self.refresh()
