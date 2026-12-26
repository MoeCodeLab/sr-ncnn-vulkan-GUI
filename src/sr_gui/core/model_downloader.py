"""Remote model manifest sync, single-model downloader, and extra-model auto-registration."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import logging
import os
import re
import shutil
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import quote

from sr_gui.core.config_store import ConfigStore
from sr_gui.core.model_catalog import ModelCatalogService
from sr_gui.core.update_checker import parse_semver
from sr_gui.domain.errors import DomainError
from sr_gui.domain.models import (
    VALID_ENGINES,
    CustomModelSpec,
    EngineType,
    FileDownloadTransport,
    HealthStatus,
    LogicalModelKey,
    ManifestSyncResult,
    ModelDownloadProgress,
    ModelDownloadResult,
    ModelManifest,
    ModelRemoteState,
    ModelSpec,
    RemoteModelEntry,
    RemoteModelFile,
    RemoteModelRegistration,
    normalize_model_tags,
)
from sr_gui.infra.paths import AppPaths
from sr_gui.infra.sr_adapter import EngineState, SrEngineAdapter
from sr_gui.version import MODELS_MANIFEST_URL, MODELS_RAW_BASE_URL, __version__

logger = logging.getLogger("sr_gui.core.model_downloader")

SUPPORTED_MANIFEST_SCHEMA = 1
DOWNLOAD_TMP_SUFFIX = ".sr_dl_tmp"
BACKUP_TMP_SUFFIX = ".sr_dl_bak"
DISK_HEADROOM_BYTES = 64 * 1024 * 1024
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _detect_sr_vulkan_version() -> str:
    try:
        return importlib.metadata.version("sr-vulkan")
    except importlib.metadata.PackageNotFoundError:
        return ""


def _get_header_ci(headers: dict[str, str], name: str) -> str:
    lower = name.lower()
    for key, val in headers.items():
        if key.lower() == lower:
            return val
    return ""


def _validate_rel_posix_path(raw: str, *, field_name: str) -> str:
    text = str(raw or "").strip()
    if not text or "\\" in text or ":" in text or text.startswith("/"):
        raise ValueError(f"Invalid relative path for {field_name}: {raw!r}")
    pure = PurePosixPath(text)
    if pure.is_absolute() or any(part in ("", ".", "..") for part in pure.parts):
        raise ValueError(f"Unsafe relative path for {field_name}: {raw!r}")
    return pure.as_posix()


def is_allowed_model_url(url: str, *, allowed_prefix: str = MODELS_RAW_BASE_URL) -> bool:
    """Return True if ``url`` starts with the trusted official raw-content prefix."""
    return bool(url) and url.startswith(allowed_prefix)


def resolve_safe_model_path(models_dir: Path, local_path: str) -> Path:
    """Resolve ``local_path`` under ``models_dir`` while rejecting path traversal."""
    normalized = _validate_rel_posix_path(local_path, field_name="local_path")
    base_resolved = models_dir.resolve()
    candidate = (base_resolved / Path(*PurePosixPath(normalized).parts)).resolve()
    if not candidate.is_relative_to(base_resolved):
        raise ValueError(f"Resolved path escapes models_dir: {local_path!r}")
    return candidate


def model_stem_for_spec(spec: ModelSpec) -> str:
    """Return the normalized ``<model_dir>/<file_name>`` stem key for a ``ModelSpec``."""
    model_dir = spec.model_dir.strip().replace("\\", "/").strip("/")
    file_name = spec.file_name.strip().replace("\\", "/").strip("/")
    if not file_name:
        return ""
    return f"{model_dir}/{file_name}" if model_dir else file_name


def remote_custom_model_id(stem: str) -> str:
    """Derive a deterministic custom-model ID for a registerable remote model stem."""
    normalized = _validate_rel_posix_path(stem, field_name="model stem")
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:12]
    return f"remote_{digest}"


def _parse_registration(stem: str, raw_reg: Any) -> RemoteModelRegistration | None:
    if raw_reg is None:
        return None
    if not isinstance(raw_reg, dict):
        raise ValueError(f"Manifest 'register' for {stem!r} must be an object")
    engine_raw = str(raw_reg.get("engine", "")).strip().lower()
    if engine_raw not in VALID_ENGINES:
        raise ValueError(f"Invalid register engine for {stem!r}: {engine_raw!r}")
    scale = int(raw_reg.get("scale", 0))
    if scale < 1 or scale > 8:
        raise ValueError(f"Invalid register scale for {stem!r}: {scale}")
    prepadding = int(raw_reg.get("prepadding", -1))
    if prepadding < -1:
        raise ValueError(f"Invalid register prepadding for {stem!r}: {prepadding}")
    noise = int(raw_reg.get("noise", -1))
    if noise < -1:
        raise ValueError(f"Invalid register noise for {stem!r}: {noise}")
    display_name = str(raw_reg.get("display_name", "") or "").strip() or PurePosixPath(stem).name
    min_ver = str(raw_reg.get("min_sr_vulkan_version", "") or "").strip()
    tags = normalize_model_tags(raw_reg.get("tags"))
    engine: EngineType = engine_raw  # type: ignore[assignment]
    return RemoteModelRegistration(
        display_name=display_name,
        engine=engine,
        scale=scale,
        prepadding=prepadding,
        noise=noise,
        min_sr_vulkan_version=min_ver,
        tags=tags,
    )


def parse_model_manifest(payload: dict[str, Any], *, etag: str = "") -> ModelManifest:
    """Parse and strictly validate a remote ``manifest.json`` dictionary."""
    schema_version = int(payload.get("schema_version", 0) or 0)
    if schema_version != SUPPORTED_MANIFEST_SCHEMA:
        raise ValueError(f"Unsupported manifest schema_version: {schema_version}")

    raw_models = payload.get("models")
    if not isinstance(raw_models, dict):
        raise ValueError("Manifest 'models' field must be an object")

    models: dict[str, RemoteModelEntry] = {}
    for raw_stem, raw_entry in raw_models.items():
        stem = _validate_rel_posix_path(str(raw_stem), field_name="model stem")
        if not isinstance(raw_entry, dict):
            raise ValueError(f"Manifest entry for {stem!r} must be an object")
        version = int(raw_entry.get("version", 1) or 1)
        if version < 1:
            raise ValueError(f"Invalid version for {stem!r}: {version}")
        raw_files = raw_entry.get("files")
        if not isinstance(raw_files, list) or not raw_files:
            raise ValueError(f"Manifest entry for {stem!r} must contain non-empty 'files'")

        parsed_files: list[RemoteModelFile] = []
        computed_total = 0
        for item in raw_files:
            if not isinstance(item, dict):
                raise ValueError(f"File entry in {stem!r} must be an object")
            repo_path = _validate_rel_posix_path(
                str(item.get("repo_path", "")), field_name="repo_path"
            )
            local_path = _validate_rel_posix_path(
                str(item.get("local_path", "")), field_name="local_path"
            )
            size = int(item.get("size", -1))
            if size < 0:
                raise ValueError(f"Invalid file size for {local_path!r}: {size}")
            sha256 = str(item.get("sha256", "")).strip().lower()
            if not _SHA256_RE.match(sha256):
                raise ValueError(f"Invalid sha256 for {local_path!r}")
            computed_total += size
            parsed_files.append(
                RemoteModelFile(
                    repo_path=repo_path,
                    local_path=local_path,
                    size=size,
                    sha256=sha256,
                )
            )

        registration = _parse_registration(stem, raw_entry.get("register"))
        entry_tags = normalize_model_tags(raw_entry.get("tags"))
        if not entry_tags and registration is not None:
            entry_tags = registration.tags
        total_size = int(raw_entry.get("total_size", computed_total) or computed_total)
        models[stem] = RemoteModelEntry(
            stem=stem,
            version=version,
            total_size=max(total_size, computed_total),
            files=tuple(parsed_files),
            tags=entry_tags,
            register=registration,
        )

    return ModelManifest(
        schema_version=schema_version,
        catalog_version=str(payload.get("catalog_version", "") or ""),
        generated_at=str(payload.get("generated_at", "") or ""),
        models_root=str(payload.get("models_root", "models") or "models"),
        models=models,
        etag=etag,
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


@dataclass(frozen=True)
class ModelRemoteSummary:
    """Computed UI projection summarizing a model's remote state and byte sizes."""

    state: ModelRemoteState
    total_size: int = 0
    pending_size: int = 0
    remote_version: int = 0
    missing_targets: int = 0
    outdated_targets: int = 0
    total_targets: int = 0
    is_remote_extra: bool = False
    needs_registration: bool = False


class ModelDownloadService:
    """Synchronizes official model metadata and downloads/registers individual models."""

    def __init__(
        self,
        *,
        paths: AppPaths,
        config_store: ConfigStore,
        model_catalog: ModelCatalogService,
        engine_adapter: SrEngineAdapter,
        transport: FileDownloadTransport,
        manifest_url: str = MODELS_MANIFEST_URL,
        raw_base_url: str = MODELS_RAW_BASE_URL,
        sr_vulkan_version: str | None = None,
    ) -> None:
        self._paths = paths
        self._config_store = config_store
        self._model_catalog = model_catalog
        self._engine_adapter = engine_adapter
        self._transport = transport
        self._manifest_url = manifest_url
        self._raw_base_url = raw_base_url if raw_base_url.endswith("/") else f"{raw_base_url}/"
        self._sr_vulkan_version = (
            _detect_sr_vulkan_version() if sr_vulkan_version is None else sr_vulkan_version
        )

        self._lock = threading.RLock()
        self._download_lock = threading.Lock()
        self._cancel_event = threading.Event()
        self._active_model_key: str = ""
        self._manifest: ModelManifest | None = None
        self._checksum_cache: dict[str, dict[str, Any]] = {}

        self._load_cached_manifest()
        self._load_checksum_cache()
        self._model_catalog.set_remote_tags_provider(self.resolve_remote_tags)

    @property
    def manifest(self) -> ModelManifest | None:
        """Return the currently loaded remote model manifest, if any."""
        with self._lock:
            return self._manifest

    @property
    def active_model_key(self) -> str:
        """Return the logical key of the model currently being downloaded, or empty."""
        with self._lock:
            return self._active_model_key

    @property
    def is_downloading(self) -> bool:
        """Return True while a model download is actively running."""
        with self._lock:
            return bool(self._active_model_key)

    def cancel_active_download(self) -> None:
        """Signal the active download (if any) to abort promptly."""
        self._cancel_event.set()

    def _load_cached_manifest(self) -> None:
        cache_path = self._paths.model_manifest_cache_file
        if not cache_path.is_file():
            return
        try:
            wrapper = json.loads(cache_path.read_text(encoding="utf-8"))
            if not isinstance(wrapper, dict):
                return
            payload = wrapper.get("payload")
            etag = str(wrapper.get("etag", "") or "")
            if isinstance(payload, dict):
                self._manifest = parse_model_manifest(payload, etag=etag)
        except Exception as exc:
            logger.warning("Ignoring corrupt model manifest cache %s: %s", cache_path, exc)

    def _save_cached_manifest(self, payload: dict[str, Any], etag: str) -> None:
        try:
            _atomic_write_json(
                self._paths.model_manifest_cache_file,
                {"etag": etag, "payload": payload},
            )
        except OSError as exc:
            logger.warning("Failed to persist model manifest cache: %s", exc)

    def _load_checksum_cache(self) -> None:
        state_path = self._paths.model_checksum_state_file
        if not state_path.is_file():
            return
        try:
            raw = json.loads(state_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                self._checksum_cache = {str(k): v for k, v in raw.items() if isinstance(v, dict)}
        except Exception as exc:
            logger.warning("Ignoring corrupt model checksum cache %s: %s", state_path, exc)

    def _save_checksum_cache(self) -> None:
        with self._lock:
            snapshot = dict(self._checksum_cache)
        try:
            _atomic_write_json(self._paths.model_checksum_state_file, snapshot)
        except OSError as exc:
            logger.warning("Failed to persist model checksum cache: %s", exc)

    def _record_file_checksum(self, path: Path, sha256: str) -> None:
        try:
            st = path.stat()
        except OSError:
            return
        key = str(path.resolve())
        with self._lock:
            self._checksum_cache[key] = {
                "size": int(st.st_size),
                "mtime_ns": int(st.st_mtime_ns),
                "sha256": sha256.lower(),
            }

    def _get_cached_sha256(self, path: Path, st: os.stat_result) -> str | None:
        key = str(path.resolve())
        with self._lock:
            cached = self._checksum_cache.get(key)
        if cached is None:
            return None
        if int(cached.get("size", -1)) == int(st.st_size) and int(
            cached.get("mtime_ns", -1)
        ) == int(st.st_mtime_ns):
            sha = str(cached.get("sha256", "")).lower()
            if _SHA256_RE.match(sha):
                return sha
        return None

    def _check_local_file_status(
        self,
        models_dir: Path,
        file_spec: RemoteModelFile,
        *,
        compute_missing_hash: bool = False,
    ) -> str:
        """Return ``'missing'``, ``'outdated'``, or ``'ready'`` for a single file."""
        try:
            target = resolve_safe_model_path(models_dir, file_spec.local_path)
        except ValueError:
            return "missing"
        if not target.is_file():
            return "missing"
        try:
            st = target.stat()
        except OSError:
            return "missing"
        if int(st.st_size) != file_spec.size:
            return "outdated"
        cached_sha = self._get_cached_sha256(target, st)
        if cached_sha is not None:
            return "ready" if cached_sha == file_spec.sha256 else "outdated"
        if not compute_missing_hash:
            return "ready"
        try:
            actual_sha = _sha256_file(target)
        except OSError:
            return "missing"
        self._record_file_checksum(target, actual_sha)
        return "ready" if actual_sha == file_spec.sha256 else "outdated"

    def verify_local_checksums(self) -> None:
        """Hash any existing local manifest files missing from the checksum cache."""
        manifest = self.manifest
        models_dir = self._configured_models_dir()
        if manifest is None or models_dir is None:
            return
        dirty = False
        for entry in manifest.models.values():
            for file_spec in entry.files:
                try:
                    target = resolve_safe_model_path(models_dir, file_spec.local_path)
                except ValueError:
                    continue
                if not target.is_file():
                    continue
                try:
                    st = target.stat()
                except OSError:
                    continue
                if int(st.st_size) != file_spec.size:
                    continue
                if self._get_cached_sha256(target, st) is not None:
                    continue
                try:
                    actual_sha = _sha256_file(target)
                except OSError:
                    continue
                self._record_file_checksum(target, actual_sha)
                dirty = True
        if dirty:
            self._save_checksum_cache()

    def sync_manifest(
        self,
        *,
        timeout_s: float = 15.0,
        force: bool = False,
        verify_local: bool = True,
    ) -> ManifestSyncResult:
        """Fetch the official ``manifest.json`` with ETag caching and validate it."""
        if not is_allowed_model_url(self._manifest_url, allowed_prefix=self._raw_base_url):
            return ManifestSyncResult(
                ok=False,
                manifest=self.manifest,
                from_cache=self.manifest is not None,
                error="Blocked untrusted manifest URL",
            )

        cached = self.manifest
        headers: dict[str, str] = {
            "Accept": "application/json",
            "User-Agent": f"sr-ncnn-vulkan-GUI/{__version__}",
        }
        if not force and cached is not None and cached.etag:
            headers["If-None-Match"] = cached.etag

        try:
            response = self._transport.get(self._manifest_url, headers=headers, timeout_s=timeout_s)
        except Exception as exc:
            return ManifestSyncResult(
                ok=False,
                manifest=cached,
                from_cache=cached is not None,
                error=f"Manifest fetch failed: {exc}",
            )

        if response.error or response.status_code == 0:
            return ManifestSyncResult(
                ok=False,
                manifest=cached,
                from_cache=cached is not None,
                error=response.error or "Network error while fetching model manifest",
            )

        if response.status_code == 304 and cached is not None:
            if verify_local:
                self.verify_local_checksums()
            return ManifestSyncResult(ok=True, manifest=cached, from_cache=True)

        if response.status_code >= 400:
            return ManifestSyncResult(
                ok=False,
                manifest=cached,
                from_cache=cached is not None,
                error=f"Model manifest returned HTTP {response.status_code}",
            )

        try:
            payload = json.loads(response.body.decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("Manifest JSON root must be an object")
            new_etag = _get_header_ci(response.headers, "ETag")
            parsed = parse_model_manifest(payload, etag=new_etag)
        except Exception as exc:
            return ManifestSyncResult(
                ok=False,
                manifest=cached,
                from_cache=cached is not None,
                error=f"Invalid model manifest: {exc}",
            )

        with self._lock:
            self._manifest = parsed
        self._save_cached_manifest(payload, parsed.etag)
        if verify_local:
            self.verify_local_checksums()
        return ManifestSyncResult(ok=True, manifest=parsed, from_cache=False)

    def _configured_models_dir(self) -> Path | None:
        raw = self._config_store.get_settings().models_dir.strip()
        if not raw:
            return None
        path = Path(raw)
        return path if path.is_dir() else None

    def _builtin_stems(self) -> set[str]:
        return {
            stem
            for spec in self._model_catalog.snapshot.models
            if spec.is_builtin and not spec.is_auto_route and (stem := model_stem_for_spec(spec))
        }

    def _custom_remote_entry_by_id(self, manifest: ModelManifest) -> dict[str, RemoteModelEntry]:
        mapping: dict[str, RemoteModelEntry] = {}
        for stem, entry in manifest.models.items():
            if entry.register is not None:
                mapping[remote_custom_model_id(stem)] = entry
        return mapping

    def _custom_spec_matches_entry(
        self,
        spec: ModelSpec,
        entry: RemoteModelEntry,
        models_dir: Path | None,
    ) -> bool:
        if spec.is_builtin:
            return False
        if spec.key.identifier == remote_custom_model_id(entry.stem):
            return True
        if models_dir is None:
            return False
        stem_pure = PurePosixPath(entry.stem)
        parent_rel = stem_pure.parent.as_posix()
        expected_dir = (
            models_dir.resolve()
            if parent_rel in ("", ".")
            else (models_dir.resolve() / Path(*stem_pure.parent.parts)).resolve()
        )
        try:
            actual_dir = Path(spec.model_dir).resolve()
        except OSError:
            return False
        return actual_dir == expected_dir and spec.file_name == stem_pure.name

    def _find_remote_entry_for_custom(
        self,
        spec: ModelSpec,
        manifest: ModelManifest,
    ) -> RemoteModelEntry | None:
        if spec.is_builtin:
            return None
        by_id = self._custom_remote_entry_by_id(manifest)
        direct = by_id.get(spec.key.identifier)
        if direct is not None:
            return direct
        models_dir = self._configured_models_dir()
        for entry in manifest.models.values():
            if entry.register is not None and self._custom_spec_matches_entry(
                spec, entry, models_dir
            ):
                return entry
        return None

    def _build_virtual_extra_spec(self, entry: RemoteModelEntry) -> ModelSpec:
        assert entry.register is not None
        custom_id = remote_custom_model_id(entry.stem)
        pure = PurePosixPath(entry.stem)
        parent_dir = "" if pure.parent.as_posix() in ("", ".") else pure.parent.as_posix()
        return ModelSpec(
            key=LogicalModelKey.custom(custom_id),
            name=f"custom_{custom_id}",
            display_name=entry.register.display_name,
            engine=entry.register.engine,
            model_dir=parent_dir,
            file_name=pure.name,
            scale=entry.register.scale,
            noise=entry.register.noise,
            prepadding=entry.register.prepadding,
            is_builtin=False,
            is_auto_route=False,
            route_targets=(),
            index=-1,
            tta_index=-1,
            readiness=HealthStatus.MISSING,
            tags=entry.tags or entry.register.tags,
        )

    def resolve_remote_tags(self, spec: ModelSpec) -> tuple[str, ...]:
        """Return manifest-sourced tags for ``spec``, or empty tuple when unavailable."""
        manifest = self.manifest
        if manifest is None:
            return ()
        if not spec.is_builtin:
            entry = self._find_remote_entry_for_custom(spec, manifest)
            if entry is None:
                return ()
            return entry.tags or (entry.register.tags if entry.register is not None else ())
        if not spec.is_auto_route:
            entry = manifest.models.get(model_stem_for_spec(spec))
            return entry.tags if entry is not None else ()

        # For auto-route models, aggregate tags from underlying route targets + "auto".
        collected: list[str] = []
        for entry in self._resolve_target_entries(spec, manifest):
            collected.extend(entry.tags)
        if not collected:
            return ()
        if spec.name.upper().startswith("JANAI_AUTO_"):
            collected = [t for t in collected if t != "grayscale"]
        collected.append("auto")
        return normalize_model_tags(collected)

    def list_extra_model_specs(self) -> list[ModelSpec]:
        """List remote manifest models with registration metadata not yet in the catalog."""
        manifest = self.manifest
        if manifest is None:
            return []
        builtin_stems = self._builtin_stems()
        existing_custom = [m for m in self._model_catalog.snapshot.models if not m.is_builtin]
        models_dir = self._configured_models_dir()

        extras: list[ModelSpec] = []
        for stem, entry in manifest.models.items():
            if entry.register is None:
                continue
            if stem in builtin_stems:
                continue
            if any(
                self._custom_spec_matches_entry(custom_spec, entry, models_dir)
                for custom_spec in existing_custom
            ):
                continue
            extras.append(self._build_virtual_extra_spec(entry))
        return extras

    def _resolve_target_entries(
        self,
        spec: ModelSpec,
        manifest: ModelManifest,
    ) -> list[RemoteModelEntry]:
        if not spec.is_builtin:
            entry = self._find_remote_entry_for_custom(spec, manifest)
            return [entry] if entry is not None else []
        if not spec.is_auto_route:
            stem = model_stem_for_spec(spec)
            entry = manifest.models.get(stem)
            return [entry] if entry is not None else []

        entries: list[RemoteModelEntry] = []
        seen_stems: set[str] = set()
        for target_name in spec.route_targets:
            target_spec = self._model_catalog.get_model(LogicalModelKey.builtin(target_name))
            if target_spec is None or target_spec.is_auto_route:
                continue
            stem = model_stem_for_spec(target_spec)
            if not stem or stem in seen_stems:
                continue
            entry = manifest.models.get(stem)
            if entry is not None:
                seen_stems.add(stem)
                entries.append(entry)
        return entries

    def get_model_summary(self, spec: ModelSpec) -> ModelRemoteSummary:
        """Compute non-blocking remote state and byte sizes for UI table rendering."""
        is_active = self.active_model_key == str(spec.key)
        manifest = self.manifest

        if not spec.is_builtin:
            if manifest is None:
                return ModelRemoteSummary(state="downloading" if is_active else "unknown")
            entry = self._find_remote_entry_for_custom(spec, manifest)
            if entry is None:
                return ModelRemoteSummary(state="unknown")
            is_registered = self._model_catalog.get_model(spec.key) is not None
            models_dir = self._configured_models_dir()
            if models_dir is None:
                state: ModelRemoteState = "downloading" if is_active else "not_downloaded"
                return ModelRemoteSummary(
                    state=state,
                    total_size=entry.total_size,
                    pending_size=entry.total_size,
                    remote_version=entry.version,
                    missing_targets=1,
                    total_targets=1,
                    is_remote_extra=True,
                    needs_registration=not is_registered,
                )
            statuses = [
                self._check_local_file_status(models_dir, f, compute_missing_hash=False)
                for f in entry.files
            ]
            has_missing = any(st == "missing" for st in statuses)
            has_outdated = any(st == "outdated" for st in statuses)
            if is_active:
                resolved_extra: ModelRemoteState = "downloading"
            elif not is_registered or has_missing:
                resolved_extra = "not_downloaded"
            elif has_outdated:
                resolved_extra = "update_available"
            else:
                resolved_extra = "ready"
            return ModelRemoteSummary(
                state=resolved_extra,
                total_size=entry.total_size,
                pending_size=entry.total_size if (has_missing or has_outdated) else 0,
                remote_version=entry.version,
                missing_targets=1 if has_missing else 0,
                outdated_targets=1 if (not has_missing and has_outdated) else 0,
                total_targets=1,
                is_remote_extra=True,
                needs_registration=not is_registered,
            )

        if manifest is None:
            if is_active:
                return ModelRemoteSummary(state="downloading")
            fallback_state: ModelRemoteState = (
                "ready" if spec.readiness == HealthStatus.OK else "not_downloaded"
            )
            return ModelRemoteSummary(state=fallback_state)

        entries = self._resolve_target_entries(spec, manifest)
        if not entries:
            return ModelRemoteSummary(state="downloading" if is_active else "unknown")

        models_dir = self._configured_models_dir()
        total_size = sum(entry.total_size for entry in entries)
        pending_size = 0
        missing_targets = 0
        outdated_targets = 0
        max_version = max(entry.version for entry in entries)

        for entry in entries:
            if models_dir is None:
                missing_targets += 1
                pending_size += entry.total_size
                continue
            statuses = [
                self._check_local_file_status(models_dir, f, compute_missing_hash=False)
                for f in entry.files
            ]
            if any(st == "missing" for st in statuses):
                missing_targets += 1
                pending_size += entry.total_size
            elif any(st == "outdated" for st in statuses):
                outdated_targets += 1
                pending_size += entry.total_size

        if is_active:
            resolved_state: ModelRemoteState = "downloading"
        elif missing_targets > 0:
            resolved_state = "not_downloaded"
        elif outdated_targets > 0:
            resolved_state = "update_available"
        else:
            resolved_state = "ready"

        return ModelRemoteSummary(
            state=resolved_state,
            total_size=total_size,
            pending_size=pending_size,
            remote_version=max_version,
            missing_targets=missing_targets,
            outdated_targets=outdated_targets,
            total_targets=len(entries),
        )

    def _build_file_url(self, repo_path: str) -> str:
        encoded = "/".join(quote(part, safe="") for part in PurePosixPath(repo_path).parts)
        url = f"{self._raw_base_url}{encoded}"
        if not is_allowed_model_url(url, allowed_prefix=self._raw_base_url):
            raise ValueError(f"Blocked untrusted download URL: {url}")
        return url

    def _entry_needs_download(self, models_dir: Path, entry: RemoteModelEntry) -> tuple[bool, bool]:
        """Return ``(needs_download, has_existing_file)`` for a single entry."""
        has_existing = False
        needs_download = False
        for file_spec in entry.files:
            status = self._check_local_file_status(models_dir, file_spec, compute_missing_hash=True)
            if status != "missing":
                has_existing = True
            if status != "ready":
                needs_download = True
        return needs_download, has_existing

    def _check_min_sr_vulkan_version(self, min_version: str) -> str:
        """Return an error string if runtime ``sr-vulkan`` is known to be older than required."""
        if not min_version or not self._sr_vulkan_version:
            return ""
        req = parse_semver(min_version)
        cur = parse_semver(self._sr_vulkan_version)
        if req is not None and cur is not None and cur < req:
            return (
                f"This model requires sr-vulkan >= {min_version} "
                f"(installed: {self._sr_vulkan_version})"
            )
        return ""

    def _build_custom_spec_for_entry(
        self,
        models_dir: Path,
        entry: RemoteModelEntry,
        *,
        existing_id: str | None = None,
    ) -> CustomModelSpec:
        assert entry.register is not None
        first_dst = resolve_safe_model_path(models_dir, entry.files[0].local_path)
        stem_name = PurePosixPath(entry.stem).name
        return CustomModelSpec(
            id=existing_id or remote_custom_model_id(entry.stem),
            display_name=entry.register.display_name,
            model_dir=str(first_dst.parent),
            file_name=stem_name,
            engine=entry.register.engine,
            scale=entry.register.scale,
            prepadding=entry.register.prepadding,
            noise=entry.register.noise,
            tags=entry.tags or entry.register.tags,
        )

    def _resolve_download_subject(
        self,
        key_str: str,
        manifest: ModelManifest,
    ) -> tuple[ModelSpec | None, RemoteModelEntry | None, bool]:
        """Return ``(spec, remote_extra_entry, is_already_registered)`` for ``key_str``."""
        catalog_spec = self._model_catalog.get_model(key_str)
        if catalog_spec is not None:
            if catalog_spec.is_builtin:
                return catalog_spec, None, True
            remote_entry = self._find_remote_entry_for_custom(catalog_spec, manifest)
            return catalog_spec, remote_entry, True

        try:
            parsed_key = LogicalModelKey.parse(key_str)
        except ValueError:
            return None, None, False

        if parsed_key.is_custom:
            by_id = self._custom_remote_entry_by_id(manifest)
            entry = by_id.get(parsed_key.identifier)
            if entry is not None:
                return self._build_virtual_extra_spec(entry), entry, False
        return None, None, False

    def download_model(
        self,
        model_key: str | LogicalModelKey,
        *,
        on_progress: Callable[[ModelDownloadProgress], None] | None = None,
        timeout_s: float = 30.0,
    ) -> ModelDownloadResult:
        """Download or update a built-in model, or download and register a remote extra model."""
        key_str = str(model_key)
        models_dir = self._configured_models_dir()
        if models_dir is None:
            catalog_spec = self._model_catalog.get_model(key_str)
            display = catalog_spec.display_name if catalog_spec is not None else key_str
            return ModelDownloadResult(
                model_key=key_str,
                display_name=display,
                status="error",
                error="Please configure a valid models directory in Settings first",
                error_code="models_dir_not_set",
            )

        if not self._download_lock.acquire(blocking=False):
            return ModelDownloadResult(
                model_key=key_str,
                display_name=key_str,
                status="error",
                error="Another model download is already in progress",
                error_code="download_busy",
            )

        try:
            self._cancel_event.clear()
            with self._lock:
                self._active_model_key = key_str

            manifest = self.manifest
            if manifest is None:
                sync_res = self.sync_manifest(verify_local=False)
                if not sync_res.ok or sync_res.manifest is None:
                    return ModelDownloadResult(
                        model_key=key_str,
                        display_name=key_str,
                        status="error",
                        error=sync_res.error or "Failed to load model manifest",
                        error_code="manifest_unavailable",
                    )
                manifest = sync_res.manifest

            spec, remote_extra_entry, is_registered = self._resolve_download_subject(
                key_str, manifest
            )
            if spec is None:
                return ModelDownloadResult(
                    model_key=key_str,
                    display_name=key_str,
                    status="error",
                    error=f"Model not found: {key_str}",
                    error_code="model_not_found",
                )
            if not spec.is_builtin and remote_extra_entry is None:
                return ModelDownloadResult(
                    model_key=key_str,
                    display_name=spec.display_name,
                    status="error",
                    error="Custom models cannot be downloaded from the official repository",
                    error_code="custom_model",
                )

            if remote_extra_entry is not None and remote_extra_entry.register is not None:
                ver_err = self._check_min_sr_vulkan_version(
                    remote_extra_entry.register.min_sr_vulkan_version
                )
                if ver_err:
                    return ModelDownloadResult(
                        model_key=key_str,
                        display_name=spec.display_name,
                        status="error",
                        error=ver_err,
                        error_code="sr_vulkan_version_too_old",
                    )

            entries = (
                [remote_extra_entry]
                if remote_extra_entry is not None
                else self._resolve_target_entries(spec, manifest)
            )
            if not entries:
                return ModelDownloadResult(
                    model_key=key_str,
                    display_name=spec.display_name,
                    status="error",
                    error=f"Model {spec.display_name} is not listed in the remote manifest",
                    error_code="manifest_entry_missing",
                )

            pending_entries: list[RemoteModelEntry] = []
            will_overwrite = False
            for entry in entries:
                needs_dl, has_existing = self._entry_needs_download(models_dir, entry)
                if needs_dl:
                    pending_entries.append(entry)
                    if has_existing:
                        will_overwrite = True

            needs_register_action = remote_extra_entry is not None and (
                not is_registered or bool(pending_entries)
            )

            if not pending_entries and not needs_register_action:
                self._save_checksum_cache()
                return ModelDownloadResult(
                    model_key=key_str,
                    display_name=spec.display_name,
                    status="completed",
                    downloaded_files=0,
                    bytes_downloaded=0,
                )

            if (will_overwrite or needs_register_action) and (
                self._engine_adapter.state == EngineState.BUSY
            ):
                return ModelDownloadResult(
                    model_key=key_str,
                    display_name=spec.display_name,
                    status="error",
                    error="Cannot update or register a model while an upscaling task is running",
                    error_code="engine_busy",
                )

            total_bytes = sum(entry.total_size for entry in pending_entries)
            if total_bytes > 0:
                try:
                    free_bytes = shutil.disk_usage(models_dir).free
                except OSError:
                    free_bytes = total_bytes + DISK_HEADROOM_BYTES
                if free_bytes < total_bytes + DISK_HEADROOM_BYTES:
                    return ModelDownloadResult(
                        model_key=key_str,
                        display_name=spec.display_name,
                        status="error",
                        error="Insufficient free disk space in models directory",
                        error_code="insufficient_disk_space",
                    )

            total_files = sum(len(entry.files) for entry in pending_entries)
            completed_bytes = 0
            completed_files = 0
            file_cursor = 0
            headers = {"User-Agent": f"sr-ncnn-vulkan-GUI/{__version__}"}
            newly_written_paths: list[Path] = []
            backup_pairs: list[tuple[Path, Path]] = []

            for entry in pending_entries:
                staged_pairs: list[tuple[Path, Path, RemoteModelFile]] = []
                try:
                    for file_spec in entry.files:
                        file_cursor += 1
                        if self._cancel_event.is_set():
                            return ModelDownloadResult(
                                model_key=key_str,
                                display_name=spec.display_name,
                                status="cancelled",
                                downloaded_files=completed_files,
                                bytes_downloaded=completed_bytes,
                            )

                        dst_path = resolve_safe_model_path(models_dir, file_spec.local_path)
                        dst_path.parent.mkdir(parents=True, exist_ok=True)
                        tmp_path = dst_path.with_name(f"{dst_path.name}{DOWNLOAD_TMP_SUFFIX}")
                        url = self._build_file_url(file_spec.repo_path)

                        base_completed = completed_bytes
                        cur_idx = file_cursor
                        cur_name = Path(file_spec.local_path).name

                        def _emit_file_progress(
                            received: int,
                            _file_total: int,
                            *,
                            _base: int = base_completed,
                            _idx: int = cur_idx,
                            _name: str = cur_name,
                        ) -> None:
                            if on_progress is None:
                                return
                            on_progress(
                                ModelDownloadProgress(
                                    model_key=key_str,
                                    display_name=spec.display_name,
                                    file_index=_idx,
                                    file_count=total_files,
                                    current_file=_name,
                                    bytes_received=min(total_bytes, _base + max(0, received)),
                                    bytes_total=total_bytes,
                                )
                            )

                        _emit_file_progress(0, file_spec.size)
                        resp = self._transport.download_file(
                            url,
                            tmp_path,
                            headers=headers,
                            timeout_s=timeout_s,
                            on_progress=_emit_file_progress,
                            is_cancelled=self._cancel_event.is_set,
                        )

                        if resp.cancelled or self._cancel_event.is_set():
                            tmp_path.unlink(missing_ok=True)
                            return ModelDownloadResult(
                                model_key=key_str,
                                display_name=spec.display_name,
                                status="cancelled",
                                downloaded_files=completed_files,
                                bytes_downloaded=completed_bytes,
                            )

                        if resp.error or resp.status_code != 200 or not tmp_path.is_file():
                            tmp_path.unlink(missing_ok=True)
                            err_msg = (
                                resp.error or f"HTTP {resp.status_code} downloading {cur_name}"
                            )
                            return ModelDownloadResult(
                                model_key=key_str,
                                display_name=spec.display_name,
                                status="error",
                                downloaded_files=completed_files,
                                bytes_downloaded=completed_bytes,
                                error=err_msg,
                                error_code="download_failed",
                            )

                        actual_size = tmp_path.stat().st_size
                        if actual_size != file_spec.size:
                            tmp_path.unlink(missing_ok=True)
                            return ModelDownloadResult(
                                model_key=key_str,
                                display_name=spec.display_name,
                                status="error",
                                downloaded_files=completed_files,
                                bytes_downloaded=completed_bytes,
                                error=(
                                    f"Size mismatch for {cur_name}: "
                                    f"expected {file_spec.size}, got {actual_size}"
                                ),
                                error_code="size_mismatch",
                            )

                        actual_sha = _sha256_file(tmp_path)
                        if actual_sha != file_spec.sha256:
                            tmp_path.unlink(missing_ok=True)
                            return ModelDownloadResult(
                                model_key=key_str,
                                display_name=spec.display_name,
                                status="error",
                                downloaded_files=completed_files,
                                bytes_downloaded=completed_bytes,
                                error=f"SHA-256 mismatch for {cur_name}",
                                error_code="checksum_mismatch",
                            )

                        staged_pairs.append((tmp_path, dst_path, file_spec))
                        completed_bytes += actual_size

                    # Atomically commit all files belonging to this model entry together.
                    for tmp_path, dst_path, file_spec in staged_pairs:
                        if remote_extra_entry is not None and dst_path.is_file():
                            bak_path = dst_path.with_name(f"{dst_path.name}{BACKUP_TMP_SUFFIX}")
                            os.replace(dst_path, bak_path)
                            backup_pairs.append((bak_path, dst_path))
                        elif remote_extra_entry is not None:
                            newly_written_paths.append(dst_path)
                        os.replace(tmp_path, dst_path)
                        self._record_file_checksum(dst_path, file_spec.sha256)
                        completed_files += 1
                except Exception as exc:
                    for tmp_path, _dst_path, _f in staged_pairs:
                        tmp_path.unlink(missing_ok=True)
                    return ModelDownloadResult(
                        model_key=key_str,
                        display_name=spec.display_name,
                        status="error",
                        downloaded_files=completed_files,
                        bytes_downloaded=completed_bytes,
                        error=str(exc),
                        error_code="download_error",
                    )
                finally:
                    for tmp_path, _dst_path, _f in staged_pairs:
                        if tmp_path.exists():
                            tmp_path.unlink(missing_ok=True)

            if remote_extra_entry is not None and needs_register_action:
                existing_id = spec.key.identifier if is_registered else None
                custom_spec = self._build_custom_spec_for_entry(
                    models_dir,
                    remote_extra_entry,
                    existing_id=existing_id,
                )
                try:
                    if is_registered:
                        _, smoke = self._model_catalog.update_custom_model(custom_spec)
                    else:
                        _, smoke = self._model_catalog.register_custom_model(custom_spec)
                except (DomainError, Exception) as exc:
                    self._rollback_extra_files(newly_written_paths, backup_pairs)
                    return ModelDownloadResult(
                        model_key=key_str,
                        display_name=spec.display_name,
                        status="error",
                        downloaded_files=0,
                        bytes_downloaded=completed_bytes,
                        error=str(exc),
                        error_code="register_failed",
                    )
                if not smoke.ok:
                    self._rollback_extra_files(newly_written_paths, backup_pairs)
                    err_detail = (
                        f"{smoke.error_code}: {smoke.error}"
                        if smoke.error_code
                        else (smoke.error or "Model smoke test failed")
                    )
                    return ModelDownloadResult(
                        model_key=key_str,
                        display_name=spec.display_name,
                        status="error",
                        downloaded_files=0,
                        bytes_downloaded=completed_bytes,
                        error=err_detail,
                        error_code="smoke_test_failed",
                    )
                for bak_path, _dst_path in backup_pairs:
                    bak_path.unlink(missing_ok=True)

            self._save_checksum_cache()
            self._model_catalog.refresh()
            return ModelDownloadResult(
                model_key=key_str,
                display_name=spec.display_name,
                status="completed",
                downloaded_files=completed_files,
                bytes_downloaded=completed_bytes,
            )
        finally:
            if self.is_downloading:
                self._save_checksum_cache()
            with self._lock:
                self._active_model_key = ""
            self._download_lock.release()
            try:
                self._model_catalog.refresh()
            except Exception:
                pass

    def _rollback_extra_files(
        self,
        newly_written: list[Path],
        backups: list[tuple[Path, Path]],
    ) -> None:
        for path in newly_written:
            path.unlink(missing_ok=True)
            with self._lock:
                self._checksum_cache.pop(str(path.resolve()), None)
        for bak_path, dst_path in backups:
            if bak_path.is_file():
                os.replace(bak_path, dst_path)
                with self._lock:
                    self._checksum_cache.pop(str(dst_path.resolve()), None)

    def cleanup_temp_files(self) -> int:
        """Remove any leftover ``*.sr_dl_tmp`` or ``*.sr_dl_bak`` files under ``models_dir``."""
        models_dir = self._configured_models_dir()
        if models_dir is None:
            return 0
        removed = 0
        for suffix in (DOWNLOAD_TMP_SUFFIX, BACKUP_TMP_SUFFIX):
            for tmp_file in models_dir.rglob(f"*{suffix}"):
                if tmp_file.is_file():
                    try:
                        tmp_file.unlink()
                        removed += 1
                    except OSError:
                        pass
        return removed

    def shutdown(self) -> None:
        """Cancel any active download and clean up temporary staging files."""
        self.cancel_active_download()
        self.cleanup_temp_files()
