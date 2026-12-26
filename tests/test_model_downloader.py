from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from PySide6.QtWidgets import QMessageBox

from conftest import FakeSrModule
from sr_gui.core.config_store import ConfigStore
from sr_gui.core.model_catalog import ModelCatalogService
from sr_gui.core.model_downloader import (
    DOWNLOAD_TMP_SUFFIX,
    ModelDownloadService,
    is_allowed_model_url,
    parse_model_manifest,
    remote_custom_model_id,
    resolve_safe_model_path,
)
from sr_gui.domain.models import (
    HealthStatus,
    HttpDownloadResponse,
    HttpResponse,
    LogicalModelKey,
    ModelDownloadProgress,
    ModelDownloadResult,
    SmokeTestResult,
    infer_builtin_model_tags,
)
from sr_gui.infra.job_repository import JobRepository
from sr_gui.infra.paths import AppPaths
from sr_gui.infra.sr_adapter import SrEngineAdapter
from sr_gui.ui.components.model_tags import MODEL_TAGS_ROLE
from sr_gui.ui.components.sr_params_widget import SrParamsWidget
from sr_gui.ui.pages.models_page import ModelsPage
from sr_gui.ui.shell.qt_event_bridge import QtEventBridge
from sr_gui.version import MODELS_RAW_BASE_URL


class _DummySmokeTester:
    def __init__(self, *, ok: bool = True, error: str = "") -> None:
        self.ok = ok
        self.error = error
        self.calls: list[Any] = []

    def run(self, spec: Any, *, timeout_s: float = 30.0) -> SmokeTestResult:
        self.calls.append(spec)
        return SmokeTestResult(
            ok=self.ok,
            error_code="" if self.ok else "smoke_failed",
            error=self.error,
        )


class _ProgrammableDownloadTransport:
    """In-memory ``FileDownloadTransport`` double for manifest and file downloads."""

    def __init__(
        self,
        *,
        manifest_responses: list[HttpResponse] | None = None,
        files: dict[str, bytes] | None = None,
        status_overrides: dict[str, int] | None = None,
        cancel_on_url: str | None = None,
        on_download_hook: Callable[[str], None] | None = None,
    ) -> None:
        self.manifest_responses = list(manifest_responses or [])
        self.files = dict(files or {})
        self.status_overrides = dict(status_overrides or {})
        self.cancel_on_url = cancel_on_url
        self.on_download_hook = on_download_hook
        self.get_requests: list[tuple[str, dict[str, str] | None]] = []
        self.download_requests: list[str] = []

    def get(
        self,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        timeout_s: float = 10.0,
    ) -> HttpResponse:
        self.get_requests.append((url, headers))
        if not self.manifest_responses:
            return HttpResponse(status_code=404, error="No response queued")
        if len(self.manifest_responses) == 1:
            return self.manifest_responses[0]
        return self.manifest_responses.pop(0)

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
        self.download_requests.append(url)
        if self.on_download_hook is not None:
            self.on_download_hook(url)
        if self.cancel_on_url and url.endswith(self.cancel_on_url):
            return HttpDownloadResponse(status_code=0, cancelled=True)
        if is_cancelled is not None and is_cancelled():
            return HttpDownloadResponse(status_code=0, cancelled=True)

        rel = url.removeprefix(MODELS_RAW_BASE_URL)
        status_code = self.status_overrides.get(rel, 200)
        if status_code != 200:
            return HttpDownloadResponse(status_code=status_code, error=f"HTTP {status_code}")

        payload = self.files.get(rel)
        if payload is None:
            return HttpDownloadResponse(status_code=404, error="Not found")

        dest_path.parent.mkdir(parents=True, exist_ok=True)
        half = max(1, len(payload) // 2)
        with dest_path.open("wb") as fh:
            fh.write(payload[:half])
            if on_progress is not None:
                on_progress(half, len(payload))
            if is_cancelled is not None and is_cancelled():
                return HttpDownloadResponse(status_code=0, cancelled=True)
            fh.write(payload[half:])
            if on_progress is not None:
                on_progress(len(payload), len(payload))
        return HttpDownloadResponse(status_code=200, bytes_written=len(payload))


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _make_manifest_payload(
    entries: dict[str, tuple[int, bytes, bytes]],
    *,
    catalog_version: str = "2026.12.24.1",
    register_map: dict[str, dict[str, Any]] | None = None,
    tags_map: dict[str, list[str]] | None = None,
) -> tuple[dict[str, Any], dict[str, bytes]]:
    models: dict[str, Any] = {}
    file_map: dict[str, bytes] = {}
    reg_lookup = register_map or {}
    tag_lookup = tags_map or {}
    for stem, (version, param_bytes, bin_bytes) in entries.items():
        p_local = f"{stem}.param"
        b_local = f"{stem}.bin"
        p_repo = f"models/{p_local}"
        b_repo = f"models/{b_local}"
        file_map[p_repo] = param_bytes
        file_map[b_repo] = bin_bytes
        entry_obj: dict[str, Any] = {
            "version": version,
            "total_size": len(param_bytes) + len(bin_bytes),
            "files": [
                {
                    "repo_path": p_repo,
                    "local_path": p_local,
                    "size": len(param_bytes),
                    "sha256": _sha256(param_bytes),
                },
                {
                    "repo_path": b_repo,
                    "local_path": b_local,
                    "size": len(bin_bytes),
                    "sha256": _sha256(bin_bytes),
                },
            ],
        }
        if stem in tag_lookup:
            entry_obj["tags"] = tag_lookup[stem]
        if stem in reg_lookup:
            entry_obj["register"] = reg_lookup[stem]
        models[stem] = entry_obj
    payload = {
        "schema_version": 1,
        "catalog_version": catalog_version,
        "generated_at": "2026-12-24T04:00:00Z",
        "models_root": "models",
        "models": models,
    }
    return payload, file_map


def _build_env(
    tmp_app_paths: AppPaths,
    tmp_path: Path,
    *,
    set_models_dir: bool = True,
    smoke_tester: _DummySmokeTester | None = None,
) -> tuple[ConfigStore, JobRepository, SrEngineAdapter, ModelCatalogService, Path]:
    models_dir = tmp_path / "models_dir"
    models_dir.mkdir(parents=True, exist_ok=True)
    config = ConfigStore(tmp_app_paths)
    if set_models_dir:
        config.update_settings(models_dir=str(models_dir))
    repo = JobRepository(tmp_app_paths.db_file)
    fake_sr = FakeSrModule()
    fake_sr.models = [
        {
            "index": 1,
            "ttaIndex": 2,
            "name": "REALCUGAN_SE_UP2X",
            "modelDir": "realcugan/models-se",
            "fileName": "up2x-no-denoise",
            "engine": "realcugan",
            "scale": 2,
            "noise": -1,
            "prepadding": 18,
            "isBuiltin": True,
            "isAutoRoute": False,
            "routeTargets": [],
        },
        {
            "index": 3,
            "ttaIndex": 4,
            "name": "REALESRGAN_ANIMAVIDEOV3_UP2X",
            "modelDir": "realesrgan",
            "fileName": "realesr-animevideov3-x2",
            "engine": "realesrgan",
            "scale": 2,
            "noise": -1,
            "prepadding": 10,
            "isBuiltin": True,
            "isAutoRoute": False,
            "routeTargets": [],
        },
        {
            "index": 5,
            "ttaIndex": 6,
            "name": "MANGAJANAI_1200P_V1_ESRGAN_UP2X",
            "modelDir": "janai/Manga",
            "fileName": "2x_MangaJaNai_1200p_V1_ESRGAN_70k",
            "engine": "realesrgan",
            "scale": 2,
            "noise": -1,
            "prepadding": 10,
            "isBuiltin": True,
            "isAutoRoute": False,
            "routeTargets": [],
        },
        {
            "index": 7,
            "ttaIndex": 8,
            "name": "MANGAJANAI_1600P_V1_ESRGAN_UP2X",
            "modelDir": "janai/Manga",
            "fileName": "2x_MangaJaNai_1600p_V1_ESRGAN_90k",
            "engine": "realesrgan",
            "scale": 2,
            "noise": -1,
            "prepadding": 10,
            "isBuiltin": True,
            "isAutoRoute": False,
            "routeTargets": [],
        },
        {
            "index": 9,
            "ttaIndex": 10,
            "name": "MANGAJANAI_AUTO_UP2X",
            "modelDir": "janai/Manga",
            "fileName": "",
            "engine": "realesrgan",
            "scale": 2,
            "noise": -1,
            "prepadding": 10,
            "isBuiltin": True,
            "isAutoRoute": True,
            "routeTargets": [
                "MANGAJANAI_1200P_V1_ESRGAN_UP2X",
                "MANGAJANAI_1600P_V1_ESRGAN_UP2X",
            ],
        },
    ]
    adapter = SrEngineAdapter(sr_module=fake_sr)
    adapter.initialize(config.get_settings().to_engine_init_config())
    tester = smoke_tester or _DummySmokeTester()
    catalog = ModelCatalogService(config, adapter, repo, tester)  # type: ignore[arg-type]
    catalog.refresh()
    return config, repo, adapter, catalog, models_dir


def test_manifest_parsing_and_security_validation(tmp_path: Path) -> None:
    payload, _ = _make_manifest_payload(
        {"realcugan/models-se/up2x-no-denoise": (1, b"param", b"weights")}
    )
    parsed = parse_model_manifest(payload, etag='"v1"')
    assert parsed.catalog_version == "2026.12.24.1"
    assert parsed.etag == '"v1"'
    assert "realcugan/models-se/up2x-no-denoise" in parsed.models

    with pytest.raises(ValueError, match="schema_version"):
        parse_model_manifest({**payload, "schema_version": 2})

    bad_path_payload = {
        **payload,
        "models": {
            "realcugan/models-se/up2x-no-denoise": {
                "version": 1,
                "files": [
                    {
                        "repo_path": "models/ok.param",
                        "local_path": "../escape.param",
                        "size": 5,
                        "sha256": _sha256(b"param"),
                    }
                ],
            }
        },
    }
    with pytest.raises(ValueError, match="Unsafe relative path"):
        parse_model_manifest(bad_path_payload)

    bad_sha_payload = {
        **payload,
        "models": {
            "realcugan/models-se/up2x-no-denoise": {
                "version": 1,
                "files": [
                    {
                        "repo_path": "models/ok.param",
                        "local_path": "ok.param",
                        "size": 5,
                        "sha256": "not-a-sha256",
                    }
                ],
            }
        },
    }
    with pytest.raises(ValueError, match="Invalid sha256"):
        parse_model_manifest(bad_sha_payload)

    assert is_allowed_model_url(f"{MODELS_RAW_BASE_URL}manifest.json") is True
    assert is_allowed_model_url("https://evil.example/manifest.json") is False

    safe = resolve_safe_model_path(tmp_path, "realesrgan/test.bin")
    assert safe.is_relative_to(tmp_path.resolve())
    with pytest.raises(ValueError):
        resolve_safe_model_path(tmp_path, "../../escape.bin")


def test_manifest_sync_etag_and_disk_cache(tmp_app_paths: AppPaths, tmp_path: Path) -> None:
    config, repo, adapter, catalog, _ = _build_env(tmp_app_paths, tmp_path)
    payload, file_map = _make_manifest_payload(
        {"realcugan/models-se/up2x-no-denoise": (1, b"p1", b"b1")}
    )
    body = json.dumps(payload).encode("utf-8")
    transport = _ProgrammableDownloadTransport(
        manifest_responses=[
            HttpResponse(status_code=200, body=body, headers={"ETag": '"tag-1"'}),
            HttpResponse(status_code=304),
            HttpResponse(status_code=500, error="Server error"),
        ],
        files=file_map,
    )
    svc = ModelDownloadService(
        paths=tmp_app_paths,
        config_store=config,
        model_catalog=catalog,
        engine_adapter=adapter,
        transport=transport,
    )
    try:
        res1 = svc.sync_manifest()
        assert res1.ok is True
        assert res1.from_cache is False
        assert res1.manifest is not None and res1.manifest.etag == '"tag-1"'

        res2 = svc.sync_manifest()
        assert res2.ok is True
        assert res2.from_cache is True
        assert transport.get_requests[1][1] is not None
        assert transport.get_requests[1][1].get("If-None-Match") == '"tag-1"'

        res3 = svc.sync_manifest(force=True)
        assert res3.ok is False
        assert res3.from_cache is True
        assert res3.manifest is not None

        # A fresh service instance restores cached manifest from disk.
        svc2 = ModelDownloadService(
            paths=tmp_app_paths,
            config_store=config,
            model_catalog=catalog,
            engine_adapter=adapter,
            transport=transport,
        )
        assert svc2.manifest is not None
        assert svc2.manifest.catalog_version == "2026.12.24.1"
    finally:
        repo.close()
        adapter.stop(wait=True)


def test_single_model_download_verify_and_atomicity(
    tmp_app_paths: AppPaths, tmp_path: Path
) -> None:
    config, repo, adapter, catalog, models_dir = _build_env(tmp_app_paths, tmp_path)
    p_bytes = b"PARAM-HEADER-1234"
    b_bytes = b"WEIGHTS-BINARY-PAYLOAD-567890"
    payload, file_map = _make_manifest_payload(
        {"realcugan/models-se/up2x-no-denoise": (1, p_bytes, b_bytes)}
    )
    transport = _ProgrammableDownloadTransport(
        manifest_responses=[HttpResponse(status_code=200, body=json.dumps(payload).encode())],
        files=file_map,
    )
    svc = ModelDownloadService(
        paths=tmp_app_paths,
        config_store=config,
        model_catalog=catalog,
        engine_adapter=adapter,
        transport=transport,
    )
    try:
        progress_events: list[ModelDownloadProgress] = []
        key = LogicalModelKey.builtin("REALCUGAN_SE_UP2X")
        res = svc.download_model(key, on_progress=progress_events.append)
        assert res.status == "completed"
        assert res.downloaded_files == 2
        assert res.bytes_downloaded == len(p_bytes) + len(b_bytes)
        assert progress_events
        assert progress_events[-1].bytes_received == len(p_bytes) + len(b_bytes)

        param_file = models_dir / "realcugan" / "models-se" / "up2x-no-denoise.param"
        bin_file = models_dir / "realcugan" / "models-se" / "up2x-no-denoise.bin"
        assert param_file.read_bytes() == p_bytes
        assert bin_file.read_bytes() == b_bytes
        assert list(models_dir.rglob(f"*{DOWNLOAD_TMP_SUFFIX}")) == []

        spec = catalog.get_model(key)
        assert spec is not None and spec.readiness == HealthStatus.OK
        assert svc.get_model_summary(spec).state == "ready"
    finally:
        repo.close()
        adapter.stop(wait=True)


def test_download_checksum_mismatch_is_atomic(tmp_app_paths: AppPaths, tmp_path: Path) -> None:
    config, repo, adapter, catalog, models_dir = _build_env(tmp_app_paths, tmp_path)
    payload, file_map = _make_manifest_payload(
        {"realcugan/models-se/up2x-no-denoise": (1, b"param-ok", b"expected-bin")}
    )
    # Corrupt .bin payload with same length so SHA-256 catches it after .param succeeds.
    file_map["models/realcugan/models-se/up2x-no-denoise.bin"] = b"corrupt!-bin"
    transport = _ProgrammableDownloadTransport(
        manifest_responses=[HttpResponse(status_code=200, body=json.dumps(payload).encode())],
        files=file_map,
    )
    svc = ModelDownloadService(
        paths=tmp_app_paths,
        config_store=config,
        model_catalog=catalog,
        engine_adapter=adapter,
        transport=transport,
    )
    try:
        res = svc.download_model(LogicalModelKey.builtin("REALCUGAN_SE_UP2X"))
        assert res.status == "error"
        assert res.error_code == "checksum_mismatch"
        # Neither .param nor .bin should have been committed, nor temp files left behind.
        assert not (models_dir / "realcugan" / "models-se" / "up2x-no-denoise.param").exists()
        assert not (models_dir / "realcugan" / "models-se" / "up2x-no-denoise.bin").exists()
        assert list(models_dir.rglob(f"*{DOWNLOAD_TMP_SUFFIX}")) == []
    finally:
        repo.close()
        adapter.stop(wait=True)


def test_update_detection_busy_guard_and_autoroute(tmp_app_paths: AppPaths, tmp_path: Path) -> None:
    config, repo, adapter, catalog, models_dir = _build_env(tmp_app_paths, tmp_path)
    # Pre-create an outdated same-size RealCUGAN model AND a ready AutoRoute target #1.
    se_dir = models_dir / "realcugan" / "models-se"
    se_dir.mkdir(parents=True, exist_ok=True)
    (se_dir / "up2x-no-denoise.param").write_bytes(b"param-v1")
    (se_dir / "up2x-no-denoise.bin").write_bytes(b"old-bin-v1")

    manga_dir = models_dir / "janai" / "Manga"
    manga_dir.mkdir(parents=True, exist_ok=True)
    (manga_dir / "2x_MangaJaNai_1200p_V1_ESRGAN_70k.param").write_bytes(b"m1200-p")
    (manga_dir / "2x_MangaJaNai_1200p_V1_ESRGAN_70k.bin").write_bytes(b"m1200-b")

    catalog.refresh()

    payload, file_map = _make_manifest_payload(
        {
            "realcugan/models-se/up2x-no-denoise": (2, b"param-v1", b"new-bin-v2"),
            "realesrgan/realesr-animevideov3-x2": (1, b"esr-p", b"esr-b"),
            "janai/Manga/2x_MangaJaNai_1200p_V1_ESRGAN_70k": (1, b"m1200-p", b"m1200-b"),
            "janai/Manga/2x_MangaJaNai_1600p_V1_ESRGAN_90k": (1, b"m1600-p", b"m1600-b"),
        }
    )
    transport = _ProgrammableDownloadTransport(
        manifest_responses=[HttpResponse(status_code=200, body=json.dumps(payload).encode())],
        files=file_map,
    )
    svc = ModelDownloadService(
        paths=tmp_app_paths,
        config_store=config,
        model_catalog=catalog,
        engine_adapter=adapter,
        transport=transport,
    )
    try:
        assert svc.sync_manifest().ok is True

        se_spec = catalog.get_model(LogicalModelKey.builtin("REALCUGAN_SE_UP2X"))
        assert se_spec is not None
        assert svc.get_model_summary(se_spec).state == "update_available"

        # While BUSY: updating an existing model is blocked; downloading a missing one works.
        adapter.acquire_lease("active-job")
        try:
            res_busy = svc.download_model(se_spec.key)
            assert res_busy.status == "error"
            assert res_busy.error_code == "engine_busy"

            res_missing = svc.download_model(
                LogicalModelKey.builtin("REALESRGAN_ANIMAVIDEOV3_UP2X")
            )
            assert res_missing.status == "completed"
        finally:
            adapter.release_lease("active-job")

        # Once idle, update succeeds.
        res_upd = svc.download_model(se_spec.key)
        assert res_upd.status == "completed"
        assert (se_dir / "up2x-no-denoise.bin").read_bytes() == b"new-bin-v2"
        assert svc.get_model_summary(se_spec).state == "ready"

        # AutoRoute model skips already-ready 1200p and downloads only missing 1600p.
        transport.download_requests.clear()
        auto_key = LogicalModelKey.builtin("MANGAJANAI_AUTO_UP2X")
        res_auto = svc.download_model(auto_key)
        assert res_auto.status == "completed"
        assert res_auto.downloaded_files == 2
        assert all("1600p" in url for url in transport.download_requests)
        auto_spec = catalog.get_model(auto_key)
        assert auto_spec is not None and auto_spec.readiness == HealthStatus.OK
    finally:
        repo.close()
        adapter.stop(wait=True)


def test_download_requires_models_dir_and_supports_cancel_and_cleanup(
    tmp_app_paths: AppPaths, tmp_path: Path
) -> None:
    config, repo, adapter, catalog, models_dir = _build_env(
        tmp_app_paths, tmp_path, set_models_dir=False
    )
    payload, file_map = _make_manifest_payload(
        {"realcugan/models-se/up2x-no-denoise": (1, b"p", b"b")}
    )
    transport = _ProgrammableDownloadTransport(
        manifest_responses=[HttpResponse(status_code=200, body=json.dumps(payload).encode())],
        files=file_map,
        cancel_on_url=".bin",
    )
    svc = ModelDownloadService(
        paths=tmp_app_paths,
        config_store=config,
        model_catalog=catalog,
        engine_adapter=adapter,
        transport=transport,
    )
    try:
        res_nodir = svc.download_model(LogicalModelKey.builtin("REALCUGAN_SE_UP2X"))
        assert res_nodir.status == "error"
        assert res_nodir.error_code == "models_dir_not_set"

        # Configure models_dir, then test cancellation cleans up staged .param temp file.
        config.update_settings(models_dir=str(models_dir))
        res_cancel = svc.download_model(LogicalModelKey.builtin("REALCUGAN_SE_UP2X"))
        assert res_cancel.status == "cancelled"
        assert list(models_dir.rglob(f"*{DOWNLOAD_TMP_SUFFIX}")) == []

        # cleanup_temp_files removes stray temp files.
        stray = models_dir / "realcugan" / f"stray.bin{DOWNLOAD_TMP_SUFFIX}"
        stray.parent.mkdir(parents=True, exist_ok=True)
        stray.write_bytes(b"partial")
        assert svc.cleanup_temp_files() == 1
        assert not stray.exists()
    finally:
        repo.close()
        adapter.stop(wait=True)


def test_models_page_single_download_and_missing_dir_prompt(
    qtbot: Any, tmp_app_paths: AppPaths, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config, repo, adapter, catalog, models_dir = _build_env(
        tmp_app_paths, tmp_path, set_models_dir=False
    )
    payload, file_map = _make_manifest_payload(
        {"realcugan/models-se/up2x-no-denoise": (1, b"param-ui", b"weights-ui")}
    )
    transport = _ProgrammableDownloadTransport(
        manifest_responses=[HttpResponse(status_code=200, body=json.dumps(payload).encode())],
        files=file_map,
    )
    svc = ModelDownloadService(
        paths=tmp_app_paths,
        config_store=config,
        model_catalog=catalog,
        engine_adapter=adapter,
        transport=transport,
    )
    bridge = QtEventBridge()
    page = ModelsPage(catalog, config, model_downloader=svc, bridge=bridge)
    qtbot.addWidget(page)
    try:
        page.refresh_catalog()
        # Select REALCUGAN_SE_UP2X row.
        target_row = next(
            idx
            for idx in range(page.table_model.rowCount())
            if (m := page.table_model.model_at(idx)) is not None and m.name == "REALCUGAN_SE_UP2X"
        )
        page.table_view.selectRow(target_row)
        assert page.download_model_btn.isEnabled() is True

        # Clicking download without models_dir prompts and emits open_settings_requested.
        settings_opened: list[bool] = []
        page.open_settings_requested.connect(lambda: settings_opened.append(True))
        monkeypatch.setattr(
            QMessageBox, "question", lambda *_args, **_kwargs: QMessageBox.StandardButton.Yes
        )
        page.download_model_btn.click()
        assert settings_opened == [True]

        # Now configure models_dir and download the selected model via UI button.
        config.update_settings(models_dir=str(models_dir))
        finished: list[ModelDownloadResult] = []
        bridge.model_download_finished.connect(finished.append)
        page.download_model_btn.click()
        qtbot.waitUntil(lambda: len(finished) == 1, timeout=5000)

        assert finished[0].status == "completed"
        assert (models_dir / "realcugan" / "models-se" / "up2x-no-denoise.bin").read_bytes() == (
            b"weights-ui"
        )
        spec = catalog.get_model(LogicalModelKey.builtin("REALCUGAN_SE_UP2X"))
        assert spec is not None and spec.readiness == HealthStatus.OK
    finally:
        repo.close()
        adapter.stop(wait=True)


def test_remote_extra_model_download_and_auto_register(
    tmp_app_paths: AppPaths, tmp_path: Path
) -> None:
    smoke = _DummySmokeTester(ok=True)
    config, repo, adapter, catalog, models_dir = _build_env(
        tmp_app_paths, tmp_path, smoke_tester=smoke
    )
    extra_stem = "other/Anime/4x_NewCommunity_fp16"
    builtin_stem = "realcugan/models-se/up2x-no-denoise"
    payload, file_map = _make_manifest_payload(
        {
            builtin_stem: (1, b"se-p", b"se-b"),
            extra_stem: (1, b"new-param-v1", b"new-weights-v1"),
        },
        register_map={
            # Even if register metadata is present on a built-in stem, it must not duplicate.
            builtin_stem: {
                "display_name": "Duplicate Builtin",
                "engine": "realcugan",
                "scale": 2,
                "prepadding": 18,
                "noise": -1,
            },
            extra_stem: {
                "display_name": "4x NewCommunity (fp16)",
                "engine": "realesrgan",
                "scale": 4,
                "prepadding": 10,
                "noise": -1,
                "min_sr_vulkan_version": "3.1.0",
            },
        },
    )
    transport = _ProgrammableDownloadTransport(
        manifest_responses=[HttpResponse(status_code=200, body=json.dumps(payload).encode())],
        files=file_map,
    )
    svc = ModelDownloadService(
        paths=tmp_app_paths,
        config_store=config,
        model_catalog=catalog,
        engine_adapter=adapter,
        transport=transport,
        sr_vulkan_version="3.1.0",
    )
    try:
        assert svc.sync_manifest().ok is True

        extras = svc.list_extra_model_specs()
        assert len(extras) == 1
        extra_spec = extras[0]
        assert extra_spec.display_name == "4x NewCommunity (fp16)"
        assert extra_spec.key == LogicalModelKey.custom(remote_custom_model_id(extra_stem))
        summary = svc.get_model_summary(extra_spec)
        assert summary.is_remote_extra is True
        assert summary.needs_registration is True
        assert summary.state == "not_downloaded"

        # Download + CPU smoke test + registerModel() + persist to custom_models.json.
        res = svc.download_model(extra_spec.key)
        assert res.status == "completed"
        assert res.downloaded_files == 2
        assert len(smoke.calls) == 1

        # Now listed as a ready registered custom model, no longer in unregistered extras.
        assert svc.list_extra_model_specs() == []
        registered = catalog.get_model(extra_spec.key)
        assert registered is not None
        assert registered.readiness == HealthStatus.OK
        assert registered.index > 0
        assert len(config.get_custom_models()) == 1
        assert svc.get_model_summary(registered).state == "ready"
        assert svc.get_model_summary(registered).needs_registration is False
    finally:
        repo.close()
        adapter.stop(wait=True)


def test_remote_extra_smoke_failure_and_version_guard_and_update_rollback(
    tmp_app_paths: AppPaths, tmp_path: Path
) -> None:
    smoke = _DummySmokeTester(ok=False, error="unsupported ncnn layer")
    config, repo, adapter, catalog, models_dir = _build_env(
        tmp_app_paths, tmp_path, smoke_tester=smoke
    )
    extra_stem = "other/Anime/4x_FutureModel_fp16"
    payload_v1, file_map_v1 = _make_manifest_payload(
        {extra_stem: (1, b"p-v1", b"b-v1")},
        register_map={
            extra_stem: {
                "display_name": "4x FutureModel",
                "engine": "realesrgan",
                "scale": 4,
                "prepadding": 10,
                "noise": -1,
                "min_sr_vulkan_version": "4.0.0",
            }
        },
    )
    transport = _ProgrammableDownloadTransport(
        manifest_responses=[HttpResponse(status_code=200, body=json.dumps(payload_v1).encode())],
        files=file_map_v1,
    )
    svc_old = ModelDownloadService(
        paths=tmp_app_paths,
        config_store=config,
        model_catalog=catalog,
        engine_adapter=adapter,
        transport=transport,
        sr_vulkan_version="3.1.0",
    )
    try:
        assert svc_old.sync_manifest().ok is True
        extra_key = LogicalModelKey.custom(remote_custom_model_id(extra_stem))

        # Blocked before download because installed sr-vulkan < min_sr_vulkan_version.
        res_ver = svc_old.download_model(extra_key)
        assert res_ver.status == "error"
        assert res_ver.error_code == "sr_vulkan_version_too_old"
        assert transport.download_requests == []

        # With compatible sr-vulkan, smoke test failure cleans up files and does not register.
        svc = ModelDownloadService(
            paths=tmp_app_paths,
            config_store=config,
            model_catalog=catalog,
            engine_adapter=adapter,
            transport=transport,
            sr_vulkan_version="4.0.0",
        )
        res_smoke_fail = svc.download_model(extra_key)
        assert res_smoke_fail.status == "error"
        assert res_smoke_fail.error_code == "smoke_test_failed"
        assert config.get_custom_models() == []
        assert not (models_dir / "other" / "Anime" / "4x_FutureModel_fp16.bin").exists()

        # Pass smoke test for v1 registration, then fail smoke test on v2 update -> rollback!
        smoke.ok = True
        assert svc.download_model(extra_key).status == "completed"
        bin_path = models_dir / "other" / "Anime" / "4x_FutureModel_fp16.bin"
        assert bin_path.read_bytes() == b"b-v1"

        payload_v2, file_map_v2 = _make_manifest_payload(
            {extra_stem: (2, b"p-v2", b"b-v2-broken")},
            catalog_version="2026.12.24.2",
            register_map=payload_v1["models"][extra_stem]["register"]
            and {extra_stem: payload_v1["models"][extra_stem]["register"]},
        )
        transport.manifest_responses = [
            HttpResponse(status_code=200, body=json.dumps(payload_v2).encode())
        ]
        transport.files = file_map_v2
        assert svc.sync_manifest(force=True).ok is True
        reg_spec = catalog.get_model(extra_key)
        assert reg_spec is not None
        assert svc.get_model_summary(reg_spec).state == "update_available"

        smoke.ok = False
        res_upd_fail = svc.download_model(extra_key)
        assert res_upd_fail.status == "error"
        assert res_upd_fail.error_code == "smoke_test_failed"
        # Rolled back cleanly to v1 weights.
        assert bin_path.read_bytes() == b"b-v1"
    finally:
        repo.close()
        adapter.stop(wait=True)


def test_models_page_displays_and_registers_remote_extra_model(
    qtbot: Any, tmp_app_paths: AppPaths, tmp_path: Path
) -> None:
    config, repo, adapter, catalog, models_dir = _build_env(tmp_app_paths, tmp_path)
    extra_stem = "other/Anime/4x_UiExtra_fp16"
    payload, file_map = _make_manifest_payload(
        {extra_stem: (1, b"ui-extra-p", b"ui-extra-b")},
        register_map={
            extra_stem: {
                "display_name": "4x UiExtra",
                "engine": "realesrgan",
                "scale": 4,
                "prepadding": 10,
                "noise": -1,
            }
        },
    )
    transport = _ProgrammableDownloadTransport(
        manifest_responses=[HttpResponse(status_code=200, body=json.dumps(payload).encode())],
        files=file_map,
    )
    svc = ModelDownloadService(
        paths=tmp_app_paths,
        config_store=config,
        model_catalog=catalog,
        engine_adapter=adapter,
        transport=transport,
    )
    bridge = QtEventBridge()
    page = ModelsPage(catalog, config, model_downloader=svc, bridge=bridge)
    qtbot.addWidget(page)
    try:
        assert svc.sync_manifest().ok is True
        page.refresh_catalog()

        target_row = next(
            idx
            for idx in range(page.table_model.rowCount())
            if (m := page.table_model.model_at(idx)) is not None and m.display_name == "4x UiExtra"
        )
        assert page.table_model.data(page.table_model.index(target_row, 4)) == "远程扩展"
        page.table_view.selectRow(target_row)
        assert page.download_model_btn.isEnabled() is True
        assert page.download_model_btn.text() == "下载并注册"
        assert page.edit_btn.isEnabled() is False
        assert page.delete_btn.isEnabled() is False

        finished: list[ModelDownloadResult] = []
        bridge.model_download_finished.connect(finished.append)
        page.download_model_btn.click()
        qtbot.waitUntil(lambda: len(finished) == 1, timeout=5000)

        assert finished[0].status == "completed"
        assert (models_dir / "other" / "Anime" / "4x_UiExtra_fp16.bin").read_bytes() == (
            b"ui-extra-b"
        )
        assert len(config.get_custom_models()) == 1
    finally:
        repo.close()
        adapter.stop(wait=True)


def test_builtin_tag_inference_and_ui_tag_filtering(
    qtbot: Any, tmp_app_paths: AppPaths, tmp_path: Path
) -> None:
    assert infer_builtin_model_tags(
        "WAIFU2X_PHOTO_UP2X_DENOISE2X", "waifu2x/models-upconv_7_photo", "waifu2x", noise=2
    ) == ("photo", "fast", "denoise")
    assert infer_builtin_model_tags(
        "REALCUGAN_NOSE_UP2X_DENOISE", "realcugan/models-nose", "realcugan", noise=0
    ) == ("anime", "illustration", "fast")
    assert infer_builtin_model_tags("CLEAR_REALITY_V1_UP4X", "ClearReality", "realesrgan") == (
        "photo",
        "fast",
    )
    assert infer_builtin_model_tags("ULTRASHARP_UP4X", "other/Photo", "realesrgan") == (
        "illustration",
        "photo",
    )
    assert infer_builtin_model_tags(
        "MANGAJANAI_1200P_V1_ESRGAN_UP2X", "janai/Manga", "realesrgan"
    ) == ("manga", "grayscale")
    assert infer_builtin_model_tags(
        "MANGAJANAI_AUTO_UP2X", "janai", "realesrgan", is_auto_route=True
    ) == ("manga", "grayscale", "auto")
    assert infer_builtin_model_tags(
        "JANAI_AUTO_ESRGAN_UP2X", "janai", "realesrgan", is_auto_route=True
    ) == ("manga", "illustration", "auto")
    assert infer_builtin_model_tags("REALESRGAN_ANIMAVIDEOV3_UP2X", "realesrgan", "realesrgan") == (
        "anime",
        "video",
        "fast",
    )
    assert infer_builtin_model_tags("ULTRASHARP_V2_LITE_UP4X", "other/Photo", "realesrgan") == (
        "photo",
        "fast",
    )

    config, repo, adapter, catalog, _ = _build_env(tmp_app_paths, tmp_path)
    extra_stem = "other/Photo/4x_CustomPhoto_fp16"
    se_stem = "realcugan/models-se/up2x-no-denoise"
    payload, file_map = _make_manifest_payload(
        {
            se_stem: (1, b"se-p", b"se-b"),
            extra_stem: (1, b"cp-p", b"cp-b"),
        },
        tags_map={
            # Manifest top-level tags override offline fallback on built-in models.
            se_stem: ["anime", "illustration", "fast"],
            extra_stem: ["photo", "fast"],
        },
        register_map={
            extra_stem: {
                "display_name": "4x CustomPhoto",
                "engine": "realesrgan",
                "scale": 4,
                "prepadding": 10,
                "noise": -1,
            }
        },
    )
    transport = _ProgrammableDownloadTransport(
        manifest_responses=[HttpResponse(status_code=200, body=json.dumps(payload).encode())],
        files=file_map,
    )
    svc = ModelDownloadService(
        paths=tmp_app_paths,
        config_store=config,
        model_catalog=catalog,
        engine_adapter=adapter,
        transport=transport,
    )
    bridge = QtEventBridge()
    page = ModelsPage(catalog, config, model_downloader=svc, bridge=bridge)
    params_widget = SrParamsWidget("image")
    qtbot.addWidget(page)
    qtbot.addWidget(params_widget)
    try:
        # Before manifest sync, built-in REALCUGAN_SE_UP2X uses offline fallback tags.
        se_key = LogicalModelKey.builtin("REALCUGAN_SE_UP2X")
        before_spec = catalog.get_model(se_key)
        assert before_spec is not None
        assert before_spec.tags == ("anime", "illustration")

        assert svc.sync_manifest().ok is True
        page.refresh_catalog()

        # After sync + refresh, manifest top-level tags take precedence for built-in models.
        after_spec = catalog.get_model(se_key)
        assert after_spec is not None
        assert after_spec.tags == ("anime", "illustration", "fast")

        # Table exposes both pill role and translated display text for tags.
        manga_row = next(
            idx
            for idx in range(page.table_model.rowCount())
            if (m := page.table_model.model_at(idx)) is not None
            and m.name == "MANGAJANAI_1200P_V1_ESRGAN_UP2X"
        )
        assert page.table_model.data(page.table_model.index(manga_row, 1), MODEL_TAGS_ROLE) == (
            "manga",
            "grayscale",
        )
        assert "漫画" in str(page.table_model.data(page.table_model.index(manga_row, 1)))
        assert "黑白" in str(page.table_model.data(page.table_model.index(manga_row, 1)))

        # Filtering by "grayscale" tag narrows to manga grayscale models.
        gray_idx = page.tag_filter.findData("grayscale")
        assert gray_idx > 0
        page.tag_filter.setCurrentIndex(gray_idx)
        assert page.table_model.rowCount() == 3  # 1200p, 1600p, Auto

        # Reset tag filter and search by Chinese tag text "写实".
        page.tag_filter.setCurrentIndex(0)
        page.search_edit.setText("写实")
        assert page.table_model.rowCount() == 1
        found = page.table_model.model_at(0)
        assert found is not None and found.display_name == "4x CustomPhoto"

        # Theme switch updates pill delegate without error.
        page.set_theme("dark")
        page.set_theme("light")

        # SrParamsWidget model picker exposes tag hints on selection and in the dialog.
        params_widget.set_models(catalog.group_models(for_video=False))
        manga_key = "builtin:MANGAJANAI_1200P_V1_ESRGAN_UP2X"
        assert params_widget.model_selector.set_selected_model_key(manga_key) is True
        label = params_widget.model_selector.full_display_text()
        assert "MangaJaNai 1200p 2x" in label
        assert "漫画" in label and "黑白" in label

        # Downloading & registering preserves tags inside custom_models.json.
        extra_key = LogicalModelKey.custom(remote_custom_model_id(extra_stem))
        assert svc.download_model(extra_key).status == "completed"
        saved_custom = config.get_custom_models()
        assert len(saved_custom) == 1
        assert saved_custom[0].tags == ("photo", "fast")
    finally:
        repo.close()
        adapter.stop(wait=True)
