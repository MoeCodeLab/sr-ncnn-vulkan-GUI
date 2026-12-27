from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import pytest

from sr_gui.core.config_store import (
    DEFAULT_LANGUAGE,
    FALLBACK_LOCALE,
    SUPPORTED_LOCALES,
    AppSettings,
    ConfigStore,
    resolve_system_locale,
)
from sr_gui.core.image_planner import (
    READ_ONLY_IMAGE_EXTENSIONS,
    SUPPORTED_IMAGE_EXTENSIONS,
    ImagePlanner,
    build_image_file_filter,
    default_output_root_for_files,
)
from sr_gui.domain.compare import (
    AnimationTimeline,
    CompareEntryKind,
    CompareMetrics,
    CompareSession,
    CompareSource,
)
from sr_gui.domain.errors import (
    DomainError,
    EngineBusyError,
    EngineNotReadyError,
    FfprobeMissingError,
    ManifestChangedError,
    SubtitleIncompatibleError,
    UnsupportedDatabaseVersionError,
    VfrConfirmError,
)
from sr_gui.domain.jobs import (
    ConflictPolicy,
    ImageItemStatus,
    ImageTaskParams,
    QualityPreset,
    VideoTaskParams,
    get_codec_bpp_factor,
    resolve_video_quality_defaults,
)
from sr_gui.domain.models import CustomModelSpec, LogicalModelKey
from sr_gui.infra.paths import AppPaths

# ---------------------------------------------------------------------------
# Domain models, jobs, compare, errors
# ---------------------------------------------------------------------------


def test_logical_model_key_roundtrip_and_validation() -> None:
    builtin = LogicalModelKey.builtin("WAIFU2X_CUNET_UP2X")
    assert builtin.is_builtin is True
    assert builtin.is_custom is False
    assert str(builtin) == "builtin:WAIFU2X_CUNET_UP2X"
    assert builtin.cpp_model_name == "WAIFU2X_CUNET_UP2X"
    assert LogicalModelKey.parse(str(builtin)) == builtin

    custom = LogicalModelKey.custom("abc-123")
    assert custom.is_custom is True
    assert custom.is_builtin is False
    assert str(custom) == "custom:abc-123"
    assert custom.cpp_model_name == "custom_abc-123"
    assert LogicalModelKey.parse(str(custom)) == custom

    with pytest.raises(ValueError):
        LogicalModelKey(kind="invalid", identifier="x")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        LogicalModelKey.builtin("bad:name")
    with pytest.raises(ValueError):
        LogicalModelKey.parse("no_separator")
    with pytest.raises(ValueError):
        LogicalModelKey.parse("unknown:id")


def test_custom_model_spec_serialization() -> None:
    spec = CustomModelSpec(
        id="u1",
        display_name="My Model",
        model_dir="/models",
        file_name="m1",
        engine="waifu2x",
        scale=2,
        prepadding=7,
        noise=1,
    )
    assert str(spec.key) == "custom:u1"
    assert spec.cpp_model_name == "custom_u1"
    assert CustomModelSpec.from_dict(spec.to_dict()) == spec

    with pytest.raises(ValueError):
        CustomModelSpec.from_dict({"id": "bad", "engine": "unknown_engine"})


def test_task_params_overrides_and_codec_tables() -> None:
    img_default = ImageTaskParams()
    assert img_default.has_advanced_overrides() is False
    img_custom = ImageTaskParams(
        tile_size=100,
        quality=75,
        auto_transform=False,
        realcugan_syncgap=1,
    )
    assert img_custom.has_advanced_overrides() is True
    assert img_custom.reset_advanced_to_defaults().has_advanced_overrides() is False
    assert ImageTaskParams.from_dict(img_custom.to_dict()) == img_custom
    assert ImageTaskParams.from_dict({}) == img_default
    assert ImageTaskParams.from_dict({"quality": 0}) == img_default
    assert ImageTaskParams.from_dict({"quality": 150}).quality == 100
    assert ImageTaskParams.from_dict({"webp_quality": 70, "avif_quality": 60}) == img_default

    vid_default = VideoTaskParams()
    assert vid_default.has_advanced_overrides() is False
    vid_custom = VideoTaskParams(
        scale=4.0,
        container="mp4",
        quality_preset=QualityPreset.HIGH,
        vcodec="hevc_nvenc",
        quality_value=19,
        preset="p5",
        bit_depth="10",
        pix_fmt="p010le",
        hdr_mode="preserve",
        even_dimensions=False,
        copy_audio=False,
        audio_codec="aac",
        copy_subtitles=False,
        subtitle_policy="skip_incompatible",
        segment_seconds=15.0,
        realcugan_syncgap=2,
    )
    assert vid_custom.has_advanced_overrides() is True
    assert vid_custom.reset_advanced_to_defaults().has_advanced_overrides() is False
    assert VideoTaskParams.from_dict(vid_custom.to_dict()) == vid_custom
    fallback_vid = VideoTaskParams.from_dict({"quality_preset": "invalid_tier"})
    assert fallback_vid.quality_preset == QualityPreset.BALANCED

    assert resolve_video_quality_defaults("libx264", QualityPreset.HIGH).quality_value == 16
    assert resolve_video_quality_defaults("unknown_codec", QualityPreset.SMALL).quality_value == 24
    assert get_codec_bpp_factor("libx265", QualityPreset.BALANCED) == pytest.approx(0.09)
    assert get_codec_bpp_factor("unknown_codec", QualityPreset.HIGH) == pytest.approx(0.22)


def test_compare_models_and_animation_timeline() -> None:
    empty = AnimationTimeline(before_delays_ms=(), after_delays_ms=())
    assert empty.effective_frame_count == 0
    assert empty.frame_count_mismatch is False
    assert empty.delay_for_frame(0) == 100
    assert empty.clamp_frame(5) == 0
    assert empty.next_frame(0) == 0
    assert empty.prev_frame(0) == 0

    only_after = AnimationTimeline(before_delays_ms=(), after_delays_ms=(40, 80))
    assert only_after.effective_frame_count == 2
    assert only_after.delay_for_frame(1) == 80

    only_before = AnimationTimeline(before_delays_ms=(50, 60, 70), after_delays_ms=())
    assert only_before.effective_frame_count == 3

    mismatch = AnimationTimeline(before_delays_ms=(5, 100, 120), after_delays_ms=(50, 60))
    assert mismatch.effective_frame_count == 2
    assert mismatch.frame_count_mismatch is True
    assert mismatch.delay_for_frame(0) == 10  # clamped >= 10ms
    assert mismatch.clamp_frame(99) == 1
    assert mismatch.next_frame(1, loop=True) == 0
    assert mismatch.next_frame(1, loop=False) == 1
    assert mismatch.prev_frame(0, loop=True) == 1
    assert mismatch.prev_frame(0, loop=False) == 0

    metrics = CompareMetrics(model_name="m", proc_tick_s=0.1)
    assert metrics.has_timings is True
    assert CompareMetrics().has_timings is False

    src = CompareSource(label="a.png")
    manual = CompareSession(
        entry_kind=CompareEntryKind.MANUAL_PAIR, before=src, after=src, metrics=metrics
    )
    assert manual.show_model_and_timings is False
    batch = CompareSession(
        entry_kind=CompareEntryKind.BATCH_ITEM, before=src, after=src, metrics=metrics
    )
    assert batch.show_model_and_timings is True


def test_domain_errors_carry_codes() -> None:
    assert DomainError("x", code="c").code == "c"
    assert FfprobeMissingError().code == "ffprobe_missing"
    assert VfrConfirmError().code == "vfr_confirm_required"
    assert SubtitleIncompatibleError().code == "subtitle_incompatible"
    assert ManifestChangedError().code == "manifest_changed"
    assert EngineNotReadyError().code == "engine_not_ready"
    assert EngineBusyError().code == "engine_busy"
    db_err = UnsupportedDatabaseVersionError(5, 1)
    assert db_err.version == 5
    assert db_err.max_supported == 1


# ---------------------------------------------------------------------------
# ConfigStore
# ---------------------------------------------------------------------------


def test_config_store_defaults_sanitization_and_subscriptions(tmp_app_paths: AppPaths) -> None:
    store = ConfigStore(tmp_app_paths)
    assert store.paths == tmp_app_paths
    assert store.restart_required is False
    assert store.effective_video_work_dir() == tmp_app_paths.video_work_dir

    events: list[tuple[AppSettings, frozenset[str]]] = []
    unsub = store.subscribe(lambda s, keys: events.append((s, keys)))

    # No-op update does not trigger subscriber.
    store.update_settings()
    assert events == []

    updated = store.update_settings(
        theme="dark",
        language="en_US",
        gpu_id=1,
        image_concurrency=99,  # clamped to 8
        webp_quality=0,  # clamped to 1
        avif_quality=150,  # clamped to 100
        avif_speed=25,  # clamped to 10
        jpeg_quality=0,  # clamped to 1
        jxl_quality=120,  # clamped to 100
        gif_quality=77,
        realcugan_syncgap=99,  # clamped to 3
        video_work_dir=str(tmp_app_paths.data_dir / "custom_work"),
    )
    assert updated.theme == "dark"
    assert updated.image_concurrency == 8
    assert updated.webp_quality == 1
    assert updated.avif_quality == 100
    assert updated.avif_speed == 10
    assert updated.jpeg_quality == 1
    assert updated.jxl_quality == 100
    assert updated.gif_quality == 77
    assert updated.realcugan_syncgap == 3
    assert store.restart_required is True
    assert store.effective_video_work_dir() == tmp_app_paths.data_dir / "custom_work"
    engine_cfg = updated.to_engine_init_config()
    assert engine_cfg.gpu_id == 1
    assert engine_cfg.avif_quality == 100
    assert engine_cfg.avif_speed == 10
    assert engine_cfg.jpeg_quality == 1
    assert engine_cfg.jxl_quality == 100
    assert engine_cfg.gif_quality == 77
    assert len(events) == 1
    assert "gpu_id" in events[0][1]

    if os.name != "nt":
        mode = stat.S_IMODE(tmp_app_paths.settings_file.stat().st_mode)
        assert mode == 0o600

    unsub()
    store.update_settings(theme="light")
    assert len(events) == 1

    # Reload from disk and verify custom models round-trip.
    custom = CustomModelSpec(
        id="cid-1",
        display_name="Custom 1",
        model_dir="/tmp/m",
        file_name="m",
        engine="realesrgan",
        scale=4,
    )
    store.save_custom_models([custom])
    reloaded = ConfigStore(tmp_app_paths)
    assert reloaded.get_settings().theme == "light"
    assert reloaded.get_custom_models() == [custom]


def test_config_store_handles_corrupt_and_invalid_json(tmp_app_paths: AppPaths) -> None:
    tmp_app_paths.settings_file.write_text("{not valid json", encoding="utf-8")
    tmp_app_paths.custom_models_file.write_text("[]", encoding="utf-8")
    store = ConfigStore(tmp_app_paths)
    assert store.get_settings() == AppSettings()
    assert store.get_custom_models() == []

    tmp_app_paths.settings_file.write_text("[]", encoding="utf-8")
    tmp_app_paths.custom_models_file.write_text(
        json.dumps({"models": ["skip", {"id": "bad", "engine": "nope"}]}),
        encoding="utf-8",
    )
    store2 = ConfigStore(tmp_app_paths)
    assert store2.get_settings() == AppSettings()
    assert store2.get_custom_models() == []

    sanitized = AppSettings.from_dict(
        {
            "theme": "rainbow",
            "language": "xx_XX",
            "proxy_mode": "carrier_pigeon",
            "gpu_id": "bad",
            "cpu_num": "bad",
            "image_concurrency": "bad",
            "unknown_future_key": 123,
        }
    )
    assert sanitized.theme == "system"
    assert sanitized.language == DEFAULT_LANGUAGE
    assert sanitized.proxy_mode == "system"
    assert sanitized.gpu_id == 0
    assert sanitized.cpu_num == 0
    assert sanitized.image_concurrency == 2


def test_resolve_system_locale_all_languages_and_english_fallback() -> None:
    assert len(SUPPORTED_LOCALES) == 12
    assert AppSettings().language == "auto"
    assert resolve_system_locale("en-GB") == "en_US"
    assert resolve_system_locale("zh-CN") == "zh_CN"
    assert resolve_system_locale("zh-Hans-SG") == "zh_CN"
    assert resolve_system_locale("zh-TW") == "zh_TW"
    assert resolve_system_locale("zh-Hant-HK") == "zh_TW"
    assert resolve_system_locale("zh_MO.UTF-8") == "zh_TW"
    assert resolve_system_locale("ja-JP") == "ja_JP"
    assert resolve_system_locale("ko_KR.UTF-8") == "ko_KR"
    assert resolve_system_locale("ru_RU") == "ru_RU"
    assert resolve_system_locale("de-AT") == "de_DE"
    assert resolve_system_locale("fr_FR@euro") == "fr_FR"
    assert resolve_system_locale("es-MX") == "es_ES"
    assert resolve_system_locale("pt-PT") == "pt_BR"
    assert resolve_system_locale("it-CH") == "it_IT"
    assert resolve_system_locale("ar-EG") == "ar_SA"
    # Unreadable or unsupported locales always fall back to English.
    for raw in (None, "", "C", "POSIX", "sv-SE", "vi_VN", "unknown"):
        assert resolve_system_locale(raw) == FALLBACK_LOCALE


# ---------------------------------------------------------------------------
# ImagePlanner
# ---------------------------------------------------------------------------


def test_image_planner_scan_gif_jxl_nested_and_conflicts(tmp_path: Path) -> None:
    planner = ImagePlanner()
    src_dir = tmp_path / "photos"
    sub_dir = src_dir / "sub"
    nested_out = src_dir / "out"
    sub_dir.mkdir(parents=True)
    nested_out.mkdir(parents=True)

    # Create sample files (invalid contents prove planner never opens files).
    (src_dir / "a.png").write_bytes(b"not-a-real-png")
    (src_dir / "b.gif").write_bytes(b"not-a-real-gif")
    (src_dir / "c.jxl").write_bytes(b"not-a-real-jxl")
    (src_dir / "e.avif").write_bytes(b"not-a-real-avif")
    (src_dir / "ignore.txt").write_bytes(b"ignore")
    (sub_dir / "d.webp").write_bytes(b"not-a-real-webp")
    # File inside nested output_root must be excluded during scan.
    (nested_out / "existing.png").write_bytes(b"existing")

    # Reject output_root == input_root
    with pytest.raises(DomainError) as exc_info:
        planner.plan(input_root=src_dir, input_paths=(), output_root=src_dir)
    assert exc_info.value.code == "same_input_output_dir"

    # Reject missing input_root
    with pytest.raises(DomainError) as exc_missing:
        planner.plan(input_root=tmp_path / "nope", input_paths=(), output_root=nested_out)
    assert exc_missing.value.code == "invalid_input_dir"

    plan_auto = planner.plan(
        input_root=src_dir,
        input_paths=(),
        output_root=nested_out,
        output_format="auto",
        recursive=True,
        conflict_policy=ConflictPolicy.SKIP,
    )
    by_src = {Path(it.src_path).name: it for it in plan_auto.items}
    assert set(by_src.keys()) == {"a.png", "b.gif", "c.jxl", "d.webp", "e.avif"}
    assert Path(by_src["b.gif"].dst_path).suffix == ".gif"
    assert Path(by_src["c.jxl"].dst_path).suffix == ".jxl"
    assert Path(by_src["e.avif"].dst_path).suffix == ".avif"
    assert plan_auto.pending_count == 5
    assert plan_auto.skipped_count == 0

    # When AVIF encoding is unavailable, auto output falls back to .webp.
    plan_no_avif_enc = planner.plan(
        input_root=src_dir,
        input_paths=(),
        output_root=nested_out,
        output_format="auto",
        recursive=True,
        conflict_policy=ConflictPolicy.SKIP,
        avif_encode_supported=False,
    )
    by_src_fallback = {Path(it.src_path).name: it for it in plan_no_avif_enc.items}
    assert Path(by_src_fallback["e.avif"].dst_path).suffix == ".webp"

    # Explicit avif output format writes .avif for all inputs.
    plan_explicit_avif = planner.plan(
        input_root=src_dir,
        input_paths=(),
        output_root=nested_out,
        output_format="avif",
        recursive=False,
    )
    assert all(Path(it.dst_path).suffix == ".avif" for it in plan_explicit_avif.items)

    non_rec = planner.plan(
        input_root=src_dir,
        input_paths=(),
        output_root=nested_out,
        recursive=False,
    )
    assert len(non_rec.items) == 4


def test_image_planner_heif_auto_png_and_explicit_format(tmp_path: Path) -> None:
    planner = ImagePlanner()
    src_dir = tmp_path / "heif_photos"
    out_dir = tmp_path / "out"
    src_dir.mkdir()
    (src_dir / "photo.heic").write_bytes(b"not-a-real-heic")
    (src_dir / "still.HEIF").write_bytes(b"not-a-real-heif")

    plan_auto = planner.plan(
        input_root=src_dir,
        input_paths=(),
        output_root=out_dir,
        output_format="auto",
    )
    by_src = {Path(it.src_path).name: it for it in plan_auto.items}
    assert set(by_src.keys()) == {"photo.heic", "still.HEIF"}
    assert Path(by_src["photo.heic"].dst_path).suffix == ".png"
    assert Path(by_src["still.HEIF"].dst_path).suffix == ".png"

    plan_webp = planner.plan(
        input_root=src_dir,
        input_paths=(),
        output_root=out_dir,
        output_format="webp",
    )
    assert all(Path(it.dst_path).suffix == ".webp" for it in plan_webp.items)


def test_image_planner_extended_writable_and_readonly_formats(tmp_path: Path) -> None:
    planner = ImagePlanner()
    src_dir = tmp_path / "extended"
    out_dir = tmp_path / "out"
    src_dir.mkdir()

    writable_files = ("a.tif", "b.tiff", "c.jp2", "d.j2k", "e.ico", "f.tga")
    readonly_files = ("g.cur", "h.pnm", "i.pbm", "j.pgm", "k.ppm", "l.psd")
    for name in (*writable_files, *readonly_files):
        (src_dir / name).write_bytes(b"stub")

    plan_auto = planner.plan(
        input_root=src_dir,
        input_paths=(),
        output_root=out_dir,
        output_format="auto",
    )
    by_src = {Path(it.src_path).name: it for it in plan_auto.items}
    assert set(by_src.keys()) == set(writable_files) | set(readonly_files)

    for name in writable_files:
        assert Path(by_src[name].dst_path).suffix == Path(name).suffix
    for name in readonly_files:
        assert Path(name).suffix in READ_ONLY_IMAGE_EXTENSIONS
        assert Path(by_src[name].dst_path).suffix == ".png"

    for explicit_fmt in ("tiff", "jp2", "j2k", "ico", "tga"):
        plan_explicit = planner.plan(
            input_root=src_dir,
            input_paths=(),
            output_root=out_dir,
            output_format=explicit_fmt,
        )
        assert all(Path(it.dst_path).suffix == f".{explicit_fmt}" for it in plan_explicit.items)

    file_filter = build_image_file_filter(include_all_files=True)
    for ext in SUPPORTED_IMAGE_EXTENSIONS:
        assert f"*{ext}" in file_filter
    assert "All Files (*.*)" in file_filter


def test_image_planner_loose_files_and_conflict_policies(tmp_path: Path) -> None:
    planner = ImagePlanner()
    dir1 = tmp_path / "dir1"
    dir2 = tmp_path / "dir2"
    out_dir = tmp_path / "out"
    dir1.mkdir()
    dir2.mkdir()
    out_dir.mkdir()

    f1 = dir1 / "shot.png"
    f2 = dir2 / "shot.jpg"
    f1.write_bytes(b"1")
    f2.write_bytes(b"2")
    (out_dir / "shot.png").write_bytes(b"disk-existing")

    assert default_output_root_for_files([f1]) == tmp_path / "dir1_sr"
    with pytest.raises(ValueError):
        default_output_root_for_files([])

    assert planner.plan(input_root=None, input_paths=(), output_root=None).items == ()

    # Cross-dir same-stem collision with explicit output_format="png"
    skip_plan = planner.plan(
        input_root=None,
        input_paths=[f1, f2],
        output_root=out_dir,
        output_format="png",
        conflict_policy=ConflictPolicy.SKIP,
    )
    assert skip_plan.skipped_count == 2
    assert skip_plan.pending_count == 0

    overwrite_plan = planner.plan(
        input_root=None,
        input_paths=[f1, f2],
        output_root=out_dir,
        output_format="png",
        conflict_policy=ConflictPolicy.OVERWRITE,
    )
    assert overwrite_plan.pending_count == 2
    assert all(it.status == ImageItemStatus.PENDING for it in overwrite_plan.items)

    rename_plan = planner.plan(
        input_root=None,
        input_paths=[f1, f2],
        output_root=out_dir,
        output_format="png",
        conflict_policy=ConflictPolicy.RENAME,
    )
    dst_names = [Path(it.dst_path).name for it in rename_plan.items]
    assert dst_names == ["shot_1.png", "shot_2.png"]


def test_image_planner_breaks_symlink_cycles(tmp_path: Path) -> None:
    root = tmp_path / "root"
    sub = root / "sub"
    out = tmp_path / "out"
    sub.mkdir(parents=True)
    (root / "img.png").write_bytes(b"x")
    loop_link = sub / "back_to_root"
    try:
        loop_link.symlink_to(root, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("Symlinks require elevated privileges on this Windows host")

    planner = ImagePlanner()
    res = planner.plan(input_root=root, input_paths=(), output_root=out, recursive=True)
    assert len(res.items) == 1


def test_model_metadata_curated_fallback_and_default_selection() -> None:
    from sr_gui.domain.model_metadata import (
        describe_model,
        pick_default_model_key,
        series_group_sort_key,
    )
    from sr_gui.domain.models import HealthStatus, LogicalModelKey, ModelSpec

    janai_auto = ModelSpec(
        key=LogicalModelKey.builtin("JANAI_AUTO_ESRGAN_UP2X"),
        name="JANAI_AUTO_ESRGAN_UP2X",
        display_name="JANAI_AUTO_ESRGAN_UP2X",
        engine="realesrgan",
        model_dir="janai",
        file_name="",
        scale=2,
        is_auto_route=True,
        readiness=HealthStatus.MISSING,
    )
    info_auto = describe_model(janai_auto)
    assert info_auto.friendly_name == "JaNai Auto 2x"
    assert info_auto.series_group == "JaNai Auto"
    assert info_auto.recommended is True
    assert info_auto.denoise_code == "medium"
    assert info_auto.speed_tier == "D"
    assert info_auto.description

    custom_spec = ModelSpec(
        key=LogicalModelKey.custom("abc123"),
        name="custom_abc123",
        display_name="My Photo 4x",
        engine="realesrgan",
        model_dir="/models",
        file_name="my_photo",
        scale=4,
        noise=2,
        is_builtin=False,
        readiness=HealthStatus.OK,
    )
    info_custom = describe_model(custom_spec)
    assert info_custom.friendly_name == "My Photo 4x"
    assert info_custom.series_group == "Custom"
    assert info_custom.denoise_code == "medium"
    assert info_custom.recommended is False

    unknown_builtin = ModelSpec(
        key=LogicalModelKey.builtin("NEW_NOMOS_TEST_UP4X"),
        name="NEW_NOMOS_TEST_UP4X",
        display_name="NEW_NOMOS_TEST_UP4X",
        engine="realesrgan",
        model_dir="nomos",
        file_name="test",
        scale=4,
        noise=0,
        readiness=HealthStatus.MISSING,
    )
    info_unknown = describe_model(unknown_builtin)
    assert info_unknown.series_group == "Nomos"
    assert info_unknown.denoise_code == "very_light"

    # Canonical ordering puts JaNai Auto before Waifu2x and Custom at the end.
    assert series_group_sort_key("JaNai Auto") < series_group_sort_key("Waifu2x")
    assert series_group_sort_key("Waifu2x") < series_group_sort_key("Custom")

    # pick_default_model_key prefers ready+recommended > ready > recommended > first.
    assert pick_default_model_key([]) == ""
    assert pick_default_model_key([unknown_builtin, janai_auto]) == str(janai_auto.key)
    assert pick_default_model_key([janai_auto, custom_spec]) == str(custom_spec.key)
    ready_rec = ModelSpec(
        key=LogicalModelKey.builtin("WAIFU2X_CUNET_UP2X_DENOISE3X"),
        name="WAIFU2X_CUNET_UP2X_DENOISE3X",
        display_name="WAIFU2X_CUNET_UP2X_DENOISE3X",
        engine="waifu2x",
        model_dir="waifu2x/models-cunet",
        file_name="noise3_scale2.0x_model",
        scale=2,
        readiness=HealthStatus.OK,
    )
    assert pick_default_model_key([custom_spec, ready_rec]) == str(ready_rec.key)
