"""Comparison session coordinator and idle-gated single-image quick-run service."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from sr_gui.core.config_store import ConfigStore
from sr_gui.core.model_catalog import ModelCatalogService
from sr_gui.domain.compare import (
    AnimationTimeline,
    CompareEntryKind,
    CompareMetrics,
    CompareSession,
    CompareSource,
    DecodedFrame,
)
from sr_gui.domain.errors import DomainError
from sr_gui.domain.jobs import ImageTaskItem
from sr_gui.domain.models import LogicalModelKey
from sr_gui.infra.image_decode_proxy import (
    ANIMATION_MAX_EDGE,
    STATIC_MAX_EDGE,
    AnimatedFrameSequence,
    ImageDecodeProxy,
)
from sr_gui.infra.sr_adapter import SrEngineAdapter


def _file_size(path: str | Path) -> int:
    try:
        return int(Path(path).stat().st_size)
    except OSError:
        return 0


def _atomic_write_bytes(dst_path: Path, data: bytes) -> None:
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = Path(f"{dst_path}.sr_tmp")
    tmp_path.write_bytes(data)
    os.replace(tmp_path, dst_path)


@dataclass
class CompareLoadedPair:
    """Active in-memory decoded comparison pair and optional quick-run bytes."""

    session: CompareSession
    before_frame: DecodedFrame
    after_frame: DecodedFrame
    before_sequence: AnimatedFrameSequence | None = None
    after_sequence: AnimatedFrameSequence | None = None
    after_bytes: bytes | None = None
    after_format: str = ""

    def close(self) -> None:
        """Release any open animated frame sequences and cached ring buffers."""
        if self.before_sequence is not None:
            self.before_sequence.close()
            self.before_sequence = None
        if self.after_sequence is not None:
            self.after_sequence.close()
            self.after_sequence = None


class CompareService:
    """Coordinates off-thread decoding, comparison sessions, and quick-run previews."""

    def __init__(
        self,
        decode_proxy: ImageDecodeProxy,
        engine_adapter: SrEngineAdapter,
        model_catalog: ModelCatalogService,
        config_store: ConfigStore,
    ) -> None:
        self._decode_proxy = decode_proxy
        self._engine_adapter = engine_adapter
        self._model_catalog = model_catalog
        self._config_store = config_store
        self._active: CompareLoadedPair | None = None

    @property
    def active_pair(self) -> CompareLoadedPair | None:
        """Return the currently loaded comparison pair, if any."""
        return self._active

    def close_active(self) -> None:
        """Close and clear the currently active comparison buffers."""
        if self._active is not None:
            self._active.close()
            self._active = None

    def _replace_active(self, pair: CompareLoadedPair) -> CompareLoadedPair:
        self.close_active()
        self._active = pair
        return pair

    def _decode_side(
        self,
        source: str | Path | bytes,
        *,
        auto_transform: bool,
    ) -> tuple[DecodedFrame, AnimatedFrameSequence | None]:
        if self._decode_proxy.is_animated(source):
            seq = self._decode_proxy.open_animation(source, max_edge=ANIMATION_MAX_EDGE)
            frame = seq.get_frame(0)
            return frame, seq
        frame = self._decode_proxy.decode_static(
            source,
            max_edge=STATIC_MAX_EDGE,
            auto_transform=auto_transform,
        )
        return frame, None

    def _build_pair(
        self,
        *,
        entry_kind: CompareEntryKind,
        before_input: str | Path | bytes,
        after_input: str | Path | bytes,
        before_label: str,
        after_label: str,
        before_path: str | None,
        after_path: str | None,
        before_size: int,
        after_size: int,
        auto_transform: bool,
        metrics: CompareMetrics | None,
        after_bytes: bytes | None = None,
        after_format: str = "",
    ) -> CompareLoadedPair:
        before_frame, before_seq = self._decode_side(before_input, auto_transform=auto_transform)
        try:
            after_frame, after_seq = self._decode_side(after_input, auto_transform=auto_transform)
        except Exception:
            if before_seq is not None:
                before_seq.close()
            raise

        timeline: AnimationTimeline | None = None
        if before_seq is not None or after_seq is not None:
            timeline = AnimationTimeline(
                before_delays_ms=before_seq.delays_ms if before_seq is not None else (),
                after_delays_ms=after_seq.delays_ms if after_seq is not None else (),
            )

        session = CompareSession(
            entry_kind=entry_kind,
            before=CompareSource(
                label=before_label,
                path=before_path,
                file_size_bytes=before_size,
                width=before_frame.orig_width,
                height=before_frame.orig_height,
                format_name=before_frame.format_name,
                bit_depth=before_frame.bit_depth,
                is_animated=before_seq is not None,
            ),
            after=CompareSource(
                label=after_label,
                path=after_path,
                file_size_bytes=after_size,
                width=after_frame.orig_width,
                height=after_frame.orig_height,
                format_name=after_frame.format_name,
                bit_depth=after_frame.bit_depth,
                is_animated=after_seq is not None,
            ),
            metrics=metrics,
            timeline=timeline,
            before_downsampled=before_frame.downsampled,
            after_downsampled=after_frame.downsampled,
        )
        pair = CompareLoadedPair(
            session=session,
            before_frame=before_frame,
            after_frame=after_frame,
            before_sequence=before_seq,
            after_sequence=after_seq,
            after_bytes=after_bytes,
            after_format=after_format,
        )
        return self._replace_active(pair)

    def open_batch_item(
        self,
        item: ImageTaskItem,
        *,
        model_name: str = "",
        auto_transform: bool | None = None,
    ) -> CompareLoadedPair:
        """Open Entry A: completed batch image item with recorded timings."""
        use_auto = (
            self._config_store.get_settings().auto_transform
            if auto_transform is None
            else auto_transform
        )
        metrics = CompareMetrics(
            model_name=model_name,
            tick_s=item.tick_s,
            decode_tick_s=item.decode_tick_s,
            proc_tick_s=item.proc_tick_s,
            encode_tick_s=item.encode_tick_s,
        )
        return self._build_pair(
            entry_kind=CompareEntryKind.BATCH_ITEM,
            before_input=item.src_path,
            after_input=item.dst_path,
            before_label=Path(item.src_path).name,
            after_label=Path(item.dst_path).name,
            before_path=item.src_path,
            after_path=item.dst_path,
            before_size=_file_size(item.src_path),
            after_size=_file_size(item.dst_path),
            auto_transform=use_auto,
            metrics=metrics,
        )

    def open_manual_pair(
        self,
        before_path: str | Path,
        after_path: str | Path,
        *,
        auto_transform: bool | None = None,
    ) -> CompareLoadedPair:
        """Open Entry C: arbitrary local before/after pair without model or timings."""
        use_auto = (
            self._config_store.get_settings().auto_transform
            if auto_transform is None
            else auto_transform
        )
        before_p = Path(before_path)
        after_p = Path(after_path)
        return self._build_pair(
            entry_kind=CompareEntryKind.MANUAL_PAIR,
            before_input=before_p,
            after_input=after_p,
            before_label=before_p.name,
            after_label=after_p.name,
            before_path=str(before_p),
            after_path=str(after_p),
            before_size=_file_size(before_p),
            after_size=_file_size(after_p),
            auto_transform=use_auto,
            metrics=None,
        )

    def run_quick_compare(
        self,
        src_path: str | Path,
        *,
        model_key: str | LogicalModelKey,
        tta: bool = False,
        scale: float = 2.0,
        width: int = 0,
        height: int = 0,
        output_format: str = "auto",
        tile_size: int = 0,
    ) -> CompareLoadedPair:
        """Execute Entry B: idle-gated single-image quick-run preview kept in memory."""
        src = Path(src_path)
        src_bytes = src.read_bytes()
        model_index = self._model_catalog.resolve_model_index(model_key, tta=tta)
        spec = self._model_catalog.get_model(model_key)
        model_label = spec.display_name if spec is not None else str(model_key)
        if tta:
            model_label = f"{model_label} (TTA)"

        settings = self._config_store.get_settings()
        out_fmt = "" if output_format in ("", "auto") else output_format.lower()

        with self._engine_adapter.lease("compare_quick_run"):
            res = self._engine_adapter.process(
                src_bytes,
                model_index,
                scale=scale,
                width=width,
                height=height,
                output_format=out_fmt,
                tile_size=tile_size,
            )

        if res.data is None or res.error:
            raise DomainError(
                res.error or "Quick-run processing failed",
                code=res.error_code or "process_error",
            )

        metrics = CompareMetrics(
            model_name=model_label,
            tick_s=res.tick_s,
            decode_tick_s=res.decode_tick_s,
            proc_tick_s=res.proc_tick_s,
            encode_tick_s=res.encode_tick_s,
        )
        return self._build_pair(
            entry_kind=CompareEntryKind.QUICK_RUN,
            before_input=src_bytes,
            after_input=res.data,
            before_label=src.name,
            after_label=f"{src.stem}_preview.{res.format or 'png'}",
            before_path=str(src),
            after_path=None,
            before_size=len(src_bytes),
            after_size=len(res.data),
            auto_transform=settings.auto_transform,
            metrics=metrics,
            after_bytes=res.data,
            after_format=res.format,
        )

    def save_quick_result(self, dst_path: str | Path) -> Path:
        """Atomically save the active quick-run output buffer to disk."""
        if self._active is None or self._active.after_bytes is None:
            raise DomainError("No quick-run preview buffer is available to save", code="no_preview")
        target = Path(dst_path)
        _atomic_write_bytes(target, self._active.after_bytes)
        return target
