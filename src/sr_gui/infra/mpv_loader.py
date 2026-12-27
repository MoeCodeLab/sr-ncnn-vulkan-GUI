"""Dynamic ``ctypes`` loader and typed thin client wrapper for external ``libmpv`` v2."""

from __future__ import annotations

import ctypes
import ctypes.util
import os
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MPV_MIN_CLIENT_API_VERSION = 0x00020000  # libmpv v2 (mpv >= 0.35)
_WIN_LOAD_DLL_DIR_AND_DEFAULT = 0x00001100

# libmpv constants (from mpv/client.h & mpv/render.h / mpv/render_gl.h)
MPV_FORMAT_NONE = 0
MPV_FORMAT_STRING = 1
MPV_FORMAT_FLAG = 3
MPV_FORMAT_INT64 = 4
MPV_FORMAT_DOUBLE = 5

MPV_EVENT_NONE = 0
MPV_EVENT_SHUTDOWN = 1
MPV_EVENT_END_FILE = 7
MPV_EVENT_FILE_LOADED = 8
MPV_EVENT_SEEK = 20
MPV_EVENT_PLAYBACK_RESTART = 21
MPV_EVENT_PROPERTY_CHANGE = 22

MPV_RENDER_PARAM_API_TYPE = 1
MPV_RENDER_PARAM_OPENGL_INIT_PARAMS = 2
MPV_RENDER_PARAM_OPENGL_FBO = 3
MPV_RENDER_PARAM_FLIP_Y = 4

_WAKEUP_CB_TYPE = ctypes.CFUNCTYPE(None, ctypes.c_void_p)
_GET_PROC_ADDR_CB_TYPE = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p)


class _MpvEventProperty(ctypes.Structure):
    _fields_ = [
        ("name", ctypes.c_char_p),
        ("format", ctypes.c_int),
        ("data", ctypes.c_void_p),
    ]


class _MpvEvent(ctypes.Structure):
    _fields_ = [
        ("event_id", ctypes.c_int),
        ("error", ctypes.c_int),
        ("reply_userdata", ctypes.c_uint64),
        ("data", ctypes.c_void_p),
    ]


class _MpvOpenGLInitParams(ctypes.Structure):
    _fields_ = [
        ("get_proc_address", _GET_PROC_ADDR_CB_TYPE),
        ("get_proc_address_ctx", ctypes.c_void_p),
    ]


class _MpvOpenGLFbo(ctypes.Structure):
    _fields_ = [
        ("fbo", ctypes.c_int),
        ("w", ctypes.c_int),
        ("h", ctypes.c_int),
        ("internal_format", ctypes.c_int),
    ]


class _MpvRenderParam(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("data", ctypes.c_void_p),
    ]


@dataclass(frozen=True)
class MpvLibraryInfo:
    """Result of probing for an external ``libmpv`` shared library."""

    available: bool
    library_path: str = ""
    api_version: int = 0
    configured_path: str = ""
    error: str = ""


@dataclass(frozen=True)
class MpvEventData:
    """Typed Python representation of one drained ``mpv_event``."""

    event_id: int
    error: int = 0
    property_name: str = ""
    property_value: object = None


def _platform_candidate_names() -> tuple[str, ...]:
    if sys.platform == "win32":
        return ("libmpv-2.dll", "mpv-2.dll")
    if sys.platform == "darwin":
        return ("libmpv.2.dylib", "libmpv.dylib")
    return ("libmpv.so.2", "libmpv.so")


def _iter_candidate_paths(configured_path: str = "") -> list[Path]:
    names = _platform_candidate_names()
    candidates: list[Path] = []
    seen: set[str] = set()

    def _add(path: Path) -> None:
        key = os.path.normcase(os.path.normpath(str(path)))
        if key not in seen:
            seen.add(key)
            candidates.append(path)

    cleaned = configured_path.strip().strip('"').strip("'")
    if cleaned:
        p = Path(cleaned).expanduser()
        if p.is_file():
            _add(p)
        elif p.is_dir():
            for name in names:
                _add(p / name)
            if sys.platform == "darwin":
                for name in names:
                    _add(p / "Contents" / "Frameworks" / name)
        else:
            # Keep non-existent explicit path so caller gets a clear error.
            _add(p)
        return candidates

    if sys.platform == "darwin":
        for base in (
            Path("/opt/homebrew/lib"),
            Path("/usr/local/lib"),
            Path("/Applications/mpv.app/Contents/MacOS/lib"),
            Path("/Applications/mpv.app/Contents/Frameworks"),
        ):
            for name in names:
                if (base / name).is_file():
                    _add(base / name)
    elif sys.platform == "win32":
        for entry in os.environ.get("PATH", "").split(os.pathsep):
            if not entry:
                continue
            d = Path(entry)
            for name in names:
                if (d / name).is_file():
                    _add(d / name)
    else:
        for base in (
            Path("/usr/lib/x86_64-linux-gnu"),
            Path("/usr/lib/aarch64-linux-gnu"),
            Path("/usr/lib64"),
            Path("/usr/lib"),
            Path("/usr/local/lib"),
        ):
            for name in names:
                if (base / name).is_file():
                    _add(base / name)

    found = ctypes.util.find_library("mpv")
    if found:
        _add(Path(found))
    for name in names:
        _add(Path(name))

    return candidates


def _load_cdll(path: Path) -> ctypes.CDLL:
    if sys.platform == "win32" and path.is_absolute():
        return ctypes.CDLL(str(path), winmode=_WIN_LOAD_DLL_DIR_AND_DEFAULT)
    return ctypes.CDLL(str(path))


def _configure_lib_signatures(lib: ctypes.CDLL) -> None:
    lib.mpv_client_api_version.argtypes = []
    lib.mpv_client_api_version.restype = ctypes.c_ulong

    lib.mpv_create.argtypes = []
    lib.mpv_create.restype = ctypes.c_void_p

    lib.mpv_initialize.argtypes = [ctypes.c_void_p]
    lib.mpv_initialize.restype = ctypes.c_int

    lib.mpv_terminate_destroy.argtypes = [ctypes.c_void_p]
    lib.mpv_terminate_destroy.restype = None

    lib.mpv_set_option.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.mpv_set_option.restype = ctypes.c_int

    lib.mpv_set_option_string.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p]
    lib.mpv_set_option_string.restype = ctypes.c_int

    lib.mpv_set_property.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.mpv_set_property.restype = ctypes.c_int

    lib.mpv_set_property_string.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p]
    lib.mpv_set_property_string.restype = ctypes.c_int

    lib.mpv_get_property.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.mpv_get_property.restype = ctypes.c_int

    lib.mpv_free.argtypes = [ctypes.c_void_p]
    lib.mpv_free.restype = None

    lib.mpv_command.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_char_p)]
    lib.mpv_command.restype = ctypes.c_int

    lib.mpv_observe_property.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_char_p,
        ctypes.c_int,
    ]
    lib.mpv_observe_property.restype = ctypes.c_int

    lib.mpv_wait_event.argtypes = [ctypes.c_void_p, ctypes.c_double]
    lib.mpv_wait_event.restype = ctypes.POINTER(_MpvEvent)

    lib.mpv_set_wakeup_callback.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    lib.mpv_set_wakeup_callback.restype = None

    if hasattr(lib, "mpv_render_context_create"):
        lib.mpv_render_context_create.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            ctypes.POINTER(_MpvRenderParam),
        ]
        lib.mpv_render_context_create.restype = ctypes.c_int

        lib.mpv_render_context_set_update_callback.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        lib.mpv_render_context_set_update_callback.restype = None

        lib.mpv_render_context_render.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_MpvRenderParam),
        ]
        lib.mpv_render_context_render.restype = ctypes.c_int

        lib.mpv_render_context_free.argtypes = [ctypes.c_void_p]
        lib.mpv_render_context_free.restype = None


def probe_libmpv(configured_path: str = "") -> MpvLibraryInfo:
    """Probe for an external ``libmpv`` v2 shared library without starting playback."""
    cleaned = configured_path.strip()
    candidates = _iter_candidate_paths(cleaned)
    last_err = ""
    for candidate in candidates:
        if cleaned and not candidate.exists():
            last_err = f"libmpv not found at {candidate}"
            continue
        try:
            lib = _load_cdll(candidate)
            _configure_lib_signatures(lib)
            api_ver = int(lib.mpv_client_api_version())
        except Exception as exc:
            last_err = str(exc)
            continue
        if api_ver < MPV_MIN_CLIENT_API_VERSION:
            last_err = (
                f"Incompatible libmpv API version 0x{api_ver:08x} "
                f"(requires >= 0x{MPV_MIN_CLIENT_API_VERSION:08x})"
            )
            continue
        return MpvLibraryInfo(
            available=True,
            library_path=str(candidate),
            api_version=api_ver,
            configured_path=cleaned,
        )

    return MpvLibraryInfo(
        available=False,
        configured_path=cleaned,
        error=last_err if cleaned else "",
    )


class MpvClient:
    """Typed, lifecycle-safe wrapper around a single ``mpv_handle*`` instance."""

    def __init__(self, library_path: str) -> None:
        lib = _load_cdll(Path(library_path))
        _configure_lib_signatures(lib)
        api_ver = int(lib.mpv_client_api_version())
        if api_ver < MPV_MIN_CLIENT_API_VERSION:
            raise RuntimeError(f"Unsupported libmpv API version: 0x{api_ver:08x}")

        ctx = lib.mpv_create()
        if not ctx:
            raise RuntimeError("mpv_create() returned NULL (check LC_NUMERIC='C')")

        self._lib = lib
        self._ctx: int | None = int(ctx)
        self._render_ctx: int | None = None
        self._closing = False
        # Retain strong references to CFUNCTYPE callbacks until after destroy.
        self._wakeup_cb_ref: Any = None
        self._render_update_cb_ref: Any = None
        self._get_proc_addr_cb_ref: Any = None
        self._api_type_buf: Any = None

    @property
    def is_closed(self) -> bool:
        """Return True once shutdown has begun or completed."""
        return self._closing or self._ctx is None

    def set_option_string(self, name: str, value: str, *, ignore_error: bool = False) -> int:
        """Set a string option on the mpv handle."""
        if self._ctx is None:
            return -1
        rc = int(
            self._lib.mpv_set_option_string(
                ctypes.c_void_p(self._ctx),
                name.encode("utf-8"),
                value.encode("utf-8"),
            )
        )
        if rc < 0 and not ignore_error:
            raise RuntimeError(f"mpv_set_option_string({name!r}, {value!r}) failed: {rc}")
        return rc

    def set_wid(self, wid: int) -> None:
        """Bind a native window handle (``HWND`` or X11 ``Window``) via ``int64``."""
        if self._ctx is None:
            return
        val = ctypes.c_int64(int(wid))
        rc = int(
            self._lib.mpv_set_option(
                ctypes.c_void_p(self._ctx),
                b"wid",
                MPV_FORMAT_INT64,
                ctypes.byref(val),
            )
        )
        if rc < 0:
            raise RuntimeError(f"mpv_set_option('wid') failed: {rc}")

    def initialize(self) -> None:
        """Finalize option configuration and initialize the mpv core."""
        if self._ctx is None:
            return
        rc = int(self._lib.mpv_initialize(ctypes.c_void_p(self._ctx)))
        if rc < 0:
            raise RuntimeError(f"mpv_initialize() failed: {rc}")

    def set_wakeup_callback(self, callback: Callable[[], None] | None) -> None:
        """Register or clear the edge-triggered wakeup callback safely."""
        if self._ctx is None:
            return
        if callback is None:
            self._lib.mpv_set_wakeup_callback(ctypes.c_void_p(self._ctx), None, None)
            self._wakeup_cb_ref = None
            return

        def _trampoline(_userdata: int | None) -> None:
            if not self._closing:
                callback()

        cb = _WAKEUP_CB_TYPE(_trampoline)
        self._wakeup_cb_ref = cb
        self._lib.mpv_set_wakeup_callback(
            ctypes.c_void_p(self._ctx),
            ctypes.cast(cb, ctypes.c_void_p),
            None,
        )

    def create_opengl_render_context(
        self,
        get_proc_address: Callable[[bytes], int],
        on_update: Callable[[], None],
    ) -> None:
        """Create an ``mpv_render_context`` bound to the active OpenGL context."""
        if self._ctx is None or not hasattr(self._lib, "mpv_render_context_create"):
            raise RuntimeError("libmpv render context API is unavailable")

        def _gpa(_ctx: int | None, name: bytes) -> int:
            return int(get_proc_address(name))

        gpa_cb = _GET_PROC_ADDR_CB_TYPE(_gpa)
        self._get_proc_addr_cb_ref = gpa_cb
        gl_init = _MpvOpenGLInitParams(get_proc_address=gpa_cb, get_proc_address_ctx=None)
        api_type = ctypes.create_string_buffer(b"opengl")
        self._api_type_buf = api_type

        params = (_MpvRenderParam * 3)(
            _MpvRenderParam(
                type=MPV_RENDER_PARAM_API_TYPE,
                data=ctypes.cast(api_type, ctypes.c_void_p),
            ),
            _MpvRenderParam(
                type=MPV_RENDER_PARAM_OPENGL_INIT_PARAMS,
                data=ctypes.cast(ctypes.byref(gl_init), ctypes.c_void_p),
            ),
            _MpvRenderParam(type=0, data=None),
        )
        out_ctx = ctypes.c_void_p()
        rc = int(
            self._lib.mpv_render_context_create(
                ctypes.byref(out_ctx),
                ctypes.c_void_p(self._ctx),
                params,
            )
        )
        if rc < 0 or not out_ctx.value:
            raise RuntimeError(f"mpv_render_context_create failed: {rc}")
        self._render_ctx = int(out_ctx.value)

        def _update_trampoline(_userdata: int | None) -> None:
            if not self._closing:
                on_update()

        upd_cb = _WAKEUP_CB_TYPE(_update_trampoline)
        self._render_update_cb_ref = upd_cb
        self._lib.mpv_render_context_set_update_callback(
            ctypes.c_void_p(self._render_ctx),
            ctypes.cast(upd_cb, ctypes.c_void_p),
            None,
        )

    def render_opengl(self, fbo_id: int, width: int, height: int) -> None:
        """Render the current frame into the active OpenGL framebuffer."""
        if self._closing or self._render_ctx is None:
            return
        fbo = _MpvOpenGLFbo(
            fbo=int(fbo_id), w=max(1, int(width)), h=max(1, int(height)), internal_format=0
        )
        flip_y = ctypes.c_int(1)
        params = (_MpvRenderParam * 3)(
            _MpvRenderParam(
                type=MPV_RENDER_PARAM_OPENGL_FBO,
                data=ctypes.cast(ctypes.byref(fbo), ctypes.c_void_p),
            ),
            _MpvRenderParam(
                type=MPV_RENDER_PARAM_FLIP_Y,
                data=ctypes.cast(ctypes.byref(flip_y), ctypes.c_void_p),
            ),
            _MpvRenderParam(type=0, data=None),
        )
        self._lib.mpv_render_context_render(ctypes.c_void_p(self._render_ctx), params)

    def free_render_context(self) -> None:
        """Free ``mpv_render_context`` (must run while the GL context is current)."""
        if self._render_ctx is not None:
            rctx = self._render_ctx
            self._render_ctx = None
            try:
                self._lib.mpv_render_context_set_update_callback(
                    ctypes.c_void_p(rctx),
                    None,
                    None,
                )
            except Exception:
                pass
            try:
                self._lib.mpv_render_context_free(ctypes.c_void_p(rctx))
            except Exception:
                pass
        self._render_update_cb_ref = None
        self._get_proc_addr_cb_ref = None
        self._api_type_buf = None

    def observe_property(self, name: str, fmt: int) -> None:
        """Subscribe to property change events."""
        if self._ctx is None:
            return
        self._lib.mpv_observe_property(
            ctypes.c_void_p(self._ctx),
            0,
            name.encode("utf-8"),
            int(fmt),
        )

    def command(self, *args: str) -> int:
        """Execute an mpv command array."""
        if self._closing or self._ctx is None:
            return -1
        encoded = [a.encode("utf-8") for a in args]
        arr = (ctypes.c_char_p * (len(encoded) + 1))(*encoded, None)
        return int(self._lib.mpv_command(ctypes.c_void_p(self._ctx), arr))

    def set_property_flag(self, name: str, value: bool) -> int:
        """Set a boolean flag property."""
        if self._closing or self._ctx is None:
            return -1
        val = ctypes.c_int(1 if value else 0)
        return int(
            self._lib.mpv_set_property(
                ctypes.c_void_p(self._ctx),
                name.encode("utf-8"),
                MPV_FORMAT_FLAG,
                ctypes.byref(val),
            )
        )

    def set_property_double(self, name: str, value: float) -> int:
        """Set a double-precision float property."""
        if self._closing or self._ctx is None:
            return -1
        val = ctypes.c_double(float(value))
        return int(
            self._lib.mpv_set_property(
                ctypes.c_void_p(self._ctx),
                name.encode("utf-8"),
                MPV_FORMAT_DOUBLE,
                ctypes.byref(val),
            )
        )

    def get_property_double(self, name: str, default: float = 0.0) -> float:
        """Read a double property from mpv, returning ``default`` on error."""
        if self._closing or self._ctx is None:
            return default
        val = ctypes.c_double(default)
        rc = int(
            self._lib.mpv_get_property(
                ctypes.c_void_p(self._ctx),
                name.encode("utf-8"),
                MPV_FORMAT_DOUBLE,
                ctypes.byref(val),
            )
        )
        return float(val.value) if rc >= 0 else default

    def get_property_int(self, name: str, default: int = 0) -> int:
        """Read an int64 property from mpv, returning ``default`` on error."""
        if self._closing or self._ctx is None:
            return default
        val = ctypes.c_int64(default)
        rc = int(
            self._lib.mpv_get_property(
                ctypes.c_void_p(self._ctx),
                name.encode("utf-8"),
                MPV_FORMAT_INT64,
                ctypes.byref(val),
            )
        )
        return int(val.value) if rc >= 0 else default

    def get_property_flag(self, name: str, default: bool = False) -> bool:
        """Read a boolean flag property from mpv."""
        if self._closing or self._ctx is None:
            return default
        val = ctypes.c_int(1 if default else 0)
        rc = int(
            self._lib.mpv_get_property(
                ctypes.c_void_p(self._ctx),
                name.encode("utf-8"),
                MPV_FORMAT_FLAG,
                ctypes.byref(val),
            )
        )
        return bool(val.value) if rc >= 0 else default

    def drain_events(self, *, max_events: int = 64) -> list[MpvEventData]:
        """Drain queued mpv events non-blockingly up to ``max_events``."""
        if self._closing or self._ctx is None:
            return []
        events: list[MpvEventData] = []
        for _ in range(max_events):
            ev_ptr = self._lib.mpv_wait_event(ctypes.c_void_p(self._ctx), 0.0)
            if not ev_ptr:
                break
            ev = ev_ptr.contents
            if ev.event_id == MPV_EVENT_NONE:
                break
            prop_name = ""
            prop_val: object = None
            if ev.event_id == MPV_EVENT_PROPERTY_CHANGE and ev.data:
                prop = ctypes.cast(ev.data, ctypes.POINTER(_MpvEventProperty)).contents
                prop_name = prop.name.decode("utf-8", errors="replace") if prop.name else ""
                if prop.data:
                    if prop.format == MPV_FORMAT_DOUBLE:
                        prop_val = float(
                            ctypes.cast(prop.data, ctypes.POINTER(ctypes.c_double)).contents.value
                        )
                    elif prop.format == MPV_FORMAT_FLAG:
                        prop_val = bool(
                            ctypes.cast(prop.data, ctypes.POINTER(ctypes.c_int)).contents.value
                        )
                    elif prop.format == MPV_FORMAT_INT64:
                        prop_val = int(
                            ctypes.cast(prop.data, ctypes.POINTER(ctypes.c_int64)).contents.value
                        )
                    elif prop.format == MPV_FORMAT_STRING:
                        raw_ptr = ctypes.cast(
                            prop.data, ctypes.POINTER(ctypes.c_char_p)
                        ).contents.value
                        prop_val = raw_ptr.decode("utf-8", errors="replace") if raw_ptr else ""
            events.append(
                MpvEventData(
                    event_id=int(ev.event_id),
                    error=int(ev.error),
                    property_name=prop_name,
                    property_value=prop_val,
                )
            )
        return events

    def close(self) -> None:
        """Unregister callbacks and terminate the mpv handle cleanly."""
        self._closing = True
        ctx = self._ctx
        self._ctx = None
        if ctx is not None:
            try:
                self._lib.mpv_set_wakeup_callback(ctypes.c_void_p(ctx), None, None)
            except Exception:
                pass
            if self._render_ctx is not None:
                self.free_render_context()
            try:
                self._lib.mpv_terminate_destroy(ctypes.c_void_p(ctx))
            except Exception:
                pass
        self._wakeup_cb_ref = None
