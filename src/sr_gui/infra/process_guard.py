"""Cross-platform process-tree termination guard (Win32 Job Object)."""

from __future__ import annotations

import ctypes
import logging
import sys
from typing import Any

logger = logging.getLogger("sr_gui.infra.process_guard")

_JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9
_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
_ERROR_ACCESS_DENIED = 5


class _IoCounters(ctypes.Structure):
    _fields_ = [
        ("ReadOperationCount", ctypes.c_uint64),
        ("WriteOperationCount", ctypes.c_uint64),
        ("OtherOperationCount", ctypes.c_uint64),
        ("ReadTransferCount", ctypes.c_uint64),
        ("WriteTransferCount", ctypes.c_uint64),
        ("OtherTransferCount", ctypes.c_uint64),
    ]


class _JobObjectBasicLimitInformation(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_uint64),
        ("PerJobUserTimeLimit", ctypes.c_uint64),
        ("LimitFlags", ctypes.c_uint32),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", ctypes.c_uint32),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", ctypes.c_uint32),
        ("SchedulingClass", ctypes.c_uint32),
    ]


class _JobObjectExtendedLimitInformation(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _JobObjectBasicLimitInformation),
        ("IoInfo", _IoCounters),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


class ProcessGuard:
    """Bind the current process to a Win32 Job Object with KILL_ON_JOB_CLOSE.

    IMPORTANT: Once assigned, the Job Object handle MUST stay open for the entire
    process lifetime and must never be explicitly closed, because closing it causes
    Windows to terminate the host GUI process along with its children.
    """

    def __init__(self) -> None:
        self._job_handle: Any = None
        self._installed = False

    @property
    def is_installed(self) -> bool:
        """Return True if a Job Object guard is actively attached."""
        return self._installed

    def install(self) -> bool:
        """Install the OS process-tree guard if supported on this platform."""
        if self._installed:
            return True
        if sys.platform != "win32":
            return False

        kernel32 = getattr(ctypes, "windll", None)
        if kernel32 is None:
            return False
        k32 = kernel32.kernel32
        k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p]
        k32.CreateJobObjectW.restype = ctypes.c_void_p
        k32.SetInformationJobObject.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_uint32,
        ]
        k32.SetInformationJobObject.restype = ctypes.c_int
        k32.AssignProcessToJobObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        k32.AssignProcessToJobObject.restype = ctypes.c_int
        k32.GetCurrentProcess.argtypes = []
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.GetLastError.argtypes = []
        k32.GetLastError.restype = ctypes.c_uint32
        k32.CloseHandle.argtypes = [ctypes.c_void_p]
        k32.CloseHandle.restype = ctypes.c_int

        job = k32.CreateJobObjectW(None, None)
        if not job:
            err = int(k32.GetLastError())
            logger.warning("CreateJobObjectW failed with error %d; continuing unguarded", err)
            return False

        info = _JobObjectExtendedLimitInformation()
        info.BasicLimitInformation.LimitFlags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        ok = k32.SetInformationJobObject(
            job,
            _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
            ctypes.byref(info),
            ctypes.sizeof(info),
        )
        if not ok:
            err = int(k32.GetLastError())
            logger.warning("SetInformationJobObject failed with error %d; closing job handle", err)
            k32.CloseHandle(job)
            return False

        current_proc = k32.GetCurrentProcess()
        assigned = k32.AssignProcessToJobObject(job, current_proc)
        if not assigned:
            err = int(k32.GetLastError())
            if err == _ERROR_ACCESS_DENIED:
                logger.warning(
                    "AssignProcessToJobObject returned ERROR_ACCESS_DENIED (5); "
                    "continuing without Job Object guard"
                )
            else:
                logger.warning(
                    "AssignProcessToJobObject failed with error %d; continuing unguarded",
                    err,
                )
            k32.CloseHandle(job)
            return False

        # Intentionally retain the handle without ever calling CloseHandle.
        self._job_handle = job
        self._installed = True
        return True
