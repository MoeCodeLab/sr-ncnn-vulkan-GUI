"""Isolated one-shot CPU smoke tester for custom ncnn models (allowed import site 3/3)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from sr_gui.domain.models import CustomModelSpec, SmokeTestResult

_CREATE_NO_WINDOW = 0x08000000


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_path, path)


def main_from_args(
    payload_path: str | Path,
    result_out_path: str | Path,
    *,
    sr_module: Any = None,
) -> int:
    """Execute the isolated CPU custom-model smoke test and write structured JSON.

    Always exits with code ``0`` when execution completes normally and reports
    validation failures via ``{"ok": false, ...}`` in ``result_out_path``.
    """
    start = time.monotonic()
    result_path = Path(result_out_path)
    sr_mod = sr_module
    initialized = False

    def _finish(ok: bool, error_code: str = "", error: str = "") -> int:
        elapsed_ms = (time.monotonic() - start) * 1000.0
        _atomic_write_json(
            result_path,
            {
                "ok": ok,
                "error_code": error_code,
                "error": error,
                "elapsed_ms": elapsed_ms,
            },
        )
        return 0

    try:
        payload = json.loads(Path(payload_path).read_text(encoding="utf-8"))
        model_id = str(payload["id"])
        model_dir = str(payload["model_dir"])
        file_name = str(payload["file_name"])
        engine = str(payload["engine"])
        scale = int(payload["scale"])
        prepadding = int(payload.get("prepadding", -1))
        noise = int(payload.get("noise", -1))
    except Exception as exc:
        return _finish(False, "invalid_payload", f"Failed to parse smoke-test payload: {exc}")

    try:
        if sr_mod is None:
            from sr_vulkan import sr_vulkan as sr_mod

        sr_mod.init()
        initialized = True
        sr_mod.setThreadNum(0, 0, 0)
        rc = int(sr_mod.initSet(-1, 0, noDefaultPath=1))
        if rc < 0:
            err = str(sr_mod.getLastError() or "CPU initSet failed")
            return _finish(False, "init_failed", err)

        model_idx = int(
            sr_mod.registerModel(
                modelName=f"custom_{model_id}",
                modelDir=model_dir,
                scale=scale,
                prepadding=prepadding,
                engine=engine,
                noise=noise,
                fileName=file_name,
            )
        )
        if model_idx <= 0:
            err = str(sr_mod.getLastError() or "registerModel failed")
            return _finish(False, "register_failed", err)

        sample = bytes(16 * 16 * 3)
        res = sr_mod.processRaw(
            sample,
            16,
            16,
            3,
            model_idx,
            scale=float(scale),
        )
        if res is None:
            err = str(sr_mod.getLastError() or "processRaw returned None")
            return _finish(False, "process_failed", err)

        out_data = res.get("data")
        err = str(res.get("error", "") or "")
        err_code = str(
            res.get("errorCode", "") or ("ok" if out_data is not None else "model_error")
        )
        if out_data is None or err:
            return _finish(False, err_code, err or "processRaw produced empty output")

        return _finish(True, "ok", "")
    except Exception as exc:
        return _finish(False, "exception", str(exc))
    finally:
        if initialized and sr_mod is not None:
            try:
                sr_mod.stop(wait=True)
            except Exception:
                pass


class CustomModelSmokeTester:
    """Launch an isolated subprocess to validate a custom ncnn model on CPU."""

    def build_command(self, payload_path: Path, result_out_path: Path) -> list[str]:
        """Build the smoke-test command for frozen or source execution."""
        if getattr(sys, "frozen", False):
            return [
                sys.executable,
                "--smoke-test-model",
                str(payload_path),
                "--result-out",
                str(result_out_path),
            ]
        return [
            sys.executable,
            "-m",
            "sr_gui",
            "--smoke-test-model",
            str(payload_path),
            "--result-out",
            str(result_out_path),
        ]

    def run(self, spec: CustomModelSpec, *, timeout_s: float = 30.0) -> SmokeTestResult:
        """Run the isolated CPU smoke test with a strict timeout."""
        start = time.monotonic()
        with tempfile.TemporaryDirectory(prefix="sr_gui_smoke_") as tmp_dir:
            tmp_root = Path(tmp_dir)
            payload_path = tmp_root / "payload.json"
            result_path = tmp_root / "result.json"
            payload_path.write_text(
                json.dumps(spec.to_dict(), ensure_ascii=False),
                encoding="utf-8",
            )

            cmd = self.build_command(payload_path, result_path)
            env = os.environ.copy()
            if not getattr(sys, "frozen", False):
                src_root = str(Path(__file__).resolve().parents[2])
                existing_py = env.get("PYTHONPATH", "")
                env["PYTHONPATH"] = (
                    f"{src_root}{os.pathsep}{existing_py}" if existing_py else src_root
                )

            popen_kwargs: dict[str, Any] = {
                "stdout": subprocess.DEVNULL,
                "stderr": subprocess.DEVNULL,
                "env": env,
            }
            if sys.platform == "win32":
                popen_kwargs["creationflags"] = _CREATE_NO_WINDOW

            try:
                proc = subprocess.run(cmd, timeout=timeout_s, check=False, **popen_kwargs)
            except subprocess.TimeoutExpired:
                return SmokeTestResult(
                    ok=False,
                    error_code="timeout",
                    error=f"Custom model smoke test timed out after {timeout_s:.1f}s",
                    elapsed_ms=(time.monotonic() - start) * 1000.0,
                )
            except OSError as exc:
                return SmokeTestResult(
                    ok=False,
                    error_code="spawn_error",
                    error=f"Failed to start smoke-test subprocess: {exc}",
                    elapsed_ms=(time.monotonic() - start) * 1000.0,
                )

            elapsed_ms = (time.monotonic() - start) * 1000.0
            if proc.returncode != 0:
                return SmokeTestResult(
                    ok=False,
                    error_code="process_crash",
                    error=f"Smoke-test subprocess exited with code {proc.returncode}",
                    elapsed_ms=elapsed_ms,
                )

            if not result_path.exists():
                return SmokeTestResult(
                    ok=False,
                    error_code="invalid_result",
                    error="Smoke-test subprocess did not write a result JSON file",
                    elapsed_ms=elapsed_ms,
                )

            try:
                data = json.loads(result_path.read_text(encoding="utf-8"))
                return SmokeTestResult(
                    ok=bool(data["ok"]),
                    error_code=str(data.get("error_code", "")),
                    error=str(data.get("error", "")),
                    elapsed_ms=float(data.get("elapsed_ms", elapsed_ms)),
                )
            except Exception as exc:
                return SmokeTestResult(
                    ok=False,
                    error_code="invalid_result",
                    error=f"Smoke-test result JSON is malformed: {exc}",
                    elapsed_ms=elapsed_ms,
                )
