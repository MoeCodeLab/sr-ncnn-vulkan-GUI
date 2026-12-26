"""Zero-Qt early-dispatch entry point for ``sr-ncnn-vulkan-GUI``."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence


def _parse_smoke_test_args(argv: Sequence[str]) -> argparse.Namespace | None:
    if "--smoke-test-model" not in argv:
        return None
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--smoke-test-model", required=True)
    parser.add_argument("--result-out", required=True)
    args, _ = parser.parse_known_args(list(argv))
    return args


def main(argv: Sequence[str] | None = None) -> int:
    """Dispatch ``--smoke-test-model`` without importing Qt, else launch the GUI."""
    args_list = list(sys.argv[1:] if argv is None else argv)
    smoke_args = _parse_smoke_test_args(args_list)
    if smoke_args is not None:
        from sr_gui.infra.model_smoke_test import main_from_args

        return int(main_from_args(smoke_args.smoke_test_model, smoke_args.result_out))

    from sr_gui.app import main as gui_main

    return int(gui_main(args_list))


if __name__ == "__main__":
    raise SystemExit(main())
