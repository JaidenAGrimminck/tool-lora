"""Compatibility entry point for sequential adapter reuse with CSV export."""

import os
import sys

from tool_selection.eval_adapter import main as evaluate


def main(argv: list[str] | None = None) -> None:
    evaluate(argv, legacy_csv=True)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
