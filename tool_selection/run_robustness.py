from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from tool_selection.backends import create_backend
from tool_selection.run_eval import run


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--catalog-order-seeds",
        type=int,
        nargs="+",
        default=[101, 202, 303, 404, 505],
    )
    args = parser.parse_args()

    config = json.loads(args.config.read_text())
    backend = create_backend(config)

    # One exact replay, followed by order-robustness runs using the same loaded model.
    run(args.config, backend_override=backend)
    for seed in args.catalog_order_seeds:
        run(args.config, catalog_order_seed_override=seed, backend_override=backend)

    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
