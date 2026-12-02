#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from trajlite_fuse.config import apply_overrides, load_config
from trajlite_fuse.engine import FourStageTrainer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train TrajLite-Fuse through stages 1-4")
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--set", action="append", default=[], metavar="KEY=VALUE",
        help="Repeatable dotted YAML override, e.g. model.base_only=true",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    config = apply_overrides(config, args.set)
    if args.resume is not None:
        config["train"]["resume"] = args.resume
    if args.device is not None:
        config["train"]["device"] = args.device
    output = Path(config["train"]["output_dir"])
    if output.exists() and any(output.iterdir()) and not config["train"].get("resume"):
        raise FileExistsError(f"Choose a new training directory or resume explicitly: {output}")
    FourStageTrainer(config).train()


if __name__ == "__main__":
    main()
