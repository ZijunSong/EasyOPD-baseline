#!/usr/bin/env python3
"""Summarize 3-seed opsd_suite results as mean ± std."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from easyopd.opsd_suite.methods import DEFAULT_SCREEN_MODEL, DEFAULT_SEEDS, model_slug
from easyopd.opsd_suite.summarize import format_table, summarize_method


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", required=True)
    parser.add_argument("--model_name", "--model-name", "--model", dest="model_name",
                        default=DEFAULT_SCREEN_MODEL)
    parser.add_argument("--seeds", default=",".join(str(s) for s in DEFAULT_SEEDS))
    parser.add_argument("--root", default="outputs/opsd_suite")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    summary = summarize_method(args.method, args.model_name, seeds, root=args.root)
    print(format_table(summary))

    out_path = Path(
        args.output
        or f"{args.root}/{args.method}/{model_slug(args.model_name)}/summary.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
