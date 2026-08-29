#!/usr/bin/env python3
"""Aggregate opsd_suite results into main comparison table."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from easyopd.opsd_suite.methods import (
    ALL_METHODS,
    BASELINE_METHODS,
    DEFAULT_SCREEN_MODEL,
    SUITE_METHODS,
    suite_run_dir,
)

BENCHMARKS = ["aime24", "aime25", "hmmt25", "math500", "amc23"]
PENDING = "待测"
COLS = BENCHMARKS + ["macro_avg", "avg_tokens"]


def load_eval(root: Path, method: str, seed: int, model_name: str) -> dict | None:
    p = suite_run_dir(method, seed, model_name, root) / "eval_metrics.json"
    if p.exists():
        with open(p) as f:
            return json.load(f)
    # backward compat: outputs/opsd_suite/{method}/seed{seed}/
    legacy = root / method / f"seed{seed}" / "eval_metrics.json"
    if legacy.exists():
        with open(legacy) as f:
            return json.load(f)
    return None


def is_numeric(val) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def aggregate_seeds(scores_list: list[dict]) -> dict:
    if not scores_list:
        return {c: PENDING for c in COLS}

    if any(s.get("status") == "pending" for s in scores_list):
        return {c: PENDING for c in COLS}

    agg: dict = {}
    for col in COLS:
        vals = [s.get(col) for s in scores_list if is_numeric(s.get(col))]
        agg[col] = sum(vals) / len(vals) if vals else PENDING
    return agg


def fmt_cell(val, col: str) -> str:
    if val == PENDING or val is None:
        return PENDING
    if is_numeric(val):
        if col == "avg_tokens":
            return f"{val:.0f}"
        return f"{val:.1f}"
    return str(val)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="outputs/opsd_suite")
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--model_name", "--model-name", dest="model_name", default=DEFAULT_SCREEN_MODEL)
    parser.add_argument("--output", default="outputs/opsd_suite/aggregate_results.json")
    args = parser.parse_args()

    root = Path(args.root)
    seeds = [int(s) for s in args.seeds.split(",")]

    table = []
    for method in ALL_METHODS:
        seed_scores = [load_eval(root, method, seed, args.model_name) for seed in seeds]
        seed_scores = [s for s in seed_scores if s is not None]
        agg = aggregate_seeds(seed_scores)
        row = {"method": method, **agg}
        if method in BASELINE_METHODS:
            row["kind"] = "baseline"
        else:
            row["kind"] = "opsd_method"
        if not seed_scores:
            row["status"] = "pending"
        elif any(s.get("status") == "pending" for s in seed_scores):
            row["status"] = "pending"
        else:
            row["status"] = "completed"
        table.append(row)

    out = {"seeds": seeds, "status": "pending", "results": table}
    if all(r.get("status") == "completed" for r in table):
        out["status"] = "completed"

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    header = "| method | AIME24 | AIME25 | HMMT25 | MATH500 | AMC23 | macro_avg | avg_tokens |"
    sep = "|---|---:|---:|---:|---:|---:|---:|---:|"
    print(header)
    print(sep)
    for row in table:
        label = row["method"]
        if row.get("kind") == "baseline":
            label = f"{label} (baseline)"
        cells = [fmt_cell(row.get(c, PENDING), c) for c in COLS]
        print(
            f"| {label} | {cells[0]} | {cells[1]} | {cells[2]} | "
            f"{cells[3]} | {cells[4]} | {cells[5]} | {cells[6]} |"
        )
    print(f"\nSaved -> {args.output}")


if __name__ == "__main__":
    main()
