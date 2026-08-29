"""Mean ± std over seeds for a single opsd_suite method."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from easyopd.opsd_suite.methods import suite_run_dir

BENCHMARKS = ["aime24", "aime25", "hmmt25", "math500", "amc23"]
COLS = BENCHMARKS + ["macro_avg", "avg_tokens"]
PENDING = "待测"


def is_numeric(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def mean_std(vals: list[float], ddof: int = 1) -> tuple[float, float]:
    n = len(vals)
    if n == 0:
        raise ValueError("mean_std requires at least one value")
    mean = sum(vals) / n
    if n == 1:
        return mean, 0.0
    var = sum((x - mean) ** 2 for x in vals) / (n - ddof)
    return mean, math.sqrt(var)


def fmt_mean_std(mean: float, std: float, col: str) -> str:
    if col == "avg_tokens":
        return f"{mean:.0f} ± {std:.0f}"
    return f"{mean:.1f} ± {std:.1f}"


def load_eval(path: Path) -> dict | None:
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def summarize_method(
    method: str,
    model_name: str,
    seeds: list[int],
    root: str | Path = "outputs/opsd_suite",
) -> dict:
    per_seed: list[dict] = []
    missing: list[int] = []
    pending: list[int] = []

    for seed in seeds:
        metrics_path = suite_run_dir(method, seed, model_name, root) / "eval_metrics.json"
        row = load_eval(metrics_path)
        if row is None:
            missing.append(seed)
            continue
        if row.get("status") != "completed":
            pending.append(seed)
            continue
        per_seed.append(row)

    summary: dict[str, Any] = {
        "method": method,
        "model_name": model_name,
        "seeds": seeds,
        "n_completed": len(per_seed),
        "missing_seeds": missing,
        "pending_seeds": pending,
        "status": "completed" if len(per_seed) == len(seeds) else "partial",
        "per_seed": [
            {c: s.get(c) for c in COLS + ["seed", "status"]}
            for s in per_seed
        ],
        "mean": {},
        "std": {},
        "mean_std": {},
    }

    if not per_seed:
        for col in COLS:
            summary["mean"][col] = PENDING
            summary["std"][col] = PENDING
            summary["mean_std"][col] = PENDING
        summary["status"] = "pending"
        return summary

    for col in COLS:
        vals = [s[col] for s in per_seed if is_numeric(s.get(col))]
        if not vals:
            summary["mean"][col] = PENDING
            summary["std"][col] = PENDING
            summary["mean_std"][col] = PENDING
            continue
        mean, std = mean_std(vals)
        summary["mean"][col] = mean
        summary["std"][col] = std
        summary["mean_std"][col] = fmt_mean_std(mean, std, col)

    return summary


def format_table(summary: dict) -> str:
    header = "| method | AIME24 | AIME25 | HMMT25 | MATH500 | AMC23 | macro_avg | avg_tokens |"
    sep = "|---|---:|---:|---:|---:|---:|---:|---:|"
    cells = [summary["mean_std"].get(c, PENDING) for c in COLS]
    row = (
        f"| {summary['method']} | {cells[0]} | {cells[1]} | {cells[2]} | "
        f"{cells[3]} | {cells[4]} | {cells[5]} | {cells[6]} |"
    )
    lines = [
        header,
        sep,
        row,
        "",
        f"model={summary['model_name']}  seeds={summary['seeds']}  "
        f"completed={summary['n_completed']}/{len(summary['seeds'])}  "
        f"status={summary['status']}",
    ]
    return "\n".join(lines)
