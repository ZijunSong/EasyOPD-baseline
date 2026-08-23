#!/usr/bin/env python3
"""Evaluate opsd_suite checkpoints on math benchmarks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from easyopd.opsd_suite.methods import ALL_METHODS, EVAL_ONLY_BASELINES

BENCHMARKS = ["aime24", "aime25", "hmmt25", "math500", "amc23"]
PENDING = "待测"


def pending_scores(
    method: str,
    seed: int,
    reason: str = "checkpoint not evaluated",
    extra: dict | None = None,
) -> dict:
    row = {b: PENDING for b in BENCHMARKS}
    row.update({
        "method": method,
        "seed": seed,
        "status": "pending",
        "macro_avg": PENDING,
        "avg_tokens": PENDING,
        "reason": reason,
    })
    if extra:
        row.update(extra)
    return row


def find_checkpoint(method: str, seed: int, checkpoint: str | None) -> Path | None:
    if method in EVAL_ONLY_BASELINES:
        # Eval-only baselines use the base model path from config, not a trained ckpt
        return None
    if checkpoint:
        p = Path(checkpoint)
        return p if p.exists() else None
    base = Path(f"outputs/opsd_suite/{method}/seed{seed}")
    for candidate in [
        base / "final",
        base / "checkpoint",
        base / "screen" / "final",
    ]:
        if candidate.exists():
            return candidate
    return None


def run_benchmark_eval(
    checkpoint: Path | None,
    method: str,
    seed: int,
    samples_per_problem: int,
) -> dict:
    """Run real benchmark evaluation.

    TODO: wire to verl / math benchmark eval scripts when training completes.
    """
    ckpt_desc = str(checkpoint) if checkpoint else "base model (no training)"
    raise NotImplementedError(
        f"Real benchmark eval not yet run for {method} seed={seed} "
        f"({samples_per_problem} samples/problem) at {ckpt_desc}."
    )


def eval_samples_for_method(method: str) -> int:
    if method == "top_16":
        return 16
    return 8


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    if args.method not in ALL_METHODS:
        raise ValueError(f"Unknown method: {args.method}")

    samples = eval_samples_for_method(args.method)
    metric = f"avg@{samples}"

    out_path = Path(
        args.output or f"outputs/opsd_suite/{args.method}/seed{args.seed}/eval_metrics.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ckpt = find_checkpoint(args.method, args.seed, args.checkpoint)

    if args.method in EVAL_ONLY_BASELINES:
        try:
            scores = run_benchmark_eval(None, args.method, args.seed, samples)
            scores["status"] = "completed"
        except NotImplementedError as e:
            scores = pending_scores(
                args.method,
                args.seed,
                str(e),
                extra={
                    "eval_only": True,
                    "samples_per_problem": samples,
                    "metric": metric,
                    "checkpoint": "Qwen/Qwen3-4B-Base",
                },
            )
    elif ckpt is None:
        scores = pending_scores(args.method, args.seed, "no checkpoint found")
    else:
        try:
            scores = run_benchmark_eval(ckpt, args.method, args.seed, samples)
            scores["status"] = "completed"
            scores["seed"] = args.seed
        except NotImplementedError as e:
            scores = pending_scores(args.method, args.seed, str(e))

    scores.setdefault("seed", args.seed)
    scores.setdefault("samples_per_problem", samples)
    scores.setdefault("metric", metric)

    with open(out_path, "w") as f:
        json.dump(scores, f, indent=2, ensure_ascii=False)

    status = scores.get("status", "pending")
    if status == "pending":
        print(f"Eval {args.method} seed={args.seed}: {PENDING} ({scores.get('reason', '')})")
    else:
        print(f"Eval {args.method} seed={args.seed}: macro_avg={scores.get('macro_avg')}")


if __name__ == "__main__":
    main()
