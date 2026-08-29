#!/usr/bin/env python3
"""Evaluate opsd_suite checkpoints / base models on math benchmarks."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from easyopd.opsd_suite.methods import (
    ALL_METHODS,
    DEFAULT_SCREEN_MODEL,
    EVAL_ONLY_BASELINES,
    SCREEN_MAX_MODEL_LEN,
    SCREEN_MAX_NEW_TOKENS,
    SCREEN_TEMPERATURE,
    SCREEN_TOP_P,
    eval_samples_for_method,
    resolve_model_path,
    suite_run_dir,
)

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


def find_checkpoint(
    method: str,
    seed: int,
    model_name: str,
    checkpoint: str | None,
) -> Path | None:
    if method in EVAL_ONLY_BASELINES:
        return None
    if checkpoint:
        p = Path(checkpoint)
        return p if p.exists() else None
    base = suite_run_dir(method, seed, model_name)
    for candidate in [
        base / "final",
        base / "checkpoint",
        base / "screen" / "final",
    ]:
        if candidate.exists():
            return candidate
    return None


def resolve_eval_model(
    method: str,
    seed: int,
    model_name: str,
    checkpoint: str | None,
) -> str:
    if method in EVAL_ONLY_BASELINES:
        return resolve_model_path(model_name)
    ckpt = find_checkpoint(method, seed, model_name, checkpoint)
    if ckpt is not None:
        return str(ckpt)
    raise FileNotFoundError(
        f"No trained checkpoint for {method} seed={seed} model={model_name}. "
        "Train first, or pass --checkpoint / use --method top_16."
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model_name", "--model-name", "--model", dest="model_name", default=None)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--benchmarks", default=",".join(BENCHMARKS))
    parser.add_argument("--n-samples", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    args = parser.parse_args()

    if args.method not in ALL_METHODS:
        raise ValueError(f"Unknown method: {args.method}")

    model_name = args.model_name or DEFAULT_SCREEN_MODEL
    samples = args.n_samples if args.n_samples is not None else eval_samples_for_method(args.method)
    out_path = Path(
        args.output
        or str(suite_run_dir(args.method, args.seed, model_name) / "eval_metrics.json")
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    eval_model = resolve_eval_model(args.method, args.seed, model_name, args.checkpoint)
    cmd = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "opsd_suite" / "run_top16_eval.py"),
        "--method", args.method,
        "--model", eval_model,
        "--seed", str(args.seed),
        "--n-samples", str(samples),
        "--benchmarks", args.benchmarks,
        "--max-new-tokens", str(SCREEN_MAX_NEW_TOKENS),
        "--max-model-len", str(SCREEN_MAX_MODEL_LEN),
        "--temperature", str(SCREEN_TEMPERATURE),
        "--top-p", str(SCREEN_TOP_P),
        "--batch-size", str(args.batch_size),
        "--gpu-memory-utilization", str(args.gpu_memory_utilization),
        "--output", str(out_path),
        "--no-merge-prior",
    ]
    print("Eval:", " ".join(cmd))
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{PROJECT_ROOT}:{env.get('PYTHONPATH', '')}"
    result = subprocess.run(cmd, cwd=PROJECT_ROOT, env=env)
    if result.returncode != 0:
        scores = pending_scores(
            args.method,
            args.seed,
            f"eval process exited {result.returncode}",
            extra={"model": eval_model, "samples_per_problem": samples},
        )
        with open(out_path, "w") as f:
            json.dump(scores, f, indent=2, ensure_ascii=False)
        sys.exit(result.returncode)

    print(f"Eval {args.method} seed={args.seed} model={eval_model} -> {out_path}")


if __name__ == "__main__":
    main()
