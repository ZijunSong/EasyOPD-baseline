#!/usr/bin/env python3
"""Unified OPSD suite CLI for training, smoke, and evaluation."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from easyopd.opsd_suite.methods import (
    ALL_METHODS,
    BASELINE_METHODS,
    EVAL_ONLY_BASELINES,
    SUITE_METHODS,
)

DEFAULT_SEEDS = [42, 43, 44]


def list_methods():
    from easyopd import EasyOPD
    registered = set(EasyOPD.list_methods())
    print("Baselines:")
    for m in BASELINE_METHODS:
        status = "OK" if m in registered else "MISSING"
        print(f"  {m:<12} [{status}]  (eval-only)")
    print("OPSD methods:")
    for m in SUITE_METHODS:
        status = "OK" if m in registered else "MISSING"
        print(f"  {m:<12} [{status}]")


def resolve_config(method: str) -> Path:
    cfg = PROJECT_ROOT / "easyopd" / "config" / "opsd_suite" / f"{method}.yaml"
    if not cfg.exists():
        raise FileNotFoundError(f"Config not found: {cfg}")
    return cfg


def write_run_metadata(
    out_dir: Path,
    method: str,
    seed: int,
    profile: str,
    eval_only: bool = False,
):
    meta = {
        "method": method,
        "seed": seed,
        "profile": profile,
        "base_model": "Qwen/Qwen3-4B-Base",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "privileged_signal": "none" if eval_only else method,
        "teacher_mode": "none" if eval_only else "frozen_initial",
        "eval_only": eval_only,
    }
    if method == "top_16":
        meta["eval_metric"] = "avg@16"
        meta["samples_per_problem"] = 16
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "run_metadata.json", "w") as f:
        json.dump(meta, f, indent=2)


def run_smoke_eval_only(method: str, seed: int, profile: str):
    out_dir = PROJECT_ROOT / "outputs" / "opsd_suite" / method / f"seed{seed}" / profile
    write_run_metadata(out_dir, method, seed, profile, eval_only=True)
    metrics = {
        "status": "eval_only_baseline",
        "samples_per_problem": 16 if method == "top_16" else 8,
        "metric": "avg@16" if method == "top_16" else "avg@8",
    }
    with open(out_dir / "smoke_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[smoke OK] {method} seed={seed} eval-only baseline")


def run_smoke(method: str, seed: int, profile: str):
    if method in EVAL_ONLY_BASELINES:
        run_smoke_eval_only(method, seed, profile)
        return

    import torch
    from easyopd.methods.self_distill_common.distill_losses import compute_distill_loss

    B, T = 2, 16
    student_lp = torch.randn(B, T, requires_grad=True)
    teacher_lp = torch.randn(B, T)
    ref_lp = torch.randn(B, T)
    mask = torch.ones(B, T)

    cfg = {}
    if method == "sr_opsd":
        loss, metrics = compute_distill_loss(method, student_lp, teacher_lp, mask, ref_lp, None, cfg)
    elif method == "sds":
        cfg = {"alignment": 0.3, "anchor_alpha": 1.0}
        loss, metrics = compute_distill_loss(method, student_lp, teacher_lp, mask, ref_lp, None, cfg)
    else:
        loss, metrics = compute_distill_loss(method, student_lp, teacher_lp, mask, None, None, cfg)

    loss.backward()
    assert student_lp.grad is not None and student_lp.grad.abs().sum() > 0
    assert not torch.isnan(loss)

    out_dir = PROJECT_ROOT / "outputs" / "opsd_suite" / method / f"seed{seed}" / profile
    write_run_metadata(out_dir, method, seed, profile)
    with open(out_dir / "smoke_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[smoke OK] {method} seed={seed} loss={loss.item():.4f}")


def run_eval_only(method: str, seed: int, profile: str):
    """Eval-only baseline: skip training, write metadata for eval stage."""
    out_dir = PROJECT_ROOT / "outputs" / "opsd_suite" / method / f"seed{seed}"
    write_run_metadata(out_dir, method, seed, profile, eval_only=True)
    print(f"[eval-only] {method} seed={seed} — no training, run eval.py for avg@16")


def run_train(method: str, seed: int, profile: str, extra_args: list[str]):
    cfg = resolve_config(method)
    out_dir = PROJECT_ROOT / "outputs" / "opsd_suite" / method / f"seed{seed}"
    write_run_metadata(out_dir, method, seed, profile)

    model_override = "Qwen/Qwen3-0.6B-Base" if profile in ("smoke", "debug") else "Qwen/Qwen3-4B-Base"
    steps = 5 if profile in ("smoke", "debug") else 500

    cmd = [
        sys.executable, str(PROJECT_ROOT / "scripts" / "run_easyopd.py"),
        "--method", method,
        "--config", str(cfg),
        f"model.name_or_path={model_override}",
        f"suite.seed={seed}",
        f"training.total_training_steps={steps}",
        f"logging.output_root={out_dir}",
    ] + extra_args

    print("Running:", " ".join(cmd))
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{PROJECT_ROOT}:{env.get('PYTHONPATH', '')}"
    result = subprocess.run(cmd, cwd=PROJECT_ROOT, env=env)
    if result.returncode != 0:
        sys.exit(result.returncode)


def main():
    parser = argparse.ArgumentParser(description="OPSD Suite unified runner")
    parser.add_argument("--list-methods", action="store_true")
    parser.add_argument("--method", type=str, help="Method name")
    parser.add_argument("--profile", default="screen", choices=["smoke", "debug", "screen", "full"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--audit-gradients", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()

    if args.list_methods:
        list_methods()
        return

    if not args.method:
        parser.error("--method required (or use --list-methods)")

    if args.method not in ALL_METHODS:
        parser.error(f"Unknown method: {args.method}")

    if args.profile == "smoke" or args.audit_gradients:
        run_smoke(args.method, args.seed, args.profile)
        return

    if args.dry_run:
        cfg = resolve_config(args.method)
        print(f"Dry run OK: method={args.method} config={cfg}")
        return

    if args.method in EVAL_ONLY_BASELINES:
        run_eval_only(args.method, args.seed, args.profile)
        return

    run_train(args.method, args.seed, args.profile, args.overrides)


if __name__ == "__main__":
    main()
