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
    DEFAULT_SCREEN_MODEL,
    EVAL_ONLY_BASELINES,
    SCREEN_GROUP_SIZE,
    SCREEN_LR,
    SCREEN_MAX_NEW_TOKENS,
    SCREEN_TEMPERATURE,
    SCREEN_TOP_P,
    SCREEN_TRAIN_BATCH_SIZE,
    SCREEN_TRAIN_STEPS,
    SMOKE_MODEL,
    SUITE_METHODS,
    eval_samples_for_method,
    resolve_model_path,
    suite_run_dir,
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


def _overrides_to_dict(items: list[str]) -> dict:
    """Parse hydra-style key=value overrides into a nested dict."""
    import ast

    out: dict = {}
    for item in items:
        if "=" not in item:
            continue
        key, value = item.split("=", 1)
        try:
            value = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            pass
        keys = key.split(".")
        d = out
        for k in keys[:-1]:
            d = d.setdefault(k, {})
        d[keys[-1]] = value
    return out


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
    model_name: str,
    eval_only: bool = False,
):
    samples = eval_samples_for_method(method)
    meta = {
        "method": method,
        "seed": seed,
        "profile": profile,
        "base_model": model_name,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "privileged_signal": "none" if eval_only else method,
        "teacher_mode": "none" if eval_only else "frozen_initial",
        "eval_only": eval_only,
        "eval_metric": f"avg@{samples}",
        "samples_per_problem": samples,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "run_metadata.json", "w") as f:
        json.dump(meta, f, indent=2)


def run_smoke_eval_only(method: str, seed: int, profile: str, model_name: str):
    out_dir = PROJECT_ROOT / suite_run_dir(method, seed, model_name) / profile
    write_run_metadata(out_dir, method, seed, profile, model_name, eval_only=True)
    samples = eval_samples_for_method(method)
    metrics = {
        "status": "eval_only_baseline",
        "samples_per_problem": samples,
        "metric": f"avg@{samples}",
    }
    with open(out_dir / "smoke_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[smoke OK] {method} seed={seed} eval-only baseline")


def run_smoke(method: str, seed: int, profile: str, model_name: str):
    if method in EVAL_ONLY_BASELINES:
        run_smoke_eval_only(method, seed, profile, model_name)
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

    out_dir = PROJECT_ROOT / suite_run_dir(method, seed, model_name) / profile
    write_run_metadata(out_dir, method, seed, profile, model_name)
    with open(out_dir / "smoke_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[smoke OK] {method} seed={seed} loss={loss.item():.4f}")


def run_eval_only(method: str, seed: int, profile: str, model_name: str):
    """Eval-only baseline: skip training, write metadata for eval stage."""
    out_dir = PROJECT_ROOT / suite_run_dir(method, seed, model_name)
    write_run_metadata(out_dir, method, seed, profile, model_name, eval_only=True)
    print(f"[eval-only] {method} seed={seed} model={model_name} — no training")


def screen_overrides(model_name: str, seed: int, profile: str) -> list[str]:
    """Unified, not-too-short screen/full defaults shared by all methods."""
    if profile in ("smoke", "debug"):
        return [
            f"model.name_or_path={SMOKE_MODEL}",
            f"suite.seed={seed}",
            "training.total_training_steps=5",
        ]
    return [
        f"model.name_or_path={model_name}",
        f"suite.seed={seed}",
        f"training.total_training_steps={SCREEN_TRAIN_STEPS}",
        f"training.train_batch_size={SCREEN_TRAIN_BATCH_SIZE}",
        f"training.lr={SCREEN_LR}",
        f"rollout.temperature={SCREEN_TEMPERATURE}",
        f"rollout.top_p={SCREEN_TOP_P}",
        f"rollout.max_new_tokens={SCREEN_MAX_NEW_TOKENS}",
        f"rollout.group_size={SCREEN_GROUP_SIZE}",
        f"eval.temperature={SCREEN_TEMPERATURE}",
        f"eval.top_p={SCREEN_TOP_P}",
        f"eval.max_new_tokens={SCREEN_MAX_NEW_TOKENS}",
        f"eval.samples_per_problem={eval_samples_for_method('opsd')}",
    ]


def run_train(method: str, seed: int, profile: str, model_name: str, extra_args: list[str]):
    cfg = resolve_config(method)
    out_dir = PROJECT_ROOT / suite_run_dir(method, seed, model_name)
    write_run_metadata(out_dir, method, seed, profile, model_name)

    cmd = [
        sys.executable, str(PROJECT_ROOT / "scripts" / "run_easyopd.py"),
        "--method", method,
        "--config", str(cfg),
        *screen_overrides(model_name, seed, profile),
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
    parser.add_argument("--model_name", "--model-name", dest="model_name", default=None,
                        help="HF id or local path (default: Qwen/Qwen3-4B-Instruct-2507)")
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

    model_name = resolve_model_path(args.model_name or DEFAULT_SCREEN_MODEL)

    if args.profile == "smoke" or args.audit_gradients:
        run_smoke(args.method, args.seed, args.profile, model_name)
        return

    if args.dry_run:
        if args.method in EVAL_ONLY_BASELINES:
            print(f"Dry run OK: method={args.method} model={model_name} eval-only")
            return
        from easyopd import EasyOPD

        cfg = resolve_config(args.method)
        extra = _overrides_to_dict(
            screen_overrides(model_name, args.seed, args.profile) + args.overrides
        )
        extra.setdefault("logging", {})
        extra["logging"]["output_root"] = str(
            PROJECT_ROOT / suite_run_dir(args.method, args.seed, model_name)
        )
        instance = EasyOPD.from_hparams(
            args.method,
            config_path=str(cfg),
            auto_resolve_data=False,
            **extra,
        )
        log_root = str(PROJECT_ROOT / suite_run_dir(args.method, args.seed, model_name))
        result = instance.train(dry_run=True, output_dir=log_root)
        print(f"Dry run OK: method={args.method} model={model_name} config={cfg}")
        if isinstance(result, dict) and result.get("command"):
            print("Launch:", " ".join(str(x) for x in result["command"]))
        return

    if args.method in EVAL_ONLY_BASELINES:
        run_eval_only(args.method, args.seed, args.profile, model_name)
        return

    run_train(args.method, args.seed, args.profile, model_name, args.overrides)


if __name__ == "__main__":
    main()
