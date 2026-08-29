"""Launch verl ``main_ppo`` for OPSD-suite methods.

Training contract (shared by all 10 methods):
  * on-policy student rollouts (GRPO group)
  * frozen-initial policy as the self-teacher (ref worker)
  * method-specific distillation via EasyOPD LossHooks
  * boxed-answer math reward for the GRPO term
"""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from typing import Any

from easyopd.opsd_suite.dataset import (
    convert_opsd_parquet_to_verl,
    write_synthetic_opsd_parquet,
)
from easyopd.opsd_suite.methods import (
    SCREEN_GROUP_SIZE,
    SCREEN_LR,
    SCREEN_MAX_NEW_TOKENS,
    SCREEN_TEMPERATURE,
    SCREEN_TOP_P,
    SCREEN_TRAIN_BATCH_SIZE,
    SCREEN_TRAIN_STEPS,
    SUITE_METHODS,
    resolve_model_path,
)

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_PI_METHODS = {"opcd", "skill_sd", "ophsd", "ps_opsd", "skald"}


def is_opsd_suite_launch(
    method_name: str,
    config: Mapping[str, Any] | None = None,
    extra_args: Mapping[str, Any] | None = None,
) -> bool:
    """True when this call should use the suite ``main_ppo`` trainer."""
    if method_name not in SUITE_METHODS:
        return False
    merged: dict[str, Any] = {}
    if isinstance(config, Mapping):
        merged.update(dict(config))
    if isinstance(extra_args, Mapping):
        for key, value in extra_args.items():
            if isinstance(value, Mapping) and isinstance(merged.get(key), dict):
                child = dict(merged[key])
                child.update(value)
                merged[key] = child
            else:
                merged[key] = value
    if isinstance(merged.get("suite"), dict):
        return True
    method = merged.get("method") or {}
    if isinstance(method, dict) and method.get("privileged_signal"):
        return True
    data = merged.get("data") or {}
    if isinstance(data, dict) and (data.get("train_parquet") or data.get("train_with_pi")):
        return True
    return method_name not in ("sdpo", "opcd")


def detect_ngpus() -> int:
    cuda = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if cuda:
        n = len([x for x in cuda.split(",") if x.strip() != ""])
        if n > 0:
            return n
    for key in (
        "NGPUS_PER_NODE",
        "PET_NPROC_PER_NODE",
        "LOCAL_WORLD_SIZE",
        "GPU_NUM",
        "NUM_GPUS",
        "VC_WORKER_GPU",
    ):
        raw = os.environ.get(key)
        if raw:
            try:
                n = int(raw)
            except ValueError:
                n = 0
            if n > 0:
                return n
    try:
        import torch

        if torch.cuda.is_available():
            n = int(torch.cuda.device_count())
            if n > 0:
                return n
    except Exception:  # noqa: BLE001
        pass
    return 1


def _deep_merge(base: dict[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    result = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def _as_dict(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def _repo_relative(path: str | Path) -> Path:
    p = Path(path)
    if p.is_absolute():
        return p
    return _PROJECT_ROOT / p


def _candidate_source_parquets(config: Mapping[str, Any], method: str) -> list[Path]:
    data = _as_dict(config.get("data"))
    preferred: list[str] = []
    if method in _PI_METHODS:
        preferred.extend(
            [
                data.get("train_with_pi") or "",
                data.get("train_parquet") or "",
            ]
        )
    else:
        preferred.extend(
            [
                data.get("train_parquet") or "",
                data.get("train_with_pi") or "",
            ]
        )
    extras = [
        "data/opsd_suite/train_with_pi.parquet",
        "data/opsd_suite/train_clean.parquet",
        "/mnt/songzijun/EasyOPD-baseline/data/opsd_suite/train_with_pi.parquet",
        "/mnt/songzijun/EasyOPD-baseline/data/opsd_suite/train_clean.parquet",
    ]
    seen: set[str] = set()
    out: list[Path] = []
    for raw in preferred + extras:
        if not raw:
            continue
        path = _repo_relative(raw)
        key = str(path)
        if key in seen:
            continue
        seen.add(key)
        out.append(path)
    return out


def resolve_verl_train_parquet(
    method: str,
    config: Mapping[str, Any],
    output_dir: Path,
    *,
    allow_synthetic: bool = True,
) -> tuple[Path, str]:
    """Return (verl-format parquet, provenance note)."""
    verl_path = output_dir / "verl_data" / f"{method}_train.parquet"
    for src in _candidate_source_parquets(config, method):
        if src.exists():
            convert_opsd_parquet_to_verl(src, verl_path, method)
            return verl_path, f"converted:{src}"
    if not allow_synthetic:
        raise FileNotFoundError(
            "No OPSD-suite train parquet found. Expected one of: "
            + ", ".join(str(p) for p in _candidate_source_parquets(config, method)[:4])
        )
    synth = output_dir / "verl_data" / "synthetic_opsd.parquet"
    write_synthetic_opsd_parquet(synth)
    convert_opsd_parquet_to_verl(synth, verl_path, method)
    return verl_path, f"synthetic:{synth}"


def _model_path(config: Mapping[str, Any]) -> str:
    model = _as_dict(config.get("model"))
    raw = model.get("name_or_path") or model.get("path") or model.get("student_model_path")
    if not raw:
        from easyopd.opsd_suite.methods import DEFAULT_SCREEN_MODEL

        raw = DEFAULT_SCREEN_MODEL
    return resolve_model_path(str(raw))


def _suite_hparams(method: str, config: Mapping[str, Any]) -> dict[str, Any]:
    training = _as_dict(config.get("training"))
    rollout = _as_dict(config.get("rollout"))
    distillation = _as_dict(config.get("distillation"))
    suite = _as_dict(config.get("suite"))
    method_cfg = _as_dict(config.get("method"))
    sds = _as_dict(config.get("sds"))
    sr = _as_dict(config.get("sr_opsd"))
    skald = _as_dict(config.get("skald"))
    sdpo = _as_dict(config.get("self_distillation"))
    return {
        "seed": int(suite.get("seed") or config.get("seed") or 42),
        "steps": int(training.get("total_training_steps") or SCREEN_TRAIN_STEPS),
        "train_batch_size": int(training.get("train_batch_size") or SCREEN_TRAIN_BATCH_SIZE),
        "lr": float(training.get("lr") or training.get("actor_lr") or SCREEN_LR),
        "group_size": int(rollout.get("group_size") or rollout.get("n") or SCREEN_GROUP_SIZE),
        "temperature": float(rollout.get("temperature") or SCREEN_TEMPERATURE),
        "top_p": float(rollout.get("top_p") or SCREEN_TOP_P),
        "max_new_tokens": int(rollout.get("max_new_tokens") or SCREEN_MAX_NEW_TOKENS),
        "loss_agg_mode": str(distillation.get("loss_agg_mode") or "token-mean"),
        "distill_coef": float(distillation.get("distill_coef") or 1.0),
        "alpha": float(sdpo.get("alpha") or 0.5),
        "anchor_alpha": float(sds.get("anchor_alpha") or 1.0),
        "alignment": float(sds.get("alignment") or 0.5),
        "lambda_mix": float(sr.get("lambda_mix") or 0.5),
        "renorm_order": float(sr.get("renorm_order") or 1.0),
        "tilt": float(skald.get("initial_tilt") or skald.get("tilt") or 1.0),
        "privileged_signal": method_cfg.get("privileged_signal"),
        "teacher_mode": method_cfg.get("teacher_mode") or "frozen_initial",
        "method": method,
    }


def build_main_ppo_command(
    method: str,
    config: Mapping[str, Any],
    *,
    output_dir: str | Path,
    train_parquet: str | Path,
    val_parquet: str | Path | None = None,
    n_gpus: int | None = None,
) -> list[str]:
    """Build the ``python -m verl.trainer.main_ppo`` argv for one suite method."""
    hp = _suite_hparams(method, config)
    model_path = _model_path(config)
    n_gpus = int(n_gpus or detect_ngpus())
    output_dir = Path(output_dir)
    train_parquet = Path(train_parquet)
    val_parquet = Path(val_parquet) if val_parquet else train_parquet

    train_batch_size = hp["train_batch_size"]
    if train_batch_size % n_gpus != 0:
        train_batch_size = max(n_gpus, train_batch_size - (train_batch_size % n_gpus))
    mini_batch = max(n_gpus, train_batch_size // 2)
    if mini_batch % n_gpus != 0:
        mini_batch = n_gpus
    max_response = int(hp["max_new_tokens"])
    max_prompt = 2048
    max_token_len = max(8192, max_prompt + max_response)
    tp = 1 if n_gpus < 2 else (2 if n_gpus % 2 == 0 else 1)
    logging_cfg = _as_dict(config.get("logging"))
    experiment = logging_cfg.get("experiment_name") or f"opsd_suite-{method}"

    overrides = [
        f"algorithm.adv_estimator=grpo",
        f"algorithm.use_kl_in_reward=False",
        f"data.train_files={train_parquet}",
        f"data.val_files={val_parquet}",
        f"data.train_batch_size={train_batch_size}",
        f"data.max_prompt_length={max_prompt}",
        f"data.max_response_length={max_response}",
        f"data.filter_overlong_prompts=True",
        "data.truncation=left",
        f"actor_rollout_ref.model.path={model_path}",
        "actor_rollout_ref.model.use_remove_padding=True",
        "actor_rollout_ref.model.enable_gradient_checkpointing=True",
        f"actor_rollout_ref.actor.optim.lr={hp['lr']}",
        f"actor_rollout_ref.actor.ppo_mini_batch_size={mini_batch}",
        "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1",
        "actor_rollout_ref.actor.use_dynamic_bsz=True",
        f"actor_rollout_ref.actor.ppo_max_token_len_per_gpu={max_token_len}",
        "actor_rollout_ref.actor.use_kl_loss=True",
        "actor_rollout_ref.actor.kl_loss_coef=0.0",
        "actor_rollout_ref.actor.kl_loss_type=low_var_kl",
        "actor_rollout_ref.actor.entropy_coeff=0.0",
        "actor_rollout_ref.actor.fsdp_config.param_offload=False",
        "actor_rollout_ref.actor.fsdp_config.optimizer_offload=False",
        "actor_rollout_ref.actor.policy_loss.loss_mode=vanilla",
        f"actor_rollout_ref.actor.opsd_suite.method={method}",
        f"actor_rollout_ref.actor.opsd_suite.distill_coef={hp['distill_coef']}",
        f"actor_rollout_ref.actor.opsd_suite.loss_agg_mode={hp['loss_agg_mode']}",
        f"actor_rollout_ref.actor.opsd_suite.alpha={hp['alpha']}",
        f"actor_rollout_ref.actor.opsd_suite.anchor_alpha={hp['anchor_alpha']}",
        f"actor_rollout_ref.actor.opsd_suite.alignment={hp['alignment']}",
        f"actor_rollout_ref.actor.opsd_suite.lambda_mix={hp['lambda_mix']}",
        f"actor_rollout_ref.actor.opsd_suite.renorm_order={hp['renorm_order']}",
        f"actor_rollout_ref.actor.opsd_suite.tilt={hp['tilt']}",
        "actor_rollout_ref.rollout.name=vllm",
        f"actor_rollout_ref.rollout.n={hp['group_size']}",
        f"actor_rollout_ref.rollout.temperature={hp['temperature']}",
        "actor_rollout_ref.rollout.do_sample=True",
        f"actor_rollout_ref.rollout.top_p={hp['top_p']}",
        "actor_rollout_ref.rollout.gpu_memory_utilization=0.5",
        f"actor_rollout_ref.rollout.tensor_model_parallel_size={tp}",
        "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1",
        "actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True",
        f"actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu={max_token_len}",
        "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1",
        "actor_rollout_ref.ref.fsdp_config.param_offload=True",
        "actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True",
        f"actor_rollout_ref.ref.log_prob_max_token_len_per_gpu={max_token_len}",
        "trainer.critic_warmup=0",
        "trainer.logger=['console']",
        "trainer.project_name=opsd_suite",
        f"trainer.experiment_name={experiment}",
        f"trainer.n_gpus_per_node={n_gpus}",
        "trainer.nnodes=1",
        "trainer.save_freq=50",
        "trainer.test_freq=-1",
        "trainer.val_before_train=False",
        f"trainer.total_epochs={int(_as_dict(config.get('training')).get('epochs') or 1)}",
        f"trainer.total_training_steps={hp['steps']}",
        f"trainer.default_local_dir={output_dir}",
        f"+easyopd.method.name={method}",
        "+easyopd.opsd_suite=True",
        f"+seed={hp['seed']}",
    ]
    return [sys.executable, "-m", "verl.trainer.main_ppo", *overrides]


def launch_opsd_suite_train(
    method_name: str,
    config: dict[str, Any],
    *,
    dry_run: bool = False,
    output_dir: str | None = None,
    extra_args: dict[str, Any] | None = None,
) -> Any:
    if method_name not in SUITE_METHODS:
        raise NotImplementedError(
            f"Method '{method_name}' is not an OPSD-suite training method. "
            "Valid methods: " + ", ".join(SUITE_METHODS)
        )
    merged = _deep_merge(dict(config or {}), extra_args or {})
    logging_cfg = _as_dict(merged.get("logging"))
    resolved_output = Path(
        output_dir
        or logging_cfg.get("output_root")
        or (_PROJECT_ROOT / "outputs" / "opsd_suite" / method_name)
    )
    resolved_output.mkdir(parents=True, exist_ok=True)

    train_parquet, data_note = resolve_verl_train_parquet(
        method_name, merged, resolved_output, allow_synthetic=True
    )
    n_gpus = detect_ngpus()
    cmd = build_main_ppo_command(
        method_name,
        merged,
        output_dir=resolved_output,
        train_parquet=train_parquet,
        n_gpus=n_gpus,
    )
    manifest = {
        "method": method_name,
        "command": cmd,
        "dry_run": dry_run,
        "output_dir": str(resolved_output),
        "train_parquet": str(train_parquet),
        "data_note": data_note,
        "n_gpus": n_gpus,
        "teacher_mode": "frozen_initial",
        "entrypoint": "verl.trainer.main_ppo",
    }
    print(
        f"[opsd_suite] method={method_name} gpus={n_gpus} "
        f"data={data_note} output={resolved_output}"
    )
    print("[opsd_suite] command:", " ".join(str(x) for x in cmd))
    if dry_run:
        return manifest

    env = os.environ.copy()
    env["PYTHONPATH"] = f"{_PROJECT_ROOT}:{env.get('PYTHONPATH', '')}"
    env.setdefault("HYDRA_FULL_ERROR", "1")
    env.setdefault("TOKENIZERS_PARALLELISM", "true")
    return subprocess.run(cmd, check=False, cwd=str(_PROJECT_ROOT), env=env)
