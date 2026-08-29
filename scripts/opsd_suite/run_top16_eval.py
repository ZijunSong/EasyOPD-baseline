#!/usr/bin/env python3
"""Run top_16 baseline: avg@16 on opsd_suite math benchmarks."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from easyopd.opsd_suite.benchmark_loaders import build_prompt, load_benchmark

# Avoid pulling in full verl (ray).
_math_spec = importlib.util.spec_from_file_location(
    "verl_math_reward",
    PROJECT_ROOT / "verl/utils/reward_score/math.py",
)
_math_mod = importlib.util.module_from_spec(_math_spec)
_math_spec.loader.exec_module(_math_mod)
math_compute_score = _math_mod.compute_score

from easyopd.opsd_suite.methods import (
    DEFAULT_SCREEN_MODEL,
    SCREEN_MAX_MODEL_LEN,
    SCREEN_MAX_NEW_TOKENS,
    SCREEN_TEMPERATURE,
    SCREEN_TOP_P,
    eval_samples_for_method,
    suite_run_dir,
)

BENCHMARKS = ["aime24", "aime25", "hmmt25", "math500", "amc23"]


def score_response(response: str, ground_truth: str) -> float:
    try:
        return float(math_compute_score(response, ground_truth))
    except Exception:
        return 0.0


def resolve_max_tokens(max_new_tokens: int, max_model_len: int) -> int:
    return min(max_new_tokens, max_model_len - 1)


def evaluate_benchmark_vllm(
    llm,
    benchmark: str,
    n_samples: int,
    max_tokens: int,
    temperature: float,
    top_p: float,
    batch_size: int,
    seed: int | None = None,
) -> dict:
    from vllm import SamplingParams
    from tqdm import tqdm

    rows = load_benchmark(benchmark)
    prompts = [build_prompt(r["problem"]) for r in rows]
    answers = [r["answer"] for r in rows]

    sampling_kwargs = dict(
        n=n_samples,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
    )
    if seed is not None:
        sampling_kwargs["seed"] = seed
    sampling_params = SamplingParams(**sampling_kwargs)

    per_problem_acc: list[float] = []
    total_tokens = 0

    for start in tqdm(range(0, len(prompts), batch_size), desc=benchmark):
        batch_prompts = prompts[start:start + batch_size]
        batch_answers = answers[start:start + batch_size]
        outputs = llm.generate(batch_prompts, sampling_params)

        for i, req_out in enumerate(outputs):
            scores = []
            resp_tokens = 0
            for comp in req_out.outputs:
                text = comp.text
                if comp.token_ids:
                    resp_tokens += len(comp.token_ids)
                else:
                    resp_tokens += max(len(text.split()), 1)
                scores.append(score_response(text, batch_answers[i]))
            per_problem_acc.append(sum(scores) / n_samples)
            total_tokens += resp_tokens / n_samples

    accuracy = sum(per_problem_acc) / len(per_problem_acc) * 100 if per_problem_acc else 0.0
    avg_tokens = total_tokens / len(per_problem_acc) if per_problem_acc else 0.0
    return {
        "benchmark": benchmark,
        "accuracy": accuracy,
        "avg_tokens": avg_tokens,
        "n_problems": len(rows),
        "n_samples": n_samples,
    }


def load_vllm_engine(model_path: str, max_model_len: int, gpu_memory_utilization: float, seed: int = 42):
    os.environ.setdefault("VLLM_USE_V1", "0")
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    from vllm import LLM

    print(f"Loading vLLM engine: {model_path} (max_model_len={max_model_len}, seed={seed})")
    return LLM(
        model=model_path,
        trust_remote_code=True,
        dtype="bfloat16",
        gpu_memory_utilization=gpu_memory_utilization,
        max_model_len=max_model_len,
        tensor_parallel_size=1,
        seed=seed,
    )


def run_eval(
    *,
    method: str,
    model: str,
    seed: int,
    n_samples: int,
    output: Path,
    benchmarks: list[str] | None = None,
    max_new_tokens: int = SCREEN_MAX_NEW_TOKENS,
    max_model_len: int = SCREEN_MAX_MODEL_LEN,
    temperature: float = SCREEN_TEMPERATURE,
    top_p: float = SCREEN_TOP_P,
    batch_size: int = 32,
    gpu_memory_utilization: float = 0.85,
    no_merge_prior: bool = False,
) -> dict:
    benches = benchmarks or list(BENCHMARKS)
    max_tokens = resolve_max_tokens(max_new_tokens, max_model_len)
    print(f"method={method} model={model} seed={seed} avg@{n_samples} max_tokens={max_tokens}")

    llm = load_vllm_engine(model, max_model_len, gpu_memory_utilization, seed=seed)

    results: dict[str, float | None] = {}
    bench_meta: dict[str, dict] = {}
    start = time.time()

    output.parent.mkdir(parents=True, exist_ok=True)

    if output.exists() and not no_merge_prior:
        try:
            with open(output) as f:
                prior = json.load(f)
            for bench in BENCHMARKS:
                if prior.get(bench) is not None:
                    results[bench] = prior[bench]
                if prior.get(f"{bench}_avg_tokens") is not None:
                    bench_meta[bench] = {
                        "avg_tokens": prior[f"{bench}_avg_tokens"],
                        "n_problems": prior.get(f"{bench}_n_problems", 0),
                    }
        except Exception:
            pass

    for bench in benches:
        print(f"\n=== Evaluating {bench} (avg@{n_samples}, vLLM, seed={seed}) ===")
        try:
            res = evaluate_benchmark_vllm(
                llm, bench, n_samples, max_tokens,
                temperature, top_p, batch_size, seed=seed,
            )
            results[bench] = res["accuracy"]
            bench_meta[bench] = {"avg_tokens": res["avg_tokens"], "n_problems": res["n_problems"]}
            print(f"{bench}: {res['accuracy']:.2f}% avg_tokens={res['avg_tokens']:.0f}")
            with open(output.parent / f"{bench}_partial.json", "w") as f:
                json.dump(res, f, indent=2)
        except Exception as e:
            print(f"{bench} FAILED: {e}")
            import traceback
            traceback.print_exc()
            results[bench] = None

    macro_vals = [v for v in results.values() if v is not None]
    macro_avg = sum(macro_vals) / len(macro_vals) if macro_vals else 0.0

    token_sum = 0.0
    token_count = 0
    for bench in BENCHMARKS:
        meta = bench_meta.get(bench)
        if meta and results.get(bench) is not None:
            token_sum += meta["avg_tokens"] * meta["n_problems"]
            token_count += meta["n_problems"]
    avg_tokens = token_sum / token_count if token_count else 0.0

    completed_benches = [b for b in BENCHMARKS if results.get(b) is not None]
    out = {
        "method": method,
        "status": "completed" if len(completed_benches) == len(BENCHMARKS) else "partial",
        "seed": seed,
        "metric": f"avg@{n_samples}",
        "backend": "vllm",
        "model": model,
        "samples_per_problem": n_samples,
        "temperature": temperature,
        "top_p": top_p,
        "max_new_tokens": max_tokens,
        "max_model_len": max_model_len,
        "batch_size": batch_size,
        "wall_time_s": time.time() - start,
        "aime24": results.get("aime24"),
        "aime25": results.get("aime25"),
        "hmmt25": results.get("hmmt25"),
        "math500": results.get("math500"),
        "amc23": results.get("amc23"),
        "macro_avg": macro_avg,
        "avg_tokens": avg_tokens,
    }
    for bench in BENCHMARKS:
        meta = bench_meta.get(bench)
        if meta:
            out[f"{bench}_avg_tokens"] = meta["avg_tokens"]
            out[f"{bench}_n_problems"] = meta["n_problems"]

    with open(output, "w") as f:
        json.dump(out, f, indent=2)

    print(f"\nSaved -> {output}")
    print(f"macro_avg={macro_avg:.2f}%")
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", default="top_16")
    parser.add_argument("--model", default=DEFAULT_SCREEN_MODEL)
    parser.add_argument("--benchmarks", default=",".join(BENCHMARKS))
    parser.add_argument("--n-samples", type=int, default=None)
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=SCREEN_MAX_NEW_TOKENS,
        help="Max new tokens per sample",
    )
    parser.add_argument("--max-model-len", type=int, default=SCREEN_MAX_MODEL_LEN)
    parser.add_argument("--temperature", type=float, default=SCREEN_TEMPERATURE)
    parser.add_argument("--top-p", type=float, default=SCREEN_TOP_P)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--backend", choices=["vllm"], default="vllm")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default=None)
    parser.add_argument("--no-merge-prior", action="store_true")
    args = parser.parse_args()

    n_samples = args.n_samples if args.n_samples is not None else eval_samples_for_method(args.method)
    out_path = Path(
        args.output
        or str(suite_run_dir(args.method, args.seed, args.model) / "eval_metrics.json")
    )
    run_eval(
        method=args.method,
        model=args.model,
        seed=args.seed,
        n_samples=n_samples,
        output=out_path,
        benchmarks=[b.strip() for b in args.benchmarks.split(",") if b.strip()],
        max_new_tokens=args.max_new_tokens,
        max_model_len=args.max_model_len,
        temperature=args.temperature,
        top_p=args.top_p,
        batch_size=args.batch_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        no_merge_prior=args.no_merge_prior,
    )


if __name__ == "__main__":
    main()
