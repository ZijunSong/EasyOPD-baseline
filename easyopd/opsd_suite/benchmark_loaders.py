"""Load benchmark problems for opsd_suite evaluation."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = PROJECT_ROOT / "data" / "opsd_suite" / "eval"
HF_CACHE = PROJECT_ROOT / "data" / "hf_cache"

BENCHMARK_FILES = {
    "aime24": EVAL_DIR / "aime24.parquet",
    "aime25": EVAL_DIR / "aime25.parquet",
    "hmmt25": EVAL_DIR / "hmmt25.parquet",
    "math500": EVAL_DIR / "math500.parquet",
    "amc23": EVAL_DIR / "amc23.parquet",
}


def _ensure_hf_env():
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    os.environ.setdefault("HF_DATASETS_CACHE", str(HF_CACHE))


def _normalize_row(problem: str, answer: str) -> dict[str, str]:
    return {"problem": str(problem).strip(), "answer": str(answer).strip()}


def load_benchmark(name: str) -> list[dict[str, str]]:
    path = BENCHMARK_FILES.get(name)
    if path and path.exists():
        df = pd.read_parquet(path)
        return df.to_dict("records")

    _ensure_hf_env()
    from datasets import load_dataset

    rows: list[dict[str, str]] = []
    if name == "aime24":
        ds = load_dataset("Maxwell-Jia/AIME_2024", split="train")
        for r in ds:
            rows.append(_normalize_row(r["Problem"], r["Answer"]))
    elif name == "aime25":
        ds = load_dataset("MathArena/aime_2025", split="train")
        for r in ds:
            rows.append(_normalize_row(r["problem"], r["answer"]))
    elif name == "hmmt25":
        ds = load_dataset("MathArena/hmmt_feb_2025", split="train")
        for r in ds:
            rows.append(_normalize_row(r["problem"], r["answer"]))
    elif name == "math500":
        ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
        for r in ds:
            rows.append(_normalize_row(r["problem"], r["answer"]))
    elif name == "amc23":
        ds = load_dataset("AI-MO/aimo-validation-amc", split="train")
        for r in ds:
            prob = r.get("problem") or r.get("question") or r.get("Problem")
            ans = r.get("answer") or r.get("Answer") or r.get("label")
            rows.append(_normalize_row(prob, ans))
    else:
        raise ValueError(f"Unknown benchmark: {name}")

    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_parquet(path, index=False)
    return rows


def build_prompt(problem: str) -> str:
    return (
        "Solve the following math problem. Show your reasoning and put the final answer in \\boxed{}.\n\n"
        f"Problem:\n{problem}"
    )
