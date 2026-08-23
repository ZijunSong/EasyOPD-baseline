#!/usr/bin/env python3
"""Check train/eval contamination for opsd_suite."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd


def normalize(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^\w\s]", "", text)
    return text


def fuzzy_overlap(a: str, b: str) -> float:
    na, nb = normalize(a), normalize(b)
    if not na or not nb:
        return 0.0
    shorter, longer = (na, nb) if len(na) <= len(nb) else (nb, na)
    return len(shorter) / max(len(longer), 1) if shorter in longer else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default="data/opsd_suite/train_raw.parquet")
    parser.add_argument("--eval-dir", default="data/opsd_suite/eval")
    parser.add_argument("--output", default="data/opsd_suite/contamination_report.json")
    parser.add_argument("--fuzzy-threshold", type=float, default=0.85)
    args = parser.parse_args()

    train_df = pd.read_parquet(args.train)
    train_problems = train_df["problem"].tolist()

    eval_problems: list[str] = []
    eval_dir = Path(args.eval_dir)
    if eval_dir.exists():
        for p in eval_dir.glob("*.parquet"):
            eval_df = pd.read_parquet(p)
            if "problem" in eval_df.columns:
                eval_problems.extend(eval_df["problem"].tolist())

    duplicates = []
    clean_indices = []
    for i, tp in enumerate(train_problems):
        is_dup = False
        nt = normalize(tp)
        for ep in eval_problems:
            ne = normalize(ep)
            if nt == ne or fuzzy_overlap(tp, ep) >= args.fuzzy_threshold:
                duplicates.append({"train_idx": i, "train_problem": tp[:200], "eval_problem": ep[:200]})
                is_dup = True
                break
        if not is_dup:
            clean_indices.append(i)

    clean_df = train_df.iloc[clean_indices].reset_index(drop=True)
    clean_path = Path(args.train).parent / "train_clean.parquet"
    clean_df.to_parquet(clean_path, index=False)

    report = {
        "train_total": len(train_df),
        "eval_total": len(eval_problems),
        "duplicates_found": len(duplicates),
        "clean_count": len(clean_df),
        "duplicates": duplicates[:50],
        "clean_path": str(clean_path),
    }
    with open(args.output, "w") as f:
        json.dump(report, f, indent=2)

    print(f"Contamination check: {len(duplicates)} duplicates removed, {len(clean_df)} clean samples")


if __name__ == "__main__":
    main()
