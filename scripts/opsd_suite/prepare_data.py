#!/usr/bin/env python3
"""Prepare opsd_suite training data from OpenThoughts math dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import pandas as pd


def normalize_text(text: str) -> str:
    return " ".join(text.split()).strip().lower()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="Ashkchamp/Openthoughts_math_filtered_30K")
    parser.add_argument("--output-dir", default="data/opsd_suite")
    parser.add_argument("--train-size", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--synthetic", action="store_true", help="Generate synthetic data if HF unavailable")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    records = []
    if args.synthetic:
        for i in range(args.train_size):
            records.append({
                "id": f"synth_{i}",
                "problem": f"Solve for x: {i+2}x + {i+1} = {3*i+7}.",
                "reference_solution": f"We solve {i+2}x + {i+1} = {3*i+7}. x = {i+2}.",
                "reference_answer": str(i + 2),
                "context_card": None,
                "problem_space_card": None,
                "skill_card": None,
                "metadata": {"source": "synthetic"},
            })
    else:
        try:
            from datasets import load_dataset
            ds = load_dataset(args.dataset, split="train")
            df = ds.to_pandas()
            # Map common column names
            problem_col = next(c for c in ["problem", "question", "prompt"] if c in df.columns)
            sol_col = next(c for c in ["solution", "reference_solution", "answer"] if c in df.columns)
            ans_col = next((c for c in ["answer", "final_answer", "reference_answer"] if c in df.columns), sol_col)
            df = df.sample(n=min(args.train_size, len(df)), random_state=args.seed)
            for idx, row in df.iterrows():
                records.append({
                    "id": str(row.get("id", idx)),
                    "problem": str(row[problem_col]),
                    "reference_solution": str(row[sol_col]),
                    "reference_answer": str(row[ans_col]),
                    "context_card": None,
                    "problem_space_card": None,
                    "skill_card": None,
                    "metadata": {},
                })
        except Exception as e:
            print(f"HF load failed ({e}), falling back to synthetic data")
            for i in range(args.train_size):
                records.append({
                    "id": f"synth_{i}",
                    "problem": f"Solve for x: {i+2}x + {i+1} = {3*i+7}.",
                    "reference_solution": f"We solve {i+2}x + {i+1} = {3*i+7}. x = {i+2}.",
                    "reference_answer": str(i + 2),
                    "context_card": None,
                    "problem_space_card": None,
                    "skill_card": None,
                    "metadata": {"source": "synthetic_fallback"},
                })

    parquet_path = out_dir / "train_raw.parquet"
    pd.DataFrame(records).to_parquet(parquet_path, index=False)

  # Save train IDs
    ids = [r["id"] for r in records]
    ids_path = out_dir / f"train_ids_{args.train_size // 1000}k.json"
    with open(ids_path, "w") as f:
        json.dump({"seed": args.seed, "ids": ids}, f)

    dataset_hash = hashlib.sha256(parquet_path.read_bytes()).hexdigest()[:16]
    meta = {"dataset": args.dataset, "count": len(records), "hash": dataset_hash}
    with open(out_dir / "prepare_metadata.json", "w") as f:
        json.dump(meta, f, indent=2)

    print(f"Prepared {len(records)} samples -> {parquet_path}")


if __name__ == "__main__":
    main()
