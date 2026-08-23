#!/usr/bin/env python3
"""Build privileged signals (context_card, problem_space_card, skill_card)."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from easyopd.methods.self_distill_common.pi import (
    heuristic_context_card,
    heuristic_problem_space_card,
    heuristic_skill_card,
)
from easyopd.opsd_suite.pi_filters import filter_card


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--types", default="context_card,problem_space_card,skill_card")
    parser.add_argument("--input", default="data/opsd_suite/train_clean.parquet")
    parser.add_argument("--output", default="data/opsd_suite/train_with_pi.parquet")
    args = parser.parse_args()

    types = [t.strip() for t in args.types.split(",")]
    df = pd.read_parquet(args.input)

    for t in types:
        if t not in df.columns:
            df[t] = None

    for idx, row in df.iterrows():
        problem = row["problem"]
        ref_sol = row["reference_solution"]
        ref_ans = row["reference_answer"]

        if "context_card" in types:
            card = heuristic_context_card(problem, ref_sol)
            card, ok = filter_card(card, ref_ans, ref_sol)
            df.at[idx, "context_card"] = card if ok else None

        if "problem_space_card" in types:
            card = heuristic_problem_space_card(problem)
            card, ok = filter_card(card, ref_ans, ref_sol)
            df.at[idx, "problem_space_card"] = card if ok else None

        if "skill_card" in types:
            card = heuristic_skill_card(problem)
            card, ok = filter_card(card, ref_ans, ref_sol)
            df.at[idx, "skill_card"] = card if ok else None

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(f"Built PI signals -> {out} ({len(df)} rows)")


if __name__ == "__main__":
    main()
