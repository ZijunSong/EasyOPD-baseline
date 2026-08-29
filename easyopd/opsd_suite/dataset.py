"""Convert OPSD-suite parquet rows into verl RLHF / GRPO format."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from easyopd.methods.self_distill_common.prompt_builders import build_student_messages


VERL_DATA_SOURCE = "opsd_suite"

_SYNTHETIC_ROWS = [
    {
        "id": "opsd_synth_0",
        "problem": "Compute 17 + 25.",
        "reference_solution": "17 + 25 = 42.",
        "reference_answer": "42",
        "context_card": "Add the two integers.",
        "problem_space_card": "arithmetic / addition",
        "skill_card": "integer addition",
    },
    {
        "id": "opsd_synth_1",
        "problem": "What is 9 * 8?",
        "reference_solution": "9 * 8 = 72.",
        "reference_answer": "72",
        "context_card": "Multiply the two integers.",
        "problem_space_card": "arithmetic / multiplication",
        "skill_card": "integer multiplication",
    },
    {
        "id": "opsd_synth_2",
        "problem": "Find the value of 100 - 37.",
        "reference_solution": "100 - 37 = 63.",
        "reference_answer": "63",
        "context_card": "Subtract 37 from 100.",
        "problem_space_card": "arithmetic / subtraction",
        "skill_card": "integer subtraction",
    },
    {
        "id": "opsd_synth_3",
        "problem": "A rectangle has sides 6 and 4. What is its area?",
        "reference_solution": "Area = 6 * 4 = 24.",
        "reference_answer": "24",
        "context_card": "Area of a rectangle is length times width.",
        "problem_space_card": "geometry / area",
        "skill_card": "rectangle area",
    },
]


def write_synthetic_opsd_parquet(dst: str | Path, n_rows: int = 32) -> Path:
    """Write a tiny math parquet so training can boot without the 10k corpus."""
    import pandas as pd

    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    base = _SYNTHETIC_ROWS
    for i in range(max(n_rows, len(base))):
        row = dict(base[i % len(base)])
        row["id"] = f"opsd_synth_{i}"
        rows.append(row)
    pd.DataFrame(rows).to_parquet(dst, index=False)
    return dst


def convert_opsd_parquet_to_verl(src: str | Path, dst: str | Path, method: str) -> Path:
    """Map opsd_suite columns onto verl's prompt / reward_model schema."""
    import pandas as pd

    src = Path(src)
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(src)
    records: list[dict[str, Any]] = []
    for idx, row in df.iterrows():
        sample = row.to_dict()
        if not sample.get("problem"):
            continue
        answer = sample.get("reference_answer")
        if answer is None:
            answer = ""
        records.append(
            {
                "data_source": VERL_DATA_SOURCE,
                "prompt": build_student_messages(sample),
                "ability": "math",
                "reward_model": {"style": "rule", "ground_truth": str(answer)},
                "extra_info": {
                    "split": "train",
                    "index": int(idx) if isinstance(idx, (int, float)) else idx,
                    "id": sample.get("id"),
                    "problem": sample.get("problem"),
                    "reference_solution": sample.get("reference_solution", ""),
                    "reference_answer": str(answer),
                    "context_card": sample.get("context_card"),
                    "problem_space_card": sample.get("problem_space_card"),
                    "skill_card": sample.get("skill_card"),
                    "opsd_method": method,
                },
            }
        )
    if not records:
        raise ValueError(f"No usable rows in {src}")
    pd.DataFrame(records).to_parquet(dst, index=False)
    return dst
