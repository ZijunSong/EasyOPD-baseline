"""Tests for opsd_suite seed summarization and path helpers."""

import json
import math
from pathlib import Path

from easyopd.opsd_suite.methods import eval_samples_for_method, model_slug, suite_run_dir
from easyopd.opsd_suite.summarize import fmt_mean_std, mean_std, summarize_method


def test_model_slug_hf_id():
    assert model_slug("Qwen/Qwen3-4B-Instruct-2507") == "Qwen__Qwen3-4B-Instruct-2507"


def test_suite_run_dir():
    p = suite_run_dir("opsd", 42, "Qwen/Qwen3-4B-Instruct-2507")
    assert p == Path("outputs/opsd_suite/opsd/Qwen__Qwen3-4B-Instruct-2507/seed42")


def test_eval_samples():
    assert eval_samples_for_method("top_16") == 16
    assert eval_samples_for_method("opsd") == 8


def test_mean_std_three_seeds():
    mean, std = mean_std([8.0, 10.0, 12.0])
    assert mean == 10.0
    assert math.isclose(std, math.sqrt(4.0))


def test_fmt_mean_std():
    assert fmt_mean_std(8.75, 1.2, "aime24") == "8.8 ± 1.2"
    assert fmt_mean_std(3851.3, 12.4, "avg_tokens") == "3851 ± 12"


def test_summarize_method(tmp_path: Path):
    method = "top_16"
    model = "Qwen/Qwen3-4B-Instruct-2507"
    for seed, acc in [(42, 8.0), (43, 10.0), (44, 12.0)]:
        d = suite_run_dir(method, seed, model, root=tmp_path)
        d.mkdir(parents=True)
        with open(d / "eval_metrics.json", "w") as f:
            json.dump({
                "status": "completed",
                "seed": seed,
                "aime24": acc,
                "aime25": acc,
                "hmmt25": acc,
                "math500": acc,
                "amc23": acc,
                "macro_avg": acc,
                "avg_tokens": 1000 + seed,
            }, f)

    summary = summarize_method(method, model, [42, 43, 44], root=tmp_path)
    assert summary["status"] == "completed"
    assert summary["n_completed"] == 3
    assert summary["mean"]["macro_avg"] == 10.0
    assert summary["mean_std"]["macro_avg"] == "10.0 ± 2.0"
