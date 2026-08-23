#!/usr/bin/env python3
"""Export benchmark parquets for opsd_suite eval."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from easyopd.opsd_suite.benchmark_loaders import BENCHMARK_FILES, load_benchmark

for name in BENCHMARK_FILES:
    rows = load_benchmark(name)
    print(f"{name}: {len(rows)} problems -> {BENCHMARK_FILES[name]}")
