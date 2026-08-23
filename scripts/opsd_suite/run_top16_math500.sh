#!/usr/bin/env bash
# top_16 avg@16 on MATH-500 via vLLM
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/../../" && pwd)"
cd "${ROOT}"

export PYTHONPATH="${ROOT}:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4}"
export VLLM_USE_V1=0
export VLLM_WORKER_MULTIPROC_METHOD=spawn

MODEL="${MODEL:-/data/szj/models/Qwen/Qwen3-4B}"
OUT="${OUT:-outputs/opsd_suite/top_16/seed42/eval_metrics.json}"
GPU_UTIL="${GPU_MEMORY_UTILIZATION:-0.85}"
PYTHON="${PYTHON:-/data/ppnm/miniconda3/envs/bishop/bin/python}"
BENCHMARKS="${BENCHMARKS:-math500}"

echo "=== top_16 vLLM eval ==="
echo "MODEL=${MODEL} CUDA=${CUDA_VISIBLE_DEVICES} batch=32 max_new_tokens=4096"
echo "BENCHMARKS=${BENCHMARKS}"

"${PYTHON}" scripts/opsd_suite/run_top16_eval.py \
  --model "${MODEL}" \
  --benchmarks "${BENCHMARKS}" \
  --backend vllm \
  --batch-size 32 \
  --max-new-tokens 4096 \
  --max-model-len 8192 \
  --n-samples 16 \
  --gpu-memory-utilization "${GPU_UTIL}" \
  --output "${OUT}"
