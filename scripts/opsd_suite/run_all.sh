#!/usr/bin/env bash
# Run baselines + 10 OPSD methods with 3 seeds (42, 43, 44)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/../../" && pwd)"
cd "${ROOT}"

export PYTHONPATH="${ROOT}:${PYTHONPATH:-}"

if [ -f "/data/ppnm/miniconda3/bin/activate" ]; then
  source /data/ppnm/miniconda3/bin/activate base 2>/dev/null || true
fi
PYTHON="${PYTHON:-python3}"

PROFILE="${PROFILE:-screen}"
SEEDS="${SEEDS:-42,43,44}"
MODEL_NAME="${MODEL_NAME:-Qwen/Qwen3-4B-Instruct-2507}"
BASELINES="${BASELINES:-top_16}"
METHODS="${METHODS:-opsd,opcd,sdpo,skill_sd,ophsd,ps_opsd,u_opsd,sds,sr_opsd,skald}"

IFS=',' read -ra SEED_ARR <<< "${SEEDS}"
IFS=',' read -ra BASELINE_ARR <<< "${BASELINES}"
IFS=',' read -ra METHOD_ARR <<< "${METHODS}"

echo "=== OPSD Suite run_all: profile=${PROFILE} seeds=${SEEDS} model=${MODEL_NAME} ==="

for baseline in "${BASELINE_ARR[@]}"; do
  for seed in "${SEED_ARR[@]}"; do
    echo "--- baseline ${baseline} seed=${seed} (eval-only) ---"
    "${PYTHON}" scripts/opsd_suite/run.py --method "${baseline}" --model_name "${MODEL_NAME}" --profile "${PROFILE}" --seed "${seed}" "$@"
    "${PYTHON}" scripts/opsd_suite/eval.py --method "${baseline}" --model_name "${MODEL_NAME}" --seed "${seed}"
  done
done

for method in "${METHOD_ARR[@]}"; do
  for seed in "${SEED_ARR[@]}"; do
    echo "--- ${method} seed=${seed} ---"
    "${PYTHON}" scripts/opsd_suite/run.py --method "${method}" --model_name "${MODEL_NAME}" --profile "${PROFILE}" --seed "${seed}" "$@"
    "${PYTHON}" scripts/opsd_suite/eval.py --method "${method}" --model_name "${MODEL_NAME}" --seed "${seed}"
  done
done

"${PYTHON}" scripts/opsd_suite/aggregate_results.py --root outputs/opsd_suite --seeds "${SEEDS}"
echo "=== run_all complete ==="
