#!/usr/bin/env bash
# Unified OPSD suite runner: one method × one model × seeds 42/43/44, then mean ± std.
#
# Only these two flags are required:
#   --method       opsd | opcd | sdpo | skill_sd | ophsd | ps_opsd | u_opsd | sds | sr_opsd | skald | top_16
#   --model_name   HF id or local path, e.g. Qwen/Qwen3-4B-Instruct-2507
#
# Example:
#   bash scripts/opsd_suite/run_method.sh --method top_16 --model_name Qwen/Qwen3-4B-Instruct-2507
#   bash scripts/opsd_suite/run_method.sh --method opsd --model_name Qwen/Qwen3-4B-Instruct-2507
#
# Other OPD knobs stay on the unified screen defaults (not smoke-short):
#   steps=500  batch=64  lr=5e-7  group_size=8
#   train/eval temperature=0.7  top_p=0.95  max_new_tokens=4096
#   eval samples: top_16 -> avg@16, other methods -> avg@8
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/../../" && pwd)"
cd "${ROOT}"

export PYTHONPATH="${ROOT}:${PYTHONPATH:-}"
export VLLM_USE_V1="${VLLM_USE_V1:-0}"
export VLLM_WORKER_MULTIPROC_METHOD="${VLLM_WORKER_MULTIPROC_METHOD:-spawn}"
if [[ -z "${NGPUS_PER_NODE:-}" && -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  _gpu_csv="${CUDA_VISIBLE_DEVICES// /}"
  NGPUS_PER_NODE=0
  IFS=',' read -ra _gpu_arr <<< "${_gpu_csv}"
  for _g in "${_gpu_arr[@]}"; do
    [[ -n "${_g}" ]] && NGPUS_PER_NODE=$((NGPUS_PER_NODE + 1))
  done
  export NGPUS_PER_NODE
fi

if [ -f "/data/ppnm/miniconda3/bin/activate" ]; then
  source /data/ppnm/miniconda3/bin/activate base 2>/dev/null || true
fi
PYTHON="${PYTHON:-python3}"

METHOD=""
MODEL_NAME=""
SEEDS="${SEEDS:-42,43,44}"
PROFILE="${PROFILE:-screen}"
SKIP_TRAIN="${SKIP_TRAIN:-0}"
SKIP_EVAL="${SKIP_EVAL:-0}"

usage() {
  cat <<'EOF'
Usage:
  bash scripts/opsd_suite/run_method.sh --method <name> --model_name <hf_id_or_path>

Required:
  --method, --model_name   (alias: --model)

Optional env:
  SEEDS=42,43,44   CUDA_VISIBLE_DEVICES=0   PYTHON=python3
  SKIP_TRAIN=1     SKIP_EVAL=1
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --method)
      METHOD="${2:-}"; shift 2 ;;
    --method=*)
      METHOD="${1#*=}"; shift ;;
    --model_name|--model-name|--model)
      MODEL_NAME="${2:-}"; shift 2 ;;
    --model_name=*|--model-name=*|--model=*)
      MODEL_NAME="${1#*=}"; shift ;;
    --seeds)
      SEEDS="${2:-}"; shift 2 ;;
    --help|-h)
      usage; exit 0 ;;
    *)
      echo "Unknown argument: $1" >&2
      usage
      exit 1 ;;
  esac
done

if [[ -z "${METHOD}" || -z "${MODEL_NAME}" ]]; then
  usage
  exit 1
fi

IFS=',' read -ra SEED_ARR <<< "${SEEDS}"

echo "============================================================"
echo " OPSD suite  method=${METHOD}  model=${MODEL_NAME}"
echo " seeds=${SEEDS}  profile=${PROFILE}"
echo " unified: steps=500 batch=64 lr=5e-7 group=8 max_new_tokens=4096 T=0.7"
echo "============================================================"

for seed in "${SEED_ARR[@]}"; do
  echo
  echo "---------- ${METHOD}  seed=${seed}  (train) ----------"
  if [[ "${SKIP_TRAIN}" != "1" ]]; then
    "${PYTHON}" scripts/opsd_suite/run.py \
      --method "${METHOD}" \
      --model_name "${MODEL_NAME}" \
      --profile "${PROFILE}" \
      --seed "${seed}"
  else
    echo "SKIP_TRAIN=1, skipping train"
  fi

  echo
  echo "---------- ${METHOD}  seed=${seed}  (eval) ----------"
  if [[ "${SKIP_EVAL}" != "1" ]]; then
    "${PYTHON}" scripts/opsd_suite/eval.py \
      --method "${METHOD}" \
      --model_name "${MODEL_NAME}" \
      --seed "${seed}"
  else
    echo "SKIP_EVAL=1, skipping eval"
  fi
done

echo
echo "---------- mean ± std over seeds ${SEEDS} ----------"
"${PYTHON}" scripts/opsd_suite/summarize_method.py \
  --method "${METHOD}" \
  --model_name "${MODEL_NAME}" \
  --seeds "${SEEDS}"

echo
echo "=== run_method complete: ${METHOD} × ${MODEL_NAME} ==="
