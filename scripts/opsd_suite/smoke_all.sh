#!/usr/bin/env bash
# Smoke test all 10 OPSD suite methods
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/../../" && pwd)"
cd "${ROOT}"

export PYTHONPATH="${ROOT}:${PYTHONPATH:-}"

# Activate conda if available
if [ -f "/data/ppnm/miniconda3/bin/activate" ]; then
  source /data/ppnm/miniconda3/bin/activate base 2>/dev/null || true
fi
PYTHON="${PYTHON:-python3}"

METHODS="opsd opcd sdpo skill_sd ophsd ps_opsd u_opsd sds sr_opsd skald top_16"
FAILED=""

echo "=== OPSD Suite smoke_all ==="

for method in ${METHODS}; do
  echo "--- smoke ${method} ---"
  if ! "${PYTHON}" scripts/opsd_suite/run.py --method "${method}" --profile smoke --seed 42 --audit-gradients; then
    FAILED="${FAILED} ${method}"
  fi
done

if [ -n "${FAILED}" ]; then
  echo "FAILED methods:${FAILED}"
  exit 1
fi

echo "=== smoke_all: 10/10 passed ==="
