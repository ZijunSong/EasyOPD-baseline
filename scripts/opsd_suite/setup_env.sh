#!/usr/bin/env bash
# Setup environment variables for OPSD suite (after install_easyopd_env.sh)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/../../" && pwd)"

export EASYOPD_ROOT="${ROOT}"
export PYTHONPATH="${ROOT}:${PYTHONPATH:-}"

# Prefer conda base if available
if [ -f "/data/ppnm/miniconda3/bin/activate" ]; then
  source /data/ppnm/miniconda3/bin/activate base 2>/dev/null || true
fi

echo "EASYOPD_ROOT=${EASYOPD_ROOT}"
echo "PYTHONPATH=${PYTHONPATH}"
python3 -c "import sys; print('python:', sys.executable)" 2>/dev/null || true
