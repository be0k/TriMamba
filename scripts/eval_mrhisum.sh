#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

"${PYTHON_BIN:-python}" main.py \
    --mode test \
    --dataset mrhisum \
    --model linearsumm \
    --data_dir "${DATA_DIR:-./data}" \
    --model_ckpt "${MODEL_CKPT:-outputs/mrhisum/linearsumm/linearsumm-mrhisum/best_model_ckpt.pth}" \
    "$@"
