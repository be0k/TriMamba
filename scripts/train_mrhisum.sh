#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

"${PYTHON_BIN:-python}" main.py \
    --mode train \
    --dataset mrhisum \
    --model linearsumm \
    --data_dir "${DATA_DIR:-./data}" \
    "$@"
