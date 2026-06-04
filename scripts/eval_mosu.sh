#!/bin/bash
set -e

python main.py \
    --mode test \
    --dataset mosu \
    --model trimamba \
    --data_dir ./data \
    --model_ckpt outputs/mosu/trimamba/trimamba-128-no-init-stride/best_model_ckpt.pth
