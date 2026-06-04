#!/bin/bash
set -e

python main.py \
    --mode test \
    --dataset mrhisum \
    --model trimamba \
    --data_dir ./data \
    --model_ckpt outputs/mrhisum/trimamba/trimamba/best_model_ckpt.pth
