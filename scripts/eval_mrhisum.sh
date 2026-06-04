#!/bin/bash
set -e

python main.py \
    --mode test \
    --dataset mrhisum \
    --model trimamba \
    --data_dir ./data \
    --model_ckpt checkpoints/best_model_ckpt_mrhisum.pth
