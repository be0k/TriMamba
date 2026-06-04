#!/bin/bash
set -e

python main.py \
    --mode train \
    --dataset mrhisum \
    --model trimamba \
    --data_dir ./data
