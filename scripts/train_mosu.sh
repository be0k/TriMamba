#!/bin/bash
set -e

python main.py \
    --mode train \
    --dataset mosu \
    --model trimamba \
    --data_dir /home/main/Desktop/Trimamba/data
