#!/bin/bash
# Usage: bash scripts/run_train_detector.sh <config> [gpus]
#   e.g. bash scripts/run_train_detector.sh configs/train/detector_htd.yaml 0,1,2,3
# train.batch_size in the config is per process.
set -e
config=$1
gpus=${2:-0}
n=$(echo "$gpus" | tr ',' '\n' | wc -l)
multi_gpu=""
if [ "$n" -gt 1 ]; then
    multi_gpu="--multi_gpu"
fi
CUDA_VISIBLE_DEVICES=$gpus accelerate launch $multi_gpu --num_processes "$n" train_detector.py --config "$config"
