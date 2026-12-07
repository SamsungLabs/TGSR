#!/bin/bash
# Usage: bash scripts/run_val.sh <config> [gpus] [extra val.py args]
#   e.g. bash scripts/run_val.sh configs/val/tgsr_realtext.yaml 0,1,2,3 --skip-existing
# Starts one val.py process per GPU (interleaved image shards), then merges the metrics.
set -e
config=$1
gpus=${2:-0}
IFS=',' read -ra gpu_list <<< "$gpus"
n=${#gpu_list[@]}
for i in "${!gpu_list[@]}"; do
    CUDA_VISIBLE_DEVICES=${gpu_list[$i]} python val.py --config "$config" --shard-index "$i" --num-shards "$n" "${@:3}" &
done
wait
python val.py --config "$config" --num-shards "$n" --aggregate-only
