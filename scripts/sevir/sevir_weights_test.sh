#!/bin/bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "usage: $0 /path/to/model.weights.ckpt [devices]" >&2
  exit 2
fi

ROOT=/test1/wzq/Weather/diffcast_lengrui
DATA=/test1/wzq/data/sevir_5to20/sevir_vil_25frames_raw_384_diffcast_date_with_meta.h5
CHECKPOINT=$1
DEVICES=${2:-0}
PYTHON_BIN=${PYTHON_BIN:-/test1/wzq/envs/df/bin/python}

cd "${ROOT}"
"${PYTHON_BIN}" train.py \
  --test \
  --weights "${CHECKPOINT}" \
  --dataset sevir \
  --data_path "${DATA}" \
  --batch_size 1 \
  --probabilistic_sampling_steps 20 \
  --num_workers 4 \
  --devices "${DEVICES}" \
  --precision bf16-mixed \
  --seed 42 \
  --test_save_limit 16
