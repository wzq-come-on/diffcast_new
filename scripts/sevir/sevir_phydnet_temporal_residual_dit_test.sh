#!/bin/bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "usage: $0 /path/to/lightning.ckpt [devices]" >&2
  exit 2
fi

ROOT=/test1/wzq/Weather/diffcast_lengrui
DATA=/test1/wzq/data/sevir_5to20/sevir_vil_25frames_raw_384_diffcast_date_with_meta.h5
RESIDUAL_STATS=${ROOT}/artifacts/calibration/phydnet_residual_stats_train_5to20.json
CHECKPOINT=$1
DEVICES=${2:-0}
PYTHON_BIN=${PYTHON_BIN:-/test1/wzq/envs/df/bin/python}

cd "${ROOT}"

"${PYTHON_BIN}" "${ROOT}/train.py" \
  --test \
  --resume "${CHECKPOINT}" \
  --dataset sevir \
  --data_path "${DATA}" \
  --backbone phydnet \
  --probabilistic temporal_residual_dit \
  --seq_len 25 \
  --frames_in 5 \
  --frames_out 20 \
  --img_size 128 \
  --batch_size 1 \
  --probabilistic_sampling_steps 20 \
  --probabilistic_params_json "{\"image_size\":128,\"patch_size\":4,\"hidden_size\":256,\"depth\":8,\"num_heads\":8,\"mlp_ratio\":4.0,\"high_frequency_channels\":48,\"gradient_checkpointing\":true,\"diffusion_steps\":1000,\"prediction_type\":\"v\",\"residual_stats_path\":\"${RESIDUAL_STATS}\",\"x0_clip\":5.0,\"x0_clip_quantile\":0.995,\"high_frequency_loss_weight\":0.10,\"intensity_loss_weight\":0.05,\"intensity_threshold\":0.40,\"intensity_temperature\":0.08}" \
  --num_workers 4 \
  --devices "${DEVICES}" \
  --precision bf16-mixed \
  --seed 42 \
  --test_save_limit 16
