#!/bin/bash
set -euo pipefail

ROOT=/test1/wzq/Weather/diffcast_lengrui
DATA=/test1/wzq/data/sevir_5to20/sevir_vil_25frames_raw_384_diffcast_date_with_meta.h5
DETERMINISTIC_CKPT=/test1/wzq/Weather/PhyDNet/save/sevir_diffcast_setting/phydnet_sevir_5in20out_best.pth
RESIDUAL_STATS=${ROOT}/artifacts/calibration/phydnet_residual_stats_train_5to20.json
PYTHON_BIN=${PYTHON_BIN:-/test1/wzq/envs/df/bin/python}
DEVICES=${DEVICES:-0,1,2,3,4,5,6}

cd "${ROOT}"

"${PYTHON_BIN}" "${ROOT}/train.py" \
  --dataset sevir \
  --data_path "${DATA}" \
  --backbone phydnet \
  --probabilistic temporal_residual_dit \
  --seq_len 25 \
  --frames_in 5 \
  --frames_out 20 \
  --img_size 128 \
  --batch_size 16 \
  --max_steps 200000 \
  --lr 8.5e-4 \
  --min_lr 1e-5 \
  --scheduler cosine \
  --probabilistic_sampling_steps 20 \
  --probabilistic_params_json "{\"image_size\":128,\"patch_size\":4,\"hidden_size\":256,\"depth\":8,\"num_heads\":8,\"mlp_ratio\":4.0,\"high_frequency_channels\":48,\"gradient_checkpointing\":true,\"diffusion_steps\":1000,\"prediction_type\":\"v\",\"residual_stats_path\":\"${RESIDUAL_STATS}\",\"x0_clip\":5.0,\"x0_clip_quantile\":0.995,\"high_frequency_loss_weight\":0.10,\"intensity_loss_weight\":0.05,\"intensity_threshold\":0.40,\"intensity_temperature\":0.08}" \
  --deterministic_checkpoint "${DETERMINISTIC_CKPT}" \
  --train_deterministic \
  --joint_training \
  --deterministic_loss_weight 0.5 \
  --probabilistic_loss_weight 0.5 \
  --deterministic_lr 2.8e-5 \
  --probabilistic_lr 8.5e-4 \
  --val_mode sample \
  --monitor val_csi \
  --monitor_mode max \
  --check_val_every_n_epoch 5 \
  --num_workers 4 \
  --devices "${DEVICES}" \
  --precision bf16-mixed \
  --seed 42 \
  --exp_note phydnet_temporal_residual_dit
