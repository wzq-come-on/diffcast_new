#!/bin/bash
set -euo pipefail

ROOT=/test1/wzq/Weather/diffcast_lengrui
DATA=/test1/wzq/data/sevir_5to20/sevir_vil_25frames_raw_384_diffcast_date_with_meta.h5
DETERMINISTIC_CKPT=/test1/wzq/Weather/PhyDNet/save/sevir_diffcast_setting/phydnet_sevir_5in20out_best.pth
RESIDUAL_STATS=${ROOT}/artifacts/calibration/phydnet_residual_stats_train_5to20.json
PYTHON_BIN=${PYTHON_BIN:-/test1/wzq/envs/df/bin/python}
DEVICES=${DEVICES:-0,1,2,3,4,5,6}

cd "${ROOT}"
"${PYTHON_BIN}" train.py \
  --dataset sevir \
  --data_path "${DATA}" \
  --backbone phydnet \
  --probabilistic rescasformer \
  --seq_len 25 \
  --frames_in 5 \
  --frames_out 20 \
  --img_size 128 \
  --batch_size 4 \
  --max_steps 200000 \
  --lr 5e-4 \
  --min_lr 1e-5 \
  --scheduler cosine \
  --lr_beta1 0.9 \
  --lr_beta2 0.999 \
  --weight_decay 1e-5 \
  --probabilistic_sampling_steps 20 \
  --probabilistic_params_json "{\"image_size\":128,\"patch_size\":4,\"frame_hidden_size\":256,\"frame_depth\":12,\"frame_heads\":4,\"sequence_hidden_size\":1152,\"sequence_depth\":12,\"sequence_heads\":16,\"mlp_ratio\":4.0,\"gradient_checkpointing\":true,\"diffusion_steps\":1000,\"prediction_type\":\"v\",\"residual_stats_path\":\"${RESIDUAL_STATS}\",\"x0_clip\":5.0,\"x0_clip_quantile\":0.995}" \
  --deterministic_checkpoint "${DETERMINISTIC_CKPT}" \
  --val_mode sample \
  --monitor val_csi \
  --monitor_mode max \
  --check_val_every_n_epoch 5 \
  --num_workers 4 \
  --devices "${DEVICES}" \
  --precision bf16-mixed \
  --seed 42 \
  --exp_note phydnet_rescasformer
