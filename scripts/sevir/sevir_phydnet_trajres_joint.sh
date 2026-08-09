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
  --probabilistic trajres_diffusion \
  --seq_len 25 \
  --frames_in 5 \
  --frames_out 20 \
  --img_size 128 \
  --batch_size 8 \
  --max_epochs 200 \
  --lr 4e-4 \
  --lr_beta1 0.9 \
  --lr_beta2 0.999 \
  --weight_decay 1e-5 \
  --probabilistic_sampling_steps 20 \
  --probabilistic_params_json "{\"segment_frames\":5,\"base_channels\":64,\"attention_heads\":4,\"diffusion_steps\":100,\"prediction_type\":\"v\",\"residual_stats_path\":\"${RESIDUAL_STATS}\",\"prefix_clean_probability\":0.25,\"prefix_noisy_probability\":0.65,\"prefix_zero_probability\":0.10,\"prefix_noise_max\":0.35}" \
  --deterministic_checkpoint "${DETERMINISTIC_CKPT}" \
  --train_deterministic \
  --joint_training \
  --deterministic_loss_weight 0.5 \
  --probabilistic_loss_weight 0.5 \
  --deterministic_lr 1e-5 \
  --probabilistic_lr 4e-4 \
  --val_mode sample \
  --monitor val_csi \
  --monitor_mode max \
  --check_val_every_n_epoch 5 \
  --num_workers 4 \
  --devices "${DEVICES}" \
  --precision bf16-mixed \
  --seed 42 \
  --exp_note phydnet_trajres_joint
