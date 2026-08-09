#!/bin/bash
set -euo pipefail

ROOT=/test1/wzq/Weather/diffcast_lengrui
DATA=/test1/wzq/data/sevir_5to20/sevir_vil_25frames_raw_384_diffcast_date_with_meta.h5
DETERMINISTIC_CKPT=${ROOT}/artifacts/pretrained/sdir_source_5to20.pt
PYTHON_BIN=${PYTHON_BIN:-/test1/wzq/envs/df/bin/python}
DEVICES=${DEVICES:-0,1,2,3,4,5,6}

cd "${ROOT}"
"${PYTHON_BIN}" train.py \
  --dataset sevir \
  --data_path "${DATA}" \
  --backbone sdir_official \
  --deterministic_params_json '{"patch_size":4,"hidden_size":512,"num_heads":4,"depth":8,"frequency_stride":16,"curriculum_alpha":1.0,"curriculum_beta":3.0,"pcpsd_weight":0.01,"model_resolution":128}' \
  --probabilistic udip \
  --seq_len 25 \
  --frames_in 5 \
  --frames_out 20 \
  --img_size 128 \
  --batch_size 8 \
  --max_epochs 200 \
  --lr 2e-4 \
  --lr_beta1 0.9 \
  --lr_beta2 0.999 \
  --weight_decay 1e-5 \
  --probabilistic_sampling_steps 20 \
  --probabilistic_params_json '{"base_channels":32,"diffusion_steps":100,"downsample_factor":4,"registration_steps":4,"registration_learning_rate":0.5,"registration_smoothness_weight":0.05,"registration_temporal_weight":0.02,"registration_magnitude_weight":0.001,"registration_gradient_weight":0.1,"max_displacement":16.0,"confidence_scale":0.1,"deformation_scale":8.0,"intensity_scale":0.1,"deformation_loss_weight":1.0,"intensity_loss_weight":1.0,"confidence_floor":0.1,"x0_clip":8.0,"per_frame_timesteps":true,"history_dropout":0.05,"anchor_dropout":0.05,"history_guidance_weight":0.0,"anchor_guidance_weight":0.0,"reconstruction_weight":0.01,"reconstruction_timestep_max":50,"gradient_reconstruction_weight":0.1}' \
  --deterministic_checkpoint "${DETERMINISTIC_CKPT}" \
  --val_mode sample \
  --monitor val_csi \
  --monitor_mode max \
  --check_val_every_n_epoch 5 \
  --num_workers 4 \
  --devices "${DEVICES}" \
  --precision bf16-mixed \
  --seed 42 \
  --exp_note sdir_udip
