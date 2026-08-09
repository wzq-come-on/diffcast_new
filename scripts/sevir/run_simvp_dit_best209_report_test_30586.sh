#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT=/test1/wzq/Weather/diffcast_new
PYTHON_BIN=/test1/wzq/envs/simvp/bin/python
DATA_PATH=/test1/wzq/data/sevir_5to20/sevir_vil_25frames_raw_384_diffcast_date_with_meta.h5
CHECKPOINT=/test1/wzq/Weather/diffcast_new/Exps_PL/simvp_temporal_residual_dit_sevir_sevir_date_simvp_temporal_residual_dit_joint_safe_ddp8_b16_20260806_r3/checkpoints/best_csi-epoch=209-step=97650-val_csi=0.31685.ckpt
OUTPUT_DIR=/test1/wzq/Weather/diffcast_new/test_outputs/simvp_temporal_residual_dit_best209_k1_new_full_30586

cd "$REPO_ROOT"

exec "$PYTHON_BIN" train.py \
  --test \
  --resume "$CHECKPOINT" \
  --dataset sevir \
  --data_path "$DATA_PATH" \
  --backbone simvp \
  --probabilistic temporal_residual_dit \
  --seq_len 25 \
  --frames_in 5 \
  --frames_out 20 \
  --img_size 128 \
  --batch_size 16 \
  --num_workers 8 \
  --devices 0,1,2,3,4,5,6,7 \
  --strategy ddp \
  --precision bf16-mixed \
  --train_deterministic \
  --joint_training \
  --joint_warmup_epochs 5 \
  --probabilistic_sampling_steps 20 \
  --probabilistic_params_json '{"image_size":128,"patch_size":4,"hidden_size":256,"depth":8,"num_heads":8,"mlp_ratio":4.0,"high_frequency_channels":48,"gradient_checkpointing":true,"force_fp32_attention":false,"sdpa_backend":"efficient","diffusion_steps":1000,"prediction_type":"v","residual_stats_path":"/test1/wzq/Weather/diffcast_new/artifacts/calibration/simvp_residual_stats_train_5to20_new_full.json","x0_clip":5.0,"x0_clip_quantile":0.995,"high_frequency_loss_weight":0.10,"intensity_loss_weight":0.05,"intensity_threshold":0.40,"intensity_temperature":0.08}' \
  --test_save_limit 0 \
  --test_save_dir "$OUTPUT_DIR"
