#!/usr/bin/env bash
set -euo pipefail

ROOT=/test1/wzq/Weather/diffcast_new
EXP=$ROOT/Exps_PL/phydnet_external_temporal_residual_dit_sevir_dit_old_csi_0285699_auxgate_finetune_20260809
cd "$ROOT"
export PYTHONPATH=.:/test1/wzq/envs/simvp/lib/python3.10/site-packages
exec /test1/wzq/envs/PhyRD/bin/python train.py \
  --dataset sevir \
  --data_path /test1/wzq/data/sevir_5to20/sevir_vil_25frames_raw_384_diffcast_date_with_meta.h5 \
  --seq_len 25 \
  --frames_in 5 \
  --frames_out 20 \
  --img_size 128 \
  --backbone phydnet_external \
  --deterministic_params_json '{"root":"/test1/wzq/Weather/PhyDNet","model_resolution":128}' \
  --probabilistic temporal_residual_dit \
  --probabilistic_params_json '{"image_size":128,"patch_size":4,"hidden_size":256,"depth":8,"num_heads":8,"mlp_ratio":4.0,"high_frequency_channels":48,"gradient_checkpointing":true,"diffusion_steps":1000,"prediction_type":"v","x0_clip":5.0,"x0_clip_quantile":0.995,"high_frequency_loss_weight":0.25,"intensity_loss_weight":0.1,"intensity_threshold":0.4,"intensity_temperature":0.08,"residual_loss_weight":0.1,"aux_timestep_gate_power":0.5}' \
  --resume "$EXP/checkpoints/last_good/last_step1000.ckpt" \
  --batch_size 14 \
  --grad_acc_step 2 \
  --max_steps 40000 \
  --lr 2e-4 \
  --min_lr 2e-5 \
  --lr_beta1 0.9 \
  --lr_beta2 0.999 \
  --weight_decay 1e-5 \
  --scheduler cosine \
  --probabilistic_sampling_steps 20 \
  --val_mode sample \
  --monitor val_csi \
  --monitor_mode max \
  --check_val_every_n_epoch 5 \
  --num_workers 4 \
  --devices 0,1,2,3 \
  --precision bf16-mixed \
  --seed 42 \
  --enable_stability_guard \
  --last_good_interval 500 \
  --loss_guard_warmup_steps 2000 \
  --exp_note dit_old_csi_0285699_auxgate_finetune_20260809 \
  --test_save_limit 16 \
  --skip_flops_profile \
  2>&1 | tee "$ROOT/artifacts/runs/m1_auxgate_finetune_4gpu_resume_step1000_20260810.log"
