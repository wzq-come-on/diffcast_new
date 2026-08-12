#!/usr/bin/env bash
set -euo pipefail

ROOT=/test1/wzq/Weather/diffcast_new
cd "$ROOT"
export PYTHONPATH=.:/test1/wzq/envs/simvp/lib/python3.10/site-packages
exec /test1/wzq/envs/PhyRD/bin/python train.py \
  --dataset sevir \
  --data_path /test1/wzq/data/sevir_5to20/sevir_vil_25frames_raw_384_diffcast_date_with_meta.h5 \
  --weights "$ROOT/artifacts/migrated/dit_old_csi_0.285699_auxgate_init.weights.ckpt" \
  --batch_size 16 \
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
  --devices 0,1,2,3,5,6,7 \
  --precision bf16-mixed \
  --seed 42 \
  --enable_stability_guard \
  --last_good_interval 500 \
  --loss_guard_warmup_steps 2000 \
  --exp_note dit_old_csi_0285699_auxgate_finetune_20260809 \
  --test_save_limit 16 \
  --skip_flops_profile \
  2>&1 | tee "$ROOT/artifacts/runs/m1_auxgate_finetune_20260809.log"
