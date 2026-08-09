#!/bin/bash

cd /test1/lengrui/diffcast || exit 1

python train.py \
  --dataset shanghai \
  --data_path /path/to/shanghai.h5 \
  --backbone phydnet \
  --use_diff \
  --seq_len 25 \
  --frames_in 5 \
  --frames_out 20 \
  --img_size 128 \
  --batch_size 4 \
  --max_epochs 200 \
  --lr 1e-4 \
  --min_lr 1e-6 \
  --scheduler cosine \
  --timesteps 1000 \
  --sampling_timesteps 250 \
  --loss_alpha 0.5 \
  --val_mode sample \
  --monitor val_csi \
  --monitor_mode max \
  --save_top_k 3 \
  --check_val_every_n_epoch 1 \
  --devices 0 \
  --precision 32 \
  --exp_note shanghai_diff_phydnet_pl
