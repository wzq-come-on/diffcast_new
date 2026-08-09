#!/bin/bash

cd /test1/lengrui/diffcast || exit 1

python train.py \
  --dataset cikm \
  --data_path /test1/lengrui/diffcast/data/cikm_uncompressed.h5 \
  --backbone simvp \
  --use_diff \
  --seq_len 15 \
  --frames_in 5 \
  --frames_out 10 \
  --img_size 128 \
  --batch_size 16 \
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
  --save_top_k 10 \
  --check_val_every_n_epoch 1 \
  --devices 0,1,2,3,4,5,6,7 \
  --precision 32 \
  --seed 0 \
  --exp_note cikm_diff_simvp_pl_sampleval