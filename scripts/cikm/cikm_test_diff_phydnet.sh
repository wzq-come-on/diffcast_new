#!/bin/bash

cd /test1/lengrui/diffcast || exit 1

python train.py \
  --test \
  --resume /test1/lengrui/diffcast/Exps_PL/Diffphydnet_cikm_cikm_diff_phydnet_pl_sampleval/checkpoints/epoch=199-step=8200-val_csi=0.58206.ckpt \
  --dataset cikm \
  --data_path /test1/lengrui/diffcast/data/cikm_uncompressed.h5 \
  --backbone phydnet \
  --use_diff \
  --seq_len 15 \
  --frames_in 5 \
  --frames_out 10 \
  --img_size 128 \
  --batch_size 24 \
  --timesteps 1000 \
  --sampling_timesteps 250 \
  --loss_alpha 0.5 \
  --devices 2,3 \
  --precision 32 \
  --test_save_limit 16 \
  --test_save_dir /test1/lengrui/diffcast/test_outputs/cikm_diff_phydnet
