#!/bin/bash

cd /test1/lengrui/diffcast || exit 1

python train.py \
  --test \
  --resume /test1/lengrui/diffcast/Exps_PL/Diffsimvp_cikm_cikm_diff_simvp_pl_sampleval/checkpoints/epoch=198-step=12338-val_csi=0.69488.ckpt \
  --dataset cikm \
  --data_path /test1/lengrui/diffcast/data/cikm_uncompressed.h5 \
  --backbone simvp \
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
  --seed 0 \
  --test_save_limit 16 \
  --test_save_dir /test1/lengrui/diffcast/test_outputs/cikm_diff_simvp