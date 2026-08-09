#!/bin/bash

python /test1/lengrui/diffcast/train.py \
  --test \
  --resume /test1/lengrui/diffcast/Exps_PL/Diffphydnet_sevir_sevir_diff_phydnet/checkpoints/epoch=099-step=62000-val_csi=0.28936.ckpt \
  --dataset sevir \
  --data_path /test1/wzq/data/sevir_5to20/sevir_vil_25frames_raw_384_diffcast_date_with_meta.h5 \
  --backbone phydnet \
  --use_diff \
  --seq_len 25 \
  --frames_in 5 \
  --frames_out 20 \
  --img_size 128 \
  --batch_size 24 \
  --timesteps 1000 \
  --sampling_timesteps 250 \
  --loss_alpha 0.5 \
  --num_workers 4 \
  --devices 2 \
  --precision 32 \
  --seed 0 \
  --test_save_limit 16 \
  --test_save_dir /test1/lengrui/diffcast/test_outputs/sevir_diff_phydnet
