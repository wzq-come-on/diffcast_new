#!/bin/bash
set -e
cd /test1/lengrui/diffcast || exit 1

python /test1/lengrui/diffcast/train.py \
  --test \
  --resume /test1/lengrui/diffcast/Exps_PL/Singlephydnet_sevir_sevir_date_single_phydnet_pl_sampleval/checkpoints/epoch=057-step=53940-val_csi=0.28969.ckpt \
  --dataset sevir \
  --data_path /test1/wzq/data/sevir_5to20/sevir_vil_25frames_raw_384_diffcast_date_with_meta.h5 \
  --backbone phydnet \
  --seq_len 25 \
  --frames_in 5 \
  --frames_out 20 \
  --img_size 128 \
  --batch_size 24 \
  --num_workers 8 \
  --devices 0,1,2,3 \
  --precision 32 \
  --seed 0 \
  --test_save_limit 16 \
  --test_save_dir /test1/lengrui/diffcast/test_outputs/sevir_single_phydnet
