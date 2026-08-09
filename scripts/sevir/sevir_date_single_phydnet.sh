#!/bin/bash
set -e
cd /test1/lengrui/diffcast || exit 1

python /test1/lengrui/diffcast/train.py \
  --dataset sevir \
  --data_path /test1/wzq/data/sevir_5to20/sevir_vil_25frames_raw_384_diffcast_date_with_meta.h5 \
  --backbone phydnet \
  --seq_len 25 \
  --frames_in 5 \
  --frames_out 20 \
  --img_size 128 \
  --batch_size 16 \
  --max_epochs 200 \
  --lr 1e-4 \
  --min_lr 1e-6 \
  --scheduler cosine \
  --val_mode sample \
  --monitor val_csi \
  --monitor_mode max \
  --save_top_k 10 \
  --check_val_every_n_epoch 1 \
  --num_workers 8 \
  --devices 0,1,2,3 \
  --precision 32 \
  --seed 0 \
  --exp_note sevir_date_single_phydnet_pl_sampleval
