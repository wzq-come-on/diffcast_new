#!/bin/bash
set -euo pipefail

ROOT=/test1/wzq/Weather/diffcast_lengrui
DATA=/test1/wzq/data/sevir_5to20/sevir_vil_25frames_raw_384_diffcast_date_with_meta.h5
SDIR_CHECKPOINT=${ROOT}/artifacts/pretrained/sdir_source_5to20.pt
PYTHON_BIN=${PYTHON_BIN:-/test1/wzq/envs/df/bin/python}
DEVICES=${DEVICES:-0,1,2,3,4,5,6}

cd "${ROOT}"
"${PYTHON_BIN}" train.py \
  --dataset sevir \
  --data_path "${DATA}" \
  --backbone pss_sdir_ferm \
  --probabilistic none \
  --deterministic_params_json "{\"sdir_checkpoint\":\"${SDIR_CHECKPOINT}\",\"patch_size\":4,\"hidden_size\":512,\"num_heads\":4,\"depth\":8,\"frequency_stride\":16,\"curriculum_alpha\":1.0,\"curriculum_beta\":3.0,\"pcpsd_weight\":0.01,\"model_resolution\":128,\"ferm_hidden_dim\":320,\"ferm_depth\":3,\"ferm_num_heads\":8,\"ferm_mlp_ratio\":4,\"ferm_gate_init\":0.001,\"ferm_output_init_std\":0.00001}" \
  --seq_len 25 \
  --frames_in 5 \
  --frames_out 20 \
  --img_size 128 \
  --batch_size 4 \
  --max_epochs 50 \
  --lr 1e-4 \
  --min_lr 1e-6 \
  --scheduler cosine \
  --lr_beta1 0.9 \
  --lr_beta2 0.999 \
  --weight_decay 1e-5 \
  --val_mode sample \
  --monitor val_csi \
  --monitor_mode max \
  --check_val_every_n_epoch 1 \
  --num_workers 4 \
  --devices "${DEVICES}" \
  --precision bf16-mixed \
  --seed 42 \
  --exp_note pss_sdir_ferm_stage_a
