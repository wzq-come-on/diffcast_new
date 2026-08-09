#!/usr/bin/env bash
# Original DiffCast probability head with SimVP deterministic backbone.
# Exact resume requires a Lightning .ckpt via RESUME=/path/to/checkpoint.ckpt.
set -euo pipefail

REPO_ROOT=${REPO_ROOT:-/test1/wzq/Weather/diffcast_new}
PYTHON_BIN=${PYTHON_BIN:-/test1/wzq/envs/simvp/bin/python}
DATA_PATH=${DATA_PATH:-/test1/wzq/data/sevir_5to20/sevir_vil_25frames_raw_384_diffcast_date_with_meta.h5}
DEVICES=${DEVICES:-0,1,2,3,4,5,6,7}
BATCH_SIZE=${BATCH_SIZE:-8}
MAX_EPOCHS=${MAX_EPOCHS:-200}
MAX_STEPS=${MAX_STEPS:-100000}
NUM_WORKERS=${NUM_WORKERS:-8}
SEED=${SEED:-0}
EXP_NOTE=${EXP_NOTE:-simvp_diffcast_aligned_new_full_ddp8_b8_acc2_100k}
RESUME=${RESUME:-}

cd "$REPO_ROOT"
[[ -x "$PYTHON_BIN" ]] || { echo "Python not found: $PYTHON_BIN"; exit 1; }
[[ -f "$DATA_PATH" ]] || { echo "Data not found: $DATA_PATH"; exit 1; }
RESUME_ARGS=()
if [[ -n "$RESUME" ]]; then
  [[ -f "$RESUME" && "$RESUME" == *.ckpt ]] || {
    echo "RESUME must point to a Lightning .ckpt"; exit 1;
  }
  RESUME_ARGS=(--resume "$RESUME")
fi

exec "$PYTHON_BIN" train.py \
  --dataset sevir \
  --data_path "$DATA_PATH" \
  --backbone simvp \
  --use_diff \
  --seq_len 25 \
  --frames_in 5 \
  --frames_out 20 \
  --img_size 128 \
  --batch_size "$BATCH_SIZE" \
  --max_epochs "$MAX_EPOCHS" \
  --max_steps "$MAX_STEPS" \
  --lr 1e-4 \
  --min_lr 1e-6 \
  --scheduler cosine \
  --timesteps 1000 \
  --sampling_timesteps 20 \
  --loss_alpha 0.5 \
  --val_mode sample \
  --monitor val_csi \
  --monitor_mode max \
  --save_top_k 10 \
  --check_val_every_n_epoch 1 \
  --num_workers "$NUM_WORKERS" \
  --devices "$DEVICES" \
  --strategy ddp \
  --precision bf16-mixed \
  --max_grad_norm 1.0 \
  --grad_acc_step 2 \
  --enable_stability_guard \
  --last_good_interval 500 \
  --seed "$SEED" \
  --exp_note "$EXP_NOTE" \
  "${RESUME_ARGS[@]}"
