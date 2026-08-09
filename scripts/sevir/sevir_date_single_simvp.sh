#!/usr/bin/env bash
# Full-data deterministic SimVP (SEVIR 5->20) on the new DiffCast framework.
# Resume exactly from a Lightning .ckpt with:
#   RESUME=/.../checkpoints/last.ckpt bash scripts/sevir/sevir_date_single_simvp.sh
set -euo pipefail

REPO_ROOT=${REPO_ROOT:-/test1/wzq/Weather/diffcast_new}
PYTHON_BIN=${PYTHON_BIN:-/test1/wzq/envs/simvp/bin/python}
DATA_PATH=${DATA_PATH:-/test1/wzq/data/sevir_5to20/sevir_vil_25frames_raw_384_diffcast_date_with_meta.h5}
DEVICES=${DEVICES:-0}
BATCH_SIZE=${BATCH_SIZE:-4}
MAX_EPOCHS=${MAX_EPOCHS:-200}
NUM_WORKERS=${NUM_WORKERS:-8}
SEED=${SEED:-0}
EXP_NOTE=${EXP_NOTE:-sevir_date_single_simvp_new_full}
RESUME=${RESUME:-}

cd "$REPO_ROOT"
[[ -x "$PYTHON_BIN" ]] || { echo "Python not found: $PYTHON_BIN"; exit 1; }
[[ -f "$DATA_PATH" ]] || { echo "Data not found: $DATA_PATH"; exit 1; }

RESUME_ARGS=()
if [[ -n "$RESUME" ]]; then
  [[ -f "$RESUME" ]] || { echo "Resume checkpoint not found: $RESUME"; exit 1; }
  [[ "$RESUME" == *.ckpt ]] || { echo "RESUME must be a Lightning .ckpt for exact continuation"; exit 1; }
  RESUME_ARGS=(--resume "$RESUME")
fi

exec "$PYTHON_BIN" train.py \
  --dataset sevir \
  --data_path "$DATA_PATH" \
  --backbone simvp \
  --seq_len 25 \
  --frames_in 5 \
  --frames_out 20 \
  --img_size 128 \
  --batch_size "$BATCH_SIZE" \
  --max_epochs "$MAX_EPOCHS" \
  --lr 1e-4 \
  --min_lr 1e-6 \
  --scheduler cosine \
  --val_mode sample \
  --monitor val_csi \
  --monitor_mode max \
  --save_top_k 10 \
  --check_val_every_n_epoch 1 \
  --num_workers "$NUM_WORKERS" \
  --devices "$DEVICES" \
  --precision 32 \
  --seed "$SEED" \
  --exp_note "$EXP_NOTE" \
  "${RESUME_ARGS[@]}"
