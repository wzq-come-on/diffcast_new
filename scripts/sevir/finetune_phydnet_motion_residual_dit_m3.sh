#!/usr/bin/env bash
# M3: PhyDNet + ToRA-style Motion AdaLN, with only the last 3 Temporal DiT
# blocks unfrozen.  The PhyDNet backbone and pixel-space high-frequency head
# remain frozen.  This starts from converted native weights with a fresh
# optimizer, so the parent checkpoint is never modified.
set -euo pipefail

REPO_ROOT=${REPO_ROOT:-/test1/wzq/Weather/diffcast_new}
PYTHON_BIN=${PYTHON_BIN:-/test1/wzq/envs/simvp/bin/python}
DATA_PATH=${DATA_PATH:-/test1/wzq/data/sevir_5to20/sevir_vil_25frames_raw_384_diffcast_date_with_meta.h5}
PHYDNET_ROOT=${PHYDNET_ROOT:-/test1/wzq/Weather/PhyDNet}
INITIAL_WEIGHTS=${INITIAL_WEIGHTS:-$REPO_ROOT/artifacts/legacy_checkpoints/native/experiments/phydnet_external_newdata_temporal_residual_dit_frozen_ddp8_b32_newdata_fresh/20260801_122209/checkpoints/checkpoint_best_epoch195_step45240.weights.ckpt}
RESIDUAL_STATS=${RESIDUAL_STATS:-$REPO_ROOT/artifacts/calibration/phydnet_residual_stats_train_5to20.json}
DEVICES=${DEVICES:-0,1,2,3}
BATCH_SIZE=${BATCH_SIZE:-16}
MAX_STEPS=${MAX_STEPS:-25000}
NUM_WORKERS=${NUM_WORKERS:-4}
SEED=${SEED:-42}
MOTION_LR=${MOTION_LR:-1e-4}
DIT_LR=${DIT_LR:-1e-5}
CHECK_VAL_EVERY_N_EPOCH=${CHECK_VAL_EVERY_N_EPOCH:-5}
RUN_STAMP=${RUN_STAMP:-$(date +%Y%m%d_%H%M%S)}
EXP_NOTE=${EXP_NOTE:-phydnet_motion_adaln_m3_tail3_25k_ddp4_b16_seed42_$RUN_STAMP}
LOG_PATH=${LOG_PATH:-$REPO_ROOT/artifacts/runs/$EXP_NOTE.log}

cd "$REPO_ROOT"
[[ -x "$PYTHON_BIN" ]] || { echo "Python not found: $PYTHON_BIN"; exit 1; }
[[ -f "$DATA_PATH" ]] || { echo "Data not found: $DATA_PATH"; exit 1; }
[[ -f "$PHYDNET_ROOT/models/phydnet_sevir.py" ]] || { echo "PhyDNet source not found: $PHYDNET_ROOT"; exit 1; }
[[ -f "$INITIAL_WEIGHTS" ]] || { echo "Weights not found: $INITIAL_WEIGHTS"; exit 1; }
[[ -f "$RESIDUAL_STATS" ]] || { echo "Residual stats not found: $RESIDUAL_STATS"; exit 1; }
mkdir -p "$(dirname "$LOG_PATH")"

exec "$PYTHON_BIN" train.py \
  --dataset sevir \
  --data_path "$DATA_PATH" \
  --backbone phydnet_external \
  --deterministic_params_json "{\"root\":\"$PHYDNET_ROOT\",\"model_resolution\":128}" \
  --probabilistic motion_residual_dit \
  --seq_len 25 \
  --frames_in 5 \
  --frames_out 20 \
  --img_size 128 \
  --batch_size "$BATCH_SIZE" \
  --max_steps "$MAX_STEPS" \
  --lr "$MOTION_LR" \
  --min_lr 1e-6 \
  --scheduler cosine \
  --probabilistic_sampling_steps 20 \
  --probabilistic_params_json "{\"image_size\":128,\"patch_size\":4,\"hidden_size\":256,\"depth\":8,\"num_heads\":8,\"mlp_ratio\":4.0,\"high_frequency_channels\":48,\"gradient_checkpointing\":true,\"force_fp32_attention\":false,\"sdpa_backend\":\"efficient\",\"diffusion_steps\":1000,\"prediction_type\":\"v\",\"residual_stats_path\":\"$RESIDUAL_STATS\",\"x0_clip\":5.0,\"x0_clip_quantile\":0.995,\"high_frequency_loss_weight\":0.10,\"intensity_loss_weight\":0.05,\"residual_loss_weight\":0.0,\"aux_timestep_gate_power\":null,\"intensity_threshold\":0.40,\"intensity_temperature\":0.08,\"freeze_base_model\":true,\"unfreeze_dit_blocks\":3,\"motion_adapter_lr\":$MOTION_LR,\"dit_finetune_lr\":$DIT_LR}" \
  --initialize_from_checkpoint "$INITIAL_WEIGHTS" \
  --val_mode sample \
  --monitor val_csi \
  --monitor_mode max \
  --save_top_k 5 \
  --check_val_every_n_epoch "$CHECK_VAL_EVERY_N_EPOCH" \
  --enable_stability_guard \
  --last_good_interval 500 \
  --loss_guard_warmup_steps 1000 \
  --max_grad_norm 1.0 \
  --num_workers "$NUM_WORKERS" \
  --devices "$DEVICES" \
  --strategy ddp \
  --precision bf16-mixed \
  --seed "$SEED" \
  --exp_note "$EXP_NOTE" 2>&1 | tee "$LOG_PATH"
