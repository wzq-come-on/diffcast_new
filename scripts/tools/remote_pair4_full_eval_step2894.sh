#!/usr/bin/env bash
set -euo pipefail

ROOT=/test1/wzq/Weather/diffcast_new
PYTHON_BIN=/test1/wzq/envs/PhyRD/bin/python
DATA=/test1/wzq/data/sevir_5to20/sevir_vil_25frames_raw_384_diffcast_date_with_meta.h5
M0_WEIGHTS=$ROOT/artifacts/migrated/dit_old_csi_0.285699.weights.ckpt
EXP=$ROOT/Exps_PL/phydnet_external_temporal_residual_dit_sevir_dit_old_csi_0285699_auxgate_finetune_20260809
M1_CKPT=$EXP/checkpoints/frozen/first_val_step2894_val_csi_0.288863.ckpt
M1_OUT=$ROOT/test_outputs/pair4_m1_auxgate_step2894_val028886_seed42_b14
M0_OUT=$ROOT/test_outputs/pair4_m0_old_csi0285699_seed42_b14
LOG=$ROOT/artifacts/runs/pair4_full_eval_step2894_20260810.log

cd "$ROOT"
export PYTHONPATH=.:/test1/wzq/envs/simvp/lib/python3.10/site-packages

run_m1() {
  if [[ -s "$M1_OUT/metrics.json" ]]; then
    echo "[SKIP] M1 metrics already exist: $M1_OUT/metrics.json"
    return
  fi
  "$PYTHON_BIN" train.py \
    --test \
    --resume "$M1_CKPT" \
    --dataset sevir \
    --data_path "$DATA" \
    --seq_len 25 \
    --frames_in 5 \
    --frames_out 20 \
    --img_size 128 \
    --backbone phydnet_external \
    --deterministic_params_json '{"root":"/test1/wzq/Weather/PhyDNet","model_resolution":128}' \
    --probabilistic temporal_residual_dit \
    --probabilistic_params_json '{"image_size":128,"patch_size":4,"hidden_size":256,"depth":8,"num_heads":8,"mlp_ratio":4.0,"high_frequency_channels":48,"gradient_checkpointing":true,"diffusion_steps":1000,"prediction_type":"v","x0_clip":5.0,"x0_clip_quantile":0.995,"high_frequency_loss_weight":0.25,"intensity_loss_weight":0.1,"intensity_threshold":0.4,"intensity_temperature":0.08,"residual_loss_weight":0.1,"aux_timestep_gate_power":0.5}' \
    --batch_size 14 \
    --probabilistic_sampling_steps 20 \
    --num_workers 4 \
    --devices 0,1,2,3 \
    --precision bf16-mixed \
    --seed 42 \
    --test_save_limit 16 \
    --test_save_dir "$M1_OUT" \
    --skip_flops_profile
}

run_m0() {
  if [[ -s "$M0_OUT/metrics.json" ]]; then
    echo "[SKIP] M0 metrics already exist: $M0_OUT/metrics.json"
    return
  fi
  "$PYTHON_BIN" train.py \
    --test \
    --weights "$M0_WEIGHTS" \
    --dataset sevir \
    --data_path "$DATA" \
    --batch_size 14 \
    --probabilistic_sampling_steps 20 \
    --num_workers 4 \
    --devices 0,1,2,3 \
    --accelerator gpu \
    --precision bf16-mixed \
    --seed 42 \
    --test_save_limit 16 \
    --test_save_dir "$M0_OUT" \
    --skip_flops_profile
}

{
  echo "[PAIR4] start $(date --iso-8601=seconds)"
  echo "[PAIR4] protocol: four H800, batch=14/GPU, seed=42, DDIM=20, K=1"
  echo "[PAIR4] M1 first: $M1_CKPT"
  run_m1
  echo "[PAIR4] M0 second: $M0_WEIGHTS"
  run_m0
  echo "[PAIR4] complete $(date --iso-8601=seconds)"
  echo "[PAIR4] M1 metrics: $M1_OUT/metrics.json"
  echo "[PAIR4] M0 metrics: $M0_OUT/metrics.json"
} 2>&1 | tee -a "$LOG"
