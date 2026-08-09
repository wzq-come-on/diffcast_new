#!/bin/bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "usage: $0 PROFILE /path/to/lightning.ckpt [devices]" >&2
  echo "profiles: phydnet_universal, phydnet_trajres, phydnet_rescasformer, phydnet_temporal, sdir_residual, sdir_udip" >&2
  exit 2
fi

ROOT=/test1/wzq/Weather/diffcast_lengrui
DATA=/test1/wzq/data/sevir_5to20/sevir_vil_25frames_raw_384_diffcast_date_with_meta.h5
PHYDNET_STATS=${ROOT}/artifacts/calibration/phydnet_residual_stats_train_5to20.json
SDIR_STATS=${ROOT}/artifacts/calibration/sdir_residual_stats_train_5to20.json
PROFILE=$1
CHECKPOINT=$2
DEVICES=${3:-0}
PYTHON_BIN=${PYTHON_BIN:-/test1/wzq/envs/df/bin/python}
BACKBONE=phydnet
DETERMINISTIC_PARAMS='{}'

case "${PROFILE}" in
  phydnet_universal)
    PROBABILISTIC=universal_residual_diffusion
    PROBABILISTIC_PARAMS='{"base_channels":64,"diffusion_steps":100,"prediction_type":"v","x0_clip":1.0,"x0_clip_quantile":null}'
    ;;
  phydnet_trajres)
    PROBABILISTIC=trajres_diffusion
    PROBABILISTIC_PARAMS="{\"segment_frames\":5,\"base_channels\":64,\"attention_heads\":4,\"diffusion_steps\":100,\"prediction_type\":\"v\",\"residual_stats_path\":\"${PHYDNET_STATS}\",\"prefix_clean_probability\":0.25,\"prefix_noisy_probability\":0.65,\"prefix_zero_probability\":0.10,\"prefix_noise_max\":0.35}"
    ;;
  phydnet_rescasformer)
    PROBABILISTIC=rescasformer
    PROBABILISTIC_PARAMS="{\"image_size\":128,\"patch_size\":4,\"frame_hidden_size\":256,\"frame_depth\":12,\"frame_heads\":4,\"sequence_hidden_size\":1152,\"sequence_depth\":12,\"sequence_heads\":16,\"mlp_ratio\":4.0,\"gradient_checkpointing\":true,\"diffusion_steps\":1000,\"prediction_type\":\"v\",\"residual_stats_path\":\"${PHYDNET_STATS}\",\"x0_clip\":5.0,\"x0_clip_quantile\":0.995}"
    ;;
  phydnet_temporal)
    PROBABILISTIC=temporal_residual_dit
    PROBABILISTIC_PARAMS="{\"image_size\":128,\"patch_size\":4,\"hidden_size\":256,\"depth\":8,\"num_heads\":8,\"mlp_ratio\":4.0,\"high_frequency_channels\":48,\"gradient_checkpointing\":true,\"diffusion_steps\":1000,\"prediction_type\":\"v\",\"residual_stats_path\":\"${PHYDNET_STATS}\",\"x0_clip\":5.0,\"x0_clip_quantile\":0.995,\"high_frequency_loss_weight\":0.10,\"intensity_loss_weight\":0.05,\"intensity_threshold\":0.40,\"intensity_temperature\":0.08}"
    ;;
  sdir_residual)
    BACKBONE=sdir_official
    DETERMINISTIC_PARAMS='{"patch_size":4,"hidden_size":512,"num_heads":4,"depth":8,"frequency_stride":16,"curriculum_alpha":1.0,"curriculum_beta":3.0,"pcpsd_weight":0.01,"model_resolution":128}'
    PROBABILISTIC=residual_diffusion
    PROBABILISTIC_PARAMS="{\"base_channels\":64,\"diffusion_steps\":100,\"prediction_type\":\"v\",\"residual_stats_path\":\"${SDIR_STATS}\",\"x0_clip\":10.0,\"x0_clip_quantile\":0.999}"
    ;;
  sdir_udip)
    BACKBONE=sdir_official
    DETERMINISTIC_PARAMS='{"patch_size":4,"hidden_size":512,"num_heads":4,"depth":8,"frequency_stride":16,"curriculum_alpha":1.0,"curriculum_beta":3.0,"pcpsd_weight":0.01,"model_resolution":128}'
    PROBABILISTIC=udip
    PROBABILISTIC_PARAMS='{"base_channels":32,"diffusion_steps":100,"downsample_factor":4,"registration_steps":4,"registration_learning_rate":0.5,"registration_smoothness_weight":0.05,"registration_temporal_weight":0.02,"registration_magnitude_weight":0.001,"registration_gradient_weight":0.1,"max_displacement":16.0,"confidence_scale":0.1,"deformation_scale":8.0,"intensity_scale":0.1,"deformation_loss_weight":1.0,"intensity_loss_weight":1.0,"confidence_floor":0.1,"x0_clip":8.0,"per_frame_timesteps":true,"history_dropout":0.05,"anchor_dropout":0.05,"history_guidance_weight":0.0,"anchor_guidance_weight":0.0,"reconstruction_weight":0.01,"reconstruction_timestep_max":50,"gradient_reconstruction_weight":0.1}'
    ;;
  *)
    echo "unknown profile: ${PROFILE}" >&2
    exit 2
    ;;
esac

cd "${ROOT}"
"${PYTHON_BIN}" train.py \
  --test \
  --resume "${CHECKPOINT}" \
  --dataset sevir \
  --data_path "${DATA}" \
  --backbone "${BACKBONE}" \
  --deterministic_params_json "${DETERMINISTIC_PARAMS}" \
  --probabilistic "${PROBABILISTIC}" \
  --probabilistic_params_json "${PROBABILISTIC_PARAMS}" \
  --probabilistic_sampling_steps 20 \
  --seq_len 25 \
  --frames_in 5 \
  --frames_out 20 \
  --img_size 128 \
  --batch_size 1 \
  --num_workers 4 \
  --devices "${DEVICES}" \
  --precision bf16-mixed \
  --seed 42 \
  --test_save_limit 16
