#!/bin/bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "usage: $0 {sdir|pss_sdir_ferm} /path/to/lightning.ckpt [devices]" >&2
  exit 2
fi

ROOT=/test1/wzq/Weather/diffcast_lengrui
DATA=/test1/wzq/data/sevir_5to20/sevir_vil_25frames_raw_384_diffcast_date_with_meta.h5
PROFILE=$1
CHECKPOINT=$2
DEVICES=${3:-0}
PYTHON_BIN=${PYTHON_BIN:-/test1/wzq/envs/df/bin/python}

case "${PROFILE}" in
  sdir)
    BACKBONE=sdir_official
    DETERMINISTIC_PARAMS='{"patch_size":4,"hidden_size":512,"num_heads":4,"depth":8,"frequency_stride":16,"curriculum_alpha":1.0,"curriculum_beta":3.0,"pcpsd_weight":0.01,"model_resolution":128}'
    ;;
  pss_sdir_ferm)
    BACKBONE=pss_sdir_ferm
    DETERMINISTIC_PARAMS="{\"sdir_checkpoint\":\"${ROOT}/artifacts/pretrained/sdir_source_5to20.pt\",\"patch_size\":4,\"hidden_size\":512,\"num_heads\":4,\"depth\":8,\"frequency_stride\":16,\"curriculum_alpha\":1.0,\"curriculum_beta\":3.0,\"pcpsd_weight\":0.01,\"model_resolution\":128,\"ferm_hidden_dim\":320,\"ferm_depth\":3,\"ferm_num_heads\":8,\"ferm_mlp_ratio\":4,\"ferm_gate_init\":0.001,\"ferm_output_init_std\":0.00001}"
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
  --probabilistic none \
  --deterministic_params_json "${DETERMINISTIC_PARAMS}" \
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
