#!/usr/bin/env bash
set -euo pipefail

ROOT=/test1/wzq/Weather/diffcast_new
PYTHON=/test1/wzq/envs/PhyRD/bin/python
DATA=/test1/wzq/data/sevir_5to20/sevir_vil_25frames_raw_384_diffcast_date_with_meta.h5
CKPT=${ROOT}/artifacts/pretrained/simvp_bilinear_v10_baseline_best.ckpt
OUT=${ROOT}/artifacts/torch_compile_benchmark_simvp_30855
LOG=${OUT}/logs

mkdir -p "${LOG}"
cd "${ROOT}"

COMMON_TRAIN=(
  --backbone simvp --probabilistic none
  --dataset sevir --data_path "${DATA}"
  --img_size 128 --img_channel 1 --seq_len 25 --frames_in 5 --frames_out 20
  --batch_size 16 --num_workers 4
  --lr 0.0001 --scheduler constant --precision 32 --devices 7
  --max_epochs 200 --max_steps 80 --check_val_every_n_epoch 999 --save_top_k 0
  --monitor val_csi --monitor_mode max --log_every_n_steps 10
  --summary_interval_steps 10 --timing_warmup_steps 20 --timing_sync_cuda
  --seed 20260811 --exp_dir "${OUT}/train"
)

"${PYTHON}" train.py "${COMMON_TRAIN[@]}" \
  --exp_note eager_b16_s80 \
  2>&1 | tee "${LOG}/train_eager.log"

"${PYTHON}" train.py "${COMMON_TRAIN[@]}" \
  --torch_compile --torch_compile_backend inductor \
  --torch_compile_mode default --torch_compile_scope predict \
  --exp_note compile_predict_default_b16_s80 \
  2>&1 | tee "${LOG}/train_compile.log"

COMMON_TEST=(
  --backbone simvp --probabilistic none
  --dataset sevir --data_path "${DATA}"
  --img_size 128 --img_channel 1 --seq_len 25 --frames_in 5 --frames_out 20
  --batch_size 1 --num_workers 2 --precision 32 --devices 7
  --test --deterministic_checkpoint "${CKPT}"
  --limit_test_batches 50 --inference_timing_warmup_batches 10
  --test_save_limit 0
)

"${PYTHON}" train.py "${COMMON_TEST[@]}" \
  --test_save_dir "${OUT}/test_eager" \
  2>&1 | tee "${LOG}/test_eager.log"

"${PYTHON}" train.py "${COMMON_TEST[@]}" \
  --torch_compile --torch_compile_backend inductor \
  --torch_compile_mode default --torch_compile_scope predict \
  --test_save_dir "${OUT}/test_compile" \
  2>&1 | tee "${LOG}/test_compile.log"

"${PYTHON}" - "${OUT}" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
eager_summary = json.loads((root / "train/Singlesimvp_sevir_eager_b16_s80/run_summary.json").read_text())
compile_summary = json.loads((root / "train/Singlesimvp_sevir_compile_predict_default_b16_s80/run_summary.json").read_text())
eager_metrics = json.loads((root / "test_eager/metrics.json").read_text())
compile_metrics = json.loads((root / "test_compile/metrics.json").read_text())
payload = {
    "protocol": {
        "gpu": 7,
        "precision": "fp32",
        "train_batch_size": 16,
        "train_steps": 80,
        "train_warmup_steps": 20,
        "inference_batch_size": 1,
        "inference_batches": 50,
        "inference_warmup_batches": 10,
        "target_epochs": 200,
        "checkpoint": str(root.parent / "pretrained/simvp_bilinear_v10_baseline_best.ckpt"),
    },
    "eager": {"summary": eager_summary, "test": eager_metrics},
    "compile": {"summary": compile_summary, "test": compile_metrics},
}
(root / "comparison.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
print(json.dumps(payload, indent=2, ensure_ascii=False))
PY
