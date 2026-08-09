# #!/bin/bash
# set -e

# # Example: export trained DiffCast-PhyDNet predictions to unified SEVIR standard files.
# # Change CKPT to your trained checkpoint.

# CKPT=/test1/lengrui/diffcast/Exps_PL/Diffphydnet_sevir_sevir_date_diff_phydnet_pl_sampleval/checkpoints/epoch=194-step=120900-val_csi=0.28272.ckpt
# META_H5=/test1/wzq/data/sevir_5to20/sevir_vil_25frames_raw_384_diffcast_date_with_meta.h5
# SEVIR_DATA=/test1/xinqu/data/sevir/OpenScienceLab___SEVIR/raw/SEVIR/data
# OUTPUT_ROOT=/test1/xinqu/linjing_rain_forecast

# python /test1/lengrui/diffcast/export_diffcast_standard_forecasts.py \
#   --project_root /test1/lengrui/diffcast \
#   --ckpt ${CKPT} \
#   --meta_h5 ${META_H5} \
#   --sevir_data ${SEVIR_DATA} \
#   --output_root ${OUTPUT_ROOT} \
#   --model_name DiffCast-phydnet \
#   --split valid \
#   --backbone phydnet \
#   --use_diff \
#   --objective pred_noise \
#   --frames_in 5 \
#   --frames_out 20 \
#   --img_size 128 \
#   --save_size 384 \
#   --timesteps 1000 \
#   --sampling_timesteps 250 \
#   --loss_alpha 0.5 \
#   --device cuda:0 \
#   --seed 0 \
#   --overwrite


#!/bin/bash
set -e

# Export trained Single PhyDNet predictions to unified SEVIR standard files.

CKPT=/test1/lengrui/diffcast/Exps_PL/Singlephydnet_sevir_sevir_date_single_phydnet_pl_sampleval/checkpoints/epoch=057-step=53940-val_csi=0.28969.ckpt
META_H5=/test1/wzq/data/sevir_5to20/sevir_vil_25frames_raw_384_diffcast_date_with_meta.h5
SEVIR_DATA=/test1/xinqu/data/sevir/OpenScienceLab___SEVIR/raw/SEVIR/data
OUTPUT_ROOT=/test1/xinqu/linjing_rain_forecast

python /test1/lengrui/diffcast/export_diffcast_standard_forecasts.py \
  --project_root /test1/lengrui/diffcast \
  --ckpt ${CKPT} \
  --meta_h5 ${META_H5} \
  --sevir_data ${SEVIR_DATA} \
  --output_root ${OUTPUT_ROOT} \
  --model_name PhyDNet \
  --split valid \
  --backbone phydnet \
  --frames_in 5 \
  --frames_out 20 \
  --img_size 128 \
  --save_size 384 \
  --device cuda:0 \
  --seed 0 \
  --overwrite
