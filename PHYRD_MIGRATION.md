# Migrated deterministic and probabilistic models

The old PhyRD model implementations were copied into this repository's native
model layout. They no longer import or execute the old `/test1/wzq/PhyRD`
checkout.

- `models/deterministic/`: registered deterministic implementations, including
  official SDIR and PSS-SDIR-FERM.
- `models/probabilistic/`: residual diffusion, universal residual diffusion,
  UDIP, trajectory residual diffusion, ResCasFormer, and temporal residual DiT.
- `models/factory.py`: combines any supported deterministic backbone with either
  the original DiffCast head or a migrated probabilistic head.
- `train.py` and `lightning_modules/lit_model.py`: unchanged training/testing
  flow, extended with generic deterministic/probabilistic selection parameters.

Example using the local PhyDNet with temporal residual DiT:

```bash
python train.py \
  --backbone phydnet \
  --probabilistic temporal_residual_dit \
  --data_path /test1/wzq/data/sevir_5to20/sevir_vil_25frames_raw_384_diffcast_date_with_meta.h5 \
  --dataset sevir --seq_len 25 --frames_in 5 --frames_out 20 \
  --img_size 128 \
  --deterministic_checkpoint /test1/wzq/Weather/PhyDNet/save/sevir_diffcast_setting/phydnet_sevir_5in20out_best.pth \
  --probabilistic_params_json '{"image_size":128,"patch_size":4,"hidden_size":256,"depth":8,"num_heads":8,"diffusion_steps":1000,"prediction_type":"v"}'
```

Use `--train_deterministic --joint_training` for joint fine-tuning. Without
those flags, the deterministic model is frozen and only the probabilistic head
is trained. Training and testing checkpoints use the original Lightning `.ckpt`
flow through `--resume`; `--test` continues to use the existing evaluator and
visualization implementation.

## Runtime and launchers

The repository currently uses two isolated Python runtimes. The migrated
PhyDNet/SDIR launchers and native migration smoke tests default to:

```text
/test1/wzq/envs/df
```

The date-based SimVP launchers, including the current SimVP + temporal
residual DiT training run, default to:

```text
/test1/wzq/envs/simvp
```

Always check the launcher's `PYTHON_BIN` setting before starting a run. The
runtime is not selected by the model name alone; it is selected by the
launcher or by an explicit `PYTHON_BIN` override.

Native SEVIR launchers live in `scripts/sevir/`:

- `sevir_sdir_deterministic.sh`
- `sevir_pss_sdir_ferm_stage_a.sh`
- `sevir_deterministic_test.sh PROFILE CHECKPOINT [DEVICES]`
- `sevir_phydnet_universal_residual_diffusion.sh`
- `sevir_phydnet_trajres_joint.sh`
- `sevir_phydnet_rescasformer.sh`
- `sevir_phydnet_temporal_residual_dit.sh`
- `sevir_sdir_residual_diffusion.sh`
- `sevir_sdir_udip.sh`
- `sevir_migrated_test.sh PROFILE CHECKPOINT [DEVICES]`

Training launchers default to devices `0,1,2,3,4,5,6`. Override the runtime or
devices without editing a script, for example:

```bash
DEVICES=0,1 PYTHON_BIN=/test1/wzq/envs/df/bin/python \
  scripts/sevir/sevir_phydnet_rescasformer.sh
```

For the date-based SimVP + temporal residual DiT launcher:

```bash
DEVICES=0,1 PYTHON_BIN=/test1/wzq/envs/simvp/bin/python \
  scripts/sevir/sevir_date_simvp_temporal_residual_dit.sh
```

The YAML files under `phyrd_configs/active/` are retained only as migration
references. New runs should use `train.py` or the launchers above so checkpoint,
validation, test metrics, and visualization remain under the native Lightning
flow.

## Verification

`tests/native_migration/` contains the migrated algorithm and composition tests.
The dependency-free runner is:

```bash
PYTHONPATH=. /test1/wzq/envs/df/bin/python \
  tests/native_migration/run_native_smoke.py
```

`cuda_factory_smoke.py` exercises training, backward propagation, and sampling
for all six probabilistic heads through `models.factory`. The external PhyDNet
and copied SDIR checkpoints have separate real-resolution CUDA smoke scripts in
the same directory. `pss_sdir_cuda_smoke.py` covers the migrated deterministic
PSS-SDIR-FERM path.

`lightning_one_step_smoke.sh` and `lightning_test_smoke.sh` are small end-to-end
checks of the native Lightning train/checkpoint/test/evaluator path. Their
outputs are written under `artifacts/smoke/`.

## Migrated checkpoints

Formal legacy checkpoints are stored under:

```text
artifacts/legacy_checkpoints/raw/
```

The corresponding new-framework weight checkpoints and model-spec sidecars are
under:

```text
artifacts/legacy_checkpoints/native/
```

`manifest.json` records the source, destination, model specification, legacy
epoch/step, and conversion status. The migration currently contains 29 exact
raw copies: 28 selected best/final PhyRD files and one original Lightning
DiffCast baseline. Twenty-four current-protocol checkpoints have matching
`*.weights.ckpt` and `*.weights.json` files. Four retired-protocol checkpoints
are explicitly marked archive-only; the original DiffCast baseline remains a
full-resume Lightning checkpoint.

Use `--weights` for testing or continuing with a fresh optimizer. The sidecar
automatically restores backbone, probability head, frame counts, resolution,
and model parameters:

```bash
/test1/wzq/envs/df/bin/python train.py \
  --weights /path/to/checkpoint_best.weights.ckpt \
  --dataset sevir \
  --data_path /test1/wzq/data/sevir_5to20/sevir_vil_25frames_raw_384_diffcast_date_with_meta.h5 \
  --batch_size 4 --lr 1e-4 --devices 0,1,2,3,4,5,6
```

For testing only:

```bash
scripts/sevir/sevir_weights_test.sh /path/to/model.weights.ckpt 0
```

Use `--resume` only with a native Lightning training checkpoint when optimizer,
scheduler, loop, epoch, and global-step restoration is required. Raw legacy
optimizer and EMA states remain preserved beside the converted weights; they
are not silently attached to a differently ordered new optimizer.
