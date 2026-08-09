"""Convert selected PhyRD checkpoints into native DiffCast weights checkpoints."""
from __future__ import annotations

import argparse
import gc
import inspect
import json
from pathlib import Path
from typing import Any, Mapping

import pytorch_lightning as pl
import torch

from models.factory import build_model
from models.probabilistic.rescasformer import ResidualCasFormerModel
from models.probabilistic.residual_diffusion import ResidualDiffusionModel
from models.probabilistic.temporal_residual_dit import (
    TemporalResidualDiffusionModel,
)
from models.probabilistic.trajres_diffusion import (
    TrajectoryResidualDiffusionModel,
)
from models.probabilistic.udip import UDIPModel
from models.probabilistic.universal_residual_diffusion import (
    UniversalResidualDiffusionModel,
)


PROBABILISTIC_CLASSES = {
    "residual_diffusion": ResidualDiffusionModel,
    "universal_residual_diffusion": UniversalResidualDiffusionModel,
    "trajres_diffusion": TrajectoryResidualDiffusionModel,
    "rescasformer": ResidualCasFormerModel,
    "temporal_residual_dit": TemporalResidualDiffusionModel,
    "udip": UDIPModel,
}


class UnsupportedLegacyProtocol(RuntimeError):
    pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def rewrite_path(value: Any, raw_root: Path) -> Any:
    if isinstance(value, str) and value.startswith("/test1/wzq/PhyRD/artifacts/"):
        relative = value.removeprefix("/test1/wzq/PhyRD/artifacts/")
        return str(raw_root / relative)
    if isinstance(value, str) and value.startswith("artifacts/"):
        return str(raw_root / value.removeprefix("artifacts/"))
    if isinstance(value, dict):
        return {key: rewrite_path(item, raw_root) for key, item in value.items()}
    if isinstance(value, list):
        return [rewrite_path(item, raw_root) for item in value]
    return value


def infer_probability(path: Path, payload: Mapping[str, Any]) -> str:
    protocol = payload.get("protocol", {})
    diffusion = protocol.get("diffusion", {}) if isinstance(protocol, Mapping) else {}
    explicit = diffusion.get("name") or diffusion.get("model")
    if explicit:
        return str(explicit)
    lowered = str(path).lower()
    for name in (
        "universal_residual_diffusion",
        "trajres_diffusion",
        "rescasformer",
        "temporal_residual_dit",
        "udip",
    ):
        if name in lowered:
            return name
    return "residual_diffusion" if "diffusion" in payload else "none"


def infer_diffusion_steps(state: Mapping[str, Any], default: int) -> int:
    for suffix in ("betas", "sqrt_alphas_cumprod"):
        value = state.get(suffix)
        if torch.is_tensor(value) and value.ndim == 1:
            return int(value.shape[0])
    return default


def probability_params(
    name: str,
    payload: Mapping[str, Any],
) -> dict[str, Any]:
    protocol = payload.get("protocol", {})
    specification = dict(protocol.get("diffusion", {}))
    specification.pop("name", None)
    specification.pop("model", None)
    specification.pop("num_segments", None)
    specification.pop("residual_stats_path", None)
    state = payload.get("diffusion", {})
    if not isinstance(state, Mapping):
        state = {}

    defaults: dict[str, Any] = {}
    if name in {"residual_diffusion", "universal_residual_diffusion"}:
        defaults["base_channels"] = 64
        defaults["diffusion_steps"] = infer_diffusion_steps(state, 100)
    elif name == "trajres_diffusion":
        defaults.update(
            base_channels=64,
            attention_heads=4,
            diffusion_steps=infer_diffusion_steps(state, 100),
        )
    elif name == "udip":
        defaults.update(
            base_channels=32,
            diffusion_steps=infer_diffusion_steps(state, 100),
        )

    parameters = {**defaults, **specification}
    signature = inspect.signature(PROBABILISTIC_CLASSES[name].__init__)
    accepts_arbitrary_keywords = any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in signature.parameters.values()
    )
    if accepts_arbitrary_keywords:
        return parameters
    accepted = {
        parameter_name
        for parameter_name, parameter in signature.parameters.items()
        if parameter_name
        not in {"self", "input_frames", "output_frames"}
        and parameter.kind
        in {
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        }
    }
    return {key: value for key, value in parameters.items() if key in accepted}


def select_candidate(
    target: Mapping[str, torch.Tensor],
    source_key: str,
    source_tensor: torch.Tensor,
    marker: str,
) -> str:
    candidates = [
        key
        for key, target_tensor in target.items()
        if marker in key
        and (key == source_key or key.endswith(f".{source_key}"))
        and tuple(target_tensor.shape) == tuple(source_tensor.shape)
    ]
    if len(candidates) != 1:
        raise RuntimeError(
            f"cannot uniquely map {marker} key {source_key!r}: {candidates[:8]}"
        )
    return candidates[0]


def overlay_state(
    target: dict[str, torch.Tensor],
    source: Mapping[str, Any],
    marker: str,
) -> int:
    mapped = 0
    for source_key, source_tensor in source.items():
        if not torch.is_tensor(source_tensor):
            continue
        target_key = select_candidate(target, str(source_key), source_tensor, marker)
        target[target_key] = source_tensor
        mapped += 1
    return mapped


def convert_one(
    source_path: Path,
    destination_path: Path,
    *,
    raw_root: Path,
) -> dict[str, Any]:
    payload = torch.load(source_path, map_location="cpu", weights_only=False)
    if not isinstance(payload, Mapping):
        raise TypeError("checkpoint root is not a mapping")
    protocol = payload.get("protocol")
    if not isinstance(protocol, Mapping):
        raise KeyError("checkpoint has no protocol mapping")

    deterministic_spec = protocol.get("deterministic")
    if not isinstance(deterministic_spec, Mapping):
        legacy_name = protocol.get("deterministic_backbone")
        legacy_params = protocol.get("deterministic_config", {})
        if legacy_name == "sdir_official" and isinstance(legacy_params, Mapping):
            deterministic_spec = {
                "name": "sdir_official",
                "params": dict(legacy_params),
            }
    if not isinstance(deterministic_spec, Mapping):
        raise UnsupportedLegacyProtocol(
            "checkpoint protocol does not identify a migrated deterministic model"
        )
    backbone = str(deterministic_spec.get("name", "")).lower()
    if backbone == "sdir":
        raise UnsupportedLegacyProtocol(
            "retired native 'sdir' checkpoint is not the migrated sdir_official model"
        )
    if backbone == "backbone_pool":
        backbone = "pool"
    deterministic_params = rewrite_path(
        dict(deterministic_spec.get("params", {})), raw_root
    )
    if (
        backbone == "pss_sdir_ferm"
        and "joint_stage5a_joint_finetuning" in str(source_path)
    ):
        deterministic_params["joint_finetuning"] = {
            "sfg_last_blocks": 2,
            "train_fr_refiner": True,
            "train_output_layer": True,
        }
    probability = infer_probability(source_path, payload)
    probabilistic_params = (
        probability_params(probability, payload) if probability != "none" else {}
    )
    input_frames = int(protocol.get("input_frames", 5))
    output_frames = int(protocol.get("output_frames", 20))
    resolution = int(protocol.get("model_resolution", 128))
    stage = str(payload.get("stage", "deterministic"))

    model = build_model(
        backbone=backbone,
        use_diff=False,
        in_shape=(1, resolution, resolution),
        frames_in=input_frames,
        frames_out=output_frames,
        device=torch.device("cpu"),
        deterministic_params=deterministic_params,
        probabilistic_name=probability,
        probabilistic_params=probabilistic_params,
        freeze_deterministic=stage != "joint_residual",
        joint_training=stage == "joint_residual",
    )
    target_state = dict(model.state_dict())
    deterministic = payload.get("deterministic")
    deterministic_count = 0
    if isinstance(deterministic, Mapping):
        deterministic_marker = (
            "composer.deterministic" if probability != "none" else "model."
        )
        deterministic_count = overlay_state(
            target_state, deterministic, deterministic_marker
        )
    diffusion = payload.get("diffusion")
    diffusion_count = 0
    if probability != "none":
        if not isinstance(diffusion, Mapping):
            raise KeyError("probabilistic checkpoint has no diffusion state")
        diffusion_count = overlay_state(
            target_state, diffusion, "composer.probabilistic"
        )

    model.load_state_dict(target_state, strict=True)
    full_state = {f"model.{key}": value for key, value in model.state_dict().items()}
    model_spec = {
        "backbone": backbone,
        "deterministic_params": deterministic_params,
        "probabilistic": probability,
        "probabilistic_params": probabilistic_params,
        "frames_in": input_frames,
        "frames_out": output_frames,
        "img_size": resolution,
        "joint_training": stage == "joint_residual",
    }
    converted = {
        "format": "diffcast_lengrui_weights_v1",
        "pytorch-lightning_version": pl.__version__,
        "state_dict": full_state,
        "model_spec": model_spec,
        "legacy_source": str(source_path),
        "legacy_stage": stage,
        "legacy_epoch": payload.get("epoch"),
        "legacy_step": payload.get("step"),
        "legacy_val_loss": payload.get("val_loss"),
        "legacy_optimizer_archived": isinstance(payload.get("optimizer"), Mapping),
        "legacy_ema_archived": isinstance(payload.get("ema"), Mapping),
        "mapped_deterministic_tensors": deterministic_count,
        "mapped_probabilistic_tensors": diffusion_count,
    }
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(converted, destination_path)
    sidecar = destination_path.with_suffix(".json")
    sidecar.write_text(
        json.dumps(
            {
                "format": converted["format"],
                "model_spec": model_spec,
                "legacy_source": converted["legacy_source"],
                "legacy_stage": stage,
                "legacy_epoch": converted["legacy_epoch"],
                "legacy_step": converted["legacy_step"],
                "optimizer_policy": "archived_only_fresh_optimizer",
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    reloaded = torch.load(destination_path, map_location="cpu", weights_only=False)
    if set(reloaded["state_dict"]) != set(full_state):
        raise RuntimeError("saved state_dict keys changed after reload")
    return {
        "source": str(source_path),
        "destination": str(destination_path),
        "status": "converted",
        "model_spec": model_spec,
        "legacy_epoch": payload.get("epoch"),
        "legacy_step": payload.get("step"),
        "optimizer_policy": "archived_only_fresh_optimizer",
        "mapped_deterministic_tensors": deterministic_count,
        "mapped_probabilistic_tensors": diffusion_count,
    }


def main() -> None:
    args = parse_args()
    raw_root = args.raw_root.resolve()
    output_root = args.output_root.resolve()
    entries: list[dict[str, Any]] = []
    sources = sorted((raw_root / "experiments").rglob("*.pt"))
    for index, source_path in enumerate(sources, start=1):
        relative = source_path.relative_to(raw_root)
        destination = output_root / relative.with_suffix(".weights.ckpt")
        if destination.exists() and not args.overwrite:
            print(f"SKIP {index}/{len(sources)} {destination}", flush=True)
            sidecar = destination.with_suffix(".json")
            if sidecar.is_file():
                metadata = json.loads(sidecar.read_text(encoding="utf-8"))
            else:
                existing = torch.load(
                    destination, map_location="cpu", weights_only=False
                )
                metadata = {
                    "format": existing.get("format"),
                    "model_spec": existing.get("model_spec"),
                    "legacy_source": existing.get("legacy_source"),
                    "legacy_stage": existing.get("legacy_stage"),
                    "legacy_epoch": existing.get("legacy_epoch"),
                    "legacy_step": existing.get("legacy_step"),
                    "optimizer_policy": "archived_only_fresh_optimizer",
                }
            model_spec = metadata.get("model_spec")
            if (
                isinstance(model_spec, dict)
                and model_spec.get("backbone") == "pss_sdir_ferm"
                and "joint_stage5a_joint_finetuning" in str(source_path)
            ):
                model_spec.setdefault("deterministic_params", {})[
                    "joint_finetuning"
                ] = {
                    "sfg_last_blocks": 2,
                    "train_fr_refiner": True,
                    "train_output_layer": True,
                }
            sidecar.write_text(
                json.dumps(metadata, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            entries.append(
                {
                    "source": str(source_path),
                    "destination": str(destination),
                    "status": "already_exists",
                    **metadata,
                }
            )
            continue
        print(f"CONVERT {index}/{len(sources)} {source_path}", flush=True)
        try:
            entry = convert_one(source_path, destination, raw_root=raw_root)
        except UnsupportedLegacyProtocol as error:
            entry = {
                "source": str(source_path),
                "destination": None,
                "status": "archived_only_unsupported_legacy_protocol",
                "error": str(error),
            }
            print(f"ARCHIVED_ONLY {entry['error']}", flush=True)
        except Exception as error:
            entry = {
                "source": str(source_path),
                "destination": str(destination),
                "status": "failed",
                "error": f"{type(error).__name__}: {error}",
            }
            print(f"FAILED {entry['error']}", flush=True)
        else:
            print(f"DONE {destination}", flush=True)
        entries.append(entry)
        gc.collect()

    baseline = (
        raw_root
        / "baselines/diffcast_original_phydnet_200k/"
        "Diffphydnet_sevir_sevir_200k_4gpu_b12/checkpoints/"
        "epoch=169-step=108460-val_csi=0.26022.ckpt"
    )
    entries.append(
        {
            "source": str(baseline),
            "destination": str(baseline),
            "status": "native_lightning_full_resume",
            "optimizer_policy": "full_resume",
        }
    )
    output_root.mkdir(parents=True, exist_ok=True)
    manifest = output_root / "manifest.json"
    manifest.write_text(
        json.dumps(entries, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    failed = [entry for entry in entries if entry["status"] == "failed"]
    archived_only = [
        entry
        for entry in entries
        if entry["status"] == "archived_only_unsupported_legacy_protocol"
    ]
    print(
        f"SUMMARY total={len(entries)} failed={len(failed)} "
        f"archived_only={len(archived_only)}",
        flush=True,
    )
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
