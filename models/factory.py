from __future__ import annotations

from typing import Any, Mapping, Tuple


def build_backbone(
    backbone: str,
    in_shape: Tuple[int, int, int],
    frames_in: int,
    frames_out: int,
    device=None,
    deterministic_params: Mapping[str, Any] | None = None,
):
    name = backbone.lower()
    params = dict(deterministic_params or {})
    if name == "simvp":
        from .simvp import get_model

        if params:
            raise ValueError("simvp does not accept --deterministic_params_json yet")
        return get_model(in_shape=in_shape, T_in=frames_in, T_out=frames_out)
    if name == "phydnet":
        from .phydnet import get_model

        if params:
            raise ValueError("phydnet does not accept --deterministic_params_json yet")
        return get_model(
            in_shape=in_shape,
            T_in=frames_in,
            T_out=frames_out,
            device=device,
        )

    if name in {"pool", "backbone_pool"}:
        from .deterministic import build_backbone_pool
        from .deterministic.adapter import DeterministicModelAdapter

        members = params.pop("members", None)
        selection = str(params.pop("selection", "uniform"))
        if params:
            raise ValueError(f"unknown deterministic pool parameters: {sorted(params)}")
        if not isinstance(members, list):
            raise ValueError("deterministic pool requires a JSON members list")
        pool = build_backbone_pool(
            members,
            input_frames=frames_in,
            output_frames=frames_out,
            selection=selection,
        )
        return DeterministicModelAdapter(pool)

    from .deterministic import build_backbone as build_registered_backbone
    from .deterministic.adapter import DeterministicModelAdapter

    migrated = build_registered_backbone(
        name,
        input_frames=frames_in,
        output_frames=frames_out,
        params=params,
    )
    return DeterministicModelAdapter(migrated)


def build_model(
    backbone: str,
    use_diff: bool,
    in_shape: Tuple[int, int, int],
    frames_in: int,
    frames_out: int,
    device=None,
    diff_dim: int = 64,
    diff_dim_mults=(1, 2, 4, 8),
    timesteps: int = 1000,
    sampling_timesteps: int = 250,
    loss_alpha: float = 0.5,
    deterministic_params: Mapping[str, Any] | None = None,
    probabilistic_name: str = "none",
    probabilistic_params: Mapping[str, Any] | None = None,
    freeze_deterministic: bool = True,
    joint_training: bool = False,
    deterministic_loss_weight: float = 0.5,
    probabilistic_loss_weight: float = 0.5,
    probabilistic_sampling_steps: int = 20,
):
    selected_probability = probabilistic_name.strip().lower()
    if use_diff:
        if selected_probability not in {"", "none", "diffcast"}:
            raise ValueError(
                "--use_diff selects the original DiffCast head and cannot be "
                "combined with another --probabilistic model"
            )
        selected_probability = "diffcast"

    base = build_backbone(
        backbone,
        in_shape,
        frames_in,
        frames_out,
        device=device,
        deterministic_params=deterministic_params,
    )
    if selected_probability in {"", "none"}:
        return base

    if selected_probability == "diffcast":
        from .diffcast import get_model as get_diffcast

        diff = get_diffcast(
            img_channels=in_shape[0],
            dim=diff_dim,
            dim_mults=diff_dim_mults,
            T_in=frames_in,
            T_out=frames_out,
            timesteps=timesteps,
            sampling_timesteps=sampling_timesteps,
            objective="pred_noise",
            loss_alpha=loss_alpha,
        )
        diff.load_backbone(base)
        return diff

    from .probabilistic_forecast import get_model as get_probabilistic_model

    return get_probabilistic_model(
        base,
        deterministic_name=backbone,
        T_in=frames_in,
        T_out=frames_out,
        probabilistic_name=selected_probability,
        probabilistic_params=probabilistic_params,
        freeze_deterministic=freeze_deterministic,
        joint_training=joint_training,
        deterministic_loss_weight=deterministic_loss_weight,
        probabilistic_loss_weight=probabilistic_loss_weight,
        sampling_steps=probabilistic_sampling_steps,
    )
