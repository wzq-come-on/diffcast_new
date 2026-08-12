"""Config-selectable probabilistic forecast models."""

from .base import ProbabilisticModel
from .registry import (
    available_probabilistic_models,
    build_probabilistic,
    register_probabilistic,
)

register_probabilistic(
    "residual_diffusion",
    "models.probabilistic.residual_diffusion:ResidualDiffusionModel",
)
register_probabilistic(
    "universal_residual_diffusion",
    "models.probabilistic.universal_residual_diffusion:UniversalResidualDiffusionModel",
)
register_probabilistic(
    "udip",
    "models.probabilistic.udip:UDIPModel",
)
register_probabilistic(
    "trajres_diffusion",
    "models.probabilistic.trajres_diffusion:TrajectoryResidualDiffusionModel",
)
register_probabilistic(
    "rescasformer",
    "models.probabilistic.rescasformer:ResidualCasFormerModel",
)
register_probabilistic(
    "temporal_residual_dit",
    "models.probabilistic.temporal_residual_dit:TemporalResidualDiffusionModel",
)
register_probabilistic(
    "motion_residual_dit",
    "models.probabilistic.motion_residual_dit:MotionResidualDiffusionModel",
)

__all__ = [
    "ProbabilisticModel",
    "available_probabilistic_models",
    "build_probabilistic",
    "register_probabilistic",
]
