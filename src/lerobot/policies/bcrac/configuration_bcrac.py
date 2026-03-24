#!/usr/bin/env python

from dataclasses import dataclass, field

from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import NormalizationMode
from lerobot.optim.optimizers import AdamConfig
from lerobot.optim.schedulers import LRSchedulerConfig
from lerobot.utils.constants import ACTION, OBS_STATE


@PreTrainedConfig.register_subclass("bcrac")
@dataclass
class BCRACConfig(PreTrainedConfig):
    """Behavior Cloning + Residual Action Correction configuration."""

    hidden_dim: int = 256
    dropout_p: float = 0.1
    alpha: float = 0.35
    hard_quantile: float = 0.7
    rac_hard_weight: float = 3.0
    freeze_base_for_rac: bool = True
    use_joint_training: bool = False
    bc_loss_weight: float = 1.0
    rac_loss_weight: float = 1.0
    # Stage-aware gating and hierarchical RAC
    use_stage_gating: bool = True
    stage_embedding_dim: int = 8
    num_stages: int = 2
    use_hierarchical_residual: bool = True
    num_residual_controllers: int = 3
    # Uncertainty-triggered residual control
    use_uncertainty_gate: bool = True
    uncertainty_temperature: float = 10.0
    uncertainty_threshold: float = 0.03
    enable_mc_dropout: bool = True
    mc_dropout_passes: int = 5
    residual_safety_clip: float = 0.5
    # Temporal residual smoothing
    use_temporal_ensemble: bool = False
    temporal_window: int = 5
    temporal_ema_alpha: float = 0.5
    # Switch-point learning
    use_switch_point_learning: bool = True
    switch_loss_weight: float = 0.2
    switch_error_threshold: float = 0.05
    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            "STATE": NormalizationMode.MIN_MAX,
            "ACTION": NormalizationMode.MIN_MAX,
            "ENV": NormalizationMode.MIN_MAX,
        }
    )

    def get_optimizer_preset(self) -> AdamConfig:
        return AdamConfig(lr=1e-3, weight_decay=0.0)

    def get_scheduler_preset(self) -> LRSchedulerConfig | None:
        return None

    def validate_features(self) -> None:
        if not self.input_features or OBS_STATE not in self.input_features:
            raise ValueError("BCRAC requires 'observation.state' in input_features.")
        if not self.output_features or ACTION not in self.output_features:
            raise ValueError("BCRAC requires 'action' in output_features.")
        if self.use_stage_gating and self.num_stages < 1:
            raise ValueError("num_stages must be >= 1 when stage gating is enabled.")
        if self.num_residual_controllers < 1:
            raise ValueError("num_residual_controllers must be >= 1.")
        if self.use_uncertainty_gate and self.mc_dropout_passes < 2:
            raise ValueError("mc_dropout_passes must be >= 2 for uncertainty gating.")
        if self.residual_safety_clip <= 0.0:
            raise ValueError("residual_safety_clip must be > 0.")
        if self.use_temporal_ensemble and self.temporal_window < 2:
            raise ValueError("temporal_window must be >= 2 when temporal ensembling is enabled.")
        if not 0.0 < self.temporal_ema_alpha <= 1.0:
            raise ValueError("temporal_ema_alpha must be in (0, 1].")

    @property
    def observation_delta_indices(self) -> list | None:
        return None

    @property
    def action_delta_indices(self) -> list | None:
        return None

    @property
    def reward_delta_indices(self) -> list | None:
        return None
