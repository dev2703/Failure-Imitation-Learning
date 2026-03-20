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
    alpha: float = 0.35
    hard_quantile: float = 0.7
    rac_hard_weight: float = 3.0
    freeze_base_for_rac: bool = True
    use_joint_training: bool = False
    bc_loss_weight: float = 1.0
    rac_loss_weight: float = 1.0
    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            "STATE": NormalizationMode.MIN_MAX,
            "ACTION": NormalizationMode.MIN_MAX,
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

    @property
    def observation_delta_indices(self) -> list | None:
        return None

    @property
    def action_delta_indices(self) -> list | None:
        return None

    @property
    def reward_delta_indices(self) -> list | None:
        return None
