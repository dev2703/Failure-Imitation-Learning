#!/usr/bin/env python

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor

from lerobot.policies.bcrac.configuration_bcrac import BCRACConfig
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.utils.constants import ACTION, OBS_STATE


class ResidualMLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_dim),
            nn.Tanh(),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class BCRACPolicy(PreTrainedPolicy):
    config_class = BCRACConfig
    name = "bcrac"

    def __init__(self, config: BCRACConfig, **kwargs):
        del kwargs
        super().__init__(config)
        config.validate_features()
        in_dim = int(config.input_features[OBS_STATE].shape[0])
        out_dim = int(config.output_features[ACTION].shape[0])
        self.base_policy = ResidualMLP(in_dim, out_dim, config.hidden_dim)
        self.rac_policy = ResidualMLP(in_dim, out_dim, config.hidden_dim)

    def get_optim_params(self) -> dict:
        return self.parameters()

    def reset(self):
        return None

    def _predict_base_and_residual(self, batch: dict[str, Tensor]) -> tuple[Tensor, Tensor, Tensor]:
        obs_state = batch[OBS_STATE]
        base_action = self.base_policy(obs_state)
        residual = self.rac_policy(obs_state)
        final = torch.clamp(base_action + self.config.alpha * residual, -1.0, 1.0)
        return base_action, residual, final

    def forward(
        self,
        batch: dict[str, Tensor],
        reduction: str = "mean",
    ) -> tuple[Tensor, dict]:
        target = batch[ACTION]
        base_action, _, final = self._predict_base_and_residual(batch)
        per_sample_base = ((base_action - target) ** 2).mean(dim=1)

        if self.config.freeze_base_for_rac and not self.config.use_joint_training:
            with torch.no_grad():
                base_detached = base_action.detach()
                base_err = ((base_detached - target) ** 2).mean(dim=1)
            threshold = torch.quantile(base_err.detach(), self.config.hard_quantile)
            hard_weight = torch.where(
                base_err >= threshold,
                torch.full_like(base_err, self.config.rac_hard_weight),
                torch.ones_like(base_err),
            )
            per_sample_rac = ((final - target) ** 2).mean(dim=1) * hard_weight
            per_sample = self.config.rac_loss_weight * per_sample_rac
        else:
            per_sample_rac = ((final - target) ** 2).mean(dim=1)
            per_sample = self.config.bc_loss_weight * per_sample_base + self.config.rac_loss_weight * per_sample_rac

        if reduction == "none":
            loss = per_sample
        elif reduction == "mean":
            loss = per_sample.mean()
        else:
            raise ValueError(f"Unsupported reduction: {reduction}")

        logs = {
            "bc_mse": per_sample_base.mean().item(),
            "rac_mse": per_sample_rac.mean().item(),
        }
        return loss, logs

    @torch.no_grad()
    def predict_action_chunk(self, batch: dict[str, Tensor], **kwargs) -> Tensor:
        del kwargs
        _, _, final = self._predict_base_and_residual(batch)
        return final

    @torch.no_grad()
    def select_action(self, batch: dict[str, Tensor], **kwargs) -> Tensor:
        del kwargs
        return self.predict_action_chunk(batch)
