#!/usr/bin/env python

from __future__ import annotations

from collections import deque

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from lerobot.policies.bcrac.configuration_bcrac import BCRACConfig
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.utils.constants import ACTION, OBS_ENV_STATE, OBS_STATE


class ResidualMLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: int, dropout_p: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout_p),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Dropout(dropout_p),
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
        state_dim = int(config.input_features[OBS_STATE].shape[0])
        env_dim = int(config.input_features.get(OBS_ENV_STATE).shape[0]) if config.input_features.get(OBS_ENV_STATE) else 0
        in_dim = state_dim + env_dim
        out_dim = int(config.output_features[ACTION].shape[0])
        self.out_dim = out_dim
        self.has_env = env_dim > 0

        self.base_policy = ResidualMLP(in_dim, out_dim, config.hidden_dim, config.dropout_p)
        self.num_residual_controllers = config.num_residual_controllers
        self.rac_controllers = nn.ModuleList(
            [ResidualMLP(in_dim, out_dim, config.hidden_dim, config.dropout_p) for _ in range(self.num_residual_controllers)]
        )
        self.manager_head = nn.Sequential(
            nn.Linear(in_dim, config.hidden_dim),
            nn.ReLU(),
            nn.Linear(config.hidden_dim, self.num_residual_controllers),
        )
        self.switch_head = nn.Sequential(
            nn.Linear(in_dim, config.hidden_dim),
            nn.ReLU(),
            nn.Linear(config.hidden_dim, 1),
        )
        if config.use_stage_gating:
            self.stage_embed = nn.Embedding(config.num_stages, config.stage_embedding_dim)
            self.stage_to_residual_gate = nn.Linear(config.stage_embedding_dim, self.num_residual_controllers)
        else:
            self.stage_embed = None
            self.stage_to_residual_gate = None
        self._temporal_residual_history: deque[Tensor] = deque(maxlen=config.temporal_window)
        self._last_debug: dict[str, Tensor] = {}

    def get_optim_params(self) -> dict:
        return self.parameters()

    def reset(self):
        self._temporal_residual_history.clear()
        self._last_debug = {}
        return None

    def _smooth_residual(self, residual: Tensor) -> Tensor:
        # Temporal smoothing is only meaningful for sequential single-step inference.
        if (
            not self.config.use_temporal_ensemble
            or self.training
            or residual.ndim != 2
            or residual.shape[0] != 1
        ):
            return residual
        current = residual.detach()
        self._temporal_residual_history.append(current)
        history = list(self._temporal_residual_history)
        if len(history) <= 1:
            return residual

        # Exponential temporal ensembling over residuals to reduce control jitter.
        smoothed = history[0]
        alpha = self.config.temporal_ema_alpha
        for past in history[1:]:
            smoothed = (1.0 - alpha) * smoothed + alpha * past
        return smoothed.to(residual.device, dtype=residual.dtype)

    def _get_features_and_stage(self, batch: dict[str, Tensor]) -> tuple[Tensor, Tensor | None]:
        obs_state = batch[OBS_STATE]
        stage = None
        if self.has_env and OBS_ENV_STATE in batch:
            env_state = batch[OBS_ENV_STATE].float()
            features = torch.cat([obs_state, env_state], dim=-1)
            if env_state.shape[-1] > 0:
                stage = env_state[:, 0].long().clamp(0, self.config.num_stages - 1)
        else:
            features = obs_state
        return features, stage

    def _ensemble_residual(self, features: Tensor, stage: Tensor | None) -> tuple[Tensor, Tensor]:
        controller_residuals = torch.stack([head(features) for head in self.rac_controllers], dim=1)
        logits = self.manager_head(features)
        if self.stage_to_residual_gate is not None and stage is not None:
            stage_logits = self.stage_to_residual_gate(self.stage_embed(stage))
            logits = logits + stage_logits
        weights = torch.softmax(logits, dim=-1)
        residual = torch.sum(controller_residuals * weights.unsqueeze(-1), dim=1)
        return residual, weights

    def _estimate_uncertainty(self, features: Tensor) -> Tensor:
        if not self.config.enable_mc_dropout or self.config.mc_dropout_passes < 2:
            return torch.zeros(features.shape[0], device=features.device)
        training_state = self.base_policy.training
        self.base_policy.train(True)
        samples = []
        with torch.no_grad():
            for _ in range(self.config.mc_dropout_passes):
                samples.append(self.base_policy(features))
        preds = torch.stack(samples, dim=0)
        if not training_state:
            self.base_policy.train(False)
        return preds.var(dim=0).mean(dim=-1)

    def _predict_base_and_residual(self, batch: dict[str, Tensor]) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        features, stage = self._get_features_and_stage(batch)
        base_action = self.base_policy(features)
        residual, controller_weights = self._ensemble_residual(features, stage)
        residual = torch.clamp(residual, -self.config.residual_safety_clip, self.config.residual_safety_clip)
        residual = self._smooth_residual(residual)
        uncertainty = self._estimate_uncertainty(features)

        if self.config.use_uncertainty_gate:
            uncertainty_gate = torch.sigmoid(
                (uncertainty - self.config.uncertainty_threshold) * self.config.uncertainty_temperature
            )
        else:
            uncertainty_gate = torch.ones_like(uncertainty)

        if self.config.use_switch_point_learning:
            switch_prob = torch.sigmoid(self.switch_head(features).squeeze(-1))
        else:
            switch_prob = torch.ones_like(uncertainty)

        gate = (uncertainty_gate * switch_prob).unsqueeze(-1)
        final = torch.clamp(base_action + (self.config.alpha * gate * residual), -1.0, 1.0)
        self._last_debug = {
            "uncertainty": uncertainty.detach(),
            "uncertainty_gate": uncertainty_gate.detach(),
            "switch_prob": switch_prob.detach(),
            "controller_weights": controller_weights.detach(),
            "residual_norm": residual.norm(dim=-1).detach(),
            "residual_on": (gate.squeeze(-1) > 0.5).float().detach(),
            "base_action": base_action.detach(),
            "residual_action": residual.detach(),
            "final_action": final.detach(),
            "gate": gate.squeeze(-1).detach(),
        }
        return base_action, residual, final, uncertainty, controller_weights

    def forward(
        self,
        batch: dict[str, Tensor],
        reduction: str = "mean",
    ) -> tuple[Tensor, dict]:
        target = batch[ACTION]
        base_action, _, final, uncertainty, controller_weights = self._predict_base_and_residual(batch)
        per_sample_base = ((base_action - target) ** 2).mean(dim=1)
        switch_loss = torch.tensor(0.0, device=target.device)
        if self.config.use_switch_point_learning:
            features, _ = self._get_features_and_stage(batch)
            switch_logits = self.switch_head(features).squeeze(-1)
            switch_target = (per_sample_base.detach() >= self.config.switch_error_threshold).float()
            switch_loss = F.binary_cross_entropy_with_logits(switch_logits, switch_target)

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
            per_sample = self.config.rac_loss_weight * per_sample_rac + self.config.switch_loss_weight * switch_loss
        else:
            per_sample_rac = ((final - target) ** 2).mean(dim=1)
            per_sample = (
                self.config.bc_loss_weight * per_sample_base
                + self.config.rac_loss_weight * per_sample_rac
                + self.config.switch_loss_weight * switch_loss
            )

        if reduction == "none":
            loss = per_sample
        elif reduction == "mean":
            loss = per_sample.mean()
        else:
            raise ValueError(f"Unsupported reduction: {reduction}")

        logs = {
            "bc_mse": per_sample_base.mean().item(),
            "rac_mse": per_sample_rac.mean().item(),
            "uncertainty": uncertainty.mean().item(),
            "switch_loss": switch_loss.item() if isinstance(switch_loss, Tensor) else float(switch_loss),
            "controller_entropy": (-controller_weights * torch.log(controller_weights + 1e-8)).sum(dim=1).mean().item(),
        }
        return loss, logs

    @torch.no_grad()
    def predict_action_chunk(self, batch: dict[str, Tensor], **kwargs) -> Tensor:
        del kwargs
        _, _, final, _, _ = self._predict_base_and_residual(batch)
        return final

    @torch.no_grad()
    def select_action(self, batch: dict[str, Tensor], return_debug: bool = False, **kwargs) -> Tensor | tuple[Tensor, dict]:
        del kwargs
        action = self.predict_action_chunk(batch)
        if not return_debug:
            return action
        out: dict[str, Tensor] = {k: v.clone() for k, v in self._last_debug.items()}
        return action, out
