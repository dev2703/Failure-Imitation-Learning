#!/usr/bin/env python

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class BehaviorEpisodeLogger:
    obs: list[np.ndarray] = field(default_factory=list)
    act: list[np.ndarray] = field(default_factory=list)  # backward-compatible alias for final_action
    base_action: list[np.ndarray] = field(default_factory=list)
    residual_action: list[np.ndarray] = field(default_factory=list)
    final_action: list[np.ndarray] = field(default_factory=list)
    reward: list[float] = field(default_factory=list)
    done: list[bool] = field(default_factory=list)
    stage_id: list[int] = field(default_factory=list)
    uncertainty: list[float] = field(default_factory=list)
    gate_uncertainty: list[float] = field(default_factory=list)
    gate_switch: list[float] = field(default_factory=list)
    residual_on: list[bool] = field(default_factory=list)
    success: list[bool] = field(default_factory=list)
    failure_reason: list[str] = field(default_factory=list)
    episode_id: list[int] = field(default_factory=list)
    task_name: list[str] = field(default_factory=list)
    step_idx: list[int] = field(default_factory=list)
    action_clipped: list[bool] = field(default_factory=list)
    clip_count: list[int] = field(default_factory=list)
    cluster_id: list[int] = field(default_factory=list)

    def log_step(
        self,
        *,
        obs: np.ndarray,
        act: np.ndarray,
        base_action: np.ndarray | None = None,
        residual_action: np.ndarray | None = None,
        final_action: np.ndarray | None = None,
        reward: float,
        done: bool,
        stage_id: int,
        uncertainty: float,
        gate_uncertainty: float,
        gate_switch: float,
        residual_on: bool,
        success: bool,
        failure_reason: str,
        episode_id: int,
        task_name: str,
        step_idx: int,
        action_clipped: bool = False,
        clip_count: int = 0,
        cluster_id: int = -1,
    ) -> None:
        obs_arr = np.asarray(obs, dtype=np.float32)
        act_arr = np.asarray(act, dtype=np.float32)
        base_arr = np.asarray(base_action, dtype=np.float32) if base_action is not None else act_arr.copy()
        residual_arr = (
            np.asarray(residual_action, dtype=np.float32) if residual_action is not None else np.zeros_like(act_arr)
        )
        final_arr = np.asarray(final_action, dtype=np.float32) if final_action is not None else act_arr.copy()
        self.obs.append(obs_arr)
        self.act.append(final_arr)
        self.base_action.append(base_arr)
        self.residual_action.append(residual_arr)
        self.final_action.append(final_arr)
        self.reward.append(float(reward))
        self.done.append(bool(done))
        self.stage_id.append(int(stage_id))
        self.uncertainty.append(float(uncertainty))
        self.gate_uncertainty.append(float(gate_uncertainty))
        self.gate_switch.append(float(gate_switch))
        self.residual_on.append(bool(residual_on))
        self.success.append(bool(success))
        self.failure_reason.append(str(failure_reason))
        self.episode_id.append(int(episode_id))
        self.task_name.append(str(task_name))
        self.step_idx.append(int(step_idx))
        self.action_clipped.append(bool(action_clipped))
        self.clip_count.append(int(clip_count))
        self.cluster_id.append(int(cluster_id))

    def save_npz(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        obs_arr = np.asarray(self.obs, dtype=np.float32) if self.obs else np.empty((0, 0), dtype=np.float32)
        act_arr = np.asarray(self.act, dtype=np.float32) if self.act else np.empty((0, 0), dtype=np.float32)
        base_arr = (
            np.asarray(self.base_action, dtype=np.float32) if self.base_action else np.empty((0, 0), dtype=np.float32)
        )
        residual_arr = (
            np.asarray(self.residual_action, dtype=np.float32)
            if self.residual_action
            else np.empty((0, 0), dtype=np.float32)
        )
        final_arr = (
            np.asarray(self.final_action, dtype=np.float32) if self.final_action else np.empty((0, 0), dtype=np.float32)
        )
        np.savez_compressed(
            path,
            obs=obs_arr,
            act=act_arr,
            base_action=base_arr,
            residual_action=residual_arr,
            final_action=final_arr,
            reward=np.asarray(self.reward, dtype=np.float32),
            done=np.asarray(self.done, dtype=np.bool_),
            stage_id=np.asarray(self.stage_id, dtype=np.int32),
            uncertainty=np.asarray(self.uncertainty, dtype=np.float32),
            gate_uncertainty=np.asarray(self.gate_uncertainty, dtype=np.float32),
            gate_switch=np.asarray(self.gate_switch, dtype=np.float32),
            residual_on=np.asarray(self.residual_on, dtype=np.bool_),
            success=np.asarray(self.success, dtype=np.bool_),
            failure_reason=np.asarray(self.failure_reason, dtype=object),
            episode_id=np.asarray(self.episode_id, dtype=np.int32),
            task_name=np.asarray(self.task_name, dtype=object),
            step_idx=np.asarray(self.step_idx, dtype=np.int32),
            action_clipped=np.asarray(self.action_clipped, dtype=np.bool_),
            clip_count=np.asarray(self.clip_count, dtype=np.int32),
            cluster_id=np.asarray(self.cluster_id, dtype=np.int32),
        )

    def apply_cluster_assignments(self, sample_indices: np.ndarray, labels: np.ndarray) -> None:
        if len(self.cluster_id) < len(self.step_idx):
            self.cluster_id = [-1 for _ in self.step_idx]
        for idx, lab in zip(sample_indices.astype(np.int64), labels.astype(np.int32), strict=False):
            if 0 <= int(idx) < len(self.cluster_id):
                self.cluster_id[int(idx)] = int(lab)

    def save_parquet(self, path: Path) -> None:
        import pandas as pd

        path.parent.mkdir(parents=True, exist_ok=True)
        df = pd.DataFrame(
            {
                "reward": self.reward,
                "done": self.done,
                "stage_id": self.stage_id,
                "uncertainty": self.uncertainty,
                "gate_uncertainty": self.gate_uncertainty,
                "gate_switch": self.gate_switch,
                "residual_on": self.residual_on,
                "success": self.success,
                "failure_reason": self.failure_reason,
                "episode_id": self.episode_id,
                "task_name": self.task_name,
                "step_idx": self.step_idx,
                "action_clipped": self.action_clipped,
                "clip_count": self.clip_count,
                "cluster_id": self.cluster_id,
            }
        )
        # Keep high-dimensional arrays in sidecar NPZ to avoid parquet object-array issues.
        df.to_parquet(path, index=False)
        sidecar = path.with_suffix(".arrays.npz")
        np.savez_compressed(
            sidecar,
            obs=np.asarray(self.obs, dtype=np.float32) if self.obs else np.empty((0, 0), dtype=np.float32),
            act=np.asarray(self.act, dtype=np.float32) if self.act else np.empty((0, 0), dtype=np.float32),
            base_action=np.asarray(self.base_action, dtype=np.float32)
            if self.base_action
            else np.empty((0, 0), dtype=np.float32),
            residual_action=np.asarray(self.residual_action, dtype=np.float32)
            if self.residual_action
            else np.empty((0, 0), dtype=np.float32),
            final_action=np.asarray(self.final_action, dtype=np.float32)
            if self.final_action
            else np.empty((0, 0), dtype=np.float32),
        )
