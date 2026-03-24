#!/usr/bin/env python

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def _majority_str(values: np.ndarray, default: str = "unknown") -> str:
    if values.size == 0:
        return default
    uniq, counts = np.unique(values.astype(str), return_counts=True)
    return str(uniq[counts.argmax()])


def _label_from_state(task_name: str, states: np.ndarray, uncertainty: np.ndarray, reward: np.ndarray) -> str:
    if states.size == 0:
        return f"[{task_name}] unknown"
    # State-only fallback heuristics.
    x = states[:, 0] if states.shape[1] > 0 else np.zeros((len(states),), dtype=np.float32)
    y = states[:, 1] if states.shape[1] > 1 else np.zeros((len(states),), dtype=np.float32)
    if "push" in task_name:
        if float(x.mean()) < -0.02 and float(np.abs(y).mean()) < 0.2:
            motion = "undershoot-left"
        elif float(x.mean()) > 0.02 and float(np.abs(y).mean()) < 0.2:
            motion = "overshoot-right"
        else:
            motion = "off-axis"
    elif "drawer" in task_name:
        low_reward = float(np.mean(reward < np.quantile(reward, 0.35)))
        motion = "partial-open-then-stall" if low_reward > 0.5 else "drawer-unstable"
    else:
        motion = "state-drift"
    u = "high-uncertainty" if float(uncertainty.mean()) > float(np.quantile(uncertainty, 0.75)) else "stable-gated"
    return f"[{task_name}] {motion} {u}"


def _normalize(v: np.ndarray) -> np.ndarray:
    if len(v) == 0:
        return v
    lo = float(v.min())
    hi = float(v.max())
    if hi - lo < 1e-8:
        return np.zeros_like(v)
    return (v - lo) / (hi - lo)


def build_cluster_metadata(
    *,
    out_path: Path,
    sample_indices: np.ndarray,
    labels: np.ndarray,
    obs: np.ndarray,
    reward: np.ndarray,
    uncertainty: np.ndarray,
    stage_id: np.ndarray,
    task_name: np.ndarray | None = None,
) -> dict[str, object]:
    records: list[dict[str, object]] = []
    unique_labels = sorted(np.unique(labels).tolist())
    for cluster_id in unique_labels:
        members = sample_indices[labels == cluster_id]
        if len(members) == 0:
            continue
        tasks = task_name[members] if task_name is not None else np.asarray(["unknown"] * len(members), dtype=object)
        dominant_task = _majority_str(tasks)
        st = stage_id[members].reshape(-1)
        stage_values, stage_counts = np.unique(st, return_counts=True)
        typical_stage = int(stage_values[stage_counts.argmax()]) if len(stage_values) else -1
        obs_members = obs[members]
        rew_members = reward[members]
        unc_members = uncertainty[members]
        # Env-specific proxy: terminal distance from last three dims if available.
        terminal_distance = (
            float(np.linalg.norm(obs_members[:, -3:], axis=1).mean()) if obs_members.shape[1] >= 3 else float("nan")
        )
        base_error_proxy = float(np.maximum(0.0, np.percentile(rew_members, 90) - rew_members).mean())
        auto_label = _label_from_state(dominant_task, obs_members, unc_members, rew_members)
        records.append(
            {
                "cluster_id": int(cluster_id),
                "count": int(len(members)),
                "dominant_task": dominant_task,
                "typical_stage_id": typical_stage,
                "mean_reward": float(rew_members.mean()),
                "mean_uncertainty": float(unc_members.mean()),
                "mean_base_error_proxy": base_error_proxy,
                "mean_terminal_distance": terminal_distance,
                "auto_label": auto_label,
            }
        )

    if records:
        reward_arr = np.asarray([float(r["mean_reward"]) for r in records], dtype=np.float32)
        dist_arr = np.asarray([float(r["mean_terminal_distance"]) for r in records], dtype=np.float32)
        unc_arr = np.asarray([float(r["mean_uncertainty"]) for r in records], dtype=np.float32)
        dist_arr = np.nan_to_num(dist_arr, nan=float(np.nanmean(dist_arr)) if np.any(~np.isnan(dist_arr)) else 0.0)
        hardness = 0.5 * (1.0 - _normalize(reward_arr)) + 0.3 * _normalize(dist_arr) + 0.2 * _normalize(unc_arr)
        failure_threshold = float(np.quantile(hardness, 0.67))
        for i, rec in enumerate(records):
            rec["hardness_score"] = float(hardness[i])
            rec["is_failure_cluster"] = bool(hardness[i] >= failure_threshold)
    else:
        failure_threshold = 0.0

    payload = {
        "clusters": records,
        "failure_cluster_thresholds": {
            "hardness_quantile": 0.67,
            "hardness_threshold": failure_threshold,
            "formula": "0.5*(1-norm(mean_reward)) + 0.3*norm(mean_terminal_distance) + 0.2*norm(mean_uncertainty)",
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return payload
