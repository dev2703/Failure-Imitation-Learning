#!/usr/bin/env python

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from lerobot.analysis.cluster_metadata import build_cluster_metadata


@dataclass
class FailureMinerConfig:
    n_clusters: int = 8
    max_obs_dims: int = 32
    min_samples: int = 20
    uncertainty_quantile: float = 0.75
    reward_quantile: float = 0.25
    seed: int = 42
    max_iter: int = 60


def load_behavior_log(path: Path) -> dict[str, np.ndarray]:
    if path.suffix == ".npz":
        raw = np.load(path, allow_pickle=True)
        return {k: raw[k] for k in raw.files}
    if path.suffix == ".parquet":
        import pandas as pd

        df = pd.read_parquet(path)
        sidecar = path.with_suffix(".arrays.npz")
        if not sidecar.exists():
            raise FileNotFoundError(f"Parquet sidecar not found at {sidecar}")
        arr = np.load(sidecar, allow_pickle=True)
        out = {k: df[k].to_numpy() for k in df.columns}
        out["obs"] = arr["obs"]
        out["act"] = arr["act"]
        if "base_action" in arr:
            out["base_action"] = arr["base_action"]
        if "residual_action" in arr:
            out["residual_action"] = arr["residual_action"]
        if "final_action" in arr:
            out["final_action"] = arr["final_action"]
        return out
    raise ValueError(f"Unsupported behavior log format: {path.suffix}")


def _zscore(x: np.ndarray) -> np.ndarray:
    std = x.std(axis=0, keepdims=True) + 1e-8
    return (x - x.mean(axis=0, keepdims=True)) / std


def _kmeans(x: np.ndarray, n_clusters: int, seed: int, max_iter: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = x.shape[0]
    n_clusters = max(1, min(n_clusters, n))
    centers = x[rng.choice(n, size=n_clusters, replace=False)]
    labels = np.zeros(n, dtype=np.int32)
    for _ in range(max_iter):
        dists = ((x[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        new_labels = dists.argmin(axis=1).astype(np.int32)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for k in range(n_clusters):
            members = x[labels == k]
            if len(members) > 0:
                centers[k] = members.mean(axis=0)
            else:
                centers[k] = x[rng.integers(0, n)]
    return labels, centers


def mine_failures(log_path: Path, out_dir: Path, cfg: FailureMinerConfig) -> dict[str, object]:
    data = load_behavior_log(log_path)
    obs = np.asarray(data["obs"], dtype=np.float32)
    uncertainty = np.asarray(data.get("uncertainty", np.zeros(len(obs))), dtype=np.float32)
    reward = np.asarray(data.get("reward", np.zeros(len(obs))), dtype=np.float32)
    stage_id = np.asarray(data.get("stage_id", np.zeros(len(obs))), dtype=np.int32).reshape(-1, 1)
    task_name = np.asarray(data.get("task_name", np.asarray(["unknown"] * len(obs), dtype=object)))
    success = np.asarray(data.get("success", np.zeros(len(obs), dtype=np.bool_)), dtype=np.bool_)
    done = np.asarray(data.get("done", np.zeros(len(obs), dtype=np.bool_)), dtype=np.bool_)

    obs_features = obs[:, : min(cfg.max_obs_dims, obs.shape[1])]
    u_thr = float(np.quantile(uncertainty, cfg.uncertainty_quantile))
    r_thr = float(np.quantile(reward, cfg.reward_quantile))

    failure_mask = (~success) | ((uncertainty >= u_thr) & (reward <= r_thr)) | (done & ~success)
    idx = np.where(failure_mask)[0]
    if len(idx) < cfg.min_samples:
        raise ValueError(
            f"Not enough failure/near-miss samples ({len(idx)} found, need at least {cfg.min_samples})."
        )

    feat = np.concatenate(
        [
            obs_features[idx],
            stage_id[idx].astype(np.float32),
            uncertainty[idx][:, None],
            reward[idx][:, None],
        ],
        axis=1,
    )
    feat = _zscore(feat)
    labels, centers = _kmeans(feat, cfg.n_clusters, cfg.seed, cfg.max_iter)

    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / "failure_cluster_assignments.npz",
        sample_indices=idx.astype(np.int32),
        cluster_labels=labels.astype(np.int32),
    )

    summaries: list[dict[str, object]] = []
    for k in sorted(np.unique(labels).tolist()):
        members = idx[labels == k]
        summaries.append(
            {
                "cluster_id": int(k),
                "count": int(len(members)),
                "avg_uncertainty": float(uncertainty[members].mean()),
                "avg_reward": float(reward[members].mean()),
                "stage_hist": {
                    str(int(s)): int((stage_id[members].reshape(-1) == s).sum())
                    for s in np.unique(stage_id[members].reshape(-1))
                },
                "terminal_success_rate": float(success[members].mean()),
                "terminal_state_prototype": obs[members[-1]].astype(np.float32).tolist(),
            }
        )

    summary = {
        "log_path": str(log_path),
        "n_samples_total": int(len(obs)),
        "n_failure_samples": int(len(idx)),
        "uncertainty_threshold": u_thr,
        "reward_threshold": r_thr,
        "failure_selection_thresholds": {
            "uncertainty_quantile": float(cfg.uncertainty_quantile),
            "reward_quantile": float(cfg.reward_quantile),
            "min_samples": int(cfg.min_samples),
        },
        "n_clusters": int(len(np.unique(labels))),
        "cluster_summaries": summaries,
        "cluster_centers": centers.astype(np.float32).tolist(),
    }
    with (out_dir / "failure_cluster_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    build_cluster_metadata(
        out_path=out_dir / "cluster_metadata.json",
        sample_indices=idx.astype(np.int32),
        labels=labels.astype(np.int32),
        obs=obs,
        reward=reward,
        uncertainty=uncertainty,
        stage_id=stage_id,
        task_name=task_name,
    )
    return summary
