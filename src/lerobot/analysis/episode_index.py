#!/usr/bin/env python

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from lerobot.analysis.failure_miner import load_behavior_log


@dataclass
class EpisodeIndexRow:
    episode_id: int
    task_name: str
    success: bool
    dominant_cluster_id: int
    max_uncertainty: float
    mean_uncertainty: float
    min_reward: float
    mean_reward: float
    residual_active_rate: float
    max_clip_count: int
    text_label: str


def _cluster_step_map(assignments: Path | None, n_steps: int) -> np.ndarray:
    out = np.full((n_steps,), -1, dtype=np.int32)
    if assignments is None or not assignments.exists():
        return out
    a = np.load(assignments)
    idx = a["sample_indices"].astype(np.int32)
    labels = a["cluster_labels"].astype(np.int32)
    mask = (idx >= 0) & (idx < n_steps)
    out[idx[mask]] = labels[mask]
    return out


def _cluster_to_label_map(cluster_metadata: Path | None) -> dict[int, str]:
    if cluster_metadata is None or not cluster_metadata.exists():
        return {}
    payload = json.loads(cluster_metadata.read_text(encoding="utf-8"))
    out: dict[int, str] = {}
    for entry in payload.get("clusters", []):
        out[int(entry["cluster_id"])] = str(entry.get("auto_label", f"cluster_{entry['cluster_id']}"))
    return out


def build_episode_index(
    behavior_log: Path,
    out_path: Path | None = None,
    assignments: Path | None = None,
    cluster_metadata: Path | None = None,
) -> dict[str, np.ndarray]:
    data = load_behavior_log(behavior_log)
    n = len(data["reward"])
    ep = np.asarray(data["episode_id"], dtype=np.int32)
    task = np.asarray(data.get("task_name", np.asarray(["unknown"] * n, dtype=object))).astype(str)
    success = np.asarray(data.get("success", np.zeros(n, dtype=np.bool_)), dtype=np.bool_)
    reward = np.asarray(data.get("reward", np.zeros(n, dtype=np.float32)), dtype=np.float32)
    uncertainty = np.asarray(data.get("uncertainty", np.zeros(n, dtype=np.float32)), dtype=np.float32)
    residual_on = np.asarray(data.get("residual_on", np.zeros(n, dtype=np.bool_)), dtype=np.bool_)
    clip_count = np.asarray(data.get("clip_count", np.zeros(n, dtype=np.int32)), dtype=np.int32)
    stage = np.asarray(data.get("stage_id", np.zeros(n, dtype=np.int32)), dtype=np.int32)
    obs = np.asarray(data.get("obs", np.zeros((n, 1), dtype=np.float32)), dtype=np.float32)

    cluster_ids = _cluster_step_map(assignments, n)
    cluster_labels = _cluster_to_label_map(cluster_metadata)

    rows: list[EpisodeIndexRow] = []
    emb: list[np.ndarray] = []
    uniq_eps = np.unique(ep)
    for eid in uniq_eps:
        m = ep == eid
        task_name = task[m][0] if np.any(m) else "unknown"
        ep_success = bool(success[m].max()) if np.any(m) else False
        valid_clusters = cluster_ids[m]
        valid_clusters = valid_clusters[valid_clusters >= 0]
        if len(valid_clusters) > 0:
            cvals, ccnts = np.unique(valid_clusters, return_counts=True)
            dom_cluster = int(cvals[ccnts.argmax()])
        else:
            dom_cluster = -1
        label = cluster_labels.get(dom_cluster, f"[{task_name}] unclustered")
        rows.append(
            EpisodeIndexRow(
                episode_id=int(eid),
                task_name=task_name,
                success=ep_success,
                dominant_cluster_id=dom_cluster,
                max_uncertainty=float(uncertainty[m].max()) if np.any(m) else 0.0,
                mean_uncertainty=float(uncertainty[m].mean()) if np.any(m) else 0.0,
                min_reward=float(reward[m].min()) if np.any(m) else 0.0,
                mean_reward=float(reward[m].mean()) if np.any(m) else 0.0,
                residual_active_rate=float(residual_on[m].mean()) if np.any(m) else 0.0,
                max_clip_count=int(clip_count[m].max()) if np.any(m) else 0,
                text_label=label,
            )
        )
        # Simple pooled episode embedding: mean/std obs + uncertainty stats + stage histogram.
        obs_mean = obs[m].mean(axis=0)
        obs_std = obs[m].std(axis=0)
        st_hist = np.array(
            [(stage[m] == 0).mean(), (stage[m] == 1).mean(), (stage[m] >= 2).mean()],
            dtype=np.float32,
        )
        emb_vec = np.concatenate(
            [
                obs_mean[: min(16, len(obs_mean))],
                obs_std[: min(16, len(obs_std))],
                np.array([uncertainty[m].mean(), uncertainty[m].max(), reward[m].mean(), reward[m].min()]),
                st_hist,
            ]
        ).astype(np.float32)
        emb.append(emb_vec)

    index = {
        "episode_id": np.asarray([r.episode_id for r in rows], dtype=np.int32),
        "task_name": np.asarray([r.task_name for r in rows], dtype=object),
        "success": np.asarray([r.success for r in rows], dtype=np.bool_),
        "dominant_cluster_id": np.asarray([r.dominant_cluster_id for r in rows], dtype=np.int32),
        "max_uncertainty": np.asarray([r.max_uncertainty for r in rows], dtype=np.float32),
        "mean_uncertainty": np.asarray([r.mean_uncertainty for r in rows], dtype=np.float32),
        "min_reward": np.asarray([r.min_reward for r in rows], dtype=np.float32),
        "mean_reward": np.asarray([r.mean_reward for r in rows], dtype=np.float32),
        "residual_active_rate": np.asarray([r.residual_active_rate for r in rows], dtype=np.float32),
        "max_clip_count": np.asarray([r.max_clip_count for r in rows], dtype=np.int32),
        "text_label": np.asarray([r.text_label for r in rows], dtype=object),
        "embedding": np.asarray(emb, dtype=np.float32),
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_path, **index)
    return index


def query_episode_index(
    index: dict[str, np.ndarray],
    *,
    task: str | None = None,
    success: bool | None = None,
    cluster_id: int | None = None,
    high_uncertainty: bool = False,
    text: str | None = None,
) -> np.ndarray:
    n = len(index["episode_id"])
    mask = np.ones((n,), dtype=np.bool_)
    if task is not None:
        mask &= np.asarray([task in str(t) for t in index["task_name"]], dtype=np.bool_)
    if success is not None:
        mask &= index["success"] == bool(success)
    if cluster_id is not None:
        mask &= index["dominant_cluster_id"] == int(cluster_id)
    if high_uncertainty:
        thr = float(np.quantile(index["max_uncertainty"], 0.9))
        mask &= index["max_uncertainty"] >= thr
    if text is not None and text.strip():
        txt = text.lower()
        mask &= np.asarray([txt in str(t).lower() for t in index["text_label"]], dtype=np.bool_)
    return np.where(mask)[0]


def nearest_episodes(index: dict[str, np.ndarray], episode_id: int, k: int = 5) -> list[tuple[int, float]]:
    ids = index["episode_id"]
    emb = index["embedding"].astype(np.float32)
    where = np.where(ids == int(episode_id))[0]
    if len(where) == 0:
        return []
    q = emb[where[0]]
    qn = np.linalg.norm(q) + 1e-8
    en = np.linalg.norm(emb, axis=1) + 1e-8
    sim = (emb @ q) / (en * qn)
    order = np.argsort(-sim)
    out: list[tuple[int, float]] = []
    for ix in order:
        eid = int(ids[ix])
        if eid == int(episode_id):
            continue
        out.append((eid, float(sim[ix])))
        if len(out) >= k:
            break
    return out
