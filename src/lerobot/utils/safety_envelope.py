#!/usr/bin/env python

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SafetyEnvelopeConfig:
    enabled: bool = False
    action_low: float = -1.0
    action_high: float = 1.0
    max_delta: float = 0.2
    obstacle_threshold: float = 0.08
    obstacle_pushback_gain: float = 0.25
    enable_obstacle_check: bool = True
    projection_mode: str = "clip"


@dataclass
class SafetyFilterState:
    prev_action: np.ndarray | None = None
    total_clip_count: int = 0
    bounds_clip_count: int = 0
    delta_clip_count: int = 0
    obstacle_clip_count: int = 0


def _project_to_safe_set(action: np.ndarray, cfg: SafetyEnvelopeConfig) -> np.ndarray:
    if cfg.projection_mode == "none":
        return action
    return np.clip(action, cfg.action_low, cfg.action_high)


def _extract_obstacle_proxy(obs_state: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    # MetaWorld state convention (approximate): ee position in first 3 dims,
    # object proxy position often around dims 4:7.
    if obs_state.ndim != 1 or obs_state.shape[0] < 7:
        return None
    ee = obs_state[:3]
    obj = obs_state[4:7]
    return ee, obj


def apply_safety_envelope(
    action: np.ndarray,
    obs_state: np.ndarray | None,
    cfg: SafetyEnvelopeConfig,
    state: SafetyFilterState | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    safe = np.asarray(action, dtype=np.float32).copy()
    info: dict[str, float] = {
        "safety_applied": 0.0,
        "velocity_clamped": 0.0,
        "obstacle_adjusted": 0.0,
        "obstacle_distance": -1.0,
        "bounds_clamped": 0.0,
        "action_clipped": 0.0,
        "clip_count": 0.0,
        "clip_reason_bounds": 0.0,
        "clip_reason_delta": 0.0,
        "clip_reason_obstacle": 0.0,
    }
    if not cfg.enabled:
        return safe, info

    # Basic action/joint envelope.
    pre = safe.copy()
    safe = _project_to_safe_set(safe, cfg)
    info["safety_applied"] = 1.0
    if np.any(np.abs(safe - pre) > 1e-6):
        info["bounds_clamped"] = 1.0
        info["clip_reason_bounds"] = 1.0
        info["clip_count"] += 1.0

    # Velocity-lite bound using delta action clipping.
    if state is not None and state.prev_action is not None:
        delta = np.clip(safe - state.prev_action, -cfg.max_delta, cfg.max_delta)
        clipped = state.prev_action + delta
        info["velocity_clamped"] = float(np.any(np.abs(clipped - safe) > 1e-6))
        if info["velocity_clamped"] > 0.0:
            info["clip_reason_delta"] = 1.0
            info["clip_count"] += 1.0
        safe = clipped

    # Heuristic obstacle-distance shield in action space.
    if cfg.enable_obstacle_check and obs_state is not None:
        proxy = _extract_obstacle_proxy(np.asarray(obs_state, dtype=np.float32))
        if proxy is not None and safe.shape[0] >= 3:
            ee, obj = proxy
            vec = obj - ee
            dist = float(np.linalg.norm(vec) + 1e-8)
            info["obstacle_distance"] = dist
            if dist < cfg.obstacle_threshold:
                avoid = -vec / dist
                approach_component = float(np.dot(safe[:3], vec / dist))
                safe[:3] = safe[:3] + (cfg.obstacle_pushback_gain * avoid)
                if approach_component > 0:
                    safe[:3] -= approach_component * (vec / dist)
                info["obstacle_adjusted"] = 1.0
                safe = _project_to_safe_set(safe, cfg)
                info["clip_reason_obstacle"] = 1.0
                info["clip_count"] += 1.0

    info["action_clipped"] = float(info["clip_count"] > 0.0)

    if state is not None:
        state.total_clip_count += int(round(float(info["clip_count"])))
        state.bounds_clip_count += int(info["clip_reason_bounds"] > 0.5)
        state.delta_clip_count += int(info["clip_reason_delta"] > 0.5)
        state.obstacle_clip_count += int(info["clip_reason_obstacle"] > 0.5)
        state.prev_action = safe.copy()
    return safe, info
