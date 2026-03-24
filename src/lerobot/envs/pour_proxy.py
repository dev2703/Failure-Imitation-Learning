#!/usr/bin/env python

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Sequence
from typing import Any

import cv2
import gymnasium as gym
import metaworld
import numpy as np
from gymnasium import spaces
from metaworld.policies import SawyerCoffeePullV3Policy, SawyerCoffeePushV3Policy


class PourProxyEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(
        self,
        obs_type: str = "pixels_agent_pos",
        render_mode: str = "rgb_array",
        camera_name: str = "corner2",
        observation_height: int = 384,
        observation_width: int = 384,
        max_episode_steps: int = 500,
        render_supersample: int = 1,
        postprocess_render: bool = True,
    ):
        super().__init__()
        self.obs_type = obs_type
        self.render_mode = render_mode
        self.camera_name = camera_name
        self.observation_height = observation_height
        self.observation_width = observation_width
        self._max_episode_steps = max_episode_steps
        self.render_supersample = max(1, int(render_supersample))
        self.postprocess_render = postprocess_render
        self._global_steps = 0
        self._stage_idx = 0
        self._steps_in_stage = 0

        self._stages = self._build_stages()
        probe_obs, _ = self._stages[0]["env"].reset(seed=42)
        self._state_dim = int(probe_obs.shape[0])
        self._last_raw_obs: np.ndarray | None = None

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)
        if self.obs_type == "pixels_agent_pos":
            self.observation_space = spaces.Dict(
                {
                    "pixels": spaces.Box(
                        low=0,
                        high=255,
                        shape=(observation_height, observation_width, 3),
                        dtype=np.uint8,
                    ),
                    "agent_pos": spaces.Box(low=-1000.0, high=1000.0, shape=(self._state_dim,), dtype=np.float32),
                    "stage_id": spaces.Box(low=0, high=10, shape=(1,), dtype=np.int32),
                }
            )
        elif self.obs_type == "pixels":
            self.observation_space = spaces.Dict(
                {
                    "pixels": spaces.Box(
                        low=0,
                        high=255,
                        shape=(observation_height, observation_width, 3),
                        dtype=np.uint8,
                    ),
                    "stage_id": spaces.Box(low=0, high=10, shape=(1,), dtype=np.int32),
                }
            )
        else:
            raise ValueError(f"Unsupported obs_type: {obs_type}")

    def _build_stage(self, task_name: str, policy_cls: Any):
        mt1 = metaworld.MT1(task_name, seed=42)
        env = mt1.train_classes[task_name](render_mode="rgb_array", camera_name=self.camera_name)
        env.set_task(mt1.train_tasks[0])
        env._freeze_rand_vec = False
        return {"name": task_name, "env": env, "policy": policy_cls()}

    def _build_stages(self):
        return [
            self._build_stage("coffee-pull-v3", SawyerCoffeePullV3Policy),
            self._build_stage("coffee-push-v3", SawyerCoffeePushV3Policy),
        ]

    @property
    def expert_policy(self):
        safe_idx = min(self._stage_idx, len(self._stages) - 1)
        return self._stages[safe_idx]["policy"]

    def _active_stage(self):
        safe_idx = min(self._stage_idx, len(self._stages) - 1)
        return self._stages[safe_idx]

    def _render_frame(self) -> np.ndarray:
        frame = self._active_stage()["env"].render()
        if self.camera_name == "corner2":
            frame = np.flip(frame, (0, 1))

        # Optional supersampling pass to reduce aliasing artifacts.
        if self.render_supersample > 1:
            hi_w = self.observation_width * self.render_supersample
            hi_h = self.observation_height * self.render_supersample
            frame = cv2.resize(frame, (hi_w, hi_h), interpolation=cv2.INTER_CUBIC)
            frame = cv2.resize(
                frame, (self.observation_width, self.observation_height), interpolation=cv2.INTER_LANCZOS4
            )
        else:
            frame = cv2.resize(
                frame, (self.observation_width, self.observation_height), interpolation=cv2.INTER_LANCZOS4
            )

        if self.postprocess_render:
            # Mild post-process for less flat synthetic look.
            frame = cv2.GaussianBlur(frame, (0, 0), 0.6)
            frame = cv2.addWeighted(frame, 1.12, frame, 0.0, 0)
            frame = np.clip(frame, 0, 255).astype(np.uint8)
        return frame.astype(np.uint8)

    def _format_obs(self, raw_obs: np.ndarray) -> dict[str, np.ndarray]:
        pixels = self._render_frame()
        stage_id = np.array([self._stage_idx], dtype=np.int32)
        if self.obs_type == "pixels":
            return {"pixels": pixels, "stage_id": stage_id}
        return {"pixels": pixels, "agent_pos": raw_obs.astype(np.float32), "stage_id": stage_id}

    def reset(self, seed: int | None = None, **kwargs):
        del kwargs
        super().reset(seed=seed)
        self._global_steps = 0
        self._stage_idx = 0
        self._steps_in_stage = 0
        raw_obs, _ = self._active_stage()["env"].reset(seed=seed)
        self._last_raw_obs = raw_obs
        return self._format_obs(raw_obs), {"is_success": False, "stage_name": self._active_stage()["name"]}

    def step(self, action: np.ndarray):
        if self._last_raw_obs is None:
            raise RuntimeError("Environment must be reset before step.")

        raw_obs, reward, terminated, truncated, info = self._active_stage()["env"].step(action)
        self._last_raw_obs = raw_obs
        self._global_steps += 1
        self._steps_in_stage += 1

        stage_success = bool(info.get("success", 0))
        stage_done = stage_success or terminated or truncated
        done = False
        completed_all_stages = False

        if stage_done:
            self._steps_in_stage = 0
            if self._stage_idx >= len(self._stages) - 1:
                done = True
                completed_all_stages = True
            else:
                self._stage_idx += 1
                raw_obs, _ = self._active_stage()["env"].reset()
                self._last_raw_obs = raw_obs

        if self._global_steps >= self._max_episode_steps:
            done = True

        obs = self._format_obs(self._last_raw_obs)
        shaped_reward = float(reward) + (5.0 if stage_success else 0.0)
        info = {
            "is_success": completed_all_stages,
            "stage_success": stage_success,
            "stage_name": self._active_stage()["name"] if not done else "done",
        }
        return obs, shaped_reward, done, False, info

    def render(self):
        if self._last_raw_obs is None:
            return None
        return self._render_frame()

    def close(self):
        for stage in self._stages:
            try:
                stage["env"].close()
            except Exception:
                # Some headless configurations can emit GLFW teardown errors.
                pass


def create_pour_proxy_envs(
    task: str,
    n_envs: int,
    gym_kwargs: dict[str, Any] | None = None,
    env_cls: Callable[[Sequence[Callable[[], Any]]], Any] | None = None,
) -> dict[str, dict[int, Any]]:
    del task
    if env_cls is None or not callable(env_cls):
        raise ValueError("env_cls must be provided and callable.")
    if n_envs <= 0:
        raise ValueError("n_envs must be > 0.")

    gym_kwargs = dict(gym_kwargs or {})
    out: dict[str, dict[int, Any]] = defaultdict(dict)
    fns = [(lambda kw=gym_kwargs: PourProxyEnv(**kw)) for _ in range(n_envs)]
    out["pour_proxy"][0] = env_cls(fns)
    return {"pour_proxy": dict(out["pour_proxy"])}
