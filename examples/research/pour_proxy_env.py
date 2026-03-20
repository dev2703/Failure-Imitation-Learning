#!/usr/bin/env python
"""Two-stage MetaWorld proxy for pick-and-pour style behavior.

This is a pragmatic base-case simulator:
- Stage 1 ("pick"): coffee-pull-v3 (pull mug from machine)
- Stage 2 ("pour_proxy"): coffee-push-v3 (push mug under machine)

It is not physically simulating fluid, but it gives a realistic manipulation
curriculum to prototype BC + recovery/correction training quickly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import gymnasium as gym
import metaworld
import numpy as np
from gymnasium import spaces
from metaworld.policies import SawyerCoffeePullV3Policy, SawyerCoffeePushV3Policy


@dataclass
class StageState:
    name: str
    env: Any
    policy: Any


class PourProxyEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(
        self,
        camera_name: str = "corner2",
        image_size: int = 256,
        max_steps_per_stage: int = 250,
        render_mode: str = "rgb_array",
    ):
        super().__init__()
        self.camera_name = camera_name
        self.image_size = image_size
        self.max_steps_per_stage = max_steps_per_stage
        self.render_mode = render_mode

        self.stages = self._build_stages()
        self.stage_idx = 0
        self.steps_in_stage = 0
        self.last_raw_obs: np.ndarray | None = None

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)
        self.observation_space = spaces.Dict(
            {
                "pixels": spaces.Box(
                    low=0,
                    high=255,
                    shape=(self.image_size, self.image_size, 3),
                    dtype=np.uint8,
                ),
                "agent_pos": spaces.Box(
                    low=-np.inf,
                    high=np.inf,
                    shape=(4,),
                    dtype=np.float32,
                ),
                "stage_id": spaces.Box(low=0, high=2, shape=(1,), dtype=np.int32),
            }
        )

    def _build_stage(self, task_name: str, policy_cls: Any) -> StageState:
        mt1 = metaworld.MT1(task_name, seed=42)
        env = mt1.train_classes[task_name](render_mode="rgb_array", camera_name=self.camera_name)
        env.set_task(mt1.train_tasks[0])
        env._freeze_rand_vec = False
        policy = policy_cls()
        return StageState(name=task_name, env=env, policy=policy)

    def _build_stages(self) -> list[StageState]:
        return [
            self._build_stage("coffee-pull-v3", SawyerCoffeePullV3Policy),
            self._build_stage("coffee-push-v3", SawyerCoffeePushV3Policy),
        ]

    def _current(self) -> StageState:
        return self.stages[self.stage_idx]

    def _format_obs(self, raw_obs: np.ndarray) -> dict[str, np.ndarray]:
        frame = self._current().env.render()
        if self.camera_name == "corner2":
            frame = np.flip(frame, (0, 1))
        frame = cv2.resize(frame, (self.image_size, self.image_size), interpolation=cv2.INTER_AREA)
        return {
            "pixels": frame.astype(np.uint8),
            "agent_pos": raw_obs[:4].astype(np.float32),
            "stage_id": np.array([self.stage_idx], dtype=np.int32),
        }

    def reset(self, seed: int | None = None, options: dict | None = None):
        del options
        super().reset(seed=seed)
        self.stage_idx = 0
        self.steps_in_stage = 0
        raw_obs, _ = self._current().env.reset(seed=seed)
        self.last_raw_obs = raw_obs
        return self._format_obs(raw_obs), {"stage_name": self._current().name, "is_success": False}

    def step(self, action: np.ndarray):
        if action.ndim != 1 or action.shape[0] != 4:
            raise ValueError(f"Expected action shape (4,), got {action.shape}")
        raw_obs, reward, terminated, truncated, info = self._current().env.step(action.astype(np.float32))
        self.last_raw_obs = raw_obs
        self.steps_in_stage += 1

        success = bool(info.get("success", 0))
        stage_done = success or terminated or truncated or self.steps_in_stage >= self.max_steps_per_stage

        done = False
        bonus = 0.0
        if stage_done:
            if success:
                bonus += 5.0
            self.stage_idx += 1
            self.steps_in_stage = 0
            if self.stage_idx >= len(self.stages):
                done = True
            else:
                raw_obs, _ = self._current().env.reset()
                self.last_raw_obs = raw_obs

        obs = self._format_obs(self.last_raw_obs)
        total_reward = float(reward) + bonus
        info = {
            "stage_name": self._current().name if not done else "done",
            "is_success": done,
            "stage_success": success,
        }
        return obs, total_reward, done, False, info

    def render(self):
        if self.last_raw_obs is None:
            return None
        return self._format_obs(self.last_raw_obs)["pixels"]

    def close(self):
        for stage in self.stages:
            stage.env.close()
