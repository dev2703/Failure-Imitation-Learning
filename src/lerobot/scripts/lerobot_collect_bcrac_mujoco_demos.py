#!/usr/bin/env python

from __future__ import annotations

import argparse
from pathlib import Path

import metaworld
import numpy as np
from metaworld.policies import SawyerCoffeePushV3Policy, SawyerDrawerOpenV3Policy
from tqdm import trange


def _make_env(task_name: str, camera_name: str):
    mt1 = metaworld.MT1(task_name, seed=42)
    env = mt1.train_classes[task_name](render_mode="rgb_array", camera_name=camera_name)
    env.set_task(mt1.train_tasks[0])
    env._freeze_rand_vec = False
    return env


def _collect_task(task_name: str, stage_id: int, episodes: int, max_steps: int, camera_name: str):
    if task_name == "coffee-push-v3":
        policy = SawyerCoffeePushV3Policy()
    elif task_name == "drawer-open-v3":
        policy = SawyerDrawerOpenV3Policy()
    else:
        raise ValueError(f"Unsupported task {task_name}")

    env = _make_env(task_name, camera_name)
    obs_buf: list[np.ndarray] = []
    stage_buf: list[np.ndarray] = []
    act_buf: list[np.ndarray] = []

    for _ in trange(episodes, desc=f"Collecting {task_name} demos"):
        obs, _ = env.reset()
        for _ in range(max_steps):
            action = policy.get_action(obs).astype(np.float32)
            obs_buf.append(obs.astype(np.float32))
            stage_buf.append(np.array([stage_id], dtype=np.float32))
            act_buf.append(action)
            next_obs, _, terminated, truncated, info = env.step(action)
            obs = next_obs
            if terminated or truncated or bool(info.get("success", 0)):
                break

    env.close()
    return obs_buf, stage_buf, act_buf


def main():
    parser = argparse.ArgumentParser(description="Collect MuJoCo (MetaWorld) expert demos for BCRAC baseline.")
    parser.add_argument("--episodes-per-task", type=int, default=100)
    parser.add_argument("--max-steps", type=int, default=250)
    parser.add_argument("--camera-name", type=str, default="corner2")
    parser.add_argument("--out", type=Path, default=Path("outputs/research/mujoco_bcrac_demos.npz"))
    args = parser.parse_args()

    push_obs, push_stage, push_act = _collect_task(
        task_name="coffee-push-v3",
        stage_id=0,
        episodes=args.episodes_per_task,
        max_steps=args.max_steps,
        camera_name=args.camera_name,
    )
    drawer_obs, drawer_stage, drawer_act = _collect_task(
        task_name="drawer-open-v3",
        stage_id=1,
        episodes=args.episodes_per_task,
        max_steps=args.max_steps,
        camera_name=args.camera_name,
    )

    obs = np.asarray(push_obs + drawer_obs, dtype=np.float32)
    stage = np.asarray(push_stage + drawer_stage, dtype=np.float32)
    act = np.asarray(push_act + drawer_act, dtype=np.float32)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, obs=obs, stage=stage, act=act)
    print(f"Saved {len(obs)} transitions to {args.out}")


if __name__ == "__main__":
    main()
