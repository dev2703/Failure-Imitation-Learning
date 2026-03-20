#!/usr/bin/env python
"""Collect expert demonstrations for PourProxyEnv."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
from tqdm import trange

sys.path.append(str(Path(__file__).resolve().parent))
from pour_proxy_env import PourProxyEnv


def collect(num_episodes: int, max_steps: int, out_path: Path):
    env = PourProxyEnv()
    obs_buf, act_buf, next_obs_buf, done_buf = [], [], [], []

    for _ in trange(num_episodes, desc="Collecting demos"):
        obs, _ = env.reset()
        for _ in range(max_steps):
            stage = env._current()  # noqa: SLF001 - intentional for expert demos
            raw_obs = env.last_raw_obs  # noqa: SLF001
            action = stage.policy.get_action(raw_obs).astype(np.float32)
            next_obs, _, done, _, _ = env.step(action)

            obs_buf.append(obs["agent_pos"])
            act_buf.append(action)
            next_obs_buf.append(next_obs["agent_pos"])
            done_buf.append(done)

            obs = next_obs
            if done:
                break

    env.close()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        obs=np.asarray(obs_buf, dtype=np.float32),
        act=np.asarray(act_buf, dtype=np.float32),
        next_obs=np.asarray(next_obs_buf, dtype=np.float32),
        done=np.asarray(done_buf, dtype=np.bool_),
    )
    print(f"Saved dataset: {out_path} with {len(obs_buf)} transitions")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--out", type=Path, default=Path("outputs/research/pour_proxy_demos.npz"))
    args = parser.parse_args()
    collect(args.episodes, args.max_steps, args.out)


if __name__ == "__main__":
    main()
