#!/usr/bin/env python

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from tqdm import trange

from lerobot.envs.pour_proxy import PourProxyEnv


def main():
    parser = argparse.ArgumentParser(description="Collect expert demos from pour_proxy env.")
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--out", type=Path, default=Path("outputs/research/pour_proxy_demos.npz"))
    parser.add_argument("--width", type=int, default=384)
    parser.add_argument("--height", type=int, default=384)
    parser.add_argument("--render-supersample", type=int, default=1)
    args = parser.parse_args()

    env = PourProxyEnv(
        observation_width=args.width,
        observation_height=args.height,
        render_supersample=args.render_supersample,
    )
    obs_buf, stage_buf, act_buf, next_obs_buf, next_stage_buf, done_buf = [], [], [], [], [], []

    for _ in trange(args.episodes, desc="Collecting demos"):
        obs, _ = env.reset()
        for _ in range(args.max_steps):
            raw_obs = env._last_raw_obs  # noqa: SLF001 - expert demonstration path
            action = env.expert_policy.get_action(raw_obs).astype(np.float32)
            next_obs, _, done, _, _ = env.step(action)

            obs_buf.append(obs["agent_pos"])
            stage_buf.append(obs["stage_id"].astype(np.float32))
            act_buf.append(action)
            next_obs_buf.append(next_obs["agent_pos"])
            next_stage_buf.append(next_obs["stage_id"].astype(np.float32))
            done_buf.append(done)
            obs = next_obs
            if done:
                break

    env.close()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        obs=np.asarray(obs_buf, dtype=np.float32),
        stage=np.asarray(stage_buf, dtype=np.float32),
        act=np.asarray(act_buf, dtype=np.float32),
        next_obs=np.asarray(next_obs_buf, dtype=np.float32),
        next_stage=np.asarray(next_stage_buf, dtype=np.float32),
        done=np.asarray(done_buf, dtype=np.bool_),
    )
    print(f"Saved {len(obs_buf)} transitions to {args.out}")


if __name__ == "__main__":
    main()
