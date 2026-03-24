#!/usr/bin/env python

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from lerobot.analysis.behavior_logger import BehaviorEpisodeLogger
from lerobot.envs.pour_proxy import PourProxyEnv
from lerobot.policies.bcrac.modeling_bcrac import BCRACPolicy
from lerobot.utils.safety_envelope import SafetyEnvelopeConfig, SafetyFilterState, apply_safety_envelope
from lerobot.utils.constants import OBS_ENV_STATE, OBS_STATE


def main():
    parser = argparse.ArgumentParser(description="Evaluate trained BCRAC policy in realtime.")
    parser.add_argument("--policy-path", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--max-steps", type=int, default=250)
    parser.add_argument("--realtime", action="store_true")
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--camera-name", type=str, default="corner2")
    parser.add_argument("--render-supersample", type=int, default=2)
    parser.add_argument("--no-postprocess-render", action="store_true")
    parser.add_argument("--save-failure-data", type=Path, default=None)
    parser.add_argument("--safety-filter", action="store_true")
    parser.add_argument("--safety-max-delta", type=float, default=0.2)
    parser.add_argument("--safety-obstacle-threshold", type=float, default=0.08)
    parser.add_argument("--safety-obstacle-gain", type=float, default=0.25)
    parser.add_argument("--disable-obstacle-check", action="store_true")
    parser.add_argument("--residual-ensemble-window", type=int, default=None)
    parser.add_argument("--residual-ensemble-alpha", type=float, default=None)
    parser.add_argument("--behavior-log", type=Path, default=None)
    parser.add_argument("--behavior-log-format", choices=["npz", "parquet"], default="npz")
    parser.add_argument("--action-noise-std", type=float, default=0.0)
    parser.add_argument("--noise-seed", type=int, default=123)
    parser.add_argument("--display-flip-vertical", action="store_true")
    parser.add_argument("--display-flip-horizontal", action="store_true")
    args = parser.parse_args()
    rng = np.random.default_rng(args.noise_seed)
    cv2 = None
    if args.realtime:
        import cv2 as _cv2

        cv2 = _cv2

    if not args.policy_path.exists():
        raise FileNotFoundError(
            f"Policy path '{args.policy_path}' does not exist. "
            "Train first or point to a valid local pretrained directory."
        )
    policy = BCRACPolicy.from_pretrained(args.policy_path)
    if args.residual_ensemble_window is not None:
        policy.config.use_temporal_ensemble = args.residual_ensemble_window > 1
        policy.config.temporal_window = args.residual_ensemble_window
    if args.residual_ensemble_alpha is not None:
        policy.config.temporal_ema_alpha = args.residual_ensemble_alpha
    policy.eval()
    device = torch.device(policy.config.device)
    safety_cfg = SafetyEnvelopeConfig(
        enabled=args.safety_filter,
        max_delta=args.safety_max_delta,
        obstacle_threshold=args.safety_obstacle_threshold,
        obstacle_pushback_gain=args.safety_obstacle_gain,
        enable_obstacle_check=not args.disable_obstacle_check,
    )

    env = PourProxyEnv(
        observation_width=args.width,
        observation_height=args.height,
        camera_name=args.camera_name,
        render_supersample=args.render_supersample,
        postprocess_render=not args.no_postprocess_render,
    )
    success = 0
    fail_obs_buf: list[torch.Tensor] = []
    fail_stage_buf: list[torch.Tensor] = []
    fail_expert_act_buf: list[torch.Tensor] = []
    behavior_logger = BehaviorEpisodeLogger() if args.behavior_log is not None else None
    frame_dt = 1.0 / max(1, args.fps)
    safety_clip_events = 0
    safety_clip_count_total = 0
    for ep in range(args.episodes):
        obs, _ = env.reset()
        done = False
        ep_reward = 0.0
        safety_state = SafetyFilterState()
        ep_obs: list[torch.Tensor] = []
        ep_stage: list[torch.Tensor] = []
        ep_expert: list[torch.Tensor] = []
        step_idx = 0
        while not done:
            t0 = time.time()
            state = torch.from_numpy(obs["agent_pos"]).float().unsqueeze(0).to(device)
            stage = torch.from_numpy(obs["stage_id"]).float().unsqueeze(0).to(device)
            action_out = policy.select_action({OBS_STATE: state, OBS_ENV_STATE: stage}, return_debug=True)
            action, debug = action_out
            action = action.squeeze(0).detach().cpu().numpy()
            if args.action_noise_std > 0.0:
                action = action + rng.normal(0.0, args.action_noise_std, size=action.shape).astype(np.float32)
                action = np.clip(action, -1.0, 1.0)
            action, safety_info = apply_safety_envelope(action, obs.get("agent_pos"), safety_cfg, safety_state)
            safety_clip_events += int(safety_info.get("action_clipped", 0.0) > 0.5)
            safety_clip_count_total += int(round(float(safety_info.get("clip_count", 0.0))))
            raw_obs = env._last_raw_obs  # noqa: SLF001 - needed for expert relabel on failures
            expert_action = env.expert_policy.get_action(raw_obs).astype("float32")
            obs, rew, done, _, info = env.step(action)
            if step_idx + 1 >= args.max_steps:
                done = True
            ep_reward += rew
            ep_obs.append(torch.from_numpy(state.squeeze(0).detach().cpu().numpy()))
            ep_stage.append(torch.from_numpy(stage.squeeze(0).detach().cpu().numpy()))
            ep_expert.append(torch.from_numpy(expert_action))
            if behavior_logger is not None:
                uncertainty = float(debug["uncertainty"].mean().item())
                gate_u = float(debug["uncertainty_gate"].mean().item())
                gate_sw = float(debug["switch_prob"].mean().item())
                residual_on = bool(debug["residual_on"].mean().item() > 0.5)
                behavior_logger.log_step(
                    obs=state.squeeze(0).detach().cpu().numpy(),
                    act=action,
                    base_action=debug["base_action"].squeeze(0).detach().cpu().numpy(),
                    residual_action=debug["residual_action"].squeeze(0).detach().cpu().numpy(),
                    final_action=debug["final_action"].squeeze(0).detach().cpu().numpy(),
                    reward=float(rew),
                    done=done,
                    stage_id=int(stage.squeeze(0).detach().cpu().numpy()[0]),
                    uncertainty=uncertainty,
                    gate_uncertainty=gate_u,
                    gate_switch=gate_sw,
                    residual_on=residual_on,
                    success=bool(info.get("is_success", False)),
                    failure_reason="" if info.get("is_success", False) else str(info.get("stage_name", "unknown")),
                    episode_id=ep,
                    task_name="pour_proxy",
                    step_idx=step_idx,
                    action_clipped=bool(safety_info.get("action_clipped", 0.0) > 0.5),
                    clip_count=int(round(float(safety_info.get("clip_count", 0.0)))),
                )
            step_idx += 1

            if args.realtime:
                frame = env.render()
                if frame is not None:
                    if args.display_flip_vertical:
                        frame = np.flip(frame, axis=0)
                    if args.display_flip_horizontal:
                        frame = np.flip(frame, axis=1)
                cv2.imshow("BCRAC Pour Proxy", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    done = True
                elapsed = time.time() - t0
                if elapsed < frame_dt:
                    time.sleep(frame_dt - elapsed)

        success += int(info.get("is_success", False))
        if not info.get("is_success", False):
            fail_obs_buf.extend(ep_obs)
            fail_stage_buf.extend(ep_stage)
            fail_expert_act_buf.extend(ep_expert)
        print(f"episode={ep} reward={ep_reward:.2f} success={info.get('is_success', False)}")

    env.close()
    if cv2 is not None:
        cv2.destroyAllWindows()
    print(f"success_rate={success / max(args.episodes, 1):.3f}")
    print(f"safety_clip_event_rate={safety_clip_events / max(1, args.episodes):.3f} total_clip_count={safety_clip_count_total}")
    if args.save_failure_data is not None:
        args.save_failure_data.parent.mkdir(parents=True, exist_ok=True)
        if fail_obs_buf:
            obs_arr = torch.stack(fail_obs_buf).numpy().astype("float32")
            stage_arr = torch.stack(fail_stage_buf).numpy().astype("float32")
            expert_arr = torch.stack(fail_expert_act_buf).numpy().astype("float32")
        else:
            obs_arr = torch.empty((0, 0), dtype=torch.float32).numpy().astype("float32")
            stage_arr = torch.empty((0, 1), dtype=torch.float32).numpy().astype("float32")
            expert_arr = torch.empty((0, 4), dtype=torch.float32).numpy().astype("float32")
        np.savez_compressed(
            args.save_failure_data,
            obs=obs_arr,
            stage=stage_arr,
            act=expert_arr,
        )
        print(f"Saved failure relabel buffer to {args.save_failure_data} with {len(obs_arr)} transitions")
    if behavior_logger is not None and args.behavior_log is not None:
        if args.behavior_log_format == "parquet":
            behavior_logger.save_parquet(args.behavior_log)
        else:
            behavior_logger.save_npz(args.behavior_log)
        print(f"Saved behavior log to {args.behavior_log}")


if __name__ == "__main__":
    main()
