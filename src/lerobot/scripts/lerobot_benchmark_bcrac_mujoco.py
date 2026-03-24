#!/usr/bin/env python

from __future__ import annotations

import argparse
from pathlib import Path

import metaworld
import numpy as np
import torch
from metaworld.policies import SawyerCoffeePushV3Policy, SawyerDrawerOpenV3Policy

from lerobot.analysis.behavior_logger import BehaviorEpisodeLogger
from lerobot.policies.bcrac.modeling_bcrac import BCRACPolicy
from lerobot.utils.constants import OBS_ENV_STATE, OBS_STATE
from lerobot.utils.safety_envelope import SafetyEnvelopeConfig, SafetyFilterState, apply_safety_envelope


def _make_env(task_name: str, camera_name: str):
    mt1 = metaworld.MT1(task_name, seed=42)
    env = mt1.train_classes[task_name](render_mode="rgb_array", camera_name=camera_name)
    env.set_task(mt1.train_tasks[0])
    env._freeze_rand_vec = False
    return env


def _apply_initial_stress(
    env,
    obs: np.ndarray,
    *,
    task_name: str,
    state_randomization_level: str,
    object_offset_scale: float,
    rng: np.random.Generator,
) -> np.ndarray:
    if state_randomization_level == "none":
        return obs
    warmup_steps = 4 if state_randomization_level == "medium" else 10
    curr_obs = obs
    for _ in range(warmup_steps):
        act = rng.normal(0.0, 0.25 if state_randomization_level == "medium" else 0.45, size=(4,)).astype(np.float32)
        if curr_obs.shape[0] >= 7:
            ee = curr_obs[:3]
            obj = curr_obs[4:7]
            vec = obj - ee
            n = float(np.linalg.norm(vec) + 1e-8)
            away = -vec / n
            act[:3] += (away * float(object_offset_scale)).astype(np.float32)
        # Keep gripper mostly open during stress warmup to avoid accidental early success.
        act[3] = -1.0 if "push" in task_name else float(np.clip(act[3], -1.0, 1.0))
        act = np.clip(act, -1.0, 1.0)
        next_obs, _, terminated, truncated, _ = env.step(act)
        curr_obs = next_obs
        if terminated or truncated:
            curr_obs, _ = env.reset()
            break
    return curr_obs


def _rollout_single(
    policy: BCRACPolicy,
    env,
    stage_id: int,
    max_steps: int,
    realtime: bool,
    frame_dt: float,
    save_failed: bool,
    safety_cfg: SafetyEnvelopeConfig,
    action_noise_std: float,
    rng: np.random.Generator,
    display_flip_vertical: bool,
    display_flip_horizontal: bool,
    behavior_logger: BehaviorEpisodeLogger | None,
    episode_id: int,
    task_name: str,
    expert_policy=None,
    cv2_mod=None,
    state_randomization_level: str = "none",
    object_offset_scale: float = 0.0,
    sensor_noise_std: float = 0.0,
    base_degrade_scale: float = 0.0,
    mid_episode_disturbance_prob: float = 0.0,
    mid_episode_disturbance_mag: float = 0.3,
):
    obs, _ = env.reset()
    obs = _apply_initial_stress(
        env,
        obs,
        task_name=task_name,
        state_randomization_level=state_randomization_level,
        object_offset_scale=object_offset_scale,
        rng=rng,
    )
    done = False
    ep_reward = 0.0
    success = False
    was_failing = False
    recovered = False
    f_obs: list[np.ndarray] = []
    f_stage: list[np.ndarray] = []
    f_act: list[np.ndarray] = []
    safety_state = SafetyFilterState()
    clip_events = 0
    clip_total = 0

    step_idx = 0
    while not done:
        obs_for_policy = obs.astype(np.float32).copy()
        if sensor_noise_std > 0.0:
            obs_for_policy = obs_for_policy + rng.normal(
                0.0, sensor_noise_std, size=obs_for_policy.shape
            ).astype(np.float32)
        state = torch.from_numpy(obs_for_policy).unsqueeze(0)
        stage = torch.tensor([[float(stage_id)]], dtype=torch.float32)
        with torch.no_grad():
            action_out = policy.select_action(
                {
                    OBS_STATE: state.to(policy.config.device),
                    OBS_ENV_STATE: stage.to(policy.config.device),
                },
                return_debug=True,
            )
        action_t, debug = action_out
        action = action_t.squeeze(0).detach().cpu().numpy()
        if base_degrade_scale > 0.0:
            s = float(np.clip(base_degrade_scale, 0.0, 1.0))
            random_component = rng.normal(0.0, 0.35, size=action.shape).astype(np.float32)
            action = (1.0 - s) * action + s * random_component
            action = np.clip(action, -1.0, 1.0)
        if mid_episode_disturbance_prob > 0.0 and step_idx > 10 and rng.random() < mid_episode_disturbance_prob:
            disturb = rng.normal(0.0, mid_episode_disturbance_mag, size=action.shape).astype(np.float32)
            action = np.clip(action + disturb, -1.0, 1.0)
        if action_noise_std > 0.0:
            action = action + rng.normal(0.0, action_noise_std, size=action.shape).astype(np.float32)
            action = np.clip(action, -1.0, 1.0)
        action, safety_info = apply_safety_envelope(action, obs, safety_cfg, safety_state)
        clip_events += int(safety_info.get("action_clipped", 0.0) > 0.5)
        clip_total += int(round(float(safety_info.get("clip_count", 0.0))))

        next_obs, reward, terminated, truncated, info = env.step(action)
        if realtime:
            frame = env.render()
            if frame is not None:
                if display_flip_vertical:
                    frame = np.flip(frame, axis=0)
                if display_flip_horizontal:
                    frame = np.flip(frame, axis=1)
                cv2_mod.imshow(f"BCRAC Benchmark Stage {stage_id}", cv2_mod.cvtColor(frame, cv2_mod.COLOR_RGB2BGR))
                if cv2_mod.waitKey(1) & 0xFF == ord("q"):
                    terminated = True
            # Keep update rate stable for human-readable real-time playback.
            import time

            time.sleep(max(0.0, frame_dt))
        ep_reward += float(reward)
        current_success = bool(info.get("success", 0))
        if not current_success and step_idx > 5:
            was_failing = True
        if was_failing and current_success:
            recovered = True
        success = current_success
        done = terminated or truncated or success or (len(f_obs) >= max_steps - 1)

        if save_failed and expert_policy is not None:
            expert_action = expert_policy.get_action(obs).astype(np.float32)
            f_obs.append(obs.astype(np.float32))
            f_stage.append(np.array([float(stage_id)], dtype=np.float32))
            f_act.append(expert_action)
        if behavior_logger is not None:
            behavior_logger.log_step(
                obs=obs.astype(np.float32),
                act=action.astype(np.float32),
                base_action=debug["base_action"].squeeze(0).detach().cpu().numpy(),
                residual_action=debug["residual_action"].squeeze(0).detach().cpu().numpy(),
                final_action=debug["final_action"].squeeze(0).detach().cpu().numpy(),
                reward=float(reward),
                done=done,
                stage_id=stage_id,
                uncertainty=float(debug["uncertainty"].mean().item()),
                gate_uncertainty=float(debug["uncertainty_gate"].mean().item()),
                gate_switch=float(debug["switch_prob"].mean().item()),
                residual_on=bool(debug["residual_on"].mean().item() > 0.5),
                success=bool(info.get("success", 0)),
                failure_reason="" if bool(info.get("success", 0)) else "task_not_solved",
                episode_id=episode_id,
                task_name=task_name,
                step_idx=step_idx,
                action_clipped=bool(safety_info.get("action_clipped", 0.0) > 0.5),
                clip_count=int(round(float(safety_info.get("clip_count", 0.0)))),
            )
        step_idx += 1
        obs = next_obs

    ep_info = {"was_failing": was_failing, "recovered": recovered}
    if success:
        return ep_reward, True, [], [], [], clip_events, clip_total, ep_info
    return ep_reward, False, f_obs, f_stage, f_act, clip_events, clip_total, ep_info


def _rollout_sequential(
    policy: BCRACPolicy,
    max_steps: int,
    camera_name: str,
    realtime: bool,
    frame_dt: float,
    save_failed: bool,
    safety_cfg: SafetyEnvelopeConfig,
    action_noise_std: float,
    rng: np.random.Generator,
    display_flip_vertical: bool,
    display_flip_horizontal: bool,
    behavior_logger: BehaviorEpisodeLogger | None,
    episode_id: int,
    cv2_mod=None,
    state_randomization_level: str = "none",
    object_offset_scale: float = 0.0,
    sensor_noise_std: float = 0.0,
    base_degrade_scale: float = 0.0,
    mid_episode_disturbance_prob: float = 0.0,
    mid_episode_disturbance_mag: float = 0.3,
):
    env_push = _make_env("coffee-push-v3", camera_name)
    env_drawer = _make_env("drawer-open-v3", camera_name)
    expert_push = SawyerCoffeePushV3Policy()
    expert_drawer = SawyerDrawerOpenV3Policy()

    reward_1, succ_1, f_obs_1, f_stage_1, f_act_1, clip_events_1, clip_total_1, info_1 = _rollout_single(
        policy,
        env_push,
        stage_id=0,
        max_steps=max_steps,
        realtime=realtime,
        frame_dt=frame_dt,
        save_failed=save_failed,
        safety_cfg=safety_cfg,
        action_noise_std=action_noise_std,
        rng=rng,
        display_flip_vertical=display_flip_vertical,
        display_flip_horizontal=display_flip_horizontal,
        behavior_logger=behavior_logger,
        episode_id=episode_id,
        task_name="coffee-push-v3",
        expert_policy=expert_push,
        cv2_mod=cv2_mod,
        state_randomization_level=state_randomization_level,
        object_offset_scale=object_offset_scale,
        sensor_noise_std=sensor_noise_std,
        base_degrade_scale=base_degrade_scale,
        mid_episode_disturbance_prob=mid_episode_disturbance_prob,
        mid_episode_disturbance_mag=mid_episode_disturbance_mag,
    )
    reward_2, succ_2, f_obs_2, f_stage_2, f_act_2, clip_events_2, clip_total_2, info_2 = _rollout_single(
        policy,
        env_drawer,
        stage_id=1,
        max_steps=max_steps,
        realtime=realtime,
        frame_dt=frame_dt,
        save_failed=save_failed,
        safety_cfg=safety_cfg,
        action_noise_std=action_noise_std,
        rng=rng,
        display_flip_vertical=display_flip_vertical,
        display_flip_horizontal=display_flip_horizontal,
        behavior_logger=behavior_logger,
        episode_id=episode_id,
        task_name="drawer-open-v3",
        expert_policy=expert_drawer,
        cv2_mod=cv2_mod,
        state_randomization_level=state_randomization_level,
        object_offset_scale=object_offset_scale,
        sensor_noise_std=sensor_noise_std,
        base_degrade_scale=base_degrade_scale,
        mid_episode_disturbance_prob=mid_episode_disturbance_prob,
        mid_episode_disturbance_mag=mid_episode_disturbance_mag,
    )
    env_push.close()
    env_drawer.close()
    merged_info = {
        "was_failing": info_1["was_failing"] or info_2["was_failing"],
        "recovered": info_1["recovered"] or info_2["recovered"],
    }
    return (
        reward_1 + reward_2,
        (succ_1 and succ_2),
        (f_obs_1 + f_obs_2),
        (f_stage_1 + f_stage_2),
        (f_act_1 + f_act_2),
        clip_events_1 + clip_events_2,
        clip_total_1 + clip_total_2,
        merged_info,
    )


def main():
    parser = argparse.ArgumentParser(description="Benchmark BCRAC on simple MuJoCo/MetaWorld tasks.")
    parser.add_argument("--policy-path", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--max-steps", type=int, default=250)
    parser.add_argument("--camera-name", type=str, default="corner2")
    parser.add_argument("--save-failure-data", type=Path, default=None)
    parser.add_argument("--realtime", action="store_true")
    parser.add_argument("--fps", type=int, default=20)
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
    parser.add_argument("--state-randomization-level", choices=["none", "medium", "aggressive"], default="none")
    parser.add_argument("--object-offset-scale", type=float, default=0.0)
    parser.add_argument("--sensor-noise-std", type=float, default=0.0)
    parser.add_argument("--base-degrade-scale", type=float, default=0.0)
    parser.add_argument("--mid-episode-disturbance-prob", type=float, default=0.0)
    parser.add_argument("--mid-episode-disturbance-mag", type=float, default=0.3)
    args = parser.parse_args()
    frame_dt = 1.0 / max(1, args.fps)
    rng = np.random.default_rng(args.noise_seed)
    cv2 = None
    if args.realtime:
        import cv2 as _cv2

        cv2 = _cv2

    policy = BCRACPolicy.from_pretrained(args.policy_path)
    if args.residual_ensemble_window is not None:
        policy.config.use_temporal_ensemble = args.residual_ensemble_window > 1
        policy.config.temporal_window = args.residual_ensemble_window
    if args.residual_ensemble_alpha is not None:
        policy.config.temporal_ema_alpha = args.residual_ensemble_alpha
    policy.eval()
    safety_cfg = SafetyEnvelopeConfig(
        enabled=args.safety_filter,
        max_delta=args.safety_max_delta,
        obstacle_threshold=args.safety_obstacle_threshold,
        obstacle_pushback_gain=args.safety_obstacle_gain,
        enable_obstacle_check=not args.disable_obstacle_check,
    )

    # Task 1: contact-rich push (single-stage)
    push_success = 0
    push_rewards: list[float] = []
    drawer_success = 0
    drawer_rewards: list[float] = []
    seq_success = 0
    seq_rewards: list[float] = []
    fail_obs: list[np.ndarray] = []
    fail_stage: list[np.ndarray] = []
    fail_act: list[np.ndarray] = []
    behavior_logger = BehaviorEpisodeLogger() if args.behavior_log is not None else None
    safety_clip_events = 0
    safety_clip_total = 0
    total_failed = 0
    total_recovered = 0

    env_push = _make_env("coffee-push-v3", args.camera_name)
    env_drawer = _make_env("drawer-open-v3", args.camera_name)
    expert_push = SawyerCoffeePushV3Policy()
    expert_drawer = SawyerDrawerOpenV3Policy()

    for ep in range(args.episodes):
        reward, success, f_obs, f_stage, f_act, clip_events, clip_total, ep_info = _rollout_single(
            policy,
            env_push,
            stage_id=0,
            max_steps=args.max_steps,
            realtime=args.realtime,
            frame_dt=frame_dt,
            save_failed=args.save_failure_data is not None,
            safety_cfg=safety_cfg,
            action_noise_std=args.action_noise_std,
            rng=rng,
            display_flip_vertical=args.display_flip_vertical,
            display_flip_horizontal=args.display_flip_horizontal,
            behavior_logger=behavior_logger,
            episode_id=ep,
            task_name="coffee-push-v3",
            expert_policy=expert_push,
            cv2_mod=cv2,
            state_randomization_level=args.state_randomization_level,
            object_offset_scale=args.object_offset_scale,
            sensor_noise_std=args.sensor_noise_std,
            base_degrade_scale=args.base_degrade_scale,
            mid_episode_disturbance_prob=args.mid_episode_disturbance_prob,
            mid_episode_disturbance_mag=args.mid_episode_disturbance_mag,
        )
        push_rewards.append(reward)
        push_success += int(success)
        safety_clip_events += clip_events
        safety_clip_total += clip_total
        if not success:
            fail_obs.extend(f_obs)
            fail_stage.extend(f_stage)
            fail_act.extend(f_act)
            total_failed += 1
        if ep_info.get("recovered", False):
            total_recovered += 1
        print(f"[push] episode={ep} reward={reward:.2f} success={success} recovered={ep_info.get('recovered', False)}")

    for ep in range(args.episodes):
        reward, success, f_obs, f_stage, f_act, clip_events, clip_total, ep_info = _rollout_single(
            policy,
            env_drawer,
            stage_id=1,
            max_steps=args.max_steps,
            realtime=args.realtime,
            frame_dt=frame_dt,
            save_failed=args.save_failure_data is not None,
            safety_cfg=safety_cfg,
            action_noise_std=args.action_noise_std,
            rng=rng,
            display_flip_vertical=args.display_flip_vertical,
            display_flip_horizontal=args.display_flip_horizontal,
            behavior_logger=behavior_logger,
            episode_id=args.episodes + ep,
            task_name="drawer-open-v3",
            expert_policy=expert_drawer,
            cv2_mod=cv2,
            state_randomization_level=args.state_randomization_level,
            object_offset_scale=args.object_offset_scale,
            sensor_noise_std=args.sensor_noise_std,
            base_degrade_scale=args.base_degrade_scale,
            mid_episode_disturbance_prob=args.mid_episode_disturbance_prob,
            mid_episode_disturbance_mag=args.mid_episode_disturbance_mag,
        )
        drawer_rewards.append(reward)
        drawer_success += int(success)
        safety_clip_events += clip_events
        safety_clip_total += clip_total
        if not success:
            fail_obs.extend(f_obs)
            fail_stage.extend(f_stage)
            fail_act.extend(f_act)
            total_failed += 1
        if ep_info.get("recovered", False):
            total_recovered += 1
        print(f"[drawer_open] episode={ep} reward={reward:.2f} success={success} recovered={ep_info.get('recovered', False)}")

    env_push.close()
    env_drawer.close()

    # Task 3: sequential benchmark (push then drawer-open)
    for ep in range(args.episodes):
        reward, success, f_obs, f_stage, f_act, clip_events, clip_total, ep_info = _rollout_sequential(
            policy,
            max_steps=args.max_steps,
            camera_name=args.camera_name,
            realtime=args.realtime,
            frame_dt=frame_dt,
            save_failed=args.save_failure_data is not None,
            safety_cfg=safety_cfg,
            action_noise_std=args.action_noise_std,
            rng=rng,
            display_flip_vertical=args.display_flip_vertical,
            display_flip_horizontal=args.display_flip_horizontal,
            behavior_logger=behavior_logger,
            episode_id=2 * args.episodes + ep,
            cv2_mod=cv2,
            state_randomization_level=args.state_randomization_level,
            object_offset_scale=args.object_offset_scale,
            sensor_noise_std=args.sensor_noise_std,
            base_degrade_scale=args.base_degrade_scale,
            mid_episode_disturbance_prob=args.mid_episode_disturbance_prob,
            mid_episode_disturbance_mag=args.mid_episode_disturbance_mag,
        )
        seq_rewards.append(reward)
        seq_success += int(success)
        safety_clip_events += clip_events
        safety_clip_total += clip_total
        if not success:
            fail_obs.extend(f_obs)
            fail_stage.extend(f_stage)
            fail_act.extend(f_act)
            total_failed += 1
        if ep_info.get("recovered", False):
            total_recovered += 1
        print(f"[sequential_push_then_drawer] episode={ep} reward={reward:.2f} success={success} recovered={ep_info.get('recovered', False)}")

    print(f"push_success_rate={push_success / max(1, args.episodes):.3f} avg_reward={float(np.mean(push_rewards)):.2f}")
    print(
        f"drawer_success_rate={drawer_success / max(1, args.episodes):.3f} avg_reward={float(np.mean(drawer_rewards)):.2f}"
    )
    print(f"sequential_success_rate={seq_success / max(1, args.episodes):.3f} avg_reward={float(np.mean(seq_rewards)):.2f}")
    recovery_rate = total_recovered / max(1, total_failed)
    print(
        f"safety_clip_event_rate={safety_clip_events / max(1, 3 * args.episodes):.3f} "
        f"total_clip_count={safety_clip_total}"
    )
    print(
        f"recovery_rate={recovery_rate:.3f} "
        f"failed_episodes={total_failed} recovered_episodes={total_recovered}"
    )
    print(
        f"robustness_score={1.0 - (total_failed / max(1, 3 * args.episodes)):.3f}"
    )

    if args.save_failure_data is not None:
        args.save_failure_data.parent.mkdir(parents=True, exist_ok=True)
        if fail_obs:
            obs_arr = np.asarray(fail_obs, dtype=np.float32)
            stage_arr = np.asarray(fail_stage, dtype=np.float32)
            act_arr = np.asarray(fail_act, dtype=np.float32)
        else:
            obs_arr = np.empty((0, 0), dtype=np.float32)
            stage_arr = np.empty((0, 1), dtype=np.float32)
            act_arr = np.empty((0, 4), dtype=np.float32)
        np.savez_compressed(args.save_failure_data, obs=obs_arr, stage=stage_arr, act=act_arr)
        print(f"Saved benchmark failure relabel data to {args.save_failure_data} with {len(obs_arr)} transitions")
    if behavior_logger is not None and args.behavior_log is not None:
        if args.behavior_log_format == "parquet":
            behavior_logger.save_parquet(args.behavior_log)
        else:
            behavior_logger.save_npz(args.behavior_log)
        print(f"Saved behavior log to {args.behavior_log}")
    if cv2 is not None:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
