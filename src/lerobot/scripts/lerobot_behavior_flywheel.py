#!/usr/bin/env python

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from shutil import which
from pathlib import Path


def _resolve_exec(name: str) -> str:
    workspace_local = Path.cwd() / ".venv" / "bin" / name
    if workspace_local.exists():
        return str(workspace_local)
    hit = which(name)
    if hit:
        return hit
    local = Path(sys.executable).resolve().parent / name
    if local.exists():
        return str(local)
    return name


def _run(cmd: list[str], cwd: Path) -> None:
    resolved = [cmd[0], *cmd[1:]]
    resolved[0] = _resolve_exec(resolved[0])
    print(f"[flywheel] running: {' '.join(resolved)}")
    proc = subprocess.run(resolved, cwd=cwd, check=False, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed with code {proc.returncode}: {' '.join(resolved)}")


def _apply_config(args: argparse.Namespace) -> argparse.Namespace:
    if args.config is None:
        return args
    if args.config.suffix.lower() in {".yaml", ".yml"}:
        try:
            import yaml
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError("YAML config requested but PyYAML is not installed.") from exc
        cfg = yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}
    else:
        cfg = json.loads(args.config.read_text(encoding="utf-8"))
    provided_flags = {
        token[2:].replace("-", "_")
        for token in sys.argv[1:]
        if token.startswith("--")
    }
    for key, value in cfg.items():
        if hasattr(args, key) and key not in provided_flags:
            setattr(args, key, value)
    path_keys = {
        "base_policy",
        "base_data",
        "workdir",
        "config",
        "report_json",
        "report_md",
    }
    for k in path_keys:
        v = getattr(args, k, None)
        if isinstance(v, str):
            setattr(args, k, Path(v))
    return args


def main():
    parser = argparse.ArgumentParser(description="End-to-end BCRAC behavior flywheel runner.")
    parser.add_argument("--base-policy", type=Path, required=False, default=None)
    parser.add_argument("--base-data", type=Path, required=False, default=None)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--workdir", type=Path, default=Path("outputs/research/flywheel_run"))
    parser.add_argument("--suite", choices=["mujoco_benchmark", "pour_proxy"], default="mujoco_benchmark")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--cluster-ids", type=str, default="0")
    parser.add_argument("--n-clusters", type=int, default=8)
    parser.add_argument("--finetune-steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--device", type=str, default="mps")
    parser.add_argument("--realtime", action="store_true")
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--action-noise-std", type=float, default=0.0)
    parser.add_argument("--sensor-noise-std", type=float, default=0.0)
    parser.add_argument("--state-randomization-level", choices=["none", "medium", "aggressive"], default="none")
    parser.add_argument("--object-offset-scale", type=float, default=0.0)
    parser.add_argument("--base-degrade-scale", type=float, default=0.0)
    parser.add_argument("--mid-episode-disturbance-prob", type=float, default=0.0)
    parser.add_argument("--mid-episode-disturbance-mag", type=float, default=0.3)
    parser.add_argument("--cluster-selection", choices=["explicit", "hardest"], default="explicit")
    parser.add_argument("--hardest-k-clusters", type=int, default=2)
    parser.add_argument("--display-flip-vertical", action="store_true")
    parser.add_argument("--display-flip-horizontal", action="store_true")
    parser.add_argument("--behavior-log-format", choices=["npz", "parquet"], default="npz")
    parser.add_argument("--noise-seed", type=int, default=123)
    parser.add_argument("--report-json", type=Path, default=None)
    parser.add_argument("--report-md", type=Path, default=None)
    parser.add_argument("--skip-rollout", action="store_true")
    parser.add_argument("--skip-mining", action="store_true")
    parser.add_argument("--skip-finetune", action="store_true")
    parser.add_argument("--skip-plots", action="store_true")
    args = _apply_config(parser.parse_args())
    if args.base_policy is None:
        raise ValueError("Missing required `base_policy` (set via --base-policy or config file).")
    if args.base_data is None:
        raise ValueError("Missing required `base_data` (set via --base-data or config file).")

    cwd = Path.cwd()
    args.workdir.mkdir(parents=True, exist_ok=True)
    behavior_log = args.workdir / ("behavior_log.parquet" if args.behavior_log_format == "parquet" else "behavior_log.npz")
    fail_buffer = args.workdir / "failure_buffer.npz"
    mine_dir = args.workdir / "failure_mining"
    assignments = mine_dir / "failure_cluster_assignments.npz"
    cluster_metadata = mine_dir / "cluster_metadata.json"
    cluster_dataset = args.workdir / "cluster_dataset.npz"
    output_policy = args.workdir / "policy_after_flywheel"
    recovery_metadata = args.workdir / "recovery_metadata.json"
    eval_json = args.workdir / "pre_post_eval.json"
    report_json = args.report_json or (args.workdir / "flywheel_report.json")
    report_md = args.report_md or (args.workdir / "flywheel_report.md")
    stress_profile = args.workdir / "stress_profile.json"
    (args.workdir / "resolved_config.json").write_text(json.dumps(vars(args), indent=2, default=str), encoding="utf-8")
    stress_profile.write_text(
        json.dumps(
            {
                "state_randomization_level": args.state_randomization_level,
                "object_offset_scale": float(args.object_offset_scale),
                "action_noise_std": float(args.action_noise_std),
                "sensor_noise_std": float(args.sensor_noise_std),
                "base_degrade_scale": float(args.base_degrade_scale),
                "mid_episode_disturbance_prob": float(args.mid_episode_disturbance_prob),
                "mid_episode_disturbance_mag": float(args.mid_episode_disturbance_mag),
                "noise_seed": int(args.noise_seed),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    if not args.skip_rollout:
        if args.suite == "mujoco_benchmark":
            rollout_cmd = [
                "lerobot-benchmark-bcrac-mujoco",
                "--policy-path",
                str(args.base_policy),
                "--episodes",
                str(args.episodes),
                "--max-steps",
                "250",
                "--save-failure-data",
                str(fail_buffer),
                "--behavior-log",
                str(behavior_log),
                "--behavior-log-format",
                args.behavior_log_format,
                "--noise-seed",
                str(args.noise_seed),
            ]
            if args.realtime:
                rollout_cmd.extend(["--realtime", "--fps", str(args.fps)])
            if args.action_noise_std > 0.0:
                rollout_cmd.extend(["--action-noise-std", str(args.action_noise_std)])
            if args.sensor_noise_std > 0.0:
                rollout_cmd.extend(["--sensor-noise-std", str(args.sensor_noise_std)])
            if args.state_randomization_level != "none":
                rollout_cmd.extend(["--state-randomization-level", args.state_randomization_level])
            if args.object_offset_scale != 0.0:
                rollout_cmd.extend(["--object-offset-scale", str(args.object_offset_scale)])
            if args.base_degrade_scale > 0.0:
                rollout_cmd.extend(["--base-degrade-scale", str(args.base_degrade_scale)])
            if args.mid_episode_disturbance_prob > 0.0:
                rollout_cmd.extend(["--mid-episode-disturbance-prob", str(args.mid_episode_disturbance_prob)])
                rollout_cmd.extend(["--mid-episode-disturbance-mag", str(args.mid_episode_disturbance_mag)])
            if args.display_flip_vertical:
                rollout_cmd.append("--display-flip-vertical")
            if args.display_flip_horizontal:
                rollout_cmd.append("--display-flip-horizontal")
            _run(
                rollout_cmd,
                cwd,
            )
        else:
            rollout_cmd = [
                "lerobot-eval-bcrac",
                "--policy-path",
                str(args.base_policy),
                "--episodes",
                str(args.episodes),
                "--save-failure-data",
                str(fail_buffer),
                "--behavior-log",
                str(behavior_log),
                "--behavior-log-format",
                args.behavior_log_format,
                "--noise-seed",
                str(args.noise_seed),
            ]
            if args.realtime:
                rollout_cmd.extend(["--realtime", "--fps", str(args.fps)])
            if args.action_noise_std > 0.0:
                rollout_cmd.extend(["--action-noise-std", str(args.action_noise_std)])
            if args.display_flip_vertical:
                rollout_cmd.append("--display-flip-vertical")
            if args.display_flip_horizontal:
                rollout_cmd.append("--display-flip-horizontal")
            _run(
                rollout_cmd,
                cwd,
            )

    if not args.skip_mining:
        _run(
            [
                "lerobot-failure-miner",
                "--log-path",
                str(behavior_log),
                "--out-dir",
                str(mine_dir),
                "--n-clusters",
                str(args.n_clusters),
            ],
            cwd,
        )
        _run(
            [
                "lerobot-extract-cluster-dataset",
                "--behavior-log",
                str(behavior_log),
                "--cluster-assignments",
                str(assignments),
                "--cluster-ids",
                args.cluster_ids,
                "--out",
                str(cluster_dataset),
            ],
            cwd,
        )

    if not args.skip_finetune:
        _run(
            [
                "lerobot-train-bcrac-recovery",
                "--base-data",
                str(args.base_data),
                "--failure-data",
                str(fail_buffer),
                "--cluster-data",
                str(cluster_dataset),
                "--init-policy",
                str(args.base_policy),
                "--output",
                str(output_policy),
                "--steps",
                str(args.finetune_steps),
                "--batch-size",
                str(args.batch_size),
                "--lr",
                str(args.lr),
                "--device",
                args.device,
                "--metadata-out",
                str(recovery_metadata),
            ],
            cwd,
        )

    after_policy = args.base_policy if args.skip_finetune else output_policy
    eval_cmd = [
        "lerobot-eval-flywheel",
        "--before-policy",
        str(args.base_policy),
        "--after-policy",
        str(after_policy),
        "--suite",
        args.suite,
        "--episodes",
        str(args.episodes),
        "--action-noise-std",
        str(args.action_noise_std),
        "--sensor-noise-std",
        str(args.sensor_noise_std),
        "--state-randomization-level",
        args.state_randomization_level,
        "--object-offset-scale",
        str(args.object_offset_scale),
        "--base-degrade-scale",
        str(args.base_degrade_scale),
        "--mid-episode-disturbance-prob",
        str(args.mid_episode_disturbance_prob),
        "--mid-episode-disturbance-mag",
        str(args.mid_episode_disturbance_mag),
        "--output",
        str(eval_json),
        "--cluster-ids",
        args.cluster_ids,
        "--cluster-selection",
        args.cluster_selection,
        "--hardest-k-clusters",
        str(args.hardest_k_clusters),
        "--cluster-assignments",
        str(assignments),
        "--cluster-metadata",
        str(cluster_metadata),
        "--cluster-source-log",
        str(behavior_log),
        "--behavior-log",
        str(args.workdir / "eval_behavior_log.npz"),
    ]
    _run(eval_cmd, cwd)

    if not args.skip_plots:
        plot_cmd = [
            "lerobot-behavior-plots",
            "--behavior-log",
            str(behavior_log),
            "--cluster-assignments",
            str(assignments),
            "--eval-jsons",
            str(eval_json),
            "--out-dir",
            str(args.workdir / "plots"),
        ]
        try:
            _run(plot_cmd, cwd)
        except RuntimeError as exc:
            print(f"[flywheel] plot generation skipped due to error: {exc}")
    report_cmd = [
        "lerobot-flywheel-report",
        "--eval-json",
        str(eval_json),
        "--cluster-metadata",
        str(cluster_metadata),
        "--recovery-metadata",
        str(recovery_metadata),
        "--stress-profile",
        str(stress_profile),
        "--output-json",
        str(report_json),
        "--output-md",
        str(report_md),
    ]
    _run(report_cmd, cwd)
    print(f"[flywheel] completed. Artifacts in {args.workdir}")


if __name__ == "__main__":
    main()
