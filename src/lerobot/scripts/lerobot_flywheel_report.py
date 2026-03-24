#!/usr/bin/env python

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _md_list(items: dict[str, float]) -> str:
    if not items:
        return "- (none)\n"
    lines = []
    for k in sorted(items.keys()):
        lines.append(f"- `{k}`: {items[k]:+.4f}" if "delta" in k else f"- `{k}`: {items[k]:.4f}")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description="Generate markdown/json summary for flywheel artifacts.")
    parser.add_argument("--eval-json", type=Path, required=True)
    parser.add_argument("--cluster-metadata", type=Path, default=None)
    parser.add_argument("--recovery-metadata", type=Path, default=None)
    parser.add_argument("--stress-profile", type=Path, default=None)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    args = parser.parse_args()

    eval_payload = _load_json(args.eval_json)
    cluster_meta = _load_json(args.cluster_metadata) if args.cluster_metadata else {}
    recovery_meta = _load_json(args.recovery_metadata) if args.recovery_metadata else {}
    stress_profile = _load_json(args.stress_profile) if args.stress_profile else {}
    selected_cluster_ids = [int(x) for x in eval_payload.get("cluster_ids", [])]

    report = {
        "before_metrics": eval_payload.get("before_metrics", {}),
        "after_metrics": eval_payload.get("after_metrics", {}),
        "delta": eval_payload.get("delta", {}),
        "cluster_pre_metrics": eval_payload.get("cluster_pre_metrics", {}),
        "cluster_post_metrics": eval_payload.get("cluster_post_metrics", {}),
        "cluster_delta": eval_payload.get("cluster_delta", {}),
        "selected_cluster_ids": selected_cluster_ids,
        "cluster_selection": eval_payload.get("cluster_selection", "explicit"),
        "hardest_k_clusters": eval_payload.get("hardest_k_clusters", None),
        "cluster_metadata": cluster_meta.get("clusters", []),
        "failure_cluster_thresholds": cluster_meta.get("failure_cluster_thresholds", {}),
        "stress_profile": stress_profile,
        "recovery_metadata": recovery_meta,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    md = []
    md.append("# Flywheel Summary Report\n")
    md.append("## Stress Profile\n")
    if report["stress_profile"]:
        sp = report["stress_profile"]
        md.append(
            f"- state_randomization={sp.get('state_randomization_level', 'none')}, "
            f"object_offset_scale={float(sp.get('object_offset_scale', 0.0)):.3f}, "
            f"action_noise_std={float(sp.get('action_noise_std', 0.0)):.3f}, "
            f"sensor_noise_std={float(sp.get('sensor_noise_std', 0.0)):.3f}, "
            f"base_degrade_scale={float(sp.get('base_degrade_scale', 0.0)):.3f}"
        )
    else:
        md.append("- (none)")
    md.append("\n## Key Metrics\n")
    for metric_key in ["recovery_rate", "robustness_score"]:
        b = float(report["before_metrics"].get(metric_key, 0.0))
        a = float(report["after_metrics"].get(metric_key, 0.0))
        d = a - b
        md.append(f"- `{metric_key}`: {b:.4f} -> {a:.4f} (`delta={d:+.4f}`)")
    md.append("\n## Task Success Pre/Post\n")
    for key, val in sorted(report["before_metrics"].items()):
        after = report["after_metrics"].get(key, 0.0)
        d = report["delta"].get(key, 0.0)
        md.append(f"- `{key}`: {float(val):.4f} -> {float(after):.4f} (`delta={float(d):+.4f}`)")
    md.append("\n## Cluster Pre/Post\n")
    if report["cluster_pre_metrics"]:
        all_keys = sorted(set(report["cluster_pre_metrics"]) | set(report["cluster_post_metrics"]))
        for key in all_keys:
            b = float(report["cluster_pre_metrics"].get(key, 0.0))
            a = float(report["cluster_post_metrics"].get(key, 0.0))
            d = float(report["cluster_delta"].get(key, 0.0))
            md.append(f"- `{key}`: {b:.4f} -> {a:.4f} (`delta={d:+.4f}`)")
    else:
        md.append("- (none)")
    md.append("\n## Cluster Labels\n")
    if report["cluster_metadata"]:
        selected = set(report["selected_cluster_ids"])
        for c in report["cluster_metadata"]:
            selected_tag = "selected" if int(c["cluster_id"]) in selected else "not-selected"
            failure_tag = "failure-cluster" if bool(c.get("is_failure_cluster", False)) else "nominal-cluster"
            md.append(
                f"- `cluster_{c['cluster_id']}` ({c['count']}): {c.get('auto_label', 'unknown')} | "
                f"task={c.get('dominant_task', 'unknown')} stage={c.get('typical_stage_id', -1)} "
                f"mean_u={float(c.get('mean_uncertainty', 0.0)):.4f} "
                f"hardness={float(c.get('hardness_score', 0.0)):.4f} [{failure_tag}, {selected_tag}]"
            )
    else:
        md.append("- (none)")
    md.append("\n## Cluster Selection Rationale\n")
    md.append(
        f"- selection_mode={report.get('cluster_selection', 'explicit')}, "
        f"selected_cluster_ids={report.get('selected_cluster_ids', [])}, "
        f"hardest_k={report.get('hardest_k_clusters', None)}"
    )
    if report.get("failure_cluster_thresholds"):
        thr = report["failure_cluster_thresholds"]
        md.append(
            f"- hardness_threshold={float(thr.get('hardness_threshold', 0.0)):.4f}, "
            f"quantile={float(thr.get('hardness_quantile', 0.0)):.2f}"
        )
    md.append("\n## Recovery Guardrails\n")
    if report["recovery_metadata"]:
        rm = report["recovery_metadata"]
        md.append(
            f"- nominal validation samples={rm.get('nominal_val_samples', 0)}, "
            f"best nominal val loss={float(rm.get('best_nominal_val_loss', 0.0)):.6f}"
        )
        md.append(
            f"- validate_every={rm.get('validate_every', 0)}, "
            f"drop_tolerance={float(rm.get('nominal_drop_tolerance', 0.0)):.3f}, "
            f"lr_backoff_factor={float(rm.get('lr_backoff_factor', 0.0)):.3f}"
        )
    else:
        md.append("- (none)")
    args.output_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Saved flywheel report json={args.output_json} md={args.output_md}")


if __name__ == "__main__":
    main()
