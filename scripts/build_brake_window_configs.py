"""Write the brake-window (M2) and adaptive-weight (M3) variants of the Top-32 推理阻力 ∪ 解题结构 ×4 run (M1), with the brake
monitor (M4) on, 1.7B Math-only and Code-only, 4gpu_4c and 8gpu_8c, b256 (2026-12-15).

M1 = top32kl_brake_solve_fixed4_toklog_4gpu_4c_b256.yaml (equal-weight Top-32 RKL, pool = full 推理阻力 ∪ full 解题结构 ×4,
others ×1, mean one per domain; the weighting that showed the gain). Variants extend it and add, per
mopd_verl/domain_gradient/brake_window.py (analysis: analysis/brake-neighborhood-20261215/README.md):
- m1m2:   M2, the 3 positions after each 推理阻力 token that are not pool positions ×4 (Code: anchors inside ``` fences
          open no window).
- m1m3:   M3, the pool weight per domain and step = clip(mean(-A | pool) / mean(-A | other), 1, 4) instead of a fixed 4,
          A = teacher - student log-prob of the sampled token.
- m1m2m3: M2 + M3; the window weight is adapted the same way from its own ratio.
Every variant logs M4 (brake rate, A and entropies around the brake tokens) to metrics and <audit>/brake_monitor.jsonl.
Anchors = full 推理阻力 (Math 65 IDs, Code 54).

4 GPUs: variants extend the M1 file itself. 8 GPUs: there was no 8-GPU M1, so this script also writes
top32kl_brake_solve_fixed4_toklog_8gpu_8c_b256.yaml = the same M1 fields on uniform_top32kl_toklog_8gpu_8c_b256.yaml (the
same-topology M1 reference, launchable), and the 8-GPU variants extend it.

Brake-only family (2026-12-15, author: only 推理阻力 shows the post-token window, so base everything on 推理阻力 alone):
M1 = top32kl_brake_fixed4_toklog_{4gpu_4c,8gpu_8c}_b256.yaml, pool = full 推理阻力 ×4, others ×1, mean one per domain,
on the equal-weight Top-32 parent of that topology, with M4 on (M4 stays on in every file for the audit). Variants
top32kl_brake_{m1m2,m1m3,m1m2m3}_toklog_*.yaml extend it with the same M2 / M3 settings as above; the window skips only
推理阻力 positions (the pool). Run ids q1p7b-<domain>-top32kl-brk-<m1|m1m2|m1m3|m1m2m3>-<4g4c|8g8c>-b256-s42.

Usage: python scripts/build_brake_window_configs.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT / "configs/token_selection/list12_classes.json"
FOLDERS = {"math": ROOT / "configs/token_selection/math/taxonomy", "code": ROOT / "configs/token_selection/code"}
TOPOLOGIES = {"4gpu_4c": "4g4c", "8gpu_8c": "8g8c"}
M1_8GPU_PARENT = "uniform_top32kl_toklog_8gpu_8c_b256.yaml"


def base(topo: str) -> str:
    return f"top32kl_brake_solve_fixed4_toklog_{topo}_b256.yaml"
WINDOW = 3
WEIGHT = 4.0
VARIANTS = {
    "m1m2": (True, False, f"M2: the {WINDOW} positions after each 推理阻力 token that are not pool positions ×{WEIGHT:g}"),
    "m1m3": (False, True, f"M3: pool weight = clip(mean(-A|pool) / mean(-A|other), 1, {WEIGHT:g}) per domain and step"),
    "m1m2m3": (True, True, f"M2 + M3: window of {WINDOW} after each 推理阻力 token; pool and window weights adaptive in [1, {WEIGHT:g}]"),
}


def brake(domain: str) -> list[int]:
    return sorted(json.loads(RECORD.read_text())["domains"][domain]["full_classes"]["brake"]["ids"])


def wrap(ids: list[int], indent: str = "      ", width: int = 118) -> str:
    lines, line = [], ""
    for i, value in enumerate(ids):
        piece = f"{value}" + (", " if i < len(ids) - 1 else "")
        if len(indent) + len(line) + len(piece.rstrip()) > width:
            lines.append(indent + line.rstrip()); line = ""
        line += piece
    lines.append(indent + line.rstrip())
    return "\n".join(lines).lstrip()


def pool(domain: str) -> list[int]:
    full = json.loads(RECORD.read_text())["domains"][domain]["full_classes"]
    return sorted(set(full["brake"]["ids"]) | set(full["solve"]["ids"]))


def names(domain: str, run: str) -> list[str]:
    return [
        f"  output_dir: audit/{run}",
        "paper_eval:",
        f"  output_dir: eval_outputs/paper_suite/{run}",
        "huggingface_checkpoint:",
        f"  path_prefix: checkpoints/{domain}/{run}",
        "trainer:",
        f"  experiment_name: {run}",
        f"  default_local_dir: checkpoints/MOPD/{run}",
    ]


def render_m1_8gpu(domain: str) -> str:
    """M1 on 8 colocated GPUs: the audit fields of the 4-GPU M1 file on the 8-GPU equal-weight Top-32 parent."""

    ids = pool(domain)
    run = f"q1p7b-{domain}-top32kl-bs100-fixed4-8g8c-b256-s42"
    lines = [
        f"# Qwen3-1.7B {domain}-only equal-weight Top-32 RKL OPD with 推理阻力 ∪ 解题结构 up-weighted ×4, mean one per domain (M1),",
        "# 8 colocated GPUs, global batch 256, seed 42, 60 steps. Same audit fields as "
        f"{base('4gpu_4c')} (the run that",
        f"# showed the gain) on {M1_8GPU_PARENT}; 8-GPU M1 reference for the brake-window variants. Pool {len(ids)} IDs.",
        "# Written by scripts/build_brake_window_configs.py; do not edit by hand.",
        f"extends: {M1_8GPU_PARENT}",
        "runtime:",
        f"  wandb_run_id: {run}",
        "  wandb_resume: never",
        "audit:",
        "  control_token_loss_weighting_enabled: true",
        "  control_token_online_selection_enabled: false",
        "  control_token_normalize_per_domain: true",
        "  control_token_phase_gate_enabled: false",
        "  control_token_span_weighting_enabled: false",
        "  control_token_speed_weighting_enabled: false",
        "  control_token_ids: []",
        "  domain_control_token_ids:",
        f"    {domain}: [{wrap(ids)}]",
        "  control_token_loss_weight: 4.0",
        "  control_token_other_weight: 1.0",
        *names(domain, run),
    ]
    return "\n".join(lines) + "\n"


def render(domain: str, tag: str, topo: str = "4gpu_4c") -> str:
    window, adaptive, what = VARIANTS[tag]
    gpus = int(topo.split("gpu")[0])
    run = f"q1p7b-{domain}-top32kl-bs100-{tag}-{TOPOLOGIES[topo]}-b256-s42"  # W&B ids are capped at 64 characters
    anchors = brake(domain)
    lines = [
        f"# Qwen3-1.7B {domain}-only Top-32 RKL OPD, 推理阻力 ∪ 解题结构 ×4 (M1, mean one), plus {what}.",
        "# M4 brake monitor on (metrics brake_monitor/*, <audit>/brake_monitor.jsonl). Anchors = full 推理阻力 "
        f"({len(anchors)} IDs).",
        f"# Identical to {base(topo)} except the fields below and the run names. {gpus} colocated GPUs, batch 256, seed 42,"
        " 60 steps.",
        "# Logic: mopd_verl/domain_gradient/brake_window.py; analysis/brake-neighborhood-20261215/README.md.",
        "# Written by scripts/build_brake_window_configs.py; do not edit by hand.",
        f"extends: {base(topo)}",
        "runtime:",
        f"  wandb_run_id: {run}",
        "  wandb_resume: never",
        "audit:",
        "  brake_monitor_enabled: true",
        "  domain_brake_window_anchor_token_ids:",
        f"    {domain}: [{wrap(anchors)}]",
        f"  brake_window_enabled: {str(window).lower()}",
    ]
    if window:
        lines += [f"  brake_window_length: {WINDOW}", f"  brake_window_weight: {WEIGHT}",
                  f"  brake_window_prose_only: {str(domain == 'code').lower()}"]
    lines.append(f"  adaptive_control_weight_enabled: {str(adaptive).lower()}")
    if adaptive:
        lines += ["  adaptive_control_weight_min: 1.0", f"  adaptive_control_weight_max: {WEIGHT}"]
    lines += names(domain, run)
    return "\n".join(lines) + "\n"


UNIFORM_PARENT = {"4gpu_4c": "uniform_top32kl_toklog_4gpu_4c_b256.yaml", "8gpu_8c": M1_8GPU_PARENT}


def brake_base(topo: str) -> str:
    return f"top32kl_brake_fixed4_toklog_{topo}_b256.yaml"


def brake_run(domain: str, tag: str, topo: str) -> str:
    return f"q1p7b-{domain}-top32kl-brk-{tag}-{TOPOLOGIES[topo]}-b256-s42"


def window_fields(domain: str, window: bool, adaptive: bool) -> list[str]:
    lines = [f"  brake_window_enabled: {str(window).lower()}"]
    if window:
        lines += [f"  brake_window_length: {WINDOW}", f"  brake_window_weight: {WEIGHT}",
                  f"  brake_window_prose_only: {str(domain == 'code').lower()}"]
    lines.append(f"  adaptive_control_weight_enabled: {str(adaptive).lower()}")
    if adaptive:
        lines += ["  adaptive_control_weight_min: 1.0", f"  adaptive_control_weight_max: {WEIGHT}"]
    return lines


def render_brake_m1(domain: str, topo: str) -> str:
    """Brake-only M1 + M4: full 推理阻力 ×4, mean one, monitor on."""

    ids = brake(domain)
    gpus = int(topo.split("gpu")[0])
    run = brake_run(domain, "m1", topo)
    lines = [
        f"# Qwen3-1.7B {domain}-only equal-weight Top-32 RKL OPD with full 推理阻力 ({len(ids)} IDs) up-weighted ×4, others ×1,",
        f"# mean one per domain (brake-only M1), plus the M4 brake monitor (brake_monitor/*, <audit>/brake_monitor.jsonl).",
        f"# {gpus} colocated GPUs, batch 256, seed 42, 60 steps. Base of the brake-only M2 / M3 variants.",
        "# Logic: mopd_verl/domain_gradient/brake_window.py; analysis/brake-neighborhood-20261215/README.md.",
        "# Written by scripts/build_brake_window_configs.py; do not edit by hand.",
        f"extends: {UNIFORM_PARENT[topo]}",
        "runtime:",
        f"  wandb_run_id: {run}",
        "  wandb_resume: never",
        "audit:",
        "  control_token_loss_weighting_enabled: true",
        "  control_token_online_selection_enabled: false",
        "  control_token_normalize_per_domain: true",
        "  control_token_phase_gate_enabled: false",
        "  control_token_span_weighting_enabled: false",
        "  control_token_speed_weighting_enabled: false",
        "  control_token_ids: []",
        "  domain_control_token_ids:",
        f"    {domain}: [{wrap(ids)}]",
        "  control_token_loss_weight: 4.0",
        "  control_token_other_weight: 1.0",
        "  brake_monitor_enabled: true",
        "  domain_brake_window_anchor_token_ids:",
        f"    {domain}: [{wrap(ids)}]",
        *window_fields(domain, False, False),
        *names(domain, run),
    ]
    return "\n".join(lines) + "\n"


def render_brake(domain: str, tag: str, topo: str) -> str:
    """Brake-only M1 + M2 / M3 (M4 inherited from the base)."""

    window, adaptive, what = VARIANTS[tag]
    gpus = int(topo.split("gpu")[0])
    run = brake_run(domain, tag, topo)
    lines = [
        f"# Qwen3-1.7B {domain}-only Top-32 RKL OPD, full 推理阻力 ×4 (brake-only M1, mean one), plus {what}.",
        "# M4 brake monitor on (inherited). Window anchors = the pool = full 推理阻力.",
        f"# Identical to {brake_base(topo)} except the fields below and the run names. {gpus} colocated GPUs, batch 256,"
        " seed 42, 60 steps.",
        "# Logic: mopd_verl/domain_gradient/brake_window.py; analysis/brake-neighborhood-20261215/README.md.",
        "# Written by scripts/build_brake_window_configs.py; do not edit by hand.",
        f"extends: {brake_base(topo)}",
        "runtime:",
        f"  wandb_run_id: {run}",
        "  wandb_resume: never",
        "audit:",
        *window_fields(domain, window, adaptive),
        *names(domain, run),
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    for domain, folder in FOLDERS.items():
        path = folder / base("8gpu_8c")
        path.write_text(render_m1_8gpu(domain))
        print(path.relative_to(ROOT))
        for topo in TOPOLOGIES:
            for tag in VARIANTS:
                path = folder / f"top32kl_brake_solve_{tag}_toklog_{topo}_b256.yaml"
                path.write_text(render(domain, tag, topo))
                print(path.relative_to(ROOT))
        for topo in TOPOLOGIES:
            path = folder / brake_base(topo)
            path.write_text(render_brake_m1(domain, topo))
            print(path.relative_to(ROOT))
            for tag in VARIANTS:
                path = folder / f"top32kl_brake_{tag}_toklog_{topo}_b256.yaml"
                path.write_text(render_brake(domain, tag, topo))
                print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
