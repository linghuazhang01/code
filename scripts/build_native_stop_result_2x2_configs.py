"""Write the sampled-token (native OPD) 2x2 class-weighting configs, Qwen3-1.7B Math-only, seed 42, 60 steps.

Factors (author, 2026-12-16): {推理阻力 ∪ 解题结构: weight 1 or 4} x {结果结构: weight 1 or 4}. The per-class Ignore runs
(native OPD) split the classes by what their supervision protects: without 推理阻力 or 解题结构 more responses fail to
terminate (truncation rises in 4/4 cohorts); without 结果结构 the responses that do finish are shorter and less often
correct (4/4 cohorts). The equal-weight Top-32 objective does not react to such weights (Brake-only x4: late brake
frequency 29.05 vs 28.98 per 1k, same length), so the factorial is run on the chosen-token objective.

Cells, one pool per cell, pool positions x4, others 1, mean one per domain:
  equal           native_opd_toklog_<topo>_b256.yaml (already in the repo; the same-topology reference)
  stop            推理阻力 ∪ 解题结构                 native_opd_brake_solve_fixed4_toklog_<topo>_b256.yaml
  result          结果结构                           native_opd_result_fixed4_toklog_<topo>_b256.yaml
  stop + result   推理阻力 ∪ 解题结构 ∪ 结果结构       native_opd_brake_solve_result_fixed4_toklog_<topo>_b256.yaml
Pools are the full classes of configs/token_selection/list12_classes.json. Topologies: 4gpu_4c and 8gpu_8c, batch 256.
The existing native_opd_resbrake_fixed4_toklog_8gpu_8c_b256.yaml (推理阻力 ∪ 结果结构, trained 2026-11-18) is a fifth
point on 8gpu_8c, not one of the four cells.

Usage: python scripts/build_native_stop_result_2x2_configs.py
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT / "configs/token_selection/list12_classes.json"
FOLDER = ROOT / "configs/token_selection/math/taxonomy"
DOMAIN = "math"
TOPOLOGIES = {"4gpu_4c": "4g4c", "8gpu_8c": "8g8c"}
CELLS = {  # file tag -> (run tag, classes, description)
    "brake_solve": ("brakesolve", ("brake", "solve"), "推理阻力 ∪ 解题结构"),
    "result": ("result", ("result",), "结果结构"),
    "brake_solve_result": ("brakesolveres", ("brake", "solve", "result"), "推理阻力 ∪ 解题结构 ∪ 结果结构"),
}


def pool(classes: tuple[str, ...]) -> list[int]:
    full = json.loads(RECORD.read_text())["domains"][DOMAIN]["full_classes"]
    return sorted(set().union(*(full[c]["ids"] for c in classes)))


def wrap(ids: list[int], indent: str = "      ", width: int = 118) -> str:
    lines, line = [], ""
    for i, value in enumerate(ids):
        piece = f"{value}" + (", " if i < len(ids) - 1 else "")
        if len(indent) + len(line) + len(piece.rstrip()) > width:
            lines.append(indent + line.rstrip()); line = ""
        line += piece
    lines.append(indent + line.rstrip())
    return "\n".join(lines).lstrip()


def path(tag: str, topo: str) -> Path:
    return FOLDER / f"native_opd_{tag}_fixed4_toklog_{topo}_b256.yaml"


def run_id(tag: str, topo: str) -> str:
    run = f"q1p7b-{DOMAIN}-opdnative-{CELLS[tag][0]}-fixed4-toklog-{TOPOLOGIES[topo]}-b256-s42"
    assert len(run) <= 64, run  # W&B ids are capped at 64 characters
    return run


def render(tag: str, topo: str) -> str:
    _, classes, what = CELLS[tag]
    ids, run = pool(classes), run_id(tag, topo)
    sha = hashlib.sha256(json.dumps(ids).encode()).hexdigest()[:16]
    return f"""# Qwen3-1.7B {DOMAIN}-only native OPD (chosen-token policy gradient) with {what} up-weighted ×4, others 1, mean one per domain.
# One cell of the 2x2 {{推理阻力 ∪ 解题结构}} x {{结果结构}} (author, 2026-12-16). Same-topology equal-weight reference:
# native_opd_toklog_{topo}_b256.yaml; this file differs from it only in the weighting fields and the run names.
# {topo.split('_')[0][:-3]} colocated GPUs, global batch 256, seed 42, 60 steps, per-token logging. Pool sha256 {sha} ({len(ids)} IDs).
# Written by scripts/build_native_stop_result_2x2_configs.py; do not edit by hand.
extends: _native_opd_toklog_{topo}_b256.yaml
runtime:
  wandb_run_id: {run}
  wandb_resume: never
audit:
  control_token_loss_weighting_enabled: true
  control_token_online_selection_enabled: false
  control_token_normalize_per_domain: true
  control_token_phase_gate_enabled: false
  control_token_span_weighting_enabled: false
  control_token_speed_weighting_enabled: false
  control_token_ids: []
  domain_control_token_ids:
    {DOMAIN}: [{wrap(ids)}]
  control_token_loss_weight: 4.0
  control_token_other_weight: 1.0
  output_dir: audit/{run}
paper_eval:
  output_dir: eval_outputs/paper_suite/{run}
huggingface_checkpoint:
  path_prefix: checkpoints/{DOMAIN}/{run}
trainer:
  experiment_name: {run}
  default_local_dir: checkpoints/MOPD/{run}
"""


def main() -> None:
    for topo in TOPOLOGIES:
        for tag in CELLS:
            path(tag, topo).write_text(render(tag, topo)); print(path(tag, topo).relative_to(ROOT))


if __name__ == "__main__":
    main()
