"""Write the Top-32 推理阻力 ∪ 解题结构 ×4 configs (the weighting that showed the gain) and their answer-state variants,
1.7B Math-only and Code-only, 4gpu_4c b256 (2026-12-02).

The effective run is q1p7b-<domain>-top32kl-brakesolve100-fixed4-4g-b256-s42 (W&B project MOPD, 2026-11-23, trained
elsewhere; its config was not in this repo). top32kl_brake_solve_fixed4_toklog_4gpu_4c_b256.yaml rebuilds it from the W&B run
config: equal-weight Top-32 RKL (k = 32) on 4 colocated GPUs, pool = full 推理阻力 ∪ full 解题结构 (list12_classes.json;
Math 140 IDs, Code 163), ×4, others 1, mean one per domain, fixed path (no online selection). That file keeps the original
run id as the reference and is not meant to be relaunched.

Variants extend it and change only the answer-state fields (mopd_verl/domain_gradient/answer_state.py, rule next_outcome):
every candidate answer is verified each step and each reasoning (pool) position is judged by the answer it leads to: +1 if
no right answer yet and the next candidate is right, -1 if the next candidate is wrong or there is none, -1 after a right
candidate. ×4 is kept only where the teacher's push on the sampled token (A = teacher - student logp) agrees; else weight 1.
- nextpost: only positions after the first candidate.
- nextall:  all pool positions; before the first candidate the direction is the outcome of the first candidate (+1 right,
            -1 wrong or no candidate).
Code candidates are closed ```python blocks that look like complete programs. Analysis behind the rules:
analysis/verified-answer-states-20261125/README.md (推理阻力 ∪ 解题结构 section).

Usage: python scripts/build_top32kl_brake_solve_answer_state_configs.py
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT / "configs/token_selection/list12_classes.json"
FOLDERS = {"math": ROOT / "configs/token_selection/math/taxonomy", "code": ROOT / "configs/token_selection/code"}
PARENT = "uniform_top32kl_toklog_4gpu_4c_b256.yaml"
BASE = "top32kl_brake_solve_fixed4_toklog_4gpu_4c_b256.yaml"
VARIANTS = {"nextpost": ("post", "after the first answer"), "nextall": ("all", "all pool positions")}


def pool(domain: str) -> list[int]:
    full = json.loads(RECORD.read_text())["domains"][domain]["full_classes"]
    return sorted(set(full["brake"]["ids"]) | set(full["solve"]["ids"]))


def wrap(ids: list[int], indent: str = "      ", width: int = 118) -> str:
    lines, line = [], ""
    for i, value in enumerate(ids):
        piece = f"{value}" + (", " if i < len(ids) - 1 else "")
        if len(indent) + len(line) + len(piece.rstrip()) > width:
            lines.append(indent + line.rstrip()); line = ""
        line += piece
    lines.append(indent + line.rstrip())
    return "\n".join(lines).lstrip()


def names(domain: str, run: str) -> str:
    return f"""  output_dir: audit/{run}
paper_eval:
  output_dir: eval_outputs/paper_suite/{run}
huggingface_checkpoint:
  path_prefix: checkpoints/{domain}/{run}
trainer:
  experiment_name: {run}
  default_local_dir: checkpoints/MOPD/{run}
"""


def render_base(domain: str) -> str:
    ids = pool(domain)
    run = f"q1p7b-{domain}-top32kl-brakesolve100-fixed4-4g-b256-s42"
    sha = hashlib.sha256(json.dumps(ids).encode()).hexdigest()[:16]
    return f"""# Qwen3-1.7B {domain}-only equal-weight Top-32 RKL OPD with 推理阻力 ∪ 解题结构 up-weighted ×4, mean one per domain, 4 colocated
# GPUs, global batch 256, seed 42, 60 steps. Rebuilt 2026-12-02 from the W&B config of {run}
# (project MOPD, 2026-11-23, trained elsewhere); keeps that run id as the reference for the answer-state variants. Do not
# relaunch under this name. Pool = full 推理阻力 ∪ full 解题结构, {len(ids)} IDs, sha256 {sha}.
# Written by scripts/build_top32kl_brake_solve_answer_state_configs.py; do not edit by hand.
extends: {PARENT}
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
    {domain}: [{wrap(ids)}]
  control_token_loss_weight: 4.0
  control_token_other_weight: 1.0
{names(domain, run)}"""


def render_variant(domain: str, tag: str) -> str:
    scope, where = VARIANTS[tag]
    run = f"q1p7b-{domain}-top32kl-bs100-{tag}-4g4c-b256-s42"  # W&B ids are capped at 64 characters
    return f"""# Qwen3-1.7B {domain}-only Top-32 RKL OPD, 推理阻力 ∪ 解题结构 ×4 (mean one), plus answer-state gating '{tag}' ({where}):
# each reasoning position is judged by the answer it leads to (next right -> more; next wrong or none, or already right ->
# less) and keeps ×4 only where the teacher's push on the sampled token (A = teacher - student logp) agrees; else weight 1.
# Candidates verified with the training scorer each step (math: every \\\\boxed{{}}, code: closed ```python blocks that look complete).
# Identical to {BASE} except the answer-state fields and the run names. 4 colocated GPUs, batch 256, seed 42, 60 steps.
# Written by scripts/build_top32kl_brake_solve_answer_state_configs.py; do not edit by hand.
extends: {BASE}
runtime:
  wandb_run_id: {run}
  wandb_resume: never
audit:
  answer_state_scope: '{scope}'
  answer_state_rule: next_outcome
  answer_state_code_candidates: complete
{names(domain, run)}"""


def main() -> None:
    for domain, folder in FOLDERS.items():
        (folder / BASE).write_text(render_base(domain)); print((folder / BASE).relative_to(ROOT))
        for tag in VARIANTS:
            path = folder / f"top32kl_brake_solve_fixed4_{tag}_toklog_4gpu_4c_b256.yaml"
            path.write_text(render_variant(domain, tag)); print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
