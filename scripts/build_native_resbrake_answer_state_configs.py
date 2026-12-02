"""Write the native-OPD R1 configs (结果结构 ∪ 推理阻力 ×4) and their answer-state variants (rules A / B), 1.7B, 8gpu_8c b256.

R1 that showed the gain (author, 2026-12-02: Math 22 -> 24, Code 37 -> 38.6) is the native-OPD run
q1p7b-<domain>-opdnative-resbrake-fixed4-toklog-8g8c-b256-s42 (W&B project MOPD, trained 2026-11-18 on another cluster,
step 60 on HF). Its config was not in this repo; native_opd_resbrake_fixed4_toklog_8gpu_8c_b256.yaml rebuilds it from the
W&B run config: chosen-token native OPD on the 8gpu_8c parent, pool = full 结果结构 ∪ full 推理阻力 (list12_classes.json),
×4, others 1, mean one per domain. That file keeps the original run id as the reference and is not meant to be relaunched.

Variants extend it and change only the answer-state fields (mopd_verl/domain_gradient/answer_state.py). Every candidate
answer is verified each step; each pool position gets the direction its verified state wants (+1 more / -1 less), and ×4 is
kept only where the teacher's push on the sampled token (A = teacher - student logp) agrees with it; otherwise weight 1.
Roles: reflection = 推理阻力, stop = <|im_end|>, concluding = the rest of 结果结构.
- signpost: positions after the first candidate. After a wrong candidate: reflection +1, concluding +1 if the next
  candidate is right else -1, stop -1. After a right candidate: reflection -1, concluding -1, stop +1.
- signall: the same, plus every pool position before the first candidate: +1 if the first candidate is right, -1 if it
  is wrong or the response has no candidate.
Code candidates are closed ```python blocks that look like complete programs. Analysis behind the rules:
analysis/verified-answer-states-20261125/README.md.

Usage: python scripts/build_native_resbrake_answer_state_configs.py
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT / "configs/token_selection/list12_classes.json"
FOLDERS = {"math": ROOT / "configs/token_selection/math/taxonomy", "code": ROOT / "configs/token_selection/code"}
PARENT = "_native_opd_toklog_8gpu_8c_b256.yaml"
R1 = "native_opd_resbrake_fixed4_toklog_8gpu_8c_b256.yaml"
VARIANTS = {  # tag -> (scope, description); both domains (author, 2026-12-02)
    "signpost": ("post", "after the first answer, keep ×4 only where the teacher's push agrees with the verified state"),
    "signall": ("all", "whole pool: as signpost, plus positions before the first answer by the outcome of that answer"),
}


def classes(domain: str) -> tuple[list[int], list[int]]:
    full = json.loads(RECORD.read_text())["domains"][domain]["full_classes"]
    return sorted(set(full["result"]["ids"]) | set(full["brake"]["ids"])), sorted(full["brake"]["ids"])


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


def render_r1(domain: str) -> str:
    pool, _ = classes(domain)
    run = f"q1p7b-{domain}-opdnative-resbrake-fixed4-toklog-8g8c-b256-s42"
    sha = hashlib.sha256(json.dumps(pool).encode()).hexdigest()[:16]
    return f"""# Qwen3-1.7B {domain}-only native OPD (chosen-token policy gradient) with 结果结构 ∪ 推理阻力 up-weighted ×4, mean one per domain
# (R1, native). 8 colocated GPUs, global batch 256, seed 42, 60 steps, per-token logging. Rebuilt 2026-12-02 from the W&B config of
# {run} (project MOPD, trained 2026-11-18 on another cluster, step 60 on HF); keeps that run id as
# the reference for the answer-state variants. Do not relaunch under this name. Pool sha256 {sha} ({len(pool)} IDs).
# Written by scripts/build_native_resbrake_answer_state_configs.py; do not edit by hand.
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
    {domain}: [{wrap(pool)}]
  control_token_loss_weight: 4.0
  control_token_other_weight: 1.0
{names(domain, run)}"""


def render_variant(domain: str, tag: str) -> str:
    scope, what = VARIANTS[tag]
    _, brake = classes(domain)
    run = f"q1p7b-{domain}-opdnative-resbrake-{tag}-8g8c-b256-s42"  # W&B ids are capped at 64 characters
    return f"""# Qwen3-1.7B {domain}-only native OPD R1 (结果结构 ∪ 推理阻力 ×4, mean one) plus answer-state gating '{tag}': {what}.
# A = teacher - student log-prob of the sampled token; a pool position keeps ×4 only where the teacher's push agrees with the
# direction its verified answer state wants (reflection = 推理阻力, stop = <|im_end|>, concluding = rest of 结果结构).
# Candidates verified with the training scorer each step (math: every \\boxed{{}}, code: closed ```python blocks that look complete).
# Identical to {R1} except the answer-state fields and the run names. 8 colocated GPUs, batch 256, seed 42, 60 steps.
# Written by scripts/build_native_resbrake_answer_state_configs.py; do not edit by hand.
extends: {R1}
runtime:
  wandb_run_id: {run}
  wandb_resume: never
audit:
  answer_state_scope: '{scope}'
  domain_answer_state_brake_token_ids:
    {domain}: [{wrap(brake)}]
  answer_state_code_candidates: complete
{names(domain, run)}"""


def main() -> None:
    for domain, folder in FOLDERS.items():
        (folder / R1).write_text(render_r1(domain)); print((folder / R1).relative_to(ROOT))
        for tag in VARIANTS:
            path = folder / f"native_opd_resbrake_fixed4_{tag}_toklog_8gpu_8c_b256.yaml"
            path.write_text(render_variant(domain, tag)); print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
