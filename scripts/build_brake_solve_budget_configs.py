"""Write the brake+solve budget configs (Qwen3-1.7B and Qwen3-4B, Math-only and Code-only, 2026-11-22).

Method. Candidate pool per domain = full 推理阻力 (brake) ∪ full 解题结构 (solve) from
configs/token_selection/list12_classes.json (Math 140 IDs, Code 163 IDs). In every optimizer step, over the whole
rollout batch (all actor ranks), each response position whose sampled token is in the pool is a candidate. Candidates
are ranked by one score and the top-p budget is selected:
- loss    : the position's own detached pre-update Top-32 renormalized reverse KL (|loss|),
- entropy : the student's full-vocabulary entropy at the position (cached before the update).
Budget = ceil(p x valid response tokens of the domain in that step), filled exactly, position by position (no whole-ID
overshoot, no occurrence gate). Selected positions get weight 4, all others 1, then the weights are divided by their
mean over the domain's valid positions of each training micro-batch (mean one; the SAPD Fixed4 path, same code as the
S9 position-level configs). Loss, data, seed and per-token logging are the matched equal-weight Top-32 reference's.

Each leaf extends the equal-weight reference of its model and topology and overrides only the audit selection keys and
the run names. Topologies are colocated (actor, vLLM rollout and FSDP teacher share every GPU):
3gpu_3c with batch 255 and 8gpu_8c with batch 256 (the only topologies every reference has for all four model x domain
cells).

Usage: python scripts/build_brake_solve_budget_configs.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT / "configs/token_selection/list12_classes.json"
CONFIGS = ROOT / "configs"
BUDGETS = (0.01, 0.02, 0.03)
SCORES = {"loss": "top_loss", "entropy": "top_entropy"}
WEIGHT = 4.0
TOPOLOGIES = {"3gpu_3c": (255, "3g3c"), "8gpu_8c": (256, "8g8c")}

# model -> domain -> (output dir, reference file for a topology, run-name prefix, checkpoint prefix dir)
MODELS = {
    "1p7b": {
        "math": (
            CONFIGS / "token_selection/math/taxonomy",
            lambda topo, batch: f"uniform_top32kl_toklog_{topo}_b{batch}.yaml",
            "q1p7b-math",
            "checkpoints/math",
        ),
        "code": (
            CONFIGS / "token_selection/code",
            lambda topo, batch: f"uniform_top32kl_toklog_{topo}_b{batch}.yaml",
            "q1p7b-code",
            "checkpoints/code",
        ),
    },
    "4b": {
        "math": (
            CONFIGS / "qwen4b_suite/math",
            lambda topo, batch: f"opd_toklog_{topo}.yaml",
            "q4b-math",
            "checkpoints/qwen4b/math",
        ),
        "code": (
            CONFIGS / "qwen4b_suite/code",
            lambda topo, batch: f"opd_toklog_{topo}.yaml",
            "q4b-code",
            "checkpoints/qwen4b/code",
        ),
    },
}


def classes(domain: str) -> tuple[list[int], list[int]]:
    full = json.loads(RECORD.read_text())["domains"][domain]["full_classes"]
    return sorted(full["brake"]["ids"]), sorted(full["solve"]["ids"])


def pool(domain: str) -> list[int]:
    brake, solve = classes(domain)
    return sorted(set(brake) | set(solve))


def pct(p: float) -> str:
    return f"{round(p * 100)}pct"


def wrap(ids: list[int], indent: str = "      ", width: int = 118) -> str:
    lines, line = [], ""
    for i, value in enumerate(ids):
        piece = f"{value}" + (", " if i < len(ids) - 1 else "")
        if len(indent) + len(line) + len(piece.rstrip()) > width:
            lines.append(indent + line.rstrip())
            line = ""
        line += piece
    lines.append(indent + line.rstrip())
    return "\n".join(lines).lstrip()


def file_name(model: str, domain: str, score: str, p: float, topo: str) -> str:
    batch = TOPOLOGIES[topo][0]
    stem = f"brake_solve_{score}_top{pct(p)}"
    if model == "1p7b":
        return f"{stem}_top32kl_toklog_{topo}_b{batch}.yaml"
    return f"{stem}_toklog_{topo}_b{batch}.yaml"


def run_name(model: str, domain: str, score: str, p: float, topo: str) -> str:
    batch, tag = TOPOLOGIES[topo]
    prefix = MODELS[model][domain][2]
    # "bs" = brake+solve; W&B run IDs are limited to 64 characters.
    return f"{prefix}-top32kl-bs-{score}-top{pct(p)}-f4-{tag}-b{batch}-s42"


def render(model: str, domain: str, score: str, p: float, topo: str) -> str:
    out_dir, reference, _, ckpt_dir = MODELS[model][domain]
    batch, _ = TOPOLOGIES[topo]
    ids = pool(domain)
    name = run_name(model, domain, score, p, topo)
    size = "Qwen3-1.7B" if model == "1p7b" else "Qwen3-4B"
    what = (
        "the position's own detached pre-update Top-32 RKL"
        if score == "loss"
        else "the student's full-vocabulary entropy at the position"
    )
    if model == "1p7b" and domain == "math":
        # The 1.7B Math reference carries candidate groups "Control" and "Structure"; configs merge key by key, so a
        # group cannot be removed and candidates may come from one source only. The pool is therefore given as these
        # same two groups: Control = brake IDs, Structure = solve IDs (disjoint; their union is the pool).
        brake, solve = classes(domain)
        pool_block = (
            "  domain_control_token_candidate_ids: {}\n"
            "  domain_control_token_candidate_groups:\n"
            f"    {domain}:\n"
            f"      Control: [{wrap(brake, indent='        ')}]\n"
            f"      Structure: [{wrap(solve, indent='        ')}]"
        )
        group_note = (
            "# Candidate groups: the Math reference's inherited group names are reused (Control = brake IDs,\n"
            "# Structure = solve IDs) because configs cannot delete a parent key.\n"
        )
    else:
        pool_block = (
            "  domain_control_token_candidate_groups: {}\n"
            "  domain_control_token_candidate_ids:\n"
            f"    {domain}: [{wrap(ids)}]"
        )
        group_note = ""
    return f"""# {size} {domain}-only equal-weight Top-32 RKL OPD with brake+solve budget weighting (2026-11-22).
# Candidate pool = full 推理阻力 (brake) ∪ full 解题结构 (solve) of {domain}: {len(ids)} token IDs
# (configs/token_selection/list12_classes.json). Each step, every response position whose sampled token is in the pool
# is a candidate; candidates are ranked by {what}
# and the top {p:.0%} of the domain's valid response tokens of that step is selected (ceil(p x valid tokens) over all
# actor ranks, exact position count, no occurrence gate). Selected positions get weight {WEIGHT:g}, the rest 1, then
# weights are divided by their mean over each training micro-batch's valid positions (mean one, SAPD Fixed4 path).
# Everything else is the matched equal-weight reference {reference(topo, batch)}.
{group_note}# Written by scripts/build_brake_solve_budget_configs.py; do not edit by hand.
extends: {reference(topo, batch)}
runtime:
  wandb_run_id: {name}
  wandb_resume: never
audit:
  control_token_loss_weighting_enabled: true
  control_token_loss_weight: {WEIGHT}
  control_token_other_weight: 1.0
  control_token_normalize_per_domain: true
  control_token_phase_gate_enabled: false
  control_token_span_weighting_enabled: false
  control_token_speed_weighting_enabled: false
  control_token_ids: []
  control_token_candidate_ids: []
  domain_control_token_ids: {{}}
{pool_block}
  control_token_online_selection_enabled: true
  control_token_online_selection_timing: current_step
  control_token_online_selection_unit: occurrence
  control_token_online_candidate_scope: configured
  control_token_online_audit_interval_steps: 1
  control_token_online_window_steps: 1
  control_token_online_min_mean_occurrences_per_step: 0.0
  control_token_online_strict_occurrence_gate: false
  control_token_online_top_k_per_group: null
  control_token_online_budget_mode: top_p
  control_token_online_top_p: {p}
  control_token_online_top_p_by_domain:
    {domain}: {p}
  control_token_online_selection_mode: {SCORES[score]}
  control_token_online_weight_mode: fixed
  control_token_loss_ratio_alpha: 1.0
  output_dir: audit/{name}
paper_eval:
  output_dir: eval_outputs/paper_suite/{name}
huggingface_checkpoint:
  path_prefix: {ckpt_dir}/{name}
trainer:
  experiment_name: {name}
  default_local_dir: checkpoints/MOPD/{name}
"""


def main() -> None:
    written = []
    for model, domains in MODELS.items():
        for domain, (out_dir, *_rest) in domains.items():
            for topo in TOPOLOGIES:
                for score in SCORES:
                    for p in BUDGETS:
                        path = out_dir / file_name(model, domain, score, p, topo)
                        path.write_text(render(model, domain, score, p, topo))
                        written.append(path)
    for path in written:
        print(path.relative_to(ROOT))
    print(f"{len(written)} files")


if __name__ == "__main__":
    main()
