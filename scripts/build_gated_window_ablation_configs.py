"""Write the method and ablation configs of the brake-window + entropy-gate rule: Qwen3-1.7B, Math-only and Code-only,
4 colocated GPUs, batch 256, seed 42, 60 steps (2026-12-23); the method and Global entropy also for Qwen3-4B, Math-only
and Code-only (2026-12-31).

Rows follow OPD_Paper sections/ablation.tex. Logic: mopd_verl/domain_gradient/gated_window.py. ``ours`` extends the
same-topology equal-weight Top-32 run; every other Top-32 variant extends ``ours`` and restates only what it changes, so
the difference between a variant and the method is the few lines in its file. The sampled-token row extends the
sampled-token (native OPD) parent. Brake and push IDs come from configs/token_selection/list12_classes.json.

The equal-weight rows need no new file:
  Equal weights, lambda = 1        uniform_top32kl_toklog_4gpu_4c_b256.yaml
  Sampled-token, equal weights     native_opd_toklog_4gpu_4c_b256.yaml

The paper uses forward windows. Keep the explicit after/after_r16 aliases and before control for existing commands.
Changed profiles use distinct run IDs to keep previous outputs separate.
The Qwen3-4B files use the same rule and values and extend configs/qwen4b_suite/{math,code}/opd_toklog_4gpu_4c.yaml.

Usage: python scripts/build_gated_window_ablation_configs.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT / "configs/token_selection/list12_classes.json"
FOLDERS = {
    "math": ROOT / "configs/token_selection/math/gated_window",
    "code": ROOT / "configs/token_selection/code/gated_window",
}
PARENTS = {"math": "../taxonomy", "code": ".."}
FOLDERS_4B = {domain: ROOT / f"configs/qwen4b_suite/{domain}/gated_window" for domain in FOLDERS}
PARENT_4B = "opd_toklog_4gpu_4c.yaml"
VARIANTS_4B = ("global_entropy",)
TAU = {"math": 2.5, "code": 2.0}
RADIUS, WEIGHT = 8, 2.0
OURS = "ours"

# tag -> (row in the paper, what changes against the method, audit fields it restates)
VARIANTS: dict[str, tuple[str, str, dict[str, object]]] = {
    "global_entropy": ("Global entropy", "rank the whole domain by entropy, with K from the forward brake gate",
                       {"gated_window_selection": "global_topk"}),
    "push_anchor": ("Push anchors", "windows open at push tokens; up to K highest-entropy positions inside them",
                    {"gated_window_selection": "push_topk"}),
    "random_window": ("Random in window", "K uniformly random positions inside the brake windows; no entropy gate",
                      {"gated_window_selection": "window_random"}),
    "r4": ("r = 4", "window radius 4", {"gated_window_radius": 4}),
    "r16": ("r = 16", "window radius 16", {"gated_window_radius": 16}),
    "tau_low": ("tau_d - 0.5", "threshold multiplier 0.5 lower", {"tau": -0.5}),
    "tau_high": ("tau_d + 0.5", "threshold multiplier 0.5 higher", {"tau": 0.5}),
    "after": ("After only", "window 0 <= t-b <= 8, the anchor and the positions after it",
              {"gated_window_side": "after"}),
    "before": ("Before only", "window -8 <= t-b <= 0, the anchor and the positions before it",
               {"gated_window_side": "before"}),
    "after_r16": ("After only, r = 16", "window 0 <= t-b <= 16, one-sided and as wide (17 positions) as the two-sided r = 8",
                  {"gated_window_side": "after", "gated_window_radius": 16}),
    "lambda4": ("lambda = 4", "weight 4 on selected positions", {"gated_window_weight": 4.0}),
    "r4_lambda4": ("r = 4, lambda = 4", "window radius 4 and weight 4 on selected positions",
                   {"gated_window_radius": 4, "gated_window_weight": 4.0}),
}

NOT_IN_PAPER = {"after", "before", "after_r16", "r4_lambda4"}


def class_ids(domain: str, name: str) -> list[int]:
    return sorted(json.loads(RECORD.read_text())["domains"][domain]["full_classes"][name]["ids"])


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


def file_name(tag: str, objective: str = "top32kl") -> str:
    return f"{objective}_gated_window_{tag}_toklog_4gpu_4c_b256.yaml"


def run_name(domain: str, tag: str, objective: str = "top32kl", model: str = "q1p7b") -> str:
    prefix = "gw" if tag in {"after", "before", "after_r16"} else "gw-fwd"
    return f"{model}-{domain}-{objective.replace('_', '')}-{prefix}-{tag.replace('_', '')}-4g4c-b256-s42"


def assemble(comment: list[str], parent: str, hf_dir: str, run: str, audit: list[str]) -> str:
    lines = [
        *(f"# {line}" for line in comment),
        "# Written by scripts/build_gated_window_ablation_configs.py; do not edit by hand.",
        f"extends: {parent}",
        "runtime:",
        f"  wandb_run_id: {run}",
        "  wandb_resume: never",
        "audit:",
        *audit,
        f"  output_dir: audit/{run}",
        "paper_eval:",
        f"  output_dir: eval_outputs/paper_suite/{run}",
        "huggingface_checkpoint:",
        f"  path_prefix: checkpoints/{hf_dir}/{run}",
        "trainer:",
        f"  experiment_name: {run}",
        f"  default_local_dir: checkpoints/MOPD/{run}",
    ]
    return "\n".join(lines) + "\n"


def method_fields(domain: str) -> list[str]:
    return [
        "  gated_window_enabled: true",
        "  gated_window_selection: gate",
        "  gated_window_side: after",
        "  domain_gated_window_anchor_token_ids:",
        f"    {domain}: [{wrap(class_ids(domain, 'brake'))}]",
        "  domain_gated_window_tau:",
        f"    {domain}: {TAU[domain]}",
        f"  gated_window_radius: {RADIUS}",
        f"  gated_window_weight: {WEIGHT}",
    ]


def render_method(domain: str, objective: str = "top32kl") -> str:
    stem = {"top32kl": "uniform_top32kl", "native_opd": "native_opd"}[objective]
    parent = f"{stem}_toklog_4gpu_4c_b256.yaml"
    loss = {"top32kl": "Top-32 reverse KL", "native_opd": "sampled-token objective"}[objective]
    row = {"top32kl": "Ours (default)", "native_opd": "Sampled-token"}[objective]
    return assemble(
        [
            f"Paper row: {row}. Qwen3-1.7B {domain}-only, {loss}, 4 colocated GPUs, batch 256, seed 42, 60 steps.",
            f"Selected: 0 <= t-b <= {RADIUS} for any brake token b and H_t >= {TAU[domain]} x step mean; weight {WEIGHT:g}, mean one",
            f"over the step. Equal-weight reference on the same topology: {parent}.",
        ],
        f"{PARENTS[domain]}/{parent}", domain, run_name(domain, OURS, objective), method_fields(domain),
    )


def render_method_4b(domain: str) -> str:
    return assemble(
        [
            f"Paper method. Qwen3-4B {domain}-only, Top-32 reverse KL, 4 colocated GPUs, batch 256, seed 42, 60 steps.",
            f"Selected: 0 <= t-b <= {RADIUS} for any brake token b and H_t >= {TAU[domain]} x step mean; weight {WEIGHT:g}, mean one",
            f"over the step. Same rule and values as Qwen3-1.7B. Equal-weight reference on the same topology: {PARENT_4B}.",
        ],
        f"../{PARENT_4B}", f"qwen4b/{domain}", run_name(domain, OURS, model="q4b"), method_fields(domain),
    )


def render_variant(domain: str, tag: str, model: str = "q1p7b") -> str:
    row, change, fields = VARIANTS[tag]
    audit: list[str] = []
    for key, value in fields.items():
        if key == "tau":
            audit += ["  domain_gated_window_tau:", f"    {domain}: {TAU[domain] + float(value)}"]
        else:
            audit.append(f"  {key}: {value}")
    if tag == "push_anchor":
        audit += ["  domain_gated_window_push_token_ids:", f"    {domain}: [{wrap(class_ids(domain, 'push'))}]"]
    label = "Not in the paper" if tag in NOT_IN_PAPER else "Paper row"
    student, hf_dir = {"q1p7b": ("Qwen3-1.7B", domain), "q4b": ("Qwen3-4B", f"qwen4b/{domain}")}[model]
    note = [f"{label}: {row}. {student} {domain}-only. Extends {file_name(OURS)}.", f"{change}."]
    if fields.get("gated_window_selection"):
        note.append("K = the number of positions the full rule selects on this run's own rollouts at that step.")
    return assemble(note, file_name(OURS), hf_dir, run_name(domain, tag, model=model), audit)


def all_files() -> dict[Path, str]:
    out: dict[Path, str] = {}
    for domain, folder in FOLDERS.items():
        out[folder / file_name(OURS)] = render_method(domain)
        out[folder / file_name(OURS, "native_opd")] = render_method(domain, "native_opd")
        for tag in VARIANTS:
            out[folder / file_name(tag)] = render_variant(domain, tag)
    for domain, folder in FOLDERS_4B.items():
        out[folder / file_name(OURS)] = render_method_4b(domain)
        for tag in VARIANTS_4B:
            out[folder / file_name(tag)] = render_variant(domain, tag, "q4b")
    return out


if __name__ == "__main__":
    for path, text in all_files().items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        print(path.relative_to(ROOT))
