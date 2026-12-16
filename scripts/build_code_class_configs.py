"""Write the Code-only sampled-token (native OPD) configs on the revised semantic classes (author, 2026-12-16).

Pools come from configs/token_selection/semantic_classes.json: Code 结果结构 has 16 IDs (the eight in-program tokens
def / import / print / main are no longer in it); 推理阻力 and 解题结构 are the full classes as before. A class position
is a class ID anywhere in the response, as in every run trained so far. Seed 42, 60 steps, per-token logging.

Two families:
  Ignore 结果结构 (16 IDs)  weight 0, everything else 1, no normalisation. Replaces the 24-ID run as the Code
           结果结构 Ignore; the 推理阻力 / 解题结构 Ignore runs in list12_class/ are unchanged and are not rewritten.
             Qwen3-1.7B  configs/token_selection/code/native_opd_result16_ignore_toklog_<topo>_b256.yaml  (2gpu_2c, 4gpu_4c, 8gpu_8c)
             Qwen3-4B    configs/qwen4b_suite/code/opd_native_result16_ignore_toklog_<topo>_b256.yaml    (2gpu_2c, 4gpu_4c)
  2x2      {推理阻力 ∪ 解题结构: weight 1 or 4} x {结果结构: weight 1 or 4}, pool x4, others 1, mean one per domain
           (the Code counterpart of scripts/build_native_stop_result_2x2_configs.py), Qwen3-1.7B, 4gpu_4c and 8gpu_8c:
             configs/token_selection/code/native_opd_<cell>_fixed4_toklog_<topo>_b256.yaml
           cells: brake_solve, result16, brake_solve_result16; the equal cell is native_opd_toklog_<topo>_b256.yaml.
           The existing native_opd_resbrake_fixed4_toklog_8gpu_8c_b256.yaml (推理阻力 ∪ the 24-ID 结果结构, trained
           2026-11-18) is not one of the four cells.

Usage: python scripts/build_code_class_configs.py
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT / "configs/token_selection/semantic_classes.json"
DOMAIN = "code"
TOPO_TAG = {"2gpu_2c": "2g2c", "4gpu_4c": "4g4c", "8gpu_8c": "8g8c"}
MODELS = {
    "q1p7b": dict(name="Qwen3-1.7B", folder=ROOT / "configs/token_selection/code", prefix="native_opd", ckpt="checkpoints/code",
                  topologies=("2gpu_2c", "4gpu_4c", "8gpu_8c"), cell_topologies=("4gpu_4c", "8gpu_8c"), ignore_parent="list12_class/_native_opd_l12class_toklog_{topo}_b256.yaml"),
    "q4b": dict(name="Qwen3-4B", folder=ROOT / "configs/qwen4b_suite/code", prefix="opd_native", ckpt="checkpoints/qwen4b/code",
                topologies=("2gpu_2c", "4gpu_4c"), ignore_parent="list12_class/_opd_native_l12class_toklog_{topo}_b256.yaml"),
}
CELLS = {  # file tag -> (run tag, classes)
    "brake_solve": ("brakesolve", ("brake", "solve")),
    "result16": ("result16", ("result",)),
    "brake_solve_result16": ("brksolveres16", ("brake", "solve", "result")),
}


def classes() -> dict:
    record = json.loads(RECORD.read_text())["domains"][DOMAIN]
    assert record["scope"] == "all" and record["classes"]["result"]["n_ids"] == 16
    return record["classes"]


def pool(names: tuple[str, ...]) -> list[int]:
    full = classes()
    return sorted(set().union(*(full[c]["ids"] for c in names)))


def label(names: tuple[str, ...]) -> str:
    full = classes()
    return " ∪ ".join(full[c]["cls"] + (" (16 IDs)" if c == "result" else "") for c in names)


def wrap(ids: list[int], indent: str = "      ", width: int = 118) -> str:
    lines, line = [], ""
    for i, value in enumerate(ids):
        piece = f"{value}" + (", " if i < len(ids) - 1 else "")
        if len(indent) + len(line) + len(piece.rstrip()) > width:
            lines.append(indent + line.rstrip()); line = ""
        line += piece
    lines.append(indent + line.rstrip())
    return "\n".join(lines).lstrip()


def checked(run: str) -> str:
    assert len(run) <= 64, run  # W&B ids are capped at 64 characters
    return run


def ignore_path(model: str, topo: str) -> Path:
    m = MODELS[model]
    return m["folder"] / f"{m['prefix']}_result16_ignore_toklog_{topo}_b256.yaml"


def ignore_run(model: str, topo: str) -> str:
    return checked(f"{model}-{DOMAIN}-opdnative-result16-ign-toklog-{TOPO_TAG[topo]}-b256-s42")


def cell_path(tag: str, topo: str) -> Path:
    m = MODELS["q1p7b"]
    return m["folder"] / f"{m['prefix']}_{tag}_fixed4_toklog_{topo}_b256.yaml"


def cell_run(tag: str, topo: str) -> str:
    return checked(f"q1p7b-{DOMAIN}-opdnative-{CELLS[tag][0]}-fixed4-toklog-{TOPO_TAG[topo]}-b256-s42")


def names_block(model: str, run: str) -> str:
    return f"""  output_dir: audit/{run}
paper_eval:
  output_dir: eval_outputs/paper_suite/{run}
huggingface_checkpoint:
  path_prefix: {MODELS[model]['ckpt']}/{run}
trainer:
  experiment_name: {run}
  default_local_dir: checkpoints/MOPD/{run}
"""


def old_ignore(model: str, topo: str) -> str:
    """The 24-ID 结果结构 Ignore of the same topology, or of 4gpu_4c where that topology has none."""
    m = MODELS[model]
    name = lambda t: f"list12_class/{m['prefix']}_full_result_ignore_toklog_{t}_b256.yaml"
    return name(topo) if (m["folder"] / name(topo)).exists() else name("4gpu_4c")


def render_ignore(model: str, topo: str) -> str:
    m, ids, run = MODELS[model], pool(("result",)), ignore_run(model, topo)
    sha = hashlib.sha256(json.dumps(ids).encode()).hexdigest()[:16]
    return f"""# {m['name']} code-only native OPD that ignores every position of 结果结构 (16 IDs: the conclusion words and the delivery signals, without
# def / import / print / main) with weight 0; all other valid positions keep weight 1. The 24-ID run is {old_ignore(model, topo)}.
# {topo.split('gpu')[0]} colocated GPUs, global batch 256, seed 42, 60 steps, per-token logging on. Pool record: semantic_classes.json (sha256 {sha}).
# Written by scripts/build_code_class_configs.py; do not edit by hand.
extends: {m['ignore_parent'].format(topo=topo)}
runtime:
  wandb_run_id: {run}
audit:
  domain_control_token_ids:
    {DOMAIN}: [{wrap(ids)}]
  control_token_loss_weight: 0.0
  control_token_other_weight: 1.0
{names_block(model, run)}"""


def render_cell(tag: str, topo: str) -> str:
    m, (_, names) = MODELS["q1p7b"], CELLS[tag]
    ids, run = pool(names), cell_run(tag, topo)
    sha = hashlib.sha256(json.dumps(ids).encode()).hexdigest()[:16]
    return f"""# {m['name']} code-only native OPD (chosen-token policy gradient) with {label(names)} up-weighted ×4, others 1, mean one per domain.
# One cell of the 2x2 {{推理阻力 ∪ 解题结构}} x {{结果结构}} (author, 2026-12-16). Same-topology equal-weight reference:
# native_opd_toklog_{topo}_b256.yaml; this file differs from it only in the weighting fields and the run names.
# {topo.split('gpu')[0]} colocated GPUs, global batch 256, seed 42, 60 steps, per-token logging. Pool record: semantic_classes.json (sha256 {sha}, {len(ids)} IDs).
# Written by scripts/build_code_class_configs.py; do not edit by hand.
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
{names_block('q1p7b', run)}"""


def files() -> dict[Path, str]:
    out = {}
    for model, m in MODELS.items():
        for topo in m["topologies"]:
            out[ignore_path(model, topo)] = render_ignore(model, topo)
    for topo in MODELS["q1p7b"]["cell_topologies"]:
        for tag in CELLS:
            out[cell_path(tag, topo)] = render_cell(tag, topo)
    return out


def main() -> None:
    for path, text in files().items():
        path.write_text(text); print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
