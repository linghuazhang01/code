"""Sampled-token (native OPD) 2x2: {推理阻力 ∪ 解题结构 ×1/×4} x {结果结构 ×1/×4}, Qwen3-1.7B Math-only,
4gpu_4c and 8gpu_8c at batch 256. The equal-weight cell is native_opd_toklog_<topo>_b256.yaml."""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import pytest
import torch

from mopd_verl.domain_gradient.phase_control import phase_token_weights
from mopd_verl.settings import load_config

ROOT = Path(__file__).resolve().parents[1]
FULL = json.loads((ROOT / "configs/token_selection/list12_classes.json").read_text())["domains"]["math"]["full_classes"]
FOLDER = ROOT / "configs/token_selection/math/taxonomy"
TOPOLOGIES = {"4gpu_4c": (4, "4g4c"), "8gpu_8c": (8, "8g8c")}
CELLS = {  # file tag -> (run tag, classes, pool size)
    "brake_solve": ("brakesolve", ("brake", "solve"), 140),
    "result": ("result", ("result",), 11),
    "brake_solve_result": ("brakesolveres", ("brake", "solve", "result"), 151),
}
CASES = [(tag, topo) for topo in TOPOLOGIES for tag in CELLS]
NAME_KEYS = {"wandb_run_id", "wandb_resume", "experiment_name", "default_local_dir", "output_dir", "path_prefix"}
WEIGHT_KEYS = {"audit.control_token_loss_weighting_enabled", "audit.domain_control_token_ids",
               "region_dpo.domain_control_token_ids"}  # region_dpo is off and only mirrors the control IDs


def _cell(tag: str, topo: str) -> Path:
    return FOLDER / f"native_opd_{tag}_fixed4_toklog_{topo}_b256.yaml"


def _reference(topo: str) -> Path:
    return FOLDER / f"native_opd_toklog_{topo}_b256.yaml"


def _flat(data: dict, prefix: str = "") -> dict:
    out = {}
    for key, value in data.items():
        if isinstance(value, dict) and key != "domain_control_token_ids":
            out.update(_flat(value, f"{prefix}{key}."))
        else:
            out[f"{prefix}{key}"] = value
    return out


def _diff(a: Path, b: Path) -> set[str]:
    left, right = _flat(asdict(load_config(a))), _flat(asdict(load_config(b)))
    changed = {k for k in left.keys() | right.keys() if left.get(k) != right.get(k)}
    return {k for k in changed if k.rsplit(".", 1)[-1] not in NAME_KEYS}


def _pool(classes: tuple[str, ...]) -> set[int]:
    return set().union(*(FULL[c]["ids"] for c in classes))


@pytest.mark.parametrize("tag,topo", CASES)
def test_pool_and_weights(tag: str, topo: str) -> None:
    _, classes, size = CELLS[tag]
    audit = load_config(_cell(tag, topo)).audit
    assert audit.control_token_loss_weighting_enabled
    assert not audit.control_token_online_selection_enabled
    assert audit.control_token_normalize_per_domain
    assert (audit.control_token_loss_weight, audit.control_token_other_weight) == (4.0, 1.0)
    assert audit.control_token_ids == []
    assert list(audit.domain_control_token_ids) == ["math"]
    ids = audit.domain_control_token_ids["math"]
    assert len(ids) == len(set(ids)) == size
    assert set(ids) == _pool(classes)
    assert (151645 in ids) == ("result" in classes)  # <|im_end|> belongs to 结果结构


def test_the_three_classes_are_disjoint_so_the_cells_form_a_factorial() -> None:
    stop, result = _pool(("brake", "solve")), _pool(("result",))
    assert not stop & result
    assert _pool(("brake", "solve", "result")) == stop | result
    assert (len(FULL["brake"]["ids"]), len(FULL["solve"]["ids"]), len(FULL["result"]["ids"])) == (65, 75, 11)


@pytest.mark.parametrize("tag,topo", CASES)
def test_cell_differs_from_the_equal_weight_reference_only_in_weighting(tag: str, topo: str) -> None:
    assert _diff(_cell(tag, topo), _reference(topo)) == WEIGHT_KEYS
    cfg = load_config(_cell(tag, topo))
    assert not cfg.region_dpo.enabled
    assert not load_config(_reference(topo)).audit.control_token_loss_weighting_enabled


@pytest.mark.parametrize("tag,topo", CASES)
def test_topology_names_and_schedule(tag: str, topo: str) -> None:
    n, short = TOPOLOGIES[topo]
    cfg = load_config(_cell(tag, topo))
    run = f"q1p7b-math-opdnative-{CELLS[tag][0]}-fixed4-toklog-{short}-b256-s42"
    assert len(run) <= 64
    assert cfg.runtime.wandb_run_id == cfg.trainer.experiment_name == run
    assert cfg.huggingface_checkpoint.path_prefix == f"checkpoints/math/{run}"
    assert cfg.audit.output_dir == f"audit/{run}"
    assert cfg.trainer.total_training_steps == 60
    assert cfg.trainer.save_freq == 1
    assert cfg.trainer.seed == 42
    assert cfg.data.train_batch_size == cfg.actor.ppo_mini_batch_size == 256
    assert cfg.trainer.n_gpus_per_node == cfg.worker_placement.actor_rollout.n_gpus_per_node == n
    assert cfg.runtime.slurm_allocation_gpus == n
    assert not cfg.worker_placement.separate_ref_policy
    assert cfg.rollout.gpu_memory_utilization == 0.6
    assert f"actor_rollout_ref.ref.fsdp_config.fsdp_size={n}" in cfg.extra_overrides
    assert load_config(_reference(topo)).runtime.wandb_run_id != run


def test_run_ids_are_unique_across_the_family() -> None:
    runs = [load_config(_cell(tag, topo)).runtime.wandb_run_id for tag, topo in CASES]
    runs += [load_config(_reference(topo)).runtime.wandb_run_id for topo in TOPOLOGIES]
    runs.append(load_config(FOLDER / "native_opd_resbrake_fixed4_toklog_8gpu_8c_b256.yaml").runtime.wandb_run_id)
    assert len(runs) == len(set(runs))


def test_both_groups_weighted_gives_four_to_one_and_mean_one() -> None:
    stop, result, other = FULL["brake"]["ids"][0], FULL["result"]["ids"][0], 7
    token_ids = torch.tensor([[stop, other, other, result], [other, other, stop, other]])
    weights = phase_token_weights(
        token_ids, torch.ones_like(token_ids), ["math", "math"],
        domain_token_ids={"math": sorted(_pool(("brake", "solve", "result")))}, control_weight=4.0, phase_enabled=False,
        span_enabled=False, phase_gates={}, span_length=0, span_decay_tau=1.0,
        normalize_per_domain=True, other_weight=1.0,
    )
    torch.testing.assert_close(weights.mean(), torch.tensor(1.0))
    torch.testing.assert_close(weights[0, 0] / weights[0, 1], torch.tensor(4.0))
    torch.testing.assert_close(weights[0, 3], weights[0, 0])
