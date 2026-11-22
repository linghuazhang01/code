"""Brake+solve budget weighting: entropy score, candidate-pool guard, and the 32 generated configs
(Qwen3-1.7B / Qwen3-4B x Math-only / Code-only x 3gpu_3c b255 / 8gpu_8c b256 x loss / entropy x top 1% / 2%)."""
from __future__ import annotations

import json
import math
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from mopd_verl.domain_gradient.brake_solve_pool import BRAKE_SOLVE_POOL_IDS
from mopd_verl.domain_gradient.current_step_selection import select_current_step
from mopd_verl.domain_gradient.occurrence import Position
from mopd_verl.domain_gradient.occurrence_config import validate_occurrence_config
from mopd_verl.launch import build_command
from mopd_verl.settings import load_config

ROOT = Path(__file__).resolve().parents[1]
RECORD = json.loads((ROOT / "configs/token_selection/list12_classes.json").read_text())
sys.path.insert(0, str(ROOT / "scripts"))
import build_brake_solve_budget_configs as gen  # noqa: E402

CASES = [
    (model, domain, score, p, topo)
    for model in gen.MODELS
    for domain in ("math", "code")
    for score in gen.SCORES
    for p in gen.BUDGETS
    for topo in gen.TOPOLOGIES
]
NAME_KEYS = {"wandb_run_id", "wandb_resume", "experiment_name", "default_local_dir", "output_dir", "path_prefix"}
SELECTION_KEYS = {
    "control_token_loss_weighting_enabled", "control_token_loss_weight", "control_token_other_weight",
    "control_token_normalize_per_domain", "control_token_phase_gate_enabled",
    "control_token_span_weighting_enabled", "control_token_speed_weighting_enabled", "control_token_ids",
    "control_token_candidate_ids", "domain_control_token_ids", "domain_control_token_candidate_groups",
    "domain_control_token_candidate_ids", "control_token_online_selection_enabled",
    "control_token_online_selection_timing", "control_token_online_selection_unit",
    "control_token_online_candidate_scope", "control_token_online_audit_interval_steps",
    "control_token_online_window_steps", "control_token_online_min_mean_occurrences_per_step",
    "control_token_online_strict_occurrence_gate", "control_token_online_top_k_per_group",
    "control_token_online_budget_mode", "control_token_online_top_p", "control_token_online_top_p_by_domain",
    "control_token_online_selection_mode", "control_token_online_weight_mode", "control_token_loss_ratio_alpha",
}


def _path(model: str, domain: str, score: str, p: float, topo: str) -> Path:
    return gen.MODELS[model][domain][0] / gen.file_name(model, domain, score, p, topo)


def _reference(model: str, domain: str, topo: str) -> Path:
    out_dir, reference, *_ = gen.MODELS[model][domain]
    return out_dir / reference(topo, gen.TOPOLOGIES[topo][0])


def _pool(domain: str) -> set[int]:
    full = RECORD["domains"][domain]["full_classes"]
    return set(full["brake"]["ids"]) | set(full["solve"]["ids"])


def _flat(data: dict, prefix: str = "") -> dict:
    out = {}
    for key, value in data.items():
        if isinstance(value, dict) and key not in {
            "domain_control_token_ids", "domain_control_token_candidate_ids",
            "domain_control_token_candidate_groups", "control_token_online_top_p_by_domain",
        }:
            out.update(_flat(value, f"{prefix}{key}."))
        else:
            out[f"{prefix}{key}"] = value
    return out


def _candidates(audit) -> set[int]:
    ids = {i for values in audit.domain_control_token_candidate_ids.values() for i in values}
    for groups in audit.domain_control_token_candidate_groups.values():
        for values in groups.values():
            ids.update(values)
    return ids


def test_pool_module_matches_record() -> None:
    assert BRAKE_SOLVE_POOL_IDS == _pool("math") | _pool("code")
    assert (len(_pool("math")), len(_pool("code"))) == (140, 163)
    for domain in ("math", "code"):
        full = RECORD["domains"][domain]["full_classes"]
        assert not set(full["brake"]["ids"]) & set(full["solve"]["ids"])


def test_generated_files_are_current() -> None:
    for case in CASES:
        assert _path(*case).read_text() == gen.render(*case), _path(*case)
    assert len(CASES) == 48


@pytest.mark.parametrize("model,domain,score,p,topo", CASES)
def test_config_selects_brake_solve_pool_by_budget(model, domain, score, p, topo) -> None:
    config = load_config(_path(model, domain, score, p, topo))
    audit = config.audit
    assert audit.domains == [domain]
    assert _candidates(audit) == _pool(domain)
    assert audit.control_token_online_selection_enabled
    assert audit.control_token_online_selection_timing == "current_step"
    assert audit.control_token_online_selection_unit == "occurrence"
    assert audit.control_token_online_selection_mode == gen.SCORES[score]
    assert audit.control_token_online_budget_mode == "top_p"
    assert dict(audit.control_token_online_top_p_by_domain) == {domain: p}
    assert audit.control_token_online_min_mean_occurrences_per_step == 0.0
    assert (audit.control_token_loss_weight, audit.control_token_other_weight) == (4.0, 1.0)
    assert audit.control_token_normalize_per_domain
    assert audit.control_token_online_weight_mode == "fixed"
    build_command(config)  # the launcher accepts the whole contract


@pytest.mark.parametrize("model,domain,score,p,topo", CASES)
def test_only_selection_and_names_differ_from_reference(model, domain, score, p, topo) -> None:
    left = _flat(asdict(load_config(_path(model, domain, score, p, topo))))
    right = _flat(asdict(load_config(_reference(model, domain, topo))))
    changed = {k for k in left.keys() | right.keys() if left.get(k) != right.get(k)}
    changed = {k for k in changed if k.rsplit(".", 1)[-1] not in NAME_KEYS}
    assert changed, "selection must differ from the reference"
    assert {k.rsplit(".", 1)[-1] for k in changed} <= SELECTION_KEYS | {"domain_control_token_ids"}
    assert all(k.startswith(("audit.", "region_dpo.")) for k in changed), changed


@pytest.mark.parametrize("model,domain,score,p,topo", CASES)
def test_names_topology_and_batch(model, domain, score, p, topo) -> None:
    config = load_config(_path(model, domain, score, p, topo))
    n_gpus = int(topo[0])
    batch, tag = gen.TOPOLOGIES[topo]
    name = gen.run_name(model, domain, score, p, topo)
    assert config.runtime.wandb_run_id == name and len(name) <= 64
    assert config.trainer.experiment_name == name
    assert config.audit.output_dir == f"audit/{name}"
    assert config.trainer.n_gpus_per_node == n_gpus
    assert config.data.train_batch_size == config.actor.ppo_mini_batch_size == batch
    assert config.worker_placement.separate_ref_policy is False
    assert config.rollout.gpu_memory_utilization == 0.6
    assert _path(model, domain, score, p, topo).name.endswith(f"{topo}_b{batch}.yaml")
    assert tag in name and f"b{batch}" in name


def _positions(rank: int, entries: list[tuple[int, float, float]]) -> list[Position]:
    return [
        Position("math", 0, 0, column, token, loss, None, 1, entropy)
        for column, (token, loss, entropy) in enumerate(entries)
    ]


def _select(ranks, mode: str, head: float):
    return select_current_step(
        ranks, {"math": [300, 301, 302]}, {"math": head}, {"math": 0.0}, 0.0, False,
        unit="occurrence", head_modes={"math": mode}, tail_mode="bottom_loss",
    )


def test_entropy_selection_ranks_by_entropy_not_loss() -> None:
    # Loss ranks the high-loss low-entropy positions first; entropy must rank the opposite way.
    rank0 = [(300, 9.0, 0.1), (301, 8.0, 0.2), (302, 0.1, 3.0), (300, 0.2, 2.5), (301, 0.3, 0.05)]
    rank1 = [(302, 7.0, 0.3), (300, 0.4, 2.0)]
    ranks = [({"math": 60}, _positions(0, rank0), None), ({"math": 40}, _positions(1, rank1), None)]
    budget = math.ceil(0.04 * 100)  # 4 positions of 100 valid tokens
    by_entropy = _select(ranks, "top_entropy", 0.04)
    assert by_entropy.metrics["math/current_step/head/budget_count"] == budget
    assert by_entropy.metrics["math/current_step/head/selected_count"] == budget
    # Entropies 3.0, 2.5, 2.0, 0.3 (rank 1 column 0 is the fourth highest).
    assert by_entropy.head["math"] == {(0, 0, 0, 2), (0, 0, 0, 3), (1, 0, 0, 1), (1, 0, 0, 0)}
    by_loss = _select(ranks, "top_loss", 0.04)
    # Losses 9, 8, 7, then 0.4 (rank 1 column 1).
    assert by_loss.head["math"] == {(0, 0, 0, 0), (0, 0, 0, 1), (1, 0, 0, 0), (1, 0, 0, 1)}
    assert by_entropy.head["math"] != by_loss.head["math"]


def test_entropy_selection_requires_entropy() -> None:
    ranks = [({"math": 10}, _positions(0, [(300, 1.0, 1.0)]), None)]
    ranks[0][1][0] = Position("math", 0, 0, 0, 300, 1.0)
    with pytest.raises(ValueError, match="student entropy"):
        _select(ranks, "top_entropy", 0.5)


def _audit_stub(config_path: Path):
    return load_config(config_path).audit


def test_entropy_mode_needs_current_step_occurrence() -> None:
    audit = _audit_stub(_path("1p7b", "code", "entropy", 0.01, "3gpu_3c"))
    validate_occurrence_config(audit)
    for key, value in (
        ("control_token_online_selection_unit", "token_id"),
        ("control_token_online_selection_timing", "next_step"),
    ):
        broken = replace(_audit_stub(_path("1p7b", "code", "entropy", 0.01, "3gpu_3c")), **{key: value})
        with pytest.raises(ValueError, match="top_entropy"):
            validate_occurrence_config(broken)


def test_pool_guard_rejects_ids_outside_brake_solve_pool() -> None:
    audit = _audit_stub(_path("4b", "math", "loss", 0.01, "3gpu_3c"))
    outside = next(i for i in range(10**6) if i not in BRAKE_SOLVE_POOL_IDS and i not in _candidates_union())
    audit = replace(audit, domain_control_token_candidate_ids={"math": sorted(_pool("math") | {outside})})
    with pytest.raises(ValueError, match="candidate IDs"):
        validate_occurrence_config(audit)


def _candidates_union() -> set[int]:
    from mopd_verl.domain_gradient.frozen_taxonomy import (
        CONTROL_TOKEN_IDS, STRUCTURE_TOKEN_IDS, TOKEN_V9_CONTROL_IDS, TOKEN_V10_CANDIDATE_IDS,
    )
    return set(CONTROL_TOKEN_IDS | STRUCTURE_TOKEN_IDS | TOKEN_V9_CONTROL_IDS | TOKEN_V10_CANDIDATE_IDS)
