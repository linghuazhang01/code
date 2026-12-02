"""R1 robustness runs (2026-12-02): seed-1042 R1 and equal-weight reference, and a frequency-matched random-ID control,
1.7B Math-only and Code-only, 3gpu_3c b255. Built by scripts/build_top32kl_result_brake_controls.py."""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd
import pytest

from mopd_verl.settings import load_config

ROOT = Path(__file__).resolve().parents[1]
CLASSES = json.loads((ROOT / "configs/token_selection/list12_classes.json").read_text())
RECORD = json.loads((ROOT / "configs/token_selection/result_brake_random_control.json").read_text())
FOLDERS = {"math": ROOT / "configs/token_selection/math/taxonomy", "code": ROOT / "configs/token_selection/code"}
DOMAINS = sorted(FOLDERS)
R1 = "top32kl_result_brake_fixed4_toklog_3gpu_3c_b255.yaml"
REFERENCE = "uniform_top32kl_toklog_3gpu_3c_b255.yaml"
NAME_KEYS = {"wandb_run_id", "wandb_resume", "experiment_name", "default_local_dir", "output_dir", "path_prefix"}
SEED_KEYS = {"data.seed", "rollout.seed", "trainer.seed"}
WEIGHT_KEYS = {"audit.control_token_loss_weighting_enabled", "audit.domain_control_token_ids",
               "region_dpo.domain_control_token_ids"}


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


def _full(domain: str, cls: str) -> set[int]:
    return set(CLASSES["domains"][domain]["full_classes"][cls]["ids"])


@pytest.mark.parametrize("domain", DOMAINS)
@pytest.mark.parametrize("leaf,parent,run", [
    ("top32kl_result_brake_fixed4_toklog_3gpu_3c_b255_s1042.yaml", R1, "q1p7b-{d}-top32kl-resbrake-fixed4-toklog-3g3c-b255-s1042"),
    ("uniform_top32kl_toklog_3gpu_3c_b255_s1042.yaml", REFERENCE, "q1p7b-{d}-top32kl-opd-toklog-3g3c-b255-s1042"),
])
def test_seed_variants_change_only_the_seed(domain: str, leaf: str, parent: str, run: str) -> None:
    path = FOLDERS[domain] / leaf
    assert _diff(path, FOLDERS[domain] / parent) == SEED_KEYS
    cfg = load_config(path)
    assert cfg.data.seed == cfg.rollout.seed == cfg.trainer.seed == 1042
    name = run.format(d=domain)
    assert cfg.runtime.wandb_run_id == cfg.trainer.experiment_name == name
    assert cfg.runtime.wandb_resume == "never"
    assert cfg.audit.output_dir == f"audit/{name}"
    assert cfg.huggingface_checkpoint.path_prefix == f"checkpoints/{domain}/{name}"


@pytest.mark.parametrize("domain", DOMAINS)
def test_random_control_matches_r1_except_the_ids(domain: str) -> None:
    path = FOLDERS[domain] / "top32kl_randmatch_fixed4_toklog_3gpu_3c_b255.yaml"
    assert _diff(path, FOLDERS[domain] / REFERENCE) <= WEIGHT_KEYS
    ctrl, r1 = load_config(path).audit, load_config(FOLDERS[domain] / R1).audit
    for key in ("control_token_loss_weighting_enabled", "control_token_online_selection_enabled", "control_token_normalize_per_domain",
                "control_token_loss_weight", "control_token_other_weight", "control_token_ids"):
        assert getattr(ctrl, key) == getattr(r1, key), key
    ids, r1_ids = ctrl.domain_control_token_ids[domain], r1.domain_control_token_ids[domain]
    assert len(ids) == len(set(ids)) == len(r1_ids)
    assert ids == RECORD["domains"][domain]["ids"]
    reasoning = _full(domain, "push") | _full(domain, "brake") | _full(domain, "result") | _full(domain, "solve")
    assert not set(ids) & reasoning
    assert 151645 not in ids
    cfg = load_config(path)
    name = f"q1p7b-{domain}-top32kl-randmatch-fixed4-toklog-3g3c-b255-s42"
    assert cfg.runtime.wandb_run_id == cfg.trainer.experiment_name == name
    assert cfg.trainer.seed == 42


@pytest.mark.parametrize("domain", DOMAINS)
def test_random_control_is_frequency_matched(domain: str) -> None:
    table = pd.read_csv(ROOT / f"analysis-output/seven-class-fullset-20261104/tables/fullset_{domain}.csv")
    freq = dict(zip(table.id, table.per_1000))
    rec = RECORD["domains"][domain]
    r1_sum = sum(freq[p["r1_id"]] for p in rec["pairs"]); rand_sum = sum(freq[i] for i in rec["ids"])
    assert abs(rand_sum - r1_sum) / r1_sum < 0.05
    for p in rec["pairs"]:  # every pair within a factor of 2 in frequency
        assert 0.5 <= p["random_per_1000"] / p["r1_per_1000"] <= 2.0, p


@pytest.mark.parametrize("domain", DOMAINS)
@pytest.mark.parametrize("leaf", ["top32kl_result_brake_fixed4_toklog_3gpu_3c_b255_s1042.yaml",
                                  "uniform_top32kl_toklog_3gpu_3c_b255_s1042.yaml", "top32kl_randmatch_fixed4_toklog_3gpu_3c_b255.yaml"])
def test_schedule_and_layout(domain: str, leaf: str) -> None:
    cfg = load_config(FOLDERS[domain] / leaf)
    assert cfg.trainer.total_training_steps == 60
    assert list(cfg.huggingface_checkpoint.steps) == [60]
    assert cfg.trainer.save_freq == 1
    assert cfg.data.train_batch_size == cfg.actor.ppo_mini_batch_size == 255
    assert cfg.trainer.n_gpus_per_node == cfg.worker_placement.actor_rollout.n_gpus_per_node == cfg.runtime.slurm_allocation_gpus == 3
    assert not cfg.worker_placement.separate_ref_policy
    assert cfg.rollout.gpu_memory_utilization == 0.6
