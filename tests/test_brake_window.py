"""Brake-anchored window (M2), adaptive control weight (M3) and brake monitor (M4), 2026-12-15: masks, ratios, the weight
function, the driver hook on a fake batch, the actor path, settings validation, launch overrides and the six configs."""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from mopd_verl.domain_gradient.brake_window import (
    ADAPTIVE_CONTROL_KEY,
    ADAPTIVE_WINDOW_KEY,
    MIN_GROUP_POSITIONS,
    WINDOW_MASK_KEY,
    attach_brake_window,
    clip_weight,
    inside_fence_mask,
    kl_ratio,
    window_mask,
)
from mopd_verl.domain_gradient.phase_control import phase_token_weights
from mopd_verl.settings import _validate_brake_window, load_config

ROOT = Path(__file__).resolve().parents[1]
FOLDERS = {"math": ROOT / "configs/token_selection/math/taxonomy", "code": ROOT / "configs/token_selection/code"}
CLASSES = json.loads((ROOT / "configs/token_selection/list12_classes.json").read_text())["domains"]
TAGS = ("m1m2", "m1m3", "m1m2m3")
BRAKE, SOLVE, X, FENCE = 3983, 50, 7, 73594  # anchor (in pool), pool-only, ordinary, ``` fence

# ---------------------------------------------------------------- masks


def test_window_mask_stays_in_row_skips_padding_and_excluded() -> None:
    anchors = torch.tensor([[1, 0, 0, 0, 0, 1], [0, 0, 1, 0, 0, 0]], dtype=torch.bool)
    valid = torch.tensor([[1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 0, 0]])
    exclude = torch.zeros_like(anchors); exclude[0, 2] = True
    w = window_mask(anchors, valid, 3, exclude=exclude)
    assert w[0].tolist() == [False, True, False, True, False, False]  # +1..+3 of col 0, minus excluded col 2
    assert w[1].tolist() == [False, False, False, True, False, False]  # padding after col 3 is not in the window


def test_inside_fence_mask_toggles_and_excludes_fences() -> None:
    ids = torch.tensor([[X, FENCE, X, X, FENCE, X, FENCE, X]])
    assert inside_fence_mask(ids, [FENCE])[0].tolist() == [False, False, True, True, False, False, False, True]
    assert not inside_fence_mask(ids, []).any()


def test_kl_ratio_needs_enough_positions_and_positive_denominator() -> None:
    n = MIN_GROUP_POSITIONS
    neg_a = torch.cat([torch.full((n,), 0.8), torch.full((n,), 0.2)])
    group = torch.cat([torch.ones(n), torch.zeros(n)]).bool()
    assert kl_ratio(neg_a, group, ~group) == pytest.approx(4.0)
    assert kl_ratio(neg_a, group & (torch.arange(2 * n) < 3), ~group) is None
    assert kl_ratio(-neg_a, group, ~group) is None  # mean(-A | other) <= 0
    assert clip_weight(4.0, 2.0, 1.0, 3.0) == 3.0 and clip_weight(0.5, 2.0, 1.0, 3.0) == 1.0
    assert clip_weight(None, 2.0, 1.0, 3.0) == 2.0

# ---------------------------------------------------------------- weight function


def _common(**kw):
    base = dict(domain_token_ids={"math": [BRAKE, SOLVE]}, control_weight=4.0, phase_enabled=False, span_enabled=False,
                phase_gates={}, span_length=0, span_decay_tau=1.0, normalize_per_domain=False, other_weight=1.0)
    base.update(kw)
    return base


def test_window_and_row_weights_before_normalisation() -> None:
    ids = torch.tensor([[BRAKE, X, X, X, X, SOLVE, X]])
    valid = torch.ones_like(ids)
    window = torch.tensor([[False, True, True, True, False, False, False]])
    w = phase_token_weights(ids, valid, ["math"], window_mask=window, window_weight=3.0, **_common())
    assert w[0].tolist() == [4.0, 3.0, 3.0, 3.0, 1.0, 4.0, 1.0]
    w = phase_token_weights(ids, valid, ["math"], window_mask=window, row_control_weight=torch.tensor([2.0]),
                            row_window_weight=torch.tensor([1.5]), **_common())
    assert w[0].tolist() == [2.0, 1.5, 1.5, 1.5, 1.0, 2.0, 1.0]
    w = phase_token_weights(ids, valid, ["math"], window_mask=window, window_weight=3.0,
                            **_common(normalize_per_domain=True))
    torch.testing.assert_close(w.mean(), torch.tensor(1.0))
    torch.testing.assert_close(w[0, 0] / w[0, 6], torch.tensor(4.0))
    with pytest.raises(ValueError):
        phase_token_weights(ids, valid, ["math"], window_mask=window[:, :3], **_common())
    assert phase_token_weights(ids, valid, ["math"], **_common())[0].tolist() == [4.0, 1, 1, 1, 1, 4.0, 1]

# ---------------------------------------------------------------- driver hook


def _fake_batch(domain: str = "math", rows: int = 2, length: int = 200, fence_row: bool = False):
    """Row pattern: [BRAKE, X, X, X, X, SOLVE, X, X] repeated. A: brake -1.6, window (+1..+3) -0.8, solve -0.4, other -0.2."""

    pattern = [BRAKE, X, X, X, X, SOLVE, X, X]
    neg_a = [1.6, 0.8, 0.8, 0.8, 0.2, 0.4, 0.2, 0.2]
    ids = torch.tensor([(pattern * (length // len(pattern)))[:length]] * rows)
    neg = torch.tensor([(neg_a * (length // len(neg_a)))[:length]] * rows)
    if fence_row:
        ids[-1, 0] = FENCE  # second row: everything after col 0 is inside a fence
    old = torch.full(ids.shape, -1.0)
    batch = SimpleNamespace(
        batch={"responses": ids, "response_mask": torch.ones_like(ids), "old_log_probs": old, "ref_log_prob": old - neg,
               "student_entropy": torch.full(ids.shape, 0.5)},
        non_tensor_batch={"domain": np.array([domain] * rows, dtype=object)})
    return batch


def _cfg(**kw):
    cfg = {"control_token_loss_weight": 4.0, "domain_control_token_ids": {"math": [BRAKE, SOLVE], "code": [BRAKE, SOLVE]},
           "domain_brake_window_anchor_token_ids": {"math": [BRAKE], "code": [BRAKE]}, "brake_window_length": 3,
           "brake_window_weight": 4.0, "adaptive_control_weight_min": 1.0, "adaptive_control_weight_max": 4.0}
    cfg.update(kw)
    return cfg


def test_driver_window_only_attaches_mask_and_monitor(tmp_path: Path) -> None:
    batch = _fake_batch()
    metrics = attach_brake_window(batch, _cfg(brake_window_enabled=True, brake_monitor_enabled=True), 3, tmp_path)
    w = batch.batch[WINDOW_MASK_KEY]
    assert w[0, :8].tolist() == [False, True, True, True, False, False, False, False]
    assert ADAPTIVE_CONTROL_KEY not in batch.batch
    assert metrics["brake_monitor/brake_per1k/math"] == pytest.approx(125.0)
    assert metrics["brake_monitor/brake_A/math"] == pytest.approx(-1.6)
    assert metrics["brake_monitor/next1_A/math"] == pytest.approx(-0.8)
    assert metrics["brake_monitor/window_share/math"] == pytest.approx(3 / 8)
    assert metrics["brake_monitor/applied_pool_weight/math"] == 4.0
    record = json.loads((tmp_path / "brake_monitor.jsonl").read_text().splitlines()[0])
    assert record["step"] == 3 and record["domains"]["math"]["next1_student_entropy"] == pytest.approx(0.5)


def test_driver_adaptive_weights_follow_the_reverse_kl_ratio() -> None:
    batch = _fake_batch()
    metrics = attach_brake_window(batch, _cfg(brake_window_enabled=True, adaptive_control_weight_enabled=True), 1)
    # other = positions 4, 6, 7 (-A 0.2); pool = brake 1.6 and solve 0.4 -> mean 1.0 -> ratio 5 -> clipped 4;
    # window = 0.8 -> ratio 4.
    assert metrics["brake_monitor/pool_kl_ratio/math"] == pytest.approx(5.0)
    assert batch.batch[ADAPTIVE_CONTROL_KEY].tolist() == [4.0, 4.0]
    assert batch.batch[ADAPTIVE_WINDOW_KEY].tolist() == pytest.approx([4.0, 4.0])
    batch = _fake_batch()
    attach_brake_window(batch, _cfg(adaptive_control_weight_enabled=True, adaptive_control_weight_max=10.0), 1)
    # without the window, "other" also holds the 0.8 positions: (3 * 0.8 + 3 * 0.2) / 6 = 0.5 -> ratio 2
    assert batch.batch[ADAPTIVE_CONTROL_KEY].tolist() == pytest.approx([2.0, 2.0])
    assert WINDOW_MASK_KEY not in batch.batch and ADAPTIVE_WINDOW_KEY not in batch.batch


def test_driver_prose_only_skips_anchors_inside_fences() -> None:
    batch = _fake_batch(domain="code", fence_row=True)
    metrics = attach_brake_window(batch, _cfg(brake_window_enabled=True, brake_window_prose_only=True), 1)
    w = batch.batch[WINDOW_MASK_KEY]
    assert w[0].any() and not w[1].any()
    assert 0.4 < metrics["brake_monitor/brake_in_code_share/code"] < 0.6


def test_driver_rejects_two_teachers_and_missing_log_probs() -> None:
    batch = _fake_batch(); batch.batch["code_teacher_log_prob"] = batch.batch["ref_log_prob"]
    with pytest.raises(ValueError):
        attach_brake_window(batch, _cfg(brake_window_enabled=True), 1)
    batch = _fake_batch(); del batch.batch["ref_log_prob"]
    with pytest.raises(ValueError):
        attach_brake_window(batch, _cfg(brake_monitor_enabled=True), 1)

# ---------------------------------------------------------------- actor


def test_actor_applies_window_and_adaptive_weights(tmp_path: Path) -> None:
    import test_domain_gradient_optimization_contracts as contracts

    with contracts.DomainGradientOptimizationContractTests()._stubbed_verl(torch):
        from mopd_verl.domain_gradient.audit import DomainGradientAudit

        actor = SimpleNamespace(actor_optimizer=SimpleNamespace(param_groups=[{}]))
        meta = {"domains": ["math"], "control_token_loss_weighting_enabled": True, "control_token_loss_weight": 4.0,
                "control_token_normalize_per_domain": False, "control_token_online_selection_enabled": False,
                "domain_control_token_ids": {"math": [BRAKE, SOLVE]}, "brake_window_enabled": True,
                "brake_window_weight": 3.0, "adaptive_control_weight_enabled": True,
                "output_dir": str(tmp_path), "step": 1}
        audit = DomainGradientAudit(actor, meta)
        ids = torch.tensor([[BRAKE, X, X, SOLVE, X]])
        batch = SimpleNamespace(batch={
            "responses": ids, "response_mask": torch.ones_like(ids).bool(),
            WINDOW_MASK_KEY: torch.tensor([[False, True, True, False, False]]),
            ADAPTIVE_CONTROL_KEY: torch.tensor([2.5]), ADAPTIVE_WINDOW_KEY: torch.tensor([1.5]),
        }, non_tensor_batch={"domain": ["math"]})
        torch.testing.assert_close(audit.training_gradient_mask(batch), torch.tensor([[2.5, 1.5, 1.5, 2.5, 1.0]]))
        del batch.batch[ADAPTIVE_WINDOW_KEY]
        torch.testing.assert_close(audit.training_gradient_mask(batch), torch.tensor([[2.5, 3.0, 3.0, 2.5, 1.0]]))
        del batch.batch[WINDOW_MASK_KEY]
        with pytest.raises(ValueError):
            audit.training_gradient_mask(batch)

# ---------------------------------------------------------------- settings, launch, configs


def _audit(domain: str, tag: str, topo: str = "4gpu_4c"):
    return load_config(FOLDERS[domain] / f"top32kl_brake_solve_{tag}_toklog_{topo}_b256.yaml").audit


@pytest.mark.parametrize("domain", ["math", "code"])
def test_8gpu_m1_matches_the_4gpu_m1_except_topology(domain: str) -> None:
    four = load_config(FOLDERS[domain] / "top32kl_brake_solve_fixed4_toklog_4gpu_4c_b256.yaml")
    eight = load_config(FOLDERS[domain] / "top32kl_brake_solve_fixed4_toklog_8gpu_8c_b256.yaml")
    assert replace(eight.audit, output_dir=four.audit.output_dir) == four.audit
    assert eight.trainer.n_gpus_per_node == 8 and eight.data.train_batch_size == 256
    assert eight.actor.ppo_mini_batch_size == 256 and eight.rollout.gpu_memory_utilization == 0.6


@pytest.mark.parametrize("topo", ["4gpu_4c", "8gpu_8c"])
@pytest.mark.parametrize("domain", ["math", "code"])
@pytest.mark.parametrize("tag", TAGS)
def test_configs_extend_m1_and_set_only_the_new_fields(domain: str, tag: str, topo: str) -> None:
    a = _audit(domain, tag, topo)
    base = load_config(FOLDERS[domain] / f"top32kl_brake_solve_fixed4_toklog_{topo}_b256.yaml").audit
    assert a.domain_control_token_ids == base.domain_control_token_ids and a.control_token_loss_weight == 4.0
    assert a.control_token_normalize_per_domain and a.brake_monitor_enabled
    assert sorted(a.domain_brake_window_anchor_token_ids[domain]) == sorted(CLASSES[domain]["full_classes"]["brake"]["ids"])
    assert set(a.domain_brake_window_anchor_token_ids[domain]) <= set(a.domain_control_token_ids[domain])
    assert a.brake_window_enabled == ("m2" in tag) and a.adaptive_control_weight_enabled == ("m3" in tag)
    assert a.brake_window_prose_only == (domain == "code" and "m2" in tag)
    assert (a.adaptive_control_weight_min, a.adaptive_control_weight_max) == (1.0, 4.0)
    assert len(a.output_dir.split("/")[-1]) <= 64 and tag in a.output_dir


@pytest.mark.parametrize("topo", ["4gpu_4c", "8gpu_8c"])
@pytest.mark.parametrize("domain", ["math", "code"])
@pytest.mark.parametrize("tag", ("fixed4",) + TAGS)
def test_brake_only_family(domain: str, tag: str, topo: str) -> None:
    cfg = load_config(FOLDERS[domain] / f"top32kl_brake_{tag}_toklog_{topo}_b256.yaml")
    a = cfg.audit
    ids = sorted(CLASSES[domain]["full_classes"]["brake"]["ids"])
    assert sorted(a.domain_control_token_ids[domain]) == ids and list(a.domain_control_token_ids) == [domain]
    assert sorted(a.domain_brake_window_anchor_token_ids[domain]) == ids
    assert a.control_token_loss_weight == 4.0 and a.control_token_other_weight == 1.0
    assert a.control_token_normalize_per_domain and not a.control_token_online_selection_enabled
    assert a.brake_monitor_enabled  # M4 always on
    assert a.brake_window_enabled == ("m2" in tag) and a.adaptive_control_weight_enabled == ("m3" in tag)
    assert a.brake_window_prose_only == (domain == "code" and "m2" in tag)
    if "m2" in tag:
        assert (a.brake_window_length, a.brake_window_weight) == (3, 4.0)
    run = a.output_dir.split("/")[-1]
    assert run == f"q1p7b-{domain}-top32kl-brk-{'m1' if tag == 'fixed4' else tag}-{topo.replace('gpu_', 'g')}-b256-s42"
    assert len(run) <= 64 and cfg.runtime.wandb_run_id == run == cfg.trainer.experiment_name
    gpus = int(topo.split("gpu")[0])
    assert cfg.trainer.n_gpus_per_node == gpus and cfg.data.train_batch_size == 256
    assert cfg.rollout.gpu_memory_utilization == 0.6
    uniform = load_config(FOLDERS[domain] / f"uniform_top32kl_toklog_{topo}_b256.yaml")
    assert cfg.actor == uniform.actor and cfg.rollout == uniform.rollout and cfg.data == uniform.data


def test_validation_rejects_bad_settings() -> None:
    a = _audit("math", "m1m2m3")
    _validate_brake_window(a)
    for bad in (dict(domain_brake_window_anchor_token_ids={}), dict(brake_window_length=0),
                dict(brake_window_weight=-1.0), dict(adaptive_control_weight_min=5.0),
                dict(answer_state_scope="post"), dict(control_token_loss_weighting_enabled=False),
                dict(domain_brake_window_anchor_token_ids={"code": [BRAKE]})):
        with pytest.raises(ValueError):
            _validate_brake_window(replace(a, **bad))
    off = replace(a, brake_window_enabled=False, adaptive_control_weight_enabled=False, brake_monitor_enabled=False,
                  brake_window_prose_only=False)
    with pytest.raises(ValueError):  # anchors without any user
        _validate_brake_window(off)
    _validate_brake_window(replace(off, domain_brake_window_anchor_token_ids={}))


def test_launch_overrides_carry_the_new_fields() -> None:
    from mopd_verl.launch import _audit_overrides

    cfg = load_config(FOLDERS["code"] / "top32kl_brake_solve_m1m2m3_toklog_4gpu_4c_b256.yaml")
    lines = set(_audit_overrides(cfg))
    for key in ("brake_window_enabled=true", "brake_window_length=3", "brake_window_weight=4.0",
                "brake_window_prose_only=true", "brake_window_fence_token_ids=[41233, 54275, 73594]",
                "adaptive_control_weight_enabled=true", "adaptive_control_weight_min=1.0",
                "adaptive_control_weight_max=4.0", "brake_monitor_enabled=true"):
        assert f"+mopd_audit.{key}" in lines
    assert any(line.startswith("+mopd_audit.domain_brake_window_anchor_token_ids={code: [30, 537,") for line in lines)


def test_builder_is_up_to_date() -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location("bwc", ROOT / "scripts/build_brake_window_configs.py")
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    for domain, folder in module.FOLDERS.items():
        assert (folder / module.base("8gpu_8c")).read_text() == module.render_m1_8gpu(domain)
        for topo in module.TOPOLOGIES:
            for tag in module.VARIANTS:
                path = folder / f"top32kl_brake_solve_{tag}_toklog_{topo}_b256.yaml"
                assert path.read_text() == module.render(domain, tag, topo)
        for topo in module.TOPOLOGIES:
            assert (folder / module.brake_base(topo)).read_text() == module.render_brake_m1(domain, topo)
            for tag in module.VARIANTS:
                path = folder / f"top32kl_brake_{tag}_toklog_{topo}_b256.yaml"
                assert path.read_text() == module.render_brake(domain, tag, topo)
