"""Gated window (paper method) and its ablations, 2026-12-23: selection against a brute-force reference, step-level mean-one
weights, the config -> launch -> audit logger -> actor chain, validation, and the config files."""
from __future__ import annotations

import importlib.util
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

from mopd_verl.domain_gradient.gated_window import (
    SELECTIONS,
    SIDES,
    WEIGHT_KEY,
    attach_gated_window,
    select_positions,
    anchor_window,
    validate_gated_window,
)
from mopd_verl.settings import load_config

ROOT = Path(__file__).resolve().parents[1]
BRAKE, PUSH, X = 3983, 2055, 7


def _builder():
    spec = importlib.util.spec_from_file_location("gwc", ROOT / "scripts/build_gated_window_ablation_configs.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


B = _builder()


def _data(rows: int = 6, cols: int = 80, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    ids = torch.full((rows, cols), X)
    draw = torch.rand((rows, cols), generator=g)
    ids[draw < 0.05] = BRAKE
    ids[draw > 0.95] = PUSH
    lengths = torch.randint(20, cols + 1, (rows,), generator=g)
    valid = torch.arange(cols).unsqueeze(0) < lengths.unsqueeze(1)
    entropy = -torch.log(torch.rand((rows, cols), generator=g).clamp_min(1e-6)) ** 2 * -1
    entropy = entropy.abs()
    entropy[~valid] = 1e6  # padding must never matter
    return ids, valid, entropy


def _brute_window(ids, valid, anchor, radius, side="after"):
    out = np.zeros(valid.shape, bool)
    for i in range(ids.shape[0]):
        for t in range(ids.shape[1]):
            if valid[i, t]:
                out[i, t] = any(
                    valid[i, b] and int(ids[i, b]) == anchor
                    for b in range(
                        t if side == "before" else max(0, t - radius),
                        t + 1 if side == "after" else min(ids.shape[1], t + radius + 1),
                    )
                )
    return out


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("radius", [0, 4, 8, 16, 200])
def test_window_matches_brute_force(radius: int, side: str) -> None:
    ids, valid, _ = _data()
    got = anchor_window(ids == BRAKE, valid, radius, side).numpy()
    np.testing.assert_array_equal(got, _brute_window(ids, valid, BRAKE, radius, side))


def test_sides_point_the_right_way_and_together_make_the_two_sided_window() -> None:
    ids, valid = torch.full((1, 30), X), torch.ones((1, 30), dtype=torch.bool)
    ids[0, 12] = BRAKE
    where = lambda side: torch.nonzero(anchor_window(ids == BRAKE, valid, 8, side)[0]).flatten().tolist()
    assert where("after") == list(range(12, 21)) and where("before") == list(range(4, 13))
    assert where("both") == list(range(4, 21))
    ids, valid, _ = _data()
    after, before, both = (anchor_window(ids == BRAKE, valid, 8, side) for side in ("after", "before", "both"))
    assert torch.equal(after | before, both) and torch.equal(after, anchor_window(ids == BRAKE, valid, 8))
    with pytest.raises(ValueError):
        anchor_window(ids == BRAKE, valid, 8, "left")


@pytest.mark.parametrize("side", ["after", "before"])
def test_side_reaches_every_selection_through_the_driver(side: str, tmp_path: Path) -> None:
    for selection in SELECTIONS:
        batch = _batch()
        kw = {"domain_gated_window_push_token_ids": {"math": [PUSH]}} if selection == "push_topk" else {}
        m = attach_gated_window(batch, _cfg(gated_window_selection=selection, gated_window_side=side, **kw), 1, tmp_path)
        ids, valid, entropy = _data()
        w = batch.batch[WEIGHT_KEY]
        chosen = valid & (w > w[valid].min())
        window = torch.from_numpy(_brute_window(ids, valid, BRAKE, 8, side))
        rule = window & (entropy >= 1.5 * entropy[valid].mean())
        assert m["gated_window/k_rule/math"] == int(rule.sum()) > 0
        if selection == "gate":
            assert torch.equal(chosen, rule)
        elif selection != "global_topk":
            allowed = window if selection == "window_random" else torch.from_numpy(_brute_window(ids, valid, PUSH, 8, side))
            assert chosen.any() and not (chosen & ~allowed).any()
    rows = [json.loads(line) for line in (tmp_path / "gated_window.jsonl").read_text().splitlines()]
    assert [row["side"] for row in rows] == [side] * len(SELECTIONS)


def _select(selection: str, **kw):
    ids, valid, entropy = _data()
    out = select_positions(ids, valid, entropy, brake_ids=[BRAKE], push_ids=[PUSH], radius=kw.get("radius", 8),
                           tau=kw.get("tau", 1.5), selection=selection, generator=torch.Generator().manual_seed(1))
    return ids, valid, entropy, out


def test_gate_matches_the_definition_and_equals_top_k_in_window() -> None:
    ids, valid, entropy, out = _select("gate")
    window = torch.from_numpy(_brute_window(ids, valid, BRAKE, 8))
    expected = window & (entropy >= 1.5 * entropy[valid].mean())
    assert torch.equal(out["selected"], expected) and out["k"] == int(expected.sum()) > 0
    ranked = torch.sort(entropy[window], descending=True).values
    torch.testing.assert_close(torch.sort(entropy[expected], descending=True).values, ranked[: out["k"]])


def test_default_forward_budget_allows_global_selection_before_anchor() -> None:
    ids = torch.tensor([[X, X, BRAKE, X, X, X]])
    valid = torch.ones_like(ids, dtype=torch.bool)
    entropy = torch.tensor([[0., 9., 0., 6., 0., 0.]])
    args = dict(brake_ids=[BRAKE], push_ids=[], radius=2, tau=2.0)
    local = select_positions(ids, valid, entropy, selection="gate", **args)
    top = select_positions(ids, valid, entropy, selection="global_topk", **args)
    both = select_positions(ids, valid, entropy, selection="global_topk", side="both", **args)
    assert both["k"] == 2
    assert top["k"] == local["k"] == 1
    assert local["selected"].nonzero().tolist() == [[0, 3]]
    assert top["selected"].nonzero().tolist() == [[0, 1]]


def test_controls_spend_the_rules_own_count() -> None:
    ids, valid, entropy, rule = _select("gate")
    k = rule["k"]
    _, _, _, top = _select("global_topk")
    assert int(top["selected"].sum()) == k and not (top["selected"] & ~valid).any()
    assert float(entropy[top["selected"]].min()) >= float(entropy[valid & ~top["selected"]].max())
    _, _, _, rand = _select("window_random")
    window = torch.from_numpy(_brute_window(ids, valid, BRAKE, 8))
    assert int(rand["selected"].sum()) == k and not (rand["selected"] & ~window).any()
    assert not torch.equal(rand["selected"], rule["selected"])
    _, _, _, push = _select("push_topk")
    push_window = torch.from_numpy(_brute_window(ids, valid, PUSH, 8))
    assert int(push["selected"].sum()) == min(k, int(push_window.sum())) and not (push["selected"] & ~push_window).any()


def _batch(domains=("math",) * 6):
    ids, valid, entropy = _data(rows=len(domains))
    return SimpleNamespace(
        batch={"responses": ids, "response_mask": valid.long(), "student_entropy": entropy},
        non_tensor_batch={"domain": np.array(domains, dtype=object)},
    )


def _cfg(**kw):
    cfg = {"gated_window_enabled": True, "gated_window_selection": "gate", "gated_window_radius": 8,
           "gated_window_weight": 2.0, "domain_gated_window_anchor_token_ids": {"math": [BRAKE], "code": [BRAKE]},
           "domain_gated_window_tau": {"math": 1.5, "code": 1.0}}
    return {**cfg, **kw}


def test_weights_are_mean_one_per_domain_over_the_step_not_per_response(tmp_path: Path) -> None:
    batch = _batch(("math", "math", "math", "code", "code", "code"))
    metrics = attach_gated_window(batch, _cfg(), 7, tmp_path)
    w, valid = batch.batch[WEIGHT_KEY], batch.batch["response_mask"].bool()
    for rows in (slice(0, 3), slice(3, 6)):
        assert float(w[rows][valid[rows]].mean()) == pytest.approx(1.0, abs=1e-5)
        values = torch.unique(w[rows][valid[rows]])
        assert len(values) == 2 and float(values[1] / values[0]) == pytest.approx(2.0)
    per_row = [float(w[i][valid[i]].mean()) for i in range(6)]
    assert max(per_row) - min(per_row) > 1e-3  # a per-response mean would make all of these 1
    assert not w[~valid].any()
    p = metrics["gated_window/selected_share/math"]
    assert metrics["gated_window/coefficient_selected/math"] == pytest.approx(2.0 / (1.0 + p))
    row = json.loads((tmp_path / "gated_window.jsonl").read_text())
    assert row["side"] == "after"
    assert row["step"] == 7 and set(row["domains"]) == {"math", "code"}
    assert row["domains"]["math"]["selected_entropy_ratio"] >= 1.5
    assert row["domains"]["math"]["mean_response_length"] == pytest.approx(float(valid[:3].sum(-1).float().mean()))


def test_random_control_is_reproducible_and_changes_with_the_step() -> None:
    def run(step):
        batch = _batch()
        attach_gated_window(batch, _cfg(gated_window_selection="window_random"), step)
        return batch.batch[WEIGHT_KEY]

    assert torch.equal(run(3), run(3)) and not torch.equal(run(3), run(4))


def test_no_brake_gives_equal_weights_and_push_logs_its_shortfall() -> None:
    batch = _batch()
    attach_gated_window(batch, _cfg(domain_gated_window_anchor_token_ids={"math": [999999]}), 1)
    valid = batch.batch["response_mask"].bool()
    assert torch.all(batch.batch[WEIGHT_KEY][valid] == 1.0)
    batch = _batch()
    m = attach_gated_window(
        batch, _cfg(gated_window_selection="push_topk", domain_gated_window_push_token_ids={"math": [999999]}), 1)
    assert m["gated_window/selected/math"] == 0 and m["gated_window/shortfall/math"] == m["gated_window/k_rule/math"] > 0


def test_driver_rejects_missing_or_bad_entropy() -> None:
    batch = _batch()
    batch.batch["student_entropy"][0, 0] = float("nan")
    with pytest.raises(ValueError):
        attach_gated_window(batch, _cfg(), 1)
    del batch.batch["student_entropy"]
    with pytest.raises(ValueError):
        attach_gated_window(batch, _cfg(), 1)


# ---------------------------------------------------------------- the switch has to survive config -> launch -> driver -> actor


def _runtime_config(cfg) -> dict:
    from mopd_verl.launch import _audit_overrides

    out: dict = {}
    for item in _audit_overrides(cfg):
        key, _, value = item.partition("=")
        key = key.lstrip("+")
        if key.startswith("mopd_audit."):
            out[key.split(".", 1)[1]] = yaml.safe_load(value)
    return {"mopd_audit": out}


@pytest.mark.parametrize("domain", ["math", "code"])
@pytest.mark.parametrize(
    "folders,objective,tag",
    [(B.FOLDERS, "top32kl", "ours"), (B.FOLDERS, "native_opd", "ours"), *((B.FOLDERS, "top32kl", t) for t in B.VARIANTS),
     (B.FOLDERS_4B, "top32kl", "ours"), *((B.FOLDERS_4B, "top32kl", t) for t in B.VARIANTS_4B)],
    ids=lambda v: v if isinstance(v, str) else ("4b" if v is B.FOLDERS_4B else "1p7b"),
)
def test_every_config_changes_the_actor_weights(tmp_path: Path, domain: str, folders: dict, objective: str, tag: str) -> None:
    import test_domain_gradient_optimization_contracts as contracts

    from mopd_verl import verl_audit

    cfg = load_config(folders[domain] / B.file_name(tag, objective))
    runtime = _runtime_config(cfg)
    expected_side = "before" if tag == "before" else "after"
    assert runtime["mopd_audit"]["gated_window_side"] == expected_side
    runtime["mopd_audit"]["output_dir"] = str(tmp_path)
    logger_class = next(c for c in vars(verl_audit).values() if isinstance(c, type) and hasattr(c, "full_gradient_meta"))
    logger = logger_class(runtime)
    assert logger.should_compute_full_gradient(1) and logger._applied_weight_path()[0] == "gated_window"
    meta = logger.full_gradient_meta("train", 1)["mopd_full_gradient"]

    batch = _batch((domain,) * 6)
    pick = torch.tensor(cfg.audit.domain_gated_window_push_token_ids.get(domain, [PUSH]))[0]
    batch.batch["responses"][batch.batch["responses"] == PUSH] = pick
    batch.batch["responses"][batch.batch["responses"] == BRAKE] = cfg.audit.domain_gated_window_anchor_token_ids[domain][0]
    attach_gated_window(batch, runtime["mopd_audit"], 1)
    with contracts.DomainGradientOptimizationContractTests()._stubbed_verl(torch):
        from mopd_verl.domain_gradient.audit import DomainGradientAudit

        audit = DomainGradientAudit(SimpleNamespace(actor_optimizer=SimpleNamespace(param_groups=[{}])), meta)
        assert audit._production_weighting_enabled() and not audit.enabled  # weights without gradient replays
        mask = audit.training_gradient_mask(batch)
        assert torch.equal(mask, batch.batch[WEIGHT_KEY]) and len(torch.unique(mask[batch.batch["response_mask"].bool()])) == 2
        del batch.batch[WEIGHT_KEY]
        with pytest.raises(ValueError):
            audit.training_gradient_mask(batch)
        silent = DomainGradientAudit(
            SimpleNamespace(actor_optimizer=SimpleNamespace(param_groups=[{}])), {**meta, "gated_window_enabled": False})
        batch.batch[WEIGHT_KEY] = mask
        with pytest.raises(ValueError):
            silent.training_gradient_mask(batch)


def test_weight_key_reaches_the_actor_and_the_trainer_calls_the_driver() -> None:
    actor = (ROOT / "third_party/verl/verl/workers/actor/dp_actor.py").read_text()
    trainer = (ROOT / "third_party/verl/verl/trainer/ppo/ray_trainer.py").read_text()
    assert f'"{WEIGHT_KEY}",' in actor
    assert trainer.index("attach_gated_window(\n") < trainer.index("self.actor_rollout_wg.update_actor(batch)")


# ---------------------------------------------------------------- settings and configs


def test_builder_is_up_to_date() -> None:
    files = B.all_files()
    assert len(files) == 32
    for path, text in files.items():
        assert path.read_text() == text, path
    for folder in (*B.FOLDERS.values(), *B.FOLDERS_4B.values()):
        assert {p for p in folder.glob("*.yaml")} == {p for p in files if p.parent == folder}


NAMES = {"output_dir": ""}


@pytest.mark.parametrize("domain", ["math", "code"])
def test_configs_differ_from_their_reference_only_where_the_row_says(domain: str) -> None:
    folder = B.FOLDERS[domain]
    record = json.loads(B.RECORD.read_text())["domains"][domain]["full_classes"]
    tau = {"math": 2.5, "code": 2.0}[domain]
    ours = load_config(folder / B.file_name("ours"))
    a = ours.audit
    assert (a.gated_window_selection, a.gated_window_radius, a.gated_window_weight) == ("gate", 8, 2.0)
    assert a.gated_window_side == "after"
    assert a.domain_gated_window_tau == {domain: tau} and list(a.domains) == [domain]
    assert sorted(a.domain_gated_window_anchor_token_ids[domain]) == sorted(record["brake"]["ids"])
    for objective, stem in (("top32kl", "uniform_top32kl"), ("native_opd", "native_opd")):
        run = load_config(folder / B.file_name("ours", objective))
        parent = load_config((folder / B.PARENTS[domain] / f"{stem}_toklog_4gpu_4c_b256.yaml").resolve())
        for part in ("actor", "rollout", "data", "model", "worker_placement"):
            assert getattr(run, part) == getattr(parent, part), part
        off = dict(gated_window_enabled=False, domain_gated_window_anchor_token_ids={}, domain_gated_window_tau={}, **NAMES)
        assert replace(run.audit, **off) == replace(parent.audit, **NAMES)
        assert run.trainer.n_gpus_per_node == 4 and run.data.train_batch_size == run.actor.ppo_mini_batch_size == 256
        assert run.trainer.save_freq == 1 and run.trainer.total_training_steps == 60
        assert run.rollout.gpu_memory_utilization == 0.6 and run.worker_placement.separate_ref_policy is False
    changed = {
        "global_entropy": dict(gated_window_selection="global_topk"),
        "push_anchor": dict(gated_window_selection="push_topk",
                            domain_gated_window_push_token_ids={domain: sorted(record["push"]["ids"])}),
        "random_window": dict(gated_window_selection="window_random"),
        "r4": dict(gated_window_radius=4), "r16": dict(gated_window_radius=16),
        "tau_low": dict(domain_gated_window_tau={domain: tau - 0.5}),
        "tau_high": dict(domain_gated_window_tau={domain: tau + 0.5}),
        "after": dict(gated_window_side="after"), "before": dict(gated_window_side="before"),
        "after_r16": dict(gated_window_side="after", gated_window_radius=16),
        "lambda4": dict(gated_window_weight=4.0),
        "r4_lambda4": dict(gated_window_radius=4, gated_window_weight=4.0),
    }
    assert set(changed) == set(B.VARIANTS)
    names = set()
    for tag, fields in changed.items():
        run = load_config(folder / B.file_name(tag))
        assert replace(run.audit, **NAMES) == replace(a, **NAMES, **fields), tag
        assert (run.actor, run.rollout, run.data) == (ours.actor, ours.rollout, ours.data)
        name = run.runtime.wandb_run_id
        assert name == run.trainer.experiment_name == run.audit.output_dir.split("/")[-1] and len(name) <= 64
        names.add(name)
    assert len(names) == len(changed)


@pytest.mark.parametrize("domain", ["math", "code"])
def test_4b_method_is_the_1p7b_method_on_the_4b_equal_weight_reference(domain: str) -> None:
    run = load_config(B.FOLDERS_4B[domain] / B.file_name("ours"))
    small = load_config(B.FOLDERS[domain] / B.file_name("ours"))
    parent = load_config(B.FOLDERS_4B[domain].parent / B.PARENT_4B)
    for part in ("actor", "rollout", "data", "model", "worker_placement"):
        assert getattr(run, part) == getattr(parent, part), part
    off = dict(gated_window_enabled=False, domain_gated_window_anchor_token_ids={}, domain_gated_window_tau={}, **NAMES)
    assert replace(run.audit, **off) == replace(parent.audit, **NAMES)
    keys = [k for k in vars(run.audit) if "gated_window" in k]
    assert len(keys) >= 9 and {k: getattr(run.audit, k) for k in keys} == {k: getattr(small.audit, k) for k in keys}
    assert (run.audit.gated_window_side, run.audit.gated_window_radius) == ("after", 8)
    assert (run.actor, run.rollout, run.data) == (small.actor, small.rollout, small.data)
    assert run.model.student_path.endswith("Qwen3-4B") and small.model.student_path.endswith("Qwen3-1.7B")
    assert replace(run.model, student_path="") == replace(small.model, student_path="")
    assert run.trainer.n_gpus_per_node == 4 and run.data.train_batch_size == run.actor.ppo_mini_batch_size == 256
    assert run.trainer.save_freq == 1 and run.trainer.total_training_steps == 60
    assert run.rollout.gpu_memory_utilization == 0.6 and run.worker_placement.separate_ref_policy is False
    name = f"q4b-{domain}-top32kl-gw-fwd-ours-4g4c-b256-s42"
    assert name == run.runtime.wandb_run_id == run.trainer.experiment_name == run.audit.output_dir.split("/")[-1]
    assert run.huggingface_checkpoint.path_prefix == f"checkpoints/qwen4b/{domain}/{name}"


@pytest.mark.parametrize("domain", ["math", "code"])
def test_4b_global_entropy_changes_only_the_selection_and_matches_1p7b(domain: str) -> None:
    ours, run = (load_config(B.FOLDERS_4B[domain] / B.file_name(tag)) for tag in ("ours", "global_entropy"))
    small = load_config(B.FOLDERS[domain] / B.file_name("global_entropy"))
    assert replace(run.audit, **NAMES) == replace(ours.audit, **NAMES, gated_window_selection="global_topk")
    for part in ("actor", "rollout", "data", "model", "worker_placement"):
        assert getattr(run, part) == getattr(ours, part), part
    keys = [k for k in vars(run.audit) if "gated_window" in k]
    assert {k: getattr(run.audit, k) for k in keys} == {k: getattr(small.audit, k) for k in keys}
    name = f"q4b-{domain}-top32kl-gw-fwd-globalentropy-4g4c-b256-s42"
    assert name == run.runtime.wandb_run_id == run.trainer.experiment_name == run.audit.output_dir.split("/")[-1]
    assert run.huggingface_checkpoint.path_prefix == f"checkpoints/qwen4b/{domain}/{name}"


def test_validation_rejects_settings_that_would_change_the_rule() -> None:
    cfg = load_config(B.FOLDERS["math"] / B.file_name("ours"))
    a = cfg.audit
    validate_gated_window(a, cfg.actor, step_batch_size=256)
    for bad in (dict(gated_window_selection="top"), dict(gated_window_side="left"), dict(gated_window_radius=-1), dict(gated_window_weight=0.0),
                dict(domain_gated_window_tau={}), dict(domain_gated_window_anchor_token_ids={"math": []}),
                dict(gated_window_selection="push_topk"), dict(domain_gated_window_push_token_ids={"math": [PUSH]}),
                dict(control_token_loss_weighting_enabled=True), dict(enabled=False), dict(gated_window_enabled=False)):
        with pytest.raises(ValueError):
            validate_gated_window(replace(a, **bad))
    with pytest.raises(ValueError):
        validate_gated_window(a, cfg.actor, step_batch_size=512)
    with pytest.raises(ValueError):
        validate_gated_window(a, replace(cfg.actor, loss_agg_mode="seq-mean"), step_batch_size=256)
    assert set(SELECTIONS) == {"gate", "global_topk", "push_topk", "window_random"}
