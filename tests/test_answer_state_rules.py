"""Answer-state, sign-aware gating on top of native R1 (2026-12-02): candidate parsing, per-row wanted directions, the
actor-side demotion by sign of A, the driver hook with a fake scorer, the weight function, settings validation and configs."""
from __future__ import annotations

import json
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from mopd_verl.domain_gradient.answer_state import (
    DIRECTION_KEY,
    attach_answer_state_directions,
    candidates,
    demote_from_directions,
    find_boxes,
    find_code_blocks,
    normalize_scope,
    row_directions,
)
from mopd_verl.domain_gradient.config import _answer_state_enabled
from mopd_verl.domain_gradient.phase_control import phase_token_weights
from mopd_verl.settings import _validate_answer_state, load_config

ROOT = Path(__file__).resolve().parents[1]
CLASSES = json.loads((ROOT / "configs/token_selection/list12_classes.json").read_text())["domains"]
FOLDERS = {"math": ROOT / "configs/token_selection/math/taxonomy", "code": ROOT / "configs/token_selection/code"}
R1 = "native_opd_resbrake_fixed4_toklog_8gpu_8c_b256.yaml"
VARIANTS = {"signpost": "post", "signall": "all"}
EOS, BUT, FIN, X = 151645, 3983, 13023, 7  # stop, reflection (推理阻力), concluding (结果结构), not pooled
POOL, BRAKE = frozenset({EOS, BUT, FIN}), frozenset({BUT})

# ---------------------------------------------------------------- parsing


def test_find_boxes_balanced_and_unclosed() -> None:
    text = b"so \\boxed{\\frac{1}{2}} then \\boxed {3} and \\boxed{4"
    assert [a for _, _, a in find_boxes(text)] == ["\\frac{1}{2}", "3"]


def test_code_blocks_and_complete_filter() -> None:
    text = b"```python\nx = int(input())\nprint(x)\n```\ndraft\n```python\nfor i in\n```\n```python\nprint(1"
    assert len(find_code_blocks(text)) == 2
    assert len(candidates("code", text, "all")) == 2
    kept = candidates("code", text, "complete")
    assert len(kept) == 1 and "x = int(input())" in kept[0][2] and kept[0][2].count("```") == 2
    assert candidates("math", b"\\boxed{7}", "complete")[0][2] == "\\boxed{7}"


def test_normalize_scope_handles_yaml_off() -> None:
    assert normalize_scope(False) == normalize_scope(None) == normalize_scope("off") == "off"
    assert normalize_scope("all") == "all"
    assert not _answer_state_enabled({"answer_state_scope": False})
    assert _answer_state_enabled({"answer_state_scope": "post"})

# ---------------------------------------------------------------- per-row directions


def _row(pieces):
    ids = [i for i, _ in pieces]
    starts = np.zeros(len(pieces) + 1, dtype=np.int64); starts[1:] = np.cumsum([len(p) for _, p in pieces])
    return ids, starts, b"".join(p for _, p in pieces)


# 0 But | 1 Final | 2 box1 | 3 But | 4 Final | 5 x | 6 box2 | 7 But | 8 Final | 9 <|im_end|>
PIECES = [(BUT, b"But"), (FIN, b"Final"), (X, b"\\boxed{1}"), (BUT, b"But"), (FIN, b"Final"), (X, b"x"),
          (X, b"\\boxed{2}"), (BUT, b"But"), (FIN, b"Final"), (EOS, b"<|im_end|>")]


def _dirs(labels, scope="post", pieces=PIECES):
    ids, starts, text = _row(pieces)
    return list(row_directions(ids, starts, candidates("math", text, "complete"), labels, pool_ids=POOL, brake_ids=BRAKE,
                               stop_token_id=EOS, scope=scope))


def test_post_scope_wrong_then_right() -> None:
    # after wrong box1 (next right): reflection +1, concluding +1; after right box2: reflection -1, concluding -1, stop +1
    assert _dirs([False, True]) == [0, 0, 0, 1, 1, 0, 0, -1, -1, 1]


def test_post_scope_wrong_then_wrong_and_right_then_wrong() -> None:
    assert _dirs([False, False]) == [0, 0, 0, 1, -1, 0, 0, 1, -1, -1]  # after wrong: concluding -1, stop -1
    assert _dirs([True, False]) == [0, 0, 0, -1, -1, 0, 0, 1, -1, -1]


def test_all_scope_adds_the_prefix_by_first_outcome() -> None:
    assert _dirs([True, True], scope="all")[:3] == [1, 1, 0]
    assert _dirs([False, True], scope="all")[:3] == [-1, -1, 0]
    no_answer = [(BUT, b"But"), (FIN, b"Final"), (X, b"x"), (EOS, b"<|im_end|>")]
    assert _dirs([], scope="all", pieces=no_answer) == [-1, -1, 0, -1]
    assert _dirs([], scope="post", pieces=no_answer) == [0, 0, 0, 0]


def test_unknown_labels_give_zero() -> None:
    assert _dirs([None, True], scope="all") == [0, 0, 0, 0, 0, 0, 0, -1, -1, 1]
    assert _dirs([False, None]) == [0, 0, 0, 1, 0, 0, 0, 0, 0, 0]  # concluding needs a known next; after unknown nothing

# ---------------------------------------------------------------- actor-side demotion


def test_demote_by_direction_and_sign() -> None:
    d = torch.tensor([[0, 1, 1, -1, -1]], dtype=torch.int8)
    a = torch.tensor([[-1.0, -0.5, 0.4, -0.3, 0.2]])
    assert demote_from_directions(d, a).tolist() == [[False, True, False, False, True]]
    with pytest.raises(ValueError):
        demote_from_directions(d, torch.zeros(1, 4))

# ---------------------------------------------------------------- driver hook


class _Tok:
    def __init__(self, table):
        self.table = table

    def convert_ids_to_tokens(self, token_id):
        return self.table[int(token_id)]


def test_attach_builds_response_aligned_directions_with_padding() -> None:
    surf = {X: "x", BUT: "But", FIN: "Final", EOS: "<|im_end|>", 11: "\\boxed{1}", 12: "\\boxed{2}", 0: "<pad>"}
    responses = torch.tensor([[BUT, 11, BUT, FIN, 12, BUT, EOS, 0, 0], [X, BUT, EOS, 0, 0, 0, 0, 0, 0]])
    response_mask = torch.tensor([[1] * 7 + [0, 0], [1, 1, 1] + [0] * 6])
    batch = SimpleNamespace(
        batch={"responses": responses, "response_mask": response_mask},
        non_tensor_batch={"domain": np.array(["math", "math"], dtype=object),
                          "data_source": np.array(["DeepMath-103K"] * 2, dtype=object),
                          "reward_model": np.array([{"ground_truth": "2"}, {"ground_truth": "2"}], dtype=object),
                          "extra_info": np.array([{}, {}], dtype=object)})
    calls = {}

    def fake_score(srcs, sols, gts, extras):
        calls["sols"] = list(sols)
        return [{"score": float(s == "\\boxed{" + g + "}")} for s, g in zip(sols, gts)]

    cfg = {"answer_state_scope": "all", "domain_control_token_ids": {"math": sorted(POOL)},
           "domain_answer_state_brake_token_ids": {"math": [BUT]}}
    metrics = attach_answer_state_directions(batch, _Tok(surf), cfg, score_fn=fake_score)
    d = batch.batch[DIRECTION_KEY]
    assert calls["sols"] == ["\\boxed{1}", "\\boxed{2}"]
    assert d.shape == responses.shape and d.dtype == torch.int8
    # row 0: first box wrong -> prefix But -1; after wrong (next right): But +1, Final +1; after right: But -1, stop +1
    assert d[0].tolist() == [-1, 0, 1, 1, 0, -1, 1, 0, 0]
    assert d[1].tolist() == [0, -1, -1, 0, 0, 0, 0, 0, 0]  # no candidate: pool tokens -1
    assert metrics["answer_state/score_timeouts_or_errors"] == 0 and metrics["answer_state/pool_tokens"] == 7

# ---------------------------------------------------------------- weights


def test_demoted_pool_positions_get_the_other_weight_then_mean_one() -> None:
    token_ids = torch.tensor([[10, 11, 10, 12]])
    common = dict(domain_token_ids={"math": [10]}, control_weight=4.0, phase_enabled=False, span_enabled=False,
                  phase_gates={}, span_length=0, span_decay_tau=1.0, normalize_per_domain=True, other_weight=1.0)
    w = phase_token_weights(token_ids, torch.ones_like(token_ids), ["math"],
                            demote_mask=torch.tensor([[False, False, True, False]]), **common)
    torch.testing.assert_close(w.mean(), torch.tensor(1.0))
    torch.testing.assert_close(w[0, 0] / w[0, 2], torch.tensor(4.0))
    torch.testing.assert_close(w[0, 2], w[0, 1])
    with pytest.raises(ValueError):
        phase_token_weights(token_ids, torch.ones_like(token_ids), ["math"], demote_mask=torch.zeros(1, 3, dtype=torch.bool),
                            **common)


def test_actor_mask_demotes_by_direction_and_sign(tmp_path: Path) -> None:
    import test_domain_gradient_optimization_contracts as contracts

    with contracts.DomainGradientOptimizationContractTests()._stubbed_verl(torch):
        from mopd_verl.domain_gradient.audit import DomainGradientAudit

        actor = SimpleNamespace(actor_optimizer=SimpleNamespace(param_groups=[{}]))
        meta = {"domains": ["math"], "control_token_loss_weighting_enabled": True, "control_token_loss_weight": 4.0,
                "control_token_normalize_per_domain": True, "control_token_online_selection_enabled": False,
                "domain_control_token_ids": {"math": [10, 30]}, "answer_state_scope": "all",
                "output_dir": str(tmp_path), "step": 1}
        audit = DomainGradientAudit(actor, meta)
        ids = torch.tensor([[10, 10, 30, 20]])
        batch = SimpleNamespace(batch={
            "responses": ids, "response_mask": torch.ones_like(ids).bool(),
            DIRECTION_KEY: torch.tensor([[1, 1, -1, 0]], dtype=torch.int8),
            "ref_log_prob": torch.tensor([[-2.0, -0.5, -1.5, -1.0]]),
            "old_log_probs": torch.tensor([[-1.0, -1.0, -1.0, -1.0]]),
        }, non_tensor_batch={"domain": ["math"]})
        # A = [-1, +0.5, -0.5, 0]: +1/A<0 demoted, +1/A>0 kept, -1/A<0 kept -> pre-norm [1, 4, 4, 1], mean 2.5
        torch.testing.assert_close(audit.training_gradient_mask(batch), torch.tensor([[0.4, 1.6, 1.6, 0.4]]))
        del batch.batch[DIRECTION_KEY]
        with pytest.raises(ValueError):
            audit.training_gradient_mask(batch)

# ---------------------------------------------------------------- settings and configs


def _audit(domain: str, tag: str):
    return load_config(FOLDERS[domain] / f"native_opd_resbrake_fixed4_{tag}_toklog_8gpu_8c_b256.yaml").audit


def test_validation_rejects_bad_settings() -> None:
    a = _audit("math", "signall")
    for bad in (dict(answer_state_scope=False), dict(answer_state_scope="both"),
                dict(domain_answer_state_brake_token_ids={"math": [999999]}), dict(domain_answer_state_brake_token_ids={}),
                dict(control_token_online_selection_enabled=True), dict(answer_state_scope="off")):
        with pytest.raises(ValueError):
            _validate_answer_state(replace(a, **bad))


def _flat(data: dict, prefix: str = "") -> dict:
    out = {}
    for key, value in data.items():
        if isinstance(value, dict) and not key.startswith("domain_"):
            out.update(_flat(value, f"{prefix}{key}."))
        else:
            out[f"{prefix}{key}"] = value
    return out


NAME_KEYS = {"wandb_run_id", "wandb_resume", "experiment_name", "default_local_dir", "output_dir", "path_prefix"}


def _diff(a: Path, b: Path) -> set[str]:
    left, right = _flat(asdict(load_config(a))), _flat(asdict(load_config(b)))
    return {k for k in left.keys() | right.keys() if left.get(k) != right.get(k) and k.rsplit(".", 1)[-1] not in NAME_KEYS}


@pytest.mark.parametrize("domain", sorted(FOLDERS))
def test_native_r1_rebuild(domain: str) -> None:
    path = FOLDERS[domain] / R1
    cfg = load_config(path)
    full = CLASSES[domain]["full_classes"]
    assert set(cfg.audit.domain_control_token_ids[domain]) == set(full["result"]["ids"]) | set(full["brake"]["ids"])
    assert (cfg.audit.control_token_loss_weight, cfg.audit.control_token_other_weight) == (4.0, 1.0)
    assert cfg.audit.control_token_normalize_per_domain and not cfg.audit.control_token_online_selection_enabled
    assert cfg.audit.answer_state_scope == "off"
    assert cfg.runtime.wandb_run_id == f"q1p7b-{domain}-opdnative-resbrake-fixed4-toklog-8g8c-b256-s42"
    assert _diff(path, FOLDERS[domain] / "_native_opd_toklog_8gpu_8c_b256.yaml") <= {
        "audit.control_token_loss_weighting_enabled", "audit.control_token_loss_weight",
        "audit.control_token_normalize_per_domain", "audit.domain_control_token_ids", "region_dpo.domain_control_token_ids"}


@pytest.mark.parametrize("domain,tag", [(d, t) for d in sorted(FOLDERS) for t in VARIANTS])
def test_variants_change_only_answer_state(domain: str, tag: str) -> None:
    path = FOLDERS[domain] / f"native_opd_resbrake_fixed4_{tag}_toklog_8gpu_8c_b256.yaml"
    changed = _diff(path, FOLDERS[domain] / R1)
    assert changed and all(k.startswith("audit.answer_state_") or k == "audit.domain_answer_state_brake_token_ids" for k in changed)
    cfg = load_config(path); a = cfg.audit
    assert a.answer_state_scope == VARIANTS[tag]
    assert set(a.domain_answer_state_brake_token_ids[domain]) == set(CLASSES[domain]["full_classes"]["brake"]["ids"])
    assert a.answer_state_stop_token_id == 151645 and a.answer_state_code_candidates == "complete"
    assert len(cfg.runtime.wandb_run_id) <= 64
    assert cfg.runtime.wandb_run_id == cfg.trainer.experiment_name == f"q1p7b-{domain}-opdnative-resbrake-{tag}-8g8c-b256-s42"
    assert cfg.data.train_batch_size == cfg.actor.ppo_mini_batch_size == 256
    assert cfg.trainer.n_gpus_per_node == cfg.worker_placement.actor_rollout.n_gpus_per_node == 8
    assert not cfg.worker_placement.separate_ref_policy and cfg.rollout.gpu_memory_utilization == 0.6
    assert cfg.trainer.total_training_steps == 60 and cfg.trainer.save_freq == 1 and cfg.trainer.seed == 42

# ---------------------------------------------------------------- next_outcome rule (推理阻力 ∪ 解题结构 pool)

SOLVE = 641  # a 解题结构 ID; under next_outcome every pool token is treated alike
BS_POOL = frozenset({BUT, SOLVE})
# 0 But | 1 Let | 2 box1 | 3 But | 4 Let | 5 box2 | 6 But | 7 Let | 8 box3 | 9 But
BS_PIECES = [(BUT, b"But"), (SOLVE, b"Let"), (X, b"\\boxed{1}"), (BUT, b"But"), (SOLVE, b"Let"), (X, b"\\boxed{2}"),
             (BUT, b"But"), (SOLVE, b"Let"), (X, b"\\boxed{3}"), (BUT, b"But")]


def _next(labels, scope):
    ids, starts, text = _row(BS_PIECES)
    return list(row_directions(ids, starts, candidates("math", text, "complete"), labels, pool_ids=BS_POOL,
                               brake_ids=frozenset(), stop_token_id=EOS, scope=scope, rule="next_outcome"))


def test_next_outcome_judges_reasoning_by_the_answer_it_leads_to() -> None:
    # W, W, R: prefix leads to wrong (-1); after W1 leads to wrong (-1); after W2 leads to right (+1); after R (-1)
    assert _next([False, False, True], "all") == [-1, -1, 0, -1, -1, 0, 1, 1, 0, -1]
    assert _next([False, False, True], "post") == [0, 0, 0, -1, -1, 0, 1, 1, 0, -1]
    # R first: prefix +1, everything after a right answer -1 (even a later fix)
    assert _next([True, False, True], "all") == [1, 1, 0, -1, -1, 0, 1, 1, 0, -1]
    assert _next([None, False, True], "all") == [0, 0, 0, 0, 0, 0, 1, 1, 0, -1]


def test_next_outcome_no_candidate() -> None:
    ids, starts, text = _row([(BUT, b"But"), (SOLVE, b"Let"), (X, b"x")])
    d = row_directions(ids, starts, [], [], pool_ids=BS_POOL, brake_ids=frozenset(), stop_token_id=EOS, scope="all",
                       rule="next_outcome")
    assert list(d) == [-1, -1, 0]


BS_BASE = "top32kl_brake_solve_fixed4_toklog_4gpu_4c_b256.yaml"


@pytest.mark.parametrize("domain", sorted(FOLDERS))
def test_brake_solve_base_rebuild(domain: str) -> None:
    path = FOLDERS[domain] / BS_BASE
    cfg = load_config(path); a = cfg.audit
    full = CLASSES[domain]["full_classes"]
    assert set(a.domain_control_token_ids[domain]) == set(full["brake"]["ids"]) | set(full["solve"]["ids"])
    assert len(a.domain_control_token_ids[domain]) == {"math": 140, "code": 163}[domain]
    assert (a.control_token_loss_weight, a.control_token_other_weight) == (4.0, 1.0) and a.control_token_normalize_per_domain
    assert not a.control_token_online_selection_enabled and a.answer_state_scope == "off"
    assert cfg.actor.distill_mode == "topk_renormalized_reverse_kl" and cfg.actor.topk_distill_k == 32
    assert cfg.runtime.wandb_run_id == f"q1p7b-{domain}-top32kl-brakesolve100-fixed4-4g-b256-s42"
    assert _diff(path, FOLDERS[domain] / "uniform_top32kl_toklog_4gpu_4c_b256.yaml") <= {
        "audit.control_token_loss_weighting_enabled", "audit.domain_control_token_ids", "region_dpo.domain_control_token_ids"}


@pytest.mark.parametrize("domain,tag,scope", [(d, t, s) for d in sorted(FOLDERS) for t, s in (("nextpost", "post"), ("nextall", "all"))])
def test_brake_solve_variants(domain: str, tag: str, scope: str) -> None:
    path = FOLDERS[domain] / f"top32kl_brake_solve_fixed4_{tag}_toklog_4gpu_4c_b256.yaml"
    assert _diff(path, FOLDERS[domain] / BS_BASE) == {"audit.answer_state_scope", "audit.answer_state_rule"}
    cfg = load_config(path); a = cfg.audit
    assert a.answer_state_scope == scope and a.answer_state_rule == "next_outcome" and not a.domain_answer_state_brake_token_ids
    assert cfg.runtime.wandb_run_id == cfg.trainer.experiment_name == f"q1p7b-{domain}-top32kl-bs100-{tag}-4g4c-b256-s42"
    assert len(cfg.runtime.wandb_run_id) <= 64
    assert cfg.data.train_batch_size == cfg.actor.ppo_mini_batch_size == 256
    assert cfg.trainer.n_gpus_per_node == cfg.worker_placement.actor_rollout.n_gpus_per_node == 4
    assert not cfg.worker_placement.separate_ref_policy and cfg.rollout.gpu_memory_utilization == 0.6
    assert cfg.trainer.total_training_steps == 60 and cfg.trainer.save_freq == 1 and cfg.trainer.seed == 42


def test_next_outcome_rejects_brake_ids() -> None:
    a = load_config(FOLDERS["math"] / "top32kl_brake_solve_fixed4_nextall_toklog_4gpu_4c_b256.yaml").audit
    with pytest.raises(ValueError):
        _validate_answer_state(replace(a, domain_answer_state_brake_token_ids={"math": [BUT]}))
    with pytest.raises(ValueError):
        _validate_answer_state(replace(a, answer_state_rule="other"))
