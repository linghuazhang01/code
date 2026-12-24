"""Brake-anchored, entropy-gated position weighting (the paper method) and its same-count ablations, 2026-12-23.

Rule, per domain d and training step, over every valid response position of the whole step (OPD_Paper sections/method.tex):
1. Anchors: every position whose token ID is in the brake list. Brakes inside code blocks count, and an anchor's own
   entropy does not matter.
2. Window: |t - b| <= ``gated_window_radius`` in the same response, both sides, anchor included. ``gated_window_side``
   keeps one side only: ``after`` is 0 <= t - b <= radius, ``before`` is -radius <= t - b <= 0 (2026-12-24).
3. Gate: student full-vocabulary entropy H_t >= tau_d x mean(H) of the domain in this step.
4. Weight: selected positions get ``gated_window_weight``, all others 1, then every weight is divided by the domain's mean
   weight over the whole step (mean one).

``gated_window_selection`` names which positions are selected. K is always the number the full rule (with the configured
side) selects on the same rollouts, so the controls spend the same count; brake and push windows use the same side:
- ``gate``           the rule above
- ``global_topk``    the K highest-entropy positions of the domain (no anchor, no window)
- ``push_topk``      up to K highest-entropy positions inside windows opened at push tokens; the shortfall is logged
- ``window_random``  K positions drawn uniformly from the brake windows (no entropy gate)

The weights are computed on the driver, because the actor sees one response per micro-batch and would normalise per
response. They travel with the batch as ``mopd_gated_window_weight`` and ``DomainGradientAudit.training_gradient_mask``
returns them unchanged. One row per step goes to ``<audit output_dir>/gated_window.jsonl`` and to the trainer metrics.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from mopd_verl.domain_gradient.structure_positions import _cfg_get, _domain_labels

WEIGHT_KEY = "mopd_gated_window_weight"
METRIC_PREFIX = "gated_window"
SELECTIONS = ("gate", "global_topk", "push_topk", "window_random")
SIDES = ("both", "after", "before")


def enabled(config: Any) -> bool:
    return bool(_cfg_get(config, "gated_window_enabled", False))


def _domain_map(value: Any) -> dict[str, Any]:
    return {str(k): v for k, v in value.items()} if hasattr(value, "items") else {}


def anchor_window(anchors: torch.Tensor, valid: torch.Tensor, radius: int, side: str = "both") -> torch.Tensor:
    """Valid positions within ``radius`` of a valid anchor in the same row, on ``side`` of it, anchor included."""

    if side not in SIDES:
        raise ValueError(f"gated_window_side must be one of {SIDES}, got {side!r}.")
    valid = valid.bool()
    anchors = anchors.bool() & valid
    out = anchors.clone()
    for d in range(1, min(int(radius), int(anchors.shape[-1]) - 1) + 1):
        if side != "before":
            out[..., d:] |= anchors[..., :-d]
        if side != "after":
            out[..., :-d] |= anchors[..., d:]
    return out & valid


def _top_entropy(entropy: torch.Tensor, candidates: torch.Tensor, k: int) -> torch.Tensor:
    index = torch.nonzero(candidates.reshape(-1), as_tuple=False).squeeze(-1)
    out = torch.zeros(candidates.numel(), dtype=torch.bool, device=candidates.device)
    k = min(int(k), int(index.numel()))
    if k > 0:
        out[index[torch.topk(entropy.reshape(-1)[index], k).indices]] = True
    return out.reshape(candidates.shape)


def _random_positions(candidates: torch.Tensor, k: int, generator: torch.Generator) -> torch.Tensor:
    index = torch.nonzero(candidates.reshape(-1), as_tuple=False).squeeze(-1)
    out = torch.zeros(candidates.numel(), dtype=torch.bool, device=candidates.device)
    order = torch.randperm(int(index.numel()), generator=generator)[: int(k)]
    out[index[order.to(index.device)]] = True
    return out.reshape(candidates.shape)


def select_positions(
    token_ids: torch.Tensor,
    valid: torch.Tensor,
    entropy: torch.Tensor,
    *,
    brake_ids: Sequence[int],
    push_ids: Sequence[int],
    radius: int,
    tau: float,
    selection: str,
    side: str = "both",
    generator: torch.Generator | None = None,
) -> dict[str, Any]:
    """Selected positions of one domain; ``valid`` holds only that domain's response positions."""

    if selection not in SELECTIONS:
        raise ValueError(f"gated_window_selection must be one of {SELECTIONS}, got {selection!r}.")
    valid = valid.bool()
    entropy = entropy.double()
    mean_entropy = float(entropy[valid].mean())

    def window_of(ids: Sequence[int]) -> tuple[torch.Tensor, torch.Tensor]:
        anchors = torch.isin(token_ids, torch.tensor(tuple(ids), dtype=token_ids.dtype, device=token_ids.device)) & valid
        return anchors, anchor_window(anchors, valid, radius, side)

    brake, brake_window = window_of(brake_ids)
    rule = brake_window & (entropy >= float(tau) * mean_entropy)
    k = int(rule.sum())
    window = brake_window
    if selection == "gate":
        selected = rule
    elif selection == "global_topk":
        selected = _top_entropy(entropy, valid, k)
    elif selection == "push_topk":
        _, window = window_of(push_ids)
        selected = _top_entropy(entropy, window, k)
    else:
        if generator is None:
            raise ValueError("window_random needs a generator.")
        selected = _random_positions(brake_window, k, generator)
    return {"selected": selected, "brake": brake, "window": window, "k": k, "mean_entropy": mean_entropy}


def attach_gated_window(batch: Any, config: Any, step: int, output_dir: str | Path | None = None) -> dict[str, float]:
    """Attach the final per-position weights to ``batch`` and return the step's metrics (driver, whole step)."""

    tensors = batch.batch
    if "student_entropy" not in tensors.keys():
        raise ValueError("Gated window weighting needs student_entropy on the driver (old log-prob recomputation).")
    valid = tensors["response_mask"].bool()
    token_ids = tensors["responses"].long()
    entropy = tensors["student_entropy"].float()
    if not token_ids.shape == valid.shape == entropy.shape:
        raise ValueError(
            f"responses {tuple(token_ids.shape)}, response_mask {tuple(valid.shape)} and student_entropy "
            f"{tuple(entropy.shape)} must have the same shape."
        )
    if not bool(torch.isfinite(entropy[valid]).all()):
        raise ValueError("student_entropy has non-finite values at valid response positions.")
    labels = _domain_labels(batch, int(token_ids.shape[0]))
    brakes = _domain_map(_cfg_get(config, "domain_gated_window_anchor_token_ids", {}))
    pushes = _domain_map(_cfg_get(config, "domain_gated_window_push_token_ids", {}))
    taus = _domain_map(_cfg_get(config, "domain_gated_window_tau", {}))
    selection = str(_cfg_get(config, "gated_window_selection", "gate"))
    side = str(_cfg_get(config, "gated_window_side", "both"))
    radius = int(_cfg_get(config, "gated_window_radius", 8))
    weight = float(_cfg_get(config, "gated_window_weight", 2.0))
    seed = int(_cfg_get(config, "gated_window_random_seed", 42))
    teacher_entropy = tensors["math_teacher_entropy"].float() if "math_teacher_entropy" in tensors.keys() else None

    weights = torch.zeros(valid.shape, dtype=torch.float32, device=valid.device)
    metrics: dict[str, float] = {}
    record: dict[str, Any] = {
        "step": int(step), "selection": selection, "side": side, "radius": radius, "weight": weight, "domains": {},
    }
    for index, domain in enumerate(sorted(set(labels))):
        if domain not in brakes or domain not in taus:
            raise ValueError(f"Gated window weighting has no anchor IDs or tau for domain {domain!r}.")
        rows = torch.tensor([label == domain for label in labels], device=valid.device, dtype=torch.bool)
        rmask = rows.unsqueeze(-1) & valid
        n = int(rmask.sum())
        if n == 0:
            continue
        generator = torch.Generator().manual_seed(seed * 1_000_003 + int(step) * 101 + index)
        out = select_positions(
            token_ids, rmask, entropy, brake_ids=brakes[domain], push_ids=pushes.get(domain, ()), radius=radius,
            tau=float(taus[domain]), selection=selection, side=side, generator=generator,
        )
        selected = out["selected"]
        count = int(selected.sum())
        mean_weight = 1.0 + (weight - 1.0) * count / n
        weights[rmask] = 1.0 / mean_weight
        weights[selected] = weight / mean_weight

        lengths = rmask[rows].sum(dim=-1)
        mean_entropy = out["mean_entropy"]
        n_brake = int(out["brake"].sum())
        values: dict[str, float | None] = {
            "tau": float(taus[domain]),
            "tokens": float(n),
            "responses": float(int(rows.sum())),
            "mean_response_length": float(lengths.float().mean()),
            "full_length_share": float((lengths >= int(valid.shape[-1])).float().mean()),
            "mean_student_entropy": mean_entropy,
            "k_rule": float(out["k"]),
            "selected": float(count),
            "shortfall": float(out["k"] - count),
            "selected_share": count / n,
            "window_share": int(out["window"].sum()) / n,
            "brake_per1k": 1000.0 * n_brake / n,
            "brake_share_of_selected": int((selected & out["brake"]).sum()) / count if count else None,
            "selected_entropy_ratio": (
                float(entropy[selected].double().mean()) / mean_entropy if count and mean_entropy > 0 else None
            ),
            "selected_teacher_entropy_ratio": None,
            "coefficient_selected": weight / mean_weight,
            "coefficient_other": 1.0 / mean_weight,
        }
        if teacher_entropy is not None and count:
            teacher_mean = float(teacher_entropy[rmask].double().mean())
            if math.isfinite(teacher_mean) and teacher_mean > 0:
                values["selected_teacher_entropy_ratio"] = float(teacher_entropy[selected].double().mean()) / teacher_mean
        record["domains"][domain] = values
        for key, value in values.items():
            if value is not None:
                metrics[f"{METRIC_PREFIX}/{key}/{domain}"] = float(value)

    tensors[WEIGHT_KEY] = weights
    if output_dir is not None:
        path = Path(str(output_dir))
        path.mkdir(parents=True, exist_ok=True)
        with open(path / "gated_window.jsonl", "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
    return metrics


def weights_from_batch(model_inputs: Mapping[str, Any], active: bool) -> torch.Tensor | None:
    """The attached weights, or an error when the driver and the actor disagree about the switch."""

    weights = model_inputs.get(WEIGHT_KEY)
    if active and weights is None:
        raise ValueError(f"Gated window weighting is enabled but the batch has no {WEIGHT_KEY} (attach_gated_window).")
    if not active and weights is not None:
        raise ValueError(f"The batch carries {WEIGHT_KEY} but gated_window_enabled did not reach the actor.")
    return weights


def validate_gated_window(audit: Any, actor: Any = None, *, step_batch_size: int | None = None) -> None:
    """Reject settings under which the run would differ from the rule in the module docstring."""

    if not audit.gated_window_enabled:
        if audit.domain_gated_window_anchor_token_ids or audit.domain_gated_window_push_token_ids or audit.domain_gated_window_tau:
            raise ValueError("Gated-window IDs or tau are set but gated_window_enabled is off.")
        return
    if not audit.enabled:
        raise ValueError("gated_window_enabled needs audit.enabled: the switch reaches the actor through the audit metadata.")
    if audit.gated_window_selection not in SELECTIONS:
        raise ValueError(f"audit.gated_window_selection must be one of {SELECTIONS}.")
    if audit.gated_window_side not in SIDES:
        raise ValueError(f"audit.gated_window_side must be one of {SIDES}.")
    if isinstance(audit.gated_window_radius, bool) or int(audit.gated_window_radius) != audit.gated_window_radius or audit.gated_window_radius < 0:
        raise ValueError("audit.gated_window_radius must be a non-negative integer.")
    if not (math.isfinite(audit.gated_window_weight) and audit.gated_window_weight > 0):
        raise ValueError("audit.gated_window_weight must be finite and positive.")
    domains = set(audit.domains)
    if set(audit.domain_gated_window_anchor_token_ids) != domains or set(audit.domain_gated_window_tau) != domains:
        raise ValueError("Gated window needs anchor IDs and tau for exactly the audit domains.")
    if any(not ids for ids in audit.domain_gated_window_anchor_token_ids.values()):
        raise ValueError("Gated-window anchor lists must be non-empty.")
    if any(not (math.isfinite(float(tau)) and float(tau) > 0) for tau in audit.domain_gated_window_tau.values()):
        raise ValueError("Gated-window tau must be finite and positive.")
    push = audit.domain_gated_window_push_token_ids
    if audit.gated_window_selection == "push_topk":
        if set(push) != domains or any(not ids for ids in push.values()):
            raise ValueError("push_topk needs non-empty push IDs for exactly the audit domains.")
    elif push:
        raise ValueError("domain_gated_window_push_token_ids is only used by gated_window_selection push_topk.")
    if (
        audit.control_token_loss_weighting_enabled
        or audit.all_domain_shared_token_loss_weighting_enabled
        or audit.dynamic_domain_loss_weighting_enabled
        or audit.structure_token_loss_weighting_enabled
        or audit.brake_window_enabled
        or audit.adaptive_control_weight_enabled
    ):
        raise ValueError("Gated window weighting cannot be combined with another token or domain weighting.")
    if actor is not None:
        if actor.token_baseline_method != "none":
            raise ValueError("Gated window weighting cannot be combined with a token baseline.")
        if actor.loss_agg_mode != "token-mean":
            raise ValueError("Gated window weighting needs loss_agg_mode token-mean (weights are normalised over the step).")
        if actor.ppo_epochs != 1 or (step_batch_size is not None and actor.ppo_mini_batch_size != step_batch_size):
            raise ValueError("Gated window weighting needs one PPO epoch and one mini-batch that covers the whole step.")
