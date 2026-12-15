"""Brake-anchored window weighting (M2), adaptive control weight (M3) and the brake monitor (M4), 2026-12-15.

Analysis behind it: analysis/brake-neighborhood-20261215/README.md. In naive and Top-32 OPD the tokens right after a
推理阻力 (brake) token carry about twice the gap of other tokens and about three times the student and teacher entropy,
and that excess does not shrink over training; those tokens are mostly function words and layout, so no meaning-based
pool selects them. In Math the brake token's own per-position reverse KL hardly closes in 60 steps.

All three parts sit on top of fixed per-domain control weighting (M1: pool positions x W, other positions x 1, optional
per-domain mean-one normalisation) and are computed on the driver from the whole batch, right before the actor update,
so every micro-batch and DP rank uses the same numbers.

M2 (``brake_window_enabled``): every valid position at offset +1..+``brake_window_length`` after an anchor token
    (``domain_brake_window_anchor_token_ids``, the brake class) that is not itself a pool position gets
    ``brake_window_weight``. With ``brake_window_prose_only`` anchors inside a ``` fence (fence tokens
    ``brake_window_fence_token_ids``) open no window; Code uses this because about 30% of its brake IDs there are syntax.
    The driver attaches the mask as ``mopd_brake_window_mask``.

M3 (``adaptive_control_weight_enabled``): the fixed weights are replaced, per domain and per step, by
    w = clip(mean(-A | group) / mean(-A | other), adaptive_control_weight_min, adaptive_control_weight_max)
    with A = teacher log-prob - student log-prob of the sampled token (``ref_log_prob - old_log_probs``). On-policy
    samples make mean(-A) an estimate of the per-position KL(student || teacher), so w is how many times more reverse KL
    a group has than the other positions: it falls back to the minimum once the group has caught up and grows when the
    group drifts away. Groups: the control pool (replaces ``control_token_loss_weight``) and, with M2 on, the window
    (replaces ``brake_window_weight``). "Other" = valid positions in neither group. The driver attaches one value per row
    as ``mopd_adaptive_control_weight`` / ``mopd_adaptive_window_weight``.

M4 (``brake_monitor_enabled``): per domain and step, brake rate per 1k response tokens, mean A at the brake token, at +1
    and elsewhere, the matching reverse-KL ratios, student / teacher entropy at the brake token and at +1 (teacher entropy
    only on steps where it is computed), the window share and the share of anchors inside code fences. Returned as
    trainer metrics (prefix ``brake_monitor/``) and appended to ``<audit output_dir>/brake_monitor.jsonl``. Warning signs
    seen before a loop collapse: brake rate rising, A at the brake falling below about -1, teacher entropy at +1 falling.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from mopd_verl.domain_gradient.structure_positions import _cfg_get, _domain_labels

WINDOW_MASK_KEY = "mopd_brake_window_mask"
ADAPTIVE_CONTROL_KEY = "mopd_adaptive_control_weight"
ADAPTIVE_WINDOW_KEY = "mopd_adaptive_window_weight"
DEFAULT_FENCE_TOKEN_IDS = (41233, 54275, 73594)  # Qwen3: ' ```\n', ' ```', '```'
METRIC_PREFIX = "brake_monitor"
# A group needs this many positions in a domain before its adaptive weight is estimated; otherwise the fixed weight is used.
MIN_GROUP_POSITIONS = 32


# --------------------------------------------------------------------------- config


def _int_list_map(value: Any) -> dict[str, tuple[int, ...]]:
    if value is None:
        return {}
    items = value.items() if hasattr(value, "items") else ()
    return {str(domain): tuple(int(i) for i in ids) for domain, ids in items}


def window_enabled(config: Any) -> bool:
    return bool(_cfg_get(config, "brake_window_enabled", False))


def adaptive_enabled(config: Any) -> bool:
    return bool(_cfg_get(config, "adaptive_control_weight_enabled", False))


def monitor_enabled(config: Any) -> bool:
    return bool(_cfg_get(config, "brake_monitor_enabled", False))


def any_enabled(config: Any) -> bool:
    return window_enabled(config) or adaptive_enabled(config) or monitor_enabled(config)


# --------------------------------------------------------------------------- masks


def _ids_mask(token_ids: torch.Tensor, labels: Sequence[str], ids_by_domain: Mapping[str, Sequence[int]]) -> torch.Tensor:
    mask = torch.zeros_like(token_ids, dtype=torch.bool)
    for domain, ids in ids_by_domain.items():
        if not ids:
            continue
        rows = torch.tensor([str(label) == domain for label in labels], device=token_ids.device, dtype=torch.bool)
        if not bool(rows.any()):
            continue
        hit = torch.isin(token_ids, torch.tensor(tuple(ids), device=token_ids.device, dtype=token_ids.dtype))
        mask |= hit & rows.unsqueeze(-1)
    return mask


def inside_fence_mask(token_ids: torch.Tensor, fence_token_ids: Sequence[int]) -> torch.Tensor:
    """True strictly inside an open ``` fence: after an odd number of fence tokens in the row (fence tokens excluded)."""

    if not fence_token_ids:
        return torch.zeros_like(token_ids, dtype=torch.bool)
    fence = torch.isin(token_ids, torch.tensor(tuple(fence_token_ids), device=token_ids.device, dtype=token_ids.dtype))
    count_before = torch.cumsum(fence.to(torch.int64), dim=-1) - fence.to(torch.int64)
    return (count_before % 2 == 1) & ~fence


def window_mask(
    anchor_mask: torch.Tensor,
    response_mask: torch.Tensor,
    length: int,
    exclude: torch.Tensor | None = None,
) -> torch.Tensor:
    """Valid positions at offset +1..+length after an anchor in the same row, minus ``exclude``."""

    valid = response_mask.bool()
    out = torch.zeros_like(valid)
    anchors = anchor_mask.bool() & valid
    seq = int(anchors.shape[-1])
    for d in range(1, min(int(length), seq - 1) + 1):
        out[..., d:] |= anchors[..., :-d]
    out &= valid
    if exclude is not None:
        out &= ~exclude.bool()
    return out


def anchor_mask_for(
    token_ids: torch.Tensor,
    response_mask: torch.Tensor,
    labels: Sequence[str],
    config: Any,
) -> tuple[torch.Tensor, torch.Tensor]:
    """(anchors used for the window, all brake positions incl. those inside fences)."""

    anchor_ids = _int_list_map(_cfg_get(config, "domain_brake_window_anchor_token_ids", {}))
    brake = _ids_mask(token_ids, labels, anchor_ids) & response_mask.bool()
    anchors = brake
    if bool(_cfg_get(config, "brake_window_prose_only", False)):
        fences = tuple(int(i) for i in (_cfg_get(config, "brake_window_fence_token_ids", None) or DEFAULT_FENCE_TOKEN_IDS))
        anchors = brake & ~inside_fence_mask(token_ids, fences)
    return anchors, brake


# --------------------------------------------------------------------------- adaptive weight


def kl_ratio(neg_advantage: torch.Tensor, group: torch.Tensor, other: torch.Tensor) -> float | None:
    """mean(-A | group) / mean(-A | other); None when either side is too small or the denominator is not positive."""

    n_group, n_other = int(group.sum()), int(other.sum())
    if n_group < MIN_GROUP_POSITIONS or n_other < MIN_GROUP_POSITIONS:
        return None
    denominator = float(neg_advantage[other].mean())
    if not math.isfinite(denominator) or denominator <= 1e-6:
        return None
    return float(neg_advantage[group].mean()) / denominator


def clip_weight(ratio: float | None, fallback: float, low: float, high: float) -> float:
    if ratio is None or not math.isfinite(ratio):
        return float(fallback)
    return float(min(max(ratio, low), high))


# --------------------------------------------------------------------------- driver


def _teacher_and_student(batch: Any) -> tuple[torch.Tensor, torch.Tensor]:
    tensors = batch.batch
    if "code_teacher_log_prob" in tensors.keys():
        raise ValueError("Brake window / adaptive weight / monitor support a single teacher only.")
    if "ref_log_prob" not in tensors.keys() or "old_log_probs" not in tensors.keys():
        raise ValueError("Brake window / adaptive weight / monitor need ref_log_prob and old_log_probs on the driver.")
    return tensors["ref_log_prob"].float(), tensors["old_log_probs"].float()


def _masked_mean(x: torch.Tensor | None, mask: torch.Tensor) -> float | None:
    if x is None or int(mask.sum()) == 0:
        return None
    return float(x.float()[mask].mean())


def attach_brake_window(batch: Any, config: Any, step: int, output_dir: str | Path | None = None) -> dict[str, float]:
    """Attach the M2 mask and M3 row weights to ``batch`` and return M4 metrics. Call after ref/old log-probs exist."""

    tensors = batch.batch
    response_mask = tensors["response_mask"].bool()
    token_ids = tensors["responses"].long()
    if token_ids.shape != response_mask.shape:
        raise ValueError(f"responses {tuple(token_ids.shape)} and response_mask {tuple(response_mask.shape)} differ.")
    labels = _domain_labels(batch, int(token_ids.shape[0]))
    teacher, student = _teacher_and_student(batch)
    advantage = (teacher - student).to(token_ids.device)
    neg_a = -advantage

    pool_ids = _int_list_map(_cfg_get(config, "domain_control_token_ids", {}))
    pool = _ids_mask(token_ids, labels, pool_ids) & response_mask
    anchors, brake = anchor_mask_for(token_ids, response_mask, labels, config)
    length = int(_cfg_get(config, "brake_window_length", 3))
    window = window_mask(anchors, response_mask, length, exclude=pool)
    next1 = window_mask(brake, response_mask, 1, exclude=brake)
    use_window = window_enabled(config)
    if use_window:
        tensors[WINDOW_MASK_KEY] = window

    fixed_pool = float(_cfg_get(config, "control_token_loss_weight", 1.0))
    fixed_window = float(_cfg_get(config, "brake_window_weight", fixed_pool))
    low = float(_cfg_get(config, "adaptive_control_weight_min", 1.0))
    high = float(_cfg_get(config, "adaptive_control_weight_max", fixed_pool))
    use_adaptive = adaptive_enabled(config)
    other = response_mask & ~pool & (~window if use_window else torch.ones_like(window))

    row_pool = torch.full((len(labels),), fixed_pool, dtype=torch.float32)
    row_window = torch.full((len(labels),), fixed_window, dtype=torch.float32)
    student_entropy = tensors["student_entropy"] if "student_entropy" in tensors.keys() else None
    teacher_entropy = tensors["math_teacher_entropy"] if "math_teacher_entropy" in tensors.keys() else None
    code_fence = inside_fence_mask(
        token_ids, tuple(int(i) for i in (_cfg_get(config, "brake_window_fence_token_ids", None) or DEFAULT_FENCE_TOKEN_IDS))
    )
    metrics: dict[str, float] = {}
    record: dict[str, Any] = {"step": int(step), "domains": {}}
    for domain in sorted(set(labels)):
        rows = torch.tensor([label == domain for label in labels], device=token_ids.device, dtype=torch.bool)
        rmask = rows.unsqueeze(-1) & response_mask
        d_pool, d_window, d_other = pool & rmask, window & rmask, other & rmask
        r_pool = kl_ratio(neg_a, d_pool, d_other)
        r_window = kl_ratio(neg_a, d_window, d_other) if use_window else None
        w_pool = clip_weight(r_pool, fixed_pool, low, high) if use_adaptive else fixed_pool
        w_window = clip_weight(r_window, fixed_window, low, high) if (use_adaptive and use_window) else fixed_window
        row_pool[rows.cpu()] = w_pool
        row_window[rows.cpu()] = w_window

        d_brake, d_next1 = brake & rmask, next1 & rmask
        d_rest = rmask & ~brake & ~next1
        n_tok = int(rmask.sum())
        values = {
            "brake_per1k": 1000.0 * int(d_brake.sum()) / max(n_tok, 1),
            "brake_A": _masked_mean(advantage, d_brake),
            "next1_A": _masked_mean(advantage, d_next1),
            "other_A": _masked_mean(advantage, d_rest),
            "brake_kl_ratio": kl_ratio(neg_a, d_brake, d_rest),
            "next1_kl_ratio": kl_ratio(neg_a, d_next1, d_rest),
            "pool_kl_ratio": r_pool,
            "window_kl_ratio": r_window,
            "brake_student_entropy": _masked_mean(student_entropy, d_brake),
            "next1_student_entropy": _masked_mean(student_entropy, d_next1),
            "other_student_entropy": _masked_mean(student_entropy, d_rest),
            "brake_teacher_entropy": _masked_mean(teacher_entropy, d_brake),
            "next1_teacher_entropy": _masked_mean(teacher_entropy, d_next1),
            "other_teacher_entropy": _masked_mean(teacher_entropy, d_rest),
            "brake_in_code_share": (int((d_brake & code_fence).sum()) / max(int(d_brake.sum()), 1)),
            "pool_share": int(d_pool.sum()) / max(n_tok, 1),
            "window_share": int(d_window.sum()) / max(n_tok, 1) if use_window else 0.0,
            "applied_pool_weight": w_pool,
            "applied_window_weight": w_window if use_window else 0.0,
            "response_tokens": float(n_tok),
        }
        record["domains"][domain] = values
        for key, value in values.items():
            if value is not None:
                metrics[f"{METRIC_PREFIX}/{key}/{domain}"] = float(value)

    if use_adaptive:
        tensors[ADAPTIVE_CONTROL_KEY] = row_pool
        if use_window:
            tensors[ADAPTIVE_WINDOW_KEY] = row_window
    if monitor_enabled(config) and output_dir is not None:
        path = Path(str(output_dir))
        path.mkdir(parents=True, exist_ok=True)
        with open(path / "brake_monitor.jsonl", "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
    return metrics


# --------------------------------------------------------------------------- actor


def apply_window_and_adaptive(
    weights: torch.Tensor,
    targeting: torch.Tensor,
    response_mask: torch.Tensor,
    *,
    other_weight: float,
    control_weight: float,
    row_control_weight: torch.Tensor | None,
    window: torch.Tensor | None,
    window_weight: float,
    row_window_weight: torch.Tensor | None,
) -> torch.Tensor:
    """Rebuild un-normalised weights: pool x (row) control weight, window x (row) window weight, rest x other."""

    if row_control_weight is not None:
        cw = row_control_weight.to(device=weights.device, dtype=torch.float32).reshape(-1, 1)
        if int(cw.shape[0]) != int(weights.shape[0]):
            raise ValueError("Adaptive control weight must have one value per row.")
    else:
        cw = torch.full((int(weights.shape[0]), 1), float(control_weight), device=weights.device)
    out = float(other_weight) + (cw - float(other_weight)) * targeting
    if window is not None:
        if window.shape != weights.shape:
            raise ValueError(f"Brake window mask {tuple(window.shape)} does not match the responses {tuple(weights.shape)}.")
        if row_window_weight is not None:
            ww = row_window_weight.to(device=weights.device, dtype=torch.float32).reshape(-1, 1).expand_as(out)
        else:
            ww = torch.full_like(out, float(window_weight))
        win = window.bool() & response_mask.bool() & (targeting <= 0)
        out = torch.where(win, ww, out)
    return out
