"""Answer-state, sign-aware gating of fixed control-token weighting (R1: 结果结构 ∪ 推理阻力 ×4), 2026-12-02.

R1 multiplies every pool position by W (4). In the loss that multiplies the teacher's push on the sampled token: with
A = teacher log-prob - student log-prob of the sampled token, ×W amplifies a push up where A > 0 and a push down where A < 0.
Here every candidate answer inside a response is verified with the training scorer, each pool position gets the direction
the verified state wants for it (+1 = want more of this token, -1 = want less, 0 = no rule), and the actor keeps ×W only
where the teacher's push agrees with that direction: a +1 position drops to the other weight where A < 0, a -1 position
where A > 0 (before per-domain normalisation).

Roles: reflection = brake class (推理阻力, ``domain_answer_state_brake_token_ids``); stop = ``answer_state_stop_token_id``
(<|im_end|>); concluding = every other pool token (结果结构 without the stop token).

Directions after a candidate (``answer_state_scope: post`` and ``all``):
                                         reflection   concluding   stop
  after a wrong candidate, next is right      +1          +1         -
  after a wrong candidate, otherwise          +1          -1         -1
  after a right candidate                     -1          -1         +1
Before the first candidate (``answer_state_scope: all`` only), all roles by the outcome of the attempt that follows:
  +1 if the first candidate is right; -1 if it is wrong or the response has no candidate at all.
A candidate whose scoring timed out or failed is unknown: positions it governs get 0 (and a fix needs a known-right next).

``answer_state_rule: next_outcome`` (used for the 推理阻力 ∪ 解题结构 pool, where every pool token is reasoning) ignores the
roles and judges each pool position by the answer it leads to: +1 if no right answer has been given yet and the next
candidate is right; -1 if the next candidate is wrong or there is none; -1 after a right candidate (reasoning is no longer
needed). Before the first candidate this is the outcome of the first candidate (scope ``all`` only).

Candidates. Math: every closed ``\\boxed{...}`` (balanced braces). Code: every closed ```python block; with
``answer_state_code_candidates: complete`` only blocks that parse and read input or define a function. Each candidate is
scored on its own by ``mopd_verl.mixed_reward.compute_score_batched``, wrapped so the scorer's last-answer extraction finds
exactly that candidate. Directions are attached on the driver before DP balancing (like the Structure position mask).
Analysis behind the rules: analysis/verified-answer-states-20261125/README.md.
"""

from __future__ import annotations

import ast
from collections.abc import Callable, Mapping, Sequence
from functools import lru_cache
from typing import Any

import numpy as np
import torch

from mopd_verl.domain_gradient.structure_positions import _cfg_get, _domain_labels

SCOPES = ("off", "post", "all")
RULES = ("roles", "next_outcome")
CODE_CANDIDATE_MODES = ("complete", "all")
DIRECTION_KEY = "mopd_answer_state_direction"
_OPEN, _CLOSE, _BOXED = b"```python", b"```", b"\\boxed"


def normalize_scope(value: Any) -> str:
    """YAML reads a bare ``off`` as False; treat False / None / empty as "off"."""

    if value is None or value is False or str(value).strip().lower() in {"", "off", "false", "none"}:
        return "off"
    return str(value).strip()


def answer_state_enabled(config: Any) -> bool:
    return normalize_scope(_cfg_get(config, "answer_state_scope", "off")) != "off"


# --------------------------------------------------------------------------- actor side


def demote_from_directions(directions: torch.Tensor, advantage: torch.Tensor) -> torch.Tensor:
    """Positions whose teacher push goes against the wanted direction: +1 with A < 0, -1 with A > 0."""

    if advantage.shape != directions.shape:
        raise ValueError(f"advantage shape {tuple(advantage.shape)} does not match directions {tuple(directions.shape)}.")
    d = directions.to(torch.int64)
    a = advantage.detach().float()
    return ((d > 0) & (a < 0)) | ((d < 0) & (a > 0))


# --------------------------------------------------------------------------- candidates


@lru_cache(maxsize=1)
def _byte_decoder() -> dict[str, int]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    extra = 0
    for value in range(256):
        if value not in bs:
            bs.append(value)
            cs.append(256 + extra)
            extra += 1
    return {chr(c): b for b, c in zip(bs, cs)}


class TokenBytes:
    """Exact bytes of each generated token (byte-level BPE), so offsets follow the generated boundaries."""

    def __init__(self, tokenizer: Any) -> None:
        self._tokenizer = tokenizer
        self._cache: dict[int, bytes] = {}
        self._decoder = _byte_decoder()

    def piece(self, token_id: int) -> bytes:
        cached = self._cache.get(token_id)
        if cached is None:
            surface = self._tokenizer.convert_ids_to_tokens(int(token_id)) or ""
            if all(ch in self._decoder for ch in surface):
                cached = bytes(self._decoder[ch] for ch in surface)
            else:  # added / special tokens are stored as plain text
                cached = surface.encode("utf-8")
            self._cache[token_id] = cached
        return cached

    def decode(self, token_ids: Sequence[int]) -> tuple[bytes, np.ndarray]:
        pieces = [self.piece(int(t)) for t in token_ids]
        starts = np.zeros(len(pieces) + 1, dtype=np.int64)
        starts[1:] = np.cumsum([len(p) for p in pieces])
        return b"".join(pieces), starts


def find_boxes(text: bytes) -> list[tuple[int, int, str]]:
    """Closed \\boxed{...}: (start byte, byte of the closing brace, answer)."""

    out, pos = [], 0
    while True:
        i = text.find(_BOXED, pos)
        if i < 0:
            return out
        j = i + len(_BOXED)
        while j < len(text) and text[j : j + 1] == b" ":
            j += 1
        if j >= len(text) or text[j : j + 1] != b"{":
            pos = i + 1
            continue
        depth, k = 0, j
        while k < len(text):
            c = text[k : k + 1]
            if c == b"{":
                depth += 1
            elif c == b"}":
                depth -= 1
                if depth == 0:
                    break
            k += 1
        if depth != 0:
            return out  # unclosed at truncation
        out.append((i, k, text[j + 1 : k].decode("utf-8", "replace").strip()))
        pos = k + 1


def find_code_blocks(text: bytes) -> list[tuple[int, int, str]]:
    """Closed ```python blocks: (start byte, last byte of the closing fence, code)."""

    out, pos = [], 0
    while True:
        i = text.find(_OPEN, pos)
        if i < 0:
            return out
        j = text.find(_CLOSE, i + len(_OPEN))
        if j < 0:
            return out  # unclosed at truncation
        out.append((i, j + len(_CLOSE) - 1, text[i + len(_OPEN) : j].decode("utf-8", "replace")))
        pos = j + len(_CLOSE)


def looks_complete(code: str) -> bool:
    try:
        ast.parse(code)
    except Exception:
        return False
    return "input(" in code or "sys.stdin" in code or "def " in code


def candidates(domain: str, text: bytes, code_mode: str) -> list[tuple[int, int, str]]:
    """(start byte, end byte, solution string for the scorer) per candidate, in order."""

    if domain == "code":
        blocks = find_code_blocks(text)
        if code_mode == "complete":
            blocks = [b for b in blocks if looks_complete(b[2])]
        return [(s, e, "```python\n" + code + "\n```") for s, e, code in blocks]
    return [(s, e, "\\boxed{" + answer + "}") for s, e, answer in find_boxes(text)]


# --------------------------------------------------------------------------- directions


def _next_outcome_directions(out, pool, starts, cands, labels, scope) -> np.ndarray:
    n = len(out)
    tok_of = lambda offset: int(np.searchsorted(starts, offset, side="right") - 1)
    ends = [tok_of(e) for _, e, _ in cands]
    lab = lambda value: 0 if value is None else (1 if value else -1)

    if scope == "all":
        hi = ends[0] + 1 if ends else n
        d = lab(labels[0]) if ends else -1  # no candidate at all: the attempt failed
        if d:
            out[:hi][pool[:hi]] = d
    for i, end in enumerate(ends):
        lo, hi = end + 1, (ends[i + 1] + 1 if i + 1 < len(ends) else n)
        if lo >= hi or labels[i] is None:
            continue
        if labels[i]:
            d = -1  # already right: further reasoning is not needed
        else:
            d = lab(labels[i + 1]) if i + 1 < len(ends) else -1  # leads to the next answer, or to nothing
        if d:
            out[lo:hi][pool[lo:hi]] = d
    return out


def row_directions(
    token_ids: Sequence[int],
    starts: np.ndarray,
    cands: Sequence[tuple[int, int, str]],
    labels: Sequence[bool | None],
    *,
    pool_ids: frozenset[int],
    brake_ids: frozenset[int],
    stop_token_id: int,
    scope: str,
    rule: str = "roles",
) -> np.ndarray:
    """Wanted direction (+1 / -1 / 0) for one response's valid tokens (see the module docstring)."""

    n = len(token_ids)
    out = np.zeros(n, dtype=np.int8)
    if scope == "off" or n == 0:
        return out
    ids = np.asarray(token_ids, dtype=np.int64)
    pool = np.isin(ids, np.fromiter(pool_ids, dtype=np.int64)) if pool_ids else np.zeros(n, dtype=bool)
    if rule == "next_outcome":
        return _next_outcome_directions(out, pool, starts, cands, labels, scope)
    reflect = pool & np.isin(ids, np.fromiter(brake_ids, dtype=np.int64)) if brake_ids else np.zeros(n, dtype=bool)
    stop = pool & (ids == stop_token_id)
    conclude = pool & ~reflect & ~stop
    tok_of = lambda offset: int(np.searchsorted(starts, offset, side="right") - 1)
    ends = [tok_of(e) for _, e, _ in cands]

    if scope == "all":
        hi = ends[0] + 1 if ends else n
        first = labels[0] if ends else False  # no candidate at all counts as a failed attempt
        if first is not None:
            out[:hi][pool[:hi]] = 1 if first else -1

    for i, end in enumerate(ends):
        lo, hi = end + 1, (ends[i + 1] + 1 if i + 1 < len(ends) else n)
        if lo >= hi or labels[i] is None:
            continue
        seg = slice(lo, hi)
        if labels[i]:  # after a right candidate: less reflection, less concluding, more stopping
            out[seg][reflect[seg] | conclude[seg]] = -1
            out[seg][stop[seg]] = 1
        else:  # after a wrong candidate: more reflection; concluding wanted only if it writes the fix
            nxt = labels[i + 1] if i + 1 < len(ends) else False
            out[seg][reflect[seg]] = 1
            if nxt is not None:
                out[seg][conclude[seg]] = 1 if nxt else -1
            out[seg][stop[seg]] = -1
    return out


ScoreFn = Callable[[Sequence[str], Sequence[str], Sequence[Any], Sequence[Any]], Sequence[Mapping[str, float]]]


def _default_score_fn(workers: int, timeout: float) -> ScoreFn:
    def score(data_sources, solution_strs, ground_truths, extra_infos):
        from mopd_verl.mixed_reward import compute_score_batched

        return compute_score_batched(
            data_sources=data_sources,
            solution_strs=solution_strs,
            ground_truths=ground_truths,
            extra_infos=extra_infos,
            max_workers=workers,
            batch_timeout_seconds=timeout,
        )

    return score


def attach_answer_state_directions(batch: Any, tokenizer: Any, config: Any, score_fn: ScoreFn | None = None) -> dict[str, float]:
    """Attach ``mopd_answer_state_direction`` (int8 in {-1, 0, +1}, response-aligned) and return step metrics."""

    scope = normalize_scope(_cfg_get(config, "answer_state_scope", "off"))
    if scope not in SCOPES:
        raise ValueError(f"answer_state_scope must be one of {SCOPES}, got {scope!r}")
    pool_map = _cfg_get(config, "domain_control_token_ids", {}) or {}
    brake_map = _cfg_get(config, "domain_answer_state_brake_token_ids", {}) or {}
    if not isinstance(pool_map, Mapping) or not isinstance(brake_map, Mapping):
        raise TypeError("domain_control_token_ids and domain_answer_state_brake_token_ids must be mappings.")
    pools = {str(d): frozenset(int(t) for t in ids) for d, ids in pool_map.items()}
    brakes = {str(d): frozenset(int(t) for t in ids) for d, ids in brake_map.items()}
    code_mode = str(_cfg_get(config, "answer_state_code_candidates", "complete") or "complete")
    if code_mode not in CODE_CANDIDATE_MODES:
        raise ValueError(f"answer_state_code_candidates must be one of {CODE_CANDIDATE_MODES}, got {code_mode!r}")
    stop_id = int(_cfg_get(config, "answer_state_stop_token_id", 151645))
    rule = str(_cfg_get(config, "answer_state_rule", "roles") or "roles")
    if rule not in RULES:
        raise ValueError(f"answer_state_rule must be one of {RULES}, got {rule!r}")
    if score_fn is None:
        score_fn = _default_score_fn(int(_cfg_get(config, "answer_state_reward_workers", 32)),
                                     float(_cfg_get(config, "answer_state_batch_timeout_seconds", 300.0)))

    responses = batch.batch["responses"]
    response_mask = batch.batch["response_mask"].bool()
    rows = int(responses.shape[0])
    domains = _domain_labels(batch, rows)
    nt = batch.non_tensor_batch
    data_sources = [str(x) for x in nt["data_source"]]
    ground_truths = [item.get("ground_truth", None) for item in nt["reward_model"]]
    extras = list(nt.get("extra_info", [{} for _ in range(rows)]))
    decoder = TokenBytes(tokenizer)

    work = []  # (row, valid columns, token ids, starts, candidates)
    tasks_src, tasks_sol, tasks_gt, tasks_extra, owner = [], [], [], [], []
    for row in range(rows):
        domain = domains[row]
        if domain not in pools:
            continue
        columns = torch.nonzero(response_mask[row], as_tuple=False).flatten().cpu().numpy()
        ids = responses[row, columns].detach().cpu().tolist()
        text, starts = decoder.decode(ids)
        cands = candidates(domain, text, code_mode)
        work.append((row, columns, ids, starts, cands))
        for _, _, solution in cands:
            tasks_src.append(data_sources[row]); tasks_sol.append(solution)
            tasks_gt.append(ground_truths[row]); tasks_extra.append(extras[row]); owner.append(len(work) - 1)

    scores = list(score_fn(tasks_src, tasks_sol, tasks_gt, tasks_extra)) if tasks_sol else []
    if len(scores) != len(tasks_sol):
        raise RuntimeError("Answer-state scoring returned a different number of results than candidates.")
    per_row: dict[int, list[bool | None]] = {}
    failures = 0
    for k, result in enumerate(scores):
        failed = float(result.get("reward_timeout", 0.0)) > 0 or float(result.get("reward_error", 0.0)) > 0
        failures += int(failed)
        per_row.setdefault(owner[k], []).append(None if failed else float(result.get("score", 0.0)) >= 0.5)

    directions = torch.zeros(response_mask.shape, dtype=torch.int8, device=response_mask.device)
    n_pool = n_up = n_down = n_post = 0
    for w, (row, columns, ids, starts, cands) in enumerate(work):
        domain = domains[row]
        d = row_directions(ids, starts, cands, per_row.get(w, []), pool_ids=pools[domain],
                           brake_ids=brakes.get(domain, frozenset()), stop_token_id=stop_id, scope=scope,
                           rule=rule)
        hit = d != 0
        if hit.any():
            directions[row, torch.as_tensor(columns[hit], device=directions.device)] = torch.as_tensor(
                d[hit], dtype=torch.int8, device=directions.device)
        n_pool += int(np.isin(np.asarray(ids), np.fromiter(pools[domain], dtype=np.int64)).sum())
        n_up += int((d > 0).sum()); n_down += int((d < 0).sum())
        if cands:
            first_end = int(np.searchsorted(starts, cands[0][1], side="right") - 1)
            n_post += int((d[first_end + 1:] != 0).sum())
    batch.batch[DIRECTION_KEY] = directions
    n_cands = len(tasks_sol)
    return {
        "answer_state/responses": float(len(work)),
        "answer_state/candidates_per_response": n_cands / max(len(work), 1),
        "answer_state/candidate_right_share": (
            sum(sum(1 for x in v if x) for v in per_row.values()) / n_cands if n_cands else 0.0
        ),
        "answer_state/score_timeouts_or_errors": float(failures),
        "answer_state/pool_tokens": float(n_pool),
        "answer_state/directed_share_of_pool": (n_up + n_down) / max(n_pool, 1),
        "answer_state/want_more_share_of_pool": n_up / max(n_pool, 1),
        "answer_state/want_less_share_of_pool": n_down / max(n_pool, 1),
        "answer_state/after_first_answer_share_of_pool": n_post / max(n_pool, 1),
    }
