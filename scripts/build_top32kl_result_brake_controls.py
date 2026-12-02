"""Write the robustness runs for R1 (Top-32 RKL OPD, 结果结构 ∪ 推理阻力 ×4), 1.7B Math-only and Code-only, 3gpu_3c b255.

Why (2026-12-02): R1 at seed 42 improved Math4 22 -> 24 and Code 37 -> 38.6 over the equal-weight Top-32 reference.
Before refining the pool, check that the gain survives a second training seed and that it comes from the class choice
rather than from up-weighting any ~3% of tokens. Analysis behind the decision: analysis/verified-answer-states-20261125.

Per domain this writes three leaves, all on the same topology as the seed-42 R1 run:
- top32kl_result_brake_fixed4_toklog_3gpu_3c_b255_s1042.yaml: R1 at seed 1042 (data, rollout and trainer seed).
- uniform_top32kl_toklog_3gpu_3c_b255_s1042.yaml: the equal-weight reference at seed 1042.
- top32kl_randmatch_fixed4_toklog_3gpu_3c_b255.yaml: seed 42, same ×4 mean-one path as R1, pool = one random ID per R1
  ID, frequency-matched. Candidates are the IDs of the seven-class full sets (same occurrence gate as the R1 classes)
  in 内容 / 虚词 / 版面 only, so no reasoning class (推理推力, 推理阻力, 结果结构, 解题结构) is in the control. R1 IDs
  are matched from the most to the least frequent; each takes a uniform draw among the 3 unused candidates nearest in
  log(per-1000 frequency). RNG seed fixed below; the pairs are recorded in configs/token_selection/result_brake_random_control.json.

Usage: python scripts/build_top32kl_result_brake_controls.py
"""
from __future__ import annotations

import hashlib
import json
import math
import random
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ROOT / "configs/token_selection/list12_classes.json"
FULLSET = ROOT / "analysis-output/seven-class-fullset-20261104/tables/fullset_{domain}.csv"
RECORD = ROOT / "configs/token_selection/result_brake_random_control.json"
TARGETS = {"math": ROOT / "configs/token_selection/math/taxonomy", "code": ROOT / "configs/token_selection/code"}
R1 = "top32kl_result_brake_fixed4_toklog_3gpu_3c_b255.yaml"
REFERENCE = "uniform_top32kl_toklog_3gpu_3c_b255.yaml"
CANDIDATE_CLASSES = ("内容", "虚词", "版面")
RNG_SEED = 20261202
NEAREST = 3
SEED = 1042


def pool(domain: str) -> list[int]:
    full = json.loads(CLASSES.read_text())["domains"][domain]["full_classes"]
    return sorted(set(full["result"]["ids"]) | set(full["brake"]["ids"]))


def match(domain: str, rng: random.Random) -> dict:
    table = pd.read_csv(str(FULLSET).format(domain=domain))
    ids = pool(domain)
    freq = dict(zip(table.id, table.per_1000)); token = dict(zip(table.id, table.token)); cls = dict(zip(table.id, table.cls))
    missing = [i for i in ids if i not in freq]
    if missing:
        raise SystemExit(f"{domain}: R1 IDs without a full-set frequency: {missing}")
    free = sorted(int(i) for i in table[table.cls.isin(CANDIDATE_CLASSES)].id if int(i) not in ids)
    pairs = []
    for pid in sorted(ids, key=lambda i: -freq[i]):
        target = math.log(freq[pid])
        near = sorted(free, key=lambda c: abs(math.log(freq[c]) - target))[:NEAREST]
        rid = rng.choice(near); free.remove(rid)
        pairs.append(dict(r1_id=pid, r1_token=token[pid], r1_cls=cls[pid], r1_per_1000=round(freq[pid], 4),
                          random_id=rid, random_token=token[rid], random_cls=cls[rid], random_per_1000=round(freq[rid], 4)))
    rand_ids = sorted(p["random_id"] for p in pairs)
    return dict(
        n_ids=len(rand_ids), ids=rand_ids, sha256=hashlib.sha256(json.dumps(rand_ids).encode()).hexdigest(),
        r1_per_1000_sum=round(sum(freq[i] for i in ids), 4), random_per_1000_sum=round(sum(freq[i] for i in rand_ids), 4),
        random_classes={c: sum(p["random_cls"] == c for p in pairs) for c in CANDIDATE_CLASSES}, pairs=pairs,
    )


def wrap(ids: list[int], indent: str = "      ", width: int = 118) -> str:
    lines, line = [], ""
    for i, value in enumerate(ids):
        piece = f"{value}" + (", " if i < len(ids) - 1 else "")
        if len(indent) + len(line) + len(piece.rstrip()) > width:
            lines.append(indent + line.rstrip()); line = ""
        line += piece
    lines.append(indent + line.rstrip())
    return "\n".join(lines).lstrip()


def names(domain: str, run: str) -> str:
    return f"""  output_dir: audit/{run}
paper_eval:
  output_dir: eval_outputs/paper_suite/{run}
huggingface_checkpoint:
  path_prefix: checkpoints/{domain}/{run}
trainer:
  experiment_name: {run}
  default_local_dir: checkpoints/MOPD/{run}
"""


def render_seed(domain: str, parent: str, run: str, what: str) -> str:
    return f"""# Qwen3-1.7B {domain}-only {what}, 3 colocated GPUs, batch 255, seed {SEED} (data, rollout and trainer), 60 steps.
# Second training seed for the R1 robustness check (2026-12-02); identical to {parent} except the seed and run names.
# Written by scripts/build_top32kl_result_brake_controls.py; do not edit by hand.
extends: {parent}
runtime:
  wandb_run_id: {run}
  wandb_resume: never
data:
  seed: {SEED}
rollout:
  seed: {SEED}
audit:
{names(domain, run).replace("trainer:", f"trainer:{chr(10)}  seed: {SEED}", 1)}"""


def render_random(domain: str, rec: dict, run: str) -> str:
    return f"""# Qwen3-1.7B {domain}-only equal-weight Top-32 RKL OPD with a frequency-matched RANDOM pool up-weighted ×4 (R1 control,
# 2026-12-02). One random ID per R1 ID ({rec['n_ids']} IDs), drawn from 内容 / 虚词 / 版面 of the seven-class full sets among
# the {NEAREST} unused IDs nearest in log frequency (RNG seed {RNG_SEED}); summed per-1000 frequency {rec['random_per_1000_sum']} vs
# R1 {rec['r1_per_1000_sum']}. Pairs: configs/token_selection/result_brake_random_control.json (sha256 {rec['sha256'][:16]}).
# Same weighting path as {R1} (×4, others 1, mean one per domain); seed 42; everything else is {REFERENCE}.
# Written by scripts/build_top32kl_result_brake_controls.py; do not edit by hand.
extends: {REFERENCE}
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
    {domain}: [{wrap(rec['ids'])}]
  control_token_loss_weight: 4.0
  control_token_other_weight: 1.0
{names(domain, run)}"""


def main() -> None:
    rng = random.Random(RNG_SEED)
    record = {"date": "2026-12-02", "rng_seed": RNG_SEED, "nearest": NEAREST, "candidate_classes": list(CANDIDATE_CLASSES),
              "source": "analysis/seven-class-fullset-20261104/tables/fullset_<domain>.csv (per_1000)", "domains": {}}
    for domain, folder in TARGETS.items():
        rec = match(domain, rng); record["domains"][domain] = rec
        files = {
            f"top32kl_result_brake_fixed4_toklog_3gpu_3c_b255_s{SEED}.yaml": render_seed(
                domain, R1, f"q1p7b-{domain}-top32kl-resbrake-fixed4-toklog-3g3c-b255-s{SEED}",
                "Top-32 RKL OPD with 结果结构 ∪ 推理阻力 ×4 (R1)"),
            f"uniform_top32kl_toklog_3gpu_3c_b255_s{SEED}.yaml": render_seed(
                domain, REFERENCE, f"q1p7b-{domain}-top32kl-opd-toklog-3g3c-b255-s{SEED}", "equal-weight Top-32 RKL OPD"),
            "top32kl_randmatch_fixed4_toklog_3gpu_3c_b255.yaml": render_random(
                domain, rec, f"q1p7b-{domain}-top32kl-randmatch-fixed4-toklog-3g3c-b255-s42"),
        }
        for name, text in files.items():
            (folder / name).write_text(text); print((folder / name).relative_to(ROOT))
    RECORD.write_text(json.dumps(record, ensure_ascii=False, indent=1) + "\n"); print(RECORD.relative_to(ROOT))


if __name__ == "__main__":
    main()
