"""Seven semantic classes used by the method (author 2026-12-16).

Start: the full classes of configs/token_selection/list12_classes.json (occurrence gate only, 2026-11-04).
Revision: in Code, the eight tokens of 结果结构 that are written inside a program (def, import, print, main, with and
without the leading space) move to 内容, the class of every other program keyword (return, else, while, range, ...).
Code 结果结构 keeps 16 IDs: the eight conclusion words and the eight delivery signals. Math is unchanged.
Scope (author 2026-12-16): in both domains a class position is a class ID anywhere in the response, as in every run
trained so far. The classes describe the reasoning text; in Code 1-5% of the brake / push / solve / result positions
sit on program lines inside ``` blocks and the rest is prose or comment reasoning
(analysis/brake-method-20261216/README.md section 8), so no block restriction is applied.

list12_classes.json is not edited: every run trained up to 2026-12-16 used its 24-ID Code 结果结构, and the configs and
tests of those runs keep pointing at it.

Needs the analysis directory behind analysis-output (seven-class-fullset-20261104) for the per-ID frequencies.
Writes configs/token_selection/semantic_classes.json."""
import csv
import hashlib
import json
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
SELECTION = CODE / "configs/token_selection"
TABLES = CODE / "analysis-output/seven-class-fullset-20261104/tables"
OUT = SELECTION / "semantic_classes.json"
SCOPE = {"math": "all", "code": "all"}  # all = every response position (audit.control_token_prose_only stays false)
# domain -> (from class, to class, IDs); tokens in the comment, ␣ = leading space
MOVES = {"code": [("result", "content", [474, 707, 750, 1159, 1173, 1350, 1887, 3817])]}  # import ␣def def ␣import ␣print print ␣main main


def sha(ids):
    return hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()


def build():
    source = json.loads((SELECTION / "list12_classes.json").read_text())["domains"]
    record = {"source": "configs/token_selection/list12_classes.json (full_classes)", "date": "2026-12-16",
              "revision": "Code: def / import / print / main (8 IDs) moved from 结果结构 to 内容; Math unchanged", "domains": {}}
    for domain, src in source.items():
        rows = list(csv.DictReader(open(TABLES / f"fullset_{domain}.csv")))
        per_1000 = {int(r["id"]): float(r["per_1000"]) for r in rows}
        token = {int(r["id"]): r["token"] for r in rows}
        ids = {k: list(c["ids"]) for k, c in src["full_classes"].items()}
        moved = []
        for origin, target, chosen in MOVES.get(domain, []):
            assert set(chosen) <= set(ids[origin]) and not set(chosen) & set(ids[target])
            ids[origin] = [i for i in ids[origin] if i not in chosen]
            ids[target] = sorted(ids[target] + chosen)
            moved.append({"from": origin, "to": target, "ids": sorted(chosen), "tokens": [token[i] for i in sorted(chosen)],
                          "pos_pct": round(sum(per_1000[i] for i in chosen) / 10, 2)})
        classes = {k: dict(cls=src["full_classes"][k]["cls"], n_ids=len(v), pos_pct=round(sum(per_1000[i] for i in v) / 10, 2), sha256=sha(v), ids=v)
                   for k, v in ids.items()}
        record["domains"][domain] = {"scope": SCOPE[domain], "n_ids": sum(c["n_ids"] for c in classes.values()), "moved": moved, "classes": classes}
    return record


if __name__ == "__main__":
    OUT.write_text(json.dumps(build(), ensure_ascii=False, indent=1) + "\n")
    for domain, d in build()["domains"].items():
        print(domain, d["n_ids"], {k: (c["n_ids"], c["pos_pct"]) for k, c in d["classes"].items()})
