"""configs/token_selection/semantic_classes.json: the seven classes used by the method (2026-12-16 revision)."""
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SELECTION = ROOT / "configs/token_selection"
NEW = json.loads((SELECTION / "semantic_classes.json").read_text())["domains"]
OLD = json.loads((SELECTION / "list12_classes.json").read_text())["domains"]
CLASSES = ("push", "brake", "result", "solve", "func", "content", "layout")
SIZE = {"math": 1257, "code": 1387}
EOS = 151645
IN_PROGRAM = [474, 707, 750, 1159, 1173, 1350, 1887, 3817]  # import ␣def def ␣import ␣print print ␣main main
CODE_RESULT = [1590, 2814, 4226, 5692, 6119, 8420, 12478, 12669, 13023, 13027, 17375, 21806, 25521, 30813, 73594, 151645]


@pytest.mark.parametrize("dom", ["math", "code"])
def test_classes_partition_the_full_set(dom: str) -> None:
    classes = NEW[dom]["classes"]
    assert tuple(classes) == CLASSES
    ids = [i for c in classes.values() for i in c["ids"]]
    assert len(ids) == len(set(ids)) == SIZE[dom] == NEW[dom]["n_ids"]
    assert set(ids) == {i for c in OLD[dom]["full_classes"].values() for i in c["ids"]}
    for k, c in classes.items():
        assert c["ids"] == sorted(set(c["ids"])) and len(c["ids"]) == c["n_ids"]
        assert hashlib.sha256(",".join(map(str, c["ids"])).encode()).hexdigest() == c["sha256"]
        assert c["cls"] == OLD[dom]["full_classes"][k]["cls"]
    assert [k for k, c in classes.items() if EOS in c["ids"]] == ["result"]


def test_scope_is_the_whole_response_in_both_domains() -> None:
    assert (NEW["math"]["scope"], NEW["code"]["scope"]) == ("all", "all")


def test_math_is_unchanged() -> None:
    assert NEW["math"]["moved"] == []
    for k in CLASSES:
        assert NEW["math"]["classes"][k] == OLD["math"]["full_classes"][k]


def test_code_result_drops_in_program_tokens() -> None:
    new, old = NEW["code"]["classes"], OLD["code"]["full_classes"]
    assert new["result"]["ids"] == CODE_RESULT == sorted(set(old["result"]["ids"]) - set(IN_PROGRAM))
    assert new["content"]["ids"] == sorted(old["content"]["ids"] + IN_PROGRAM)
    assert (new["result"]["n_ids"], new["content"]["n_ids"]) == (16, 915)
    assert (new["result"]["pos_pct"], new["content"]["pos_pct"]) == (0.33, 35.19)
    for k in ("push", "brake", "solve", "func", "layout"):
        assert new[k] == old[k]
    assert NEW["code"]["moved"] == [{"from": "result", "to": "content", "ids": IN_PROGRAM, "pos_pct": 0.17,
                                     "tokens": ["import", "␣def", "def", "␣import", "␣print", "print", "␣main", "main"]}]


def test_trained_record_keeps_24_ids() -> None:
    assert OLD["code"]["full_classes"]["result"]["n_ids"] == 24 and set(IN_PROGRAM) <= set(OLD["code"]["full_classes"]["result"]["ids"])


def test_file_matches_generator() -> None:
    if not (ROOT / "analysis-output/seven-class-fullset-20261104/tables/fullset_code.csv").exists():
        pytest.skip("analysis directory not present")
    spec = importlib.util.spec_from_file_location("build_semantic_classes", ROOT / "scripts/build_semantic_classes.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.build()["domains"] == NEW
