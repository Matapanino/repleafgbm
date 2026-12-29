"""The tables of the second final comparison."""
import json
from pathlib import Path

from narrow_dev3 import largest, narrow, size


def test_large_tables_leave_and_the_first_reserve_of_the_same_cell_comes_in():
    def row(name, role, cell, d, n=1000, task="regression", classes=0):
        return dict(name=name, role=role, cell=cell, d=d, n=n, task=task, classes=classes, why="")

    rows = [row("a", "dev", "x", 11), row("b", "dev", "x", 10), row("c", "dev", "y", 4, task="multiclass", classes=3), row("r0", "reserve", "x", 70), row("r1", "reserve", "x", 9), row("r2", "reserve", "x", 9)]
    after = {r["name"]: r["role"] for r in narrow(rows, 6000)}
    assert after == dict(a="skipped", b="dev", c="skipped", r0="skipped", r1="dev", r2="reserve")
    assert rows[0]["role"] == "dev"  # the input stays as it is
    assert size(row("z", "dev", "x", 5, n=10**6)) == 50000  # rows count up to the cap


def test_the_stored_list_is_what_the_rule_gives():
    here = Path(__file__).parent
    assert json.loads((here / "dev3_final.json").read_text()) == narrow(json.loads((here / "dev3.json").read_text()), largest())
