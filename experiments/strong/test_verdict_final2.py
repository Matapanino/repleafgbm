"""The reading of the second final comparison, on made-up records."""
import json
import sys

import arms_final2 as F
import numpy as np
import pytest
import verdict_final2 as V


def records(tmp_path, gain, one=0.0, split=0.0, drop=None, error=False, tables=100):
    r = np.random.default_rng(0)
    info = [dict(name=f"t{i}", role="dev", task=["regression", "binary", "multiclass"][i % 3], stratum="numeric", n=1000 * (i % 12 + 1)) for i in range(tables)] + [dict(name="spare", role="skipped")]
    rows = []
    for i in range(tables):
        for s in V.SPLITS:
            for a in sorted(V.ARMS):
                x = r.normal() * 0.02 + (gain + (one if i == 0 else 0) + (split if s else 0) if a == V.OURS else 0)
                rows.append(dict(dataset=f"t{i}", seed=s, arm=a, test=float(np.exp(x)), guess=2.0, sec=1.0, trial=0, **(dict(error=None) if error else {})))
    if error:
        rows[3]["error"] = "boom"
    if drop:
        rows = [q for q in rows if not drop(q)]
    (tmp_path / "dev3.json").write_text(json.dumps(info))
    (tmp_path / "r.jsonl").write_text("\n".join(map(json.dumps, rows)))
    return [str(tmp_path / "dev3.json"), str(tmp_path / "r.jsonl")]


def say(monkeypatch, capsys, args):
    monkeypatch.setattr(sys, "argv", ["verdict", *args])
    V.main()
    return next(x for x in capsys.readouterr().out.splitlines() if x.startswith("RESULT"))


def test_the_arms_are_those_the_verdict_reads():
    assert {a for a, *_ in F.ARMS} == V.ARMS and len(F.ARMS) == len(V.ARMS)
    arms = {a: p for a, _, p in F.ARMS}
    assert len(arms[V.OURS]["members"]) == len(arms[V.OURS]["then"]) == 8
    assert arms[V.RIVAL]["n"] == 20 and arms[V.RIVAL]["then"] == "half refit" and arms["C_best"]["space"] == arms[V.RIVAL]["space"]


def test_the_two_sides_together_are_all_arms():
    import arms_final2_cat as C
    import arms_final2_ours as O

    assert sorted(a[0] for a in O.ARMS + C.ARMS) == sorted(a[0] for a in F.ARMS) and [a[0] for a in O.ARMS] == [V.OURS, "E_slow_refit"]


@pytest.mark.parametrize("how, words", [
    (dict(gain=-0.05), ("beats", "| clearly")), (dict(gain=-0.02), ("beats", "not clearly")), (dict(gain=0.0), ("no difference shown",)), (dict(gain=0.03), ("no difference shown",)),
    (dict(gain=0.0, one=-3.0), ("no difference shown",)),  # one table does not make a win
    (dict(gain=-0.02, split=0.025), ("no difference shown",)),  # one split is not enough
])
def test_a_win_needs_every_condition(tmp_path, monkeypatch, capsys, how, words):
    said = say(monkeypatch, capsys, records(tmp_path, **how))
    assert all(w in said for w in words), said


@pytest.mark.parametrize("how", [dict(drop=lambda q: q["dataset"] == "t5" and q["arm"] == "C_best"), dict(drop=lambda q: q["seed"] == 1), dict(error=True)])
def test_an_incomplete_run_is_not_read(tmp_path, monkeypatch, how):
    monkeypatch.setattr(sys, "argv", ["verdict", *records(tmp_path, -0.05, **how)])
    with pytest.raises(SystemExit, match="not read"):
        V.main()


def test_sides_tested_on_other_rows_are_not_read(tmp_path, monkeypatch):
    table, rows = records(tmp_path, -0.05)
    lines = [json.loads(x) for x in open(rows)]
    lines[0]["guess"] = 2.001
    open(rows, "w").write("\n".join(map(json.dumps, lines)))
    monkeypatch.setattr(sys, "argv", ["verdict", table, rows])
    with pytest.raises(SystemExit, match="same rows"):
        V.main()


def test_doubled_records_are_not_read(tmp_path, monkeypatch):
    table, rows = records(tmp_path, -0.05)
    monkeypatch.setattr(sys, "argv", ["verdict", table, rows, rows])
    with pytest.raises(SystemExit, match="1000 double"):
        V.main()
