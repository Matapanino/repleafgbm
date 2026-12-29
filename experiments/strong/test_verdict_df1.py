"""Frozen df1 rules, using synthetic fits only."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from arms_df1 import ARMS


def fits(candidate=None):
    files = ["dev3_final"] if candidate else ["splits", "dev2"]
    arms = ["shipped", candidate, "C_default"] if candidate else [a for a, _, _ in ARMS]
    return pd.DataFrame(
        dict(dataset=r["name"], task=r["task"], seed=s, arm=a, test=0.99, guess=1, sec=1.0)
        for file in files
        for r in json.loads(Path(__file__).with_name(file + ".json").read_text())
        if r["role"] == "dev"
        for s in ((2, 3) if candidate else (21, 22))
        for a in arms
    )


@pytest.mark.parametrize("candidate", [None, "plain"])
def test_refusals(candidate, capsys):
    from verdict_df1 import report

    d = fits(candidate)
    assert len(d) == (91 * 2 * 3 if candidate else 72 * 2 * 11)
    for bad in [d[:-1], pd.concat([d, d[:1]]), d.assign(error="failed")]:
        with pytest.raises(ValueError):
            report(bad, candidate)
    for key, value in [
        ("dataset", "other"),
        ("task", "other"),
        ("seed", 42),
        ("arm", "other"),
        ("test", -1),
        ("test", np.nan),
        ("guess", 2),
        ("guess", -1),
        ("sec", np.inf),
        ("sec", 0),
        ("sec", -1),
    ]:
        bad = d.copy()
        bad.loc[0, key] = value
        with pytest.raises(ValueError):
            report(bad, candidate)
    for rival in ("shipped", "C_td", "C_default", "other"):
        with pytest.raises(ValueError):
            report(fits(rival), rival)
    assert not capsys.readouterr().out


def test_choice(capsys):
    from verdict_df1 import report

    d = fits()
    d.loc[d.arm == "C_td", "test"] = 0.1
    report(d)
    assert capsys.readouterr().out.endswith("CHOSEN: none\n")
    for arm, loss, sec in [
        ("plain", 0.8, 1),
        ("obl", 0.802, 0.8),
        ("full", 0.8039, 0.7),
        ("obl_lines", 0.80401, 0.1),
        ("obl_pairs", 0.6, 2.1),
    ]:
        d.loc[d.arm == arm, ["test", "sec"]] = loss - 0.01, sec
    d.loc[(d.arm == "obl_pairs") & (d.seed == 21), "sec"] = 0.01
    report(d)
    text = capsys.readouterr().out
    assert text.endswith("CHOSEN: full\n")
    assert "wins 72" in text and "categories=" in text and "task=" in text
    half = d.dataset.isin(d.dataset.unique()[:36])
    d.loc[d.arm == "plain", "sec"] = np.where(half[d.arm == "plain"], 0.2, 5)
    d.loc[d.arm.isin(["obl", "full"]), "sec"] = 2
    report(d)
    assert capsys.readouterr().out.endswith("CHOSEN: plain\n")


def test_confirmation(capsys):
    from verdict_df1 import report

    d = fits("full")
    arm = d.arm == "full"
    d.loc[arm, "test"] = 0.9
    d.loc[d.arm == "C_default", "test"] = 0.2
    report(d, "full")
    assert capsys.readouterr().out.endswith("PROPOSED: yes\n")
    for mask, loss in [
        (d.seed == 3, 0.99),
        (d.task == "multiclass", 1.01),
        (d.dataset.isin(d.dataset.unique()[:46]), 0.99),
        (arm, 0.99),
    ]:
        bad = d.copy()
        bad.loc[arm & mask, "test"] = loss
        report(bad, "full")
        assert capsys.readouterr().out.endswith("PROPOSED: no\n")
    # Narrow majorities in every task, insufficient signed-rank evidence.
    rank = d.groupby("task").dataset.rank(method="dense")
    size = d.groupby("task").dataset.transform("nunique")
    d.loc[arm, "test"] = 0.49
    d.loc[arm & (rank > (size + 1) / 2), "test"] = 1.99
    report(d, "full")
    text = capsys.readouterr().out
    assert "< 0.05: False" in text and text.count(": False") == 1
    assert text.endswith("PROPOSED: no\n")
