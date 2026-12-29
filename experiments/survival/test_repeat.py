"""The repeat is compared fold by fold with svf, and only a real difference recomputes the tables."""
import json

import pytest
from verdict_repeat import REPEATED, main

OLD = "results_svf.jsonl"


def _new(tmp_path, change=None):
    rows = [json.loads(line) for line in open(OLD)]
    rows = [r for r in rows if r["arm"] in REPEATED]
    if change:
        change(rows)
    path = tmp_path / "new.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def test_equal_results_keep_the_guide(tmp_path, capsys):
    main(OLD, _new(tmp_path), tmp_path / "m.jsonl")
    assert "134 of 134" in capsys.readouterr().out.replace("\n1:", " 1:")


def test_a_changed_fold_is_named_and_the_tables_are_computed_again(tmp_path, capsys):
    def change(rows):
        rows[0]["folds"][1]["ibs"] += 0.001

    main(OLD, _new(tmp_path, change), tmp_path / "m.jsonl")
    out = capsys.readouterr().out
    assert "133 of 134" in out and "2: the guide gets" in out and "cat_tuned" in out


@pytest.mark.parametrize("change", [lambda r: r.pop(), lambda r: r.append(r[0])])
def test_missing_and_double_records_are_refused(tmp_path, change):
    with pytest.raises(ValueError):
        main(OLD, _new(tmp_path, change), tmp_path / "m.jsonl")
