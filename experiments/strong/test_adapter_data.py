"""The ledger adapter of the kernels that build tables."""
import json

import adapter_data as A
import pytest


@pytest.mark.parametrize("name, tables, status", [("dev2.json", 30, "complete"), ("dev2.json", 29, "incomplete"), ("dev3.json", 90, "complete"), ("dev3.json", 89, "incomplete")])
def test_a_table_set_is_done_when_it_is_long_enough_and_has_no_copies(tmp_path, name, tables, status):
    rows = [dict(name=f"t{i}", role="dev", sha="x", why="") for i in range(tables)]
    (tmp_path / name).write_text(json.dumps(rows))
    (tmp_path / "overlap.json").write_text("[]")
    task = dict(expected_units=["tables"], protocol_sha256="p", input_hashes={}, config_sha256="c")
    v = A.validate(dict(task=task, output_dir=str(tmp_path), attempt=dict(source_sha256="s")))
    assert v["status"] == status and v["checkpoint"]["path"] == name and list(v["artifacts"]) == [name]
    (tmp_path / "overlap.json").write_text(json.dumps([dict(new="t0", old="u", same=True, side="old")]))
    assert A.validate(dict(task=task, output_dir=str(tmp_path), attempt=dict(source_sha256="s")))["status"] == "incomplete"
