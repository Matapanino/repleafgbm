"""From the third set to the tables of the second final comparison: none larger than the largest one that the first comparison finished. ``python3 narrow_dev3.py`` writes dev3_final.json.

Decided from the sizes alone, before any fit: a cell that does not end within the 12 hours of a kernel never ends, and the verdict refuses a run with gaps.
Size is training rows x columns x classes (one for regression and two classes). A gap is filled as the builder fills it: the first unused reserve of the same cell.
"""
import json
from pathlib import Path

HERE = Path(__file__).parent


def size(r):
    return min(0.6 * r["n"], 10000) * r["d"] * (r["classes"] if r["task"] == "multiclass" else 1)


def narrow(rows, limit):
    rows = [dict(r) for r in rows]
    for r in rows:
        if r["role"] in ("dev", "reserve") and size(r) > limit:
            gap = r["role"] == "dev"
            r.update(role="skipped", why="larger than any table of the first comparison")
            other = next((q for q in rows if q["role"] == "reserve" and q["cell"] == r["cell"] and size(q) <= limit), None) if gap else None
            if other:
                other["role"] = "dev"
    return rows


def largest():
    """The largest table of the first final comparison, whose tables are the holdout of the first two lists."""
    return max(size(r) for f in ("splits.json", "dev2.json") for r in json.loads((HERE / f).read_text()) if r["role"] == "holdout")


if __name__ == "__main__":
    before = json.loads((HERE / "dev3.json").read_text())
    after = narrow(before, largest())
    (HERE / "dev3_final.json").write_text(json.dumps(after, indent=1))
    use = lambda rows: {r["name"] for r in rows if r["role"] == "dev"}  # noqa: E731
    print("limit", largest(), len(use(before)), "->", len(use(after)), "out", sorted(use(before) - use(after)), "in", sorted(use(after) - use(before)))
