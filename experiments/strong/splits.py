"""Assign benchmark tables to dev (levers are chosen here) or holdout (judged once).

Tables that share a source are kept on the same side, and the assignment is a
hash of the source name, so it was fixed before any result existed.
"""
import hashlib
import json
import sys

GROUP = {
    "pol_reg": "pol", "pol_cls": "pol", "house_16H_reg": "house_16H", "house_16H_cls": "house_16H",
    "houses": "california", "california_cls": "california", "house_sales": "house_sales", "house_sales_raw": "house_sales",
    "diamonds": "diamonds", "diamonds_raw": "diamonds", "wine_quality": "wine", "wine_quality_full": "wine",
    "wine_quality_white": "wine", "Diabetes130US": "diabetes130", "Diabetes130US_mc": "diabetes130",
}
# Second copies of a table already present: they would double-count one source.
DROP = {"diamonds_raw", "wine_quality_full", "house_sales_raw"}

# 100 classes: one cell costs about as much as the rest of a shard (decided before any result).
TOO_COSTLY = {"helena"}


def main(manifest, out):
    rows = [r for r in json.load(open(manifest)) if "error" not in r and r["name"] not in DROP]
    kept = []
    for task in ("regression", "binary", "multiclass"):
        part = [r for r in rows if r["task"] == task]
        key = lambda r: hashlib.sha256(("v1:" + GROUP.get(r["name"], r["name"])).encode()).hexdigest()  # noqa: E731
        for r in sorted(part, key=key):
            role = "dev" if int(key(r), 16) % 2 == 0 else "holdout"
            n = min(int(r["n"] * 0.6), 10000)
            kept.append(dict(r, role=role, cost=n * r["d"] * (max(r["classes"], 2) if task == "multiclass" else 1)))
    for r in kept:
        if r["name"] in TOO_COSTLY:
            r["role"] = "skipped"
    json.dump(kept, open(out, "w"), indent=1)
    for role in ("dev", "holdout"):
        print(role, {t: sum(r["role"] == role and r["task"] == t for r in kept) for t in ("regression", "binary", "multiclass")})


if __name__ == "__main__":
    main(*sys.argv[1:])
