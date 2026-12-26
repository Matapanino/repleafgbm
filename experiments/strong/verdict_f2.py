"""Read f2 by the rules written in LOG.md before launch: each part against S_full_node, on all tables and on the group named for it."""
import argparse
import json
from pathlib import Path

import analyze as A
from verdict_c1 import compare
from verdict_e2 import line, passes

REF = "S_full_node"
CATEGORICAL = {r["name"] for r in json.loads((Path(__file__).parent / "splits.json").read_text()) if r.get("n_cat")}
# part -> arm, what it must beat besides the base, the tables named before launch, and the gain in percent expected there on each split
PARTS = {
    "smooth model": ("S_fn_smooth", ["S_fn_smooth_lin"], ["kin8nm", "wilt", "segment", "phoneme", "vehicle", "visualizing_soil", "cpu_act", "Moneyball"], -1.0),
    "smooth model, careful": ("S_fn_smooth_safe", ["S_fn_smooth_lin", "S_fn_smooth"], ["kin8nm", "wilt", "segment", "phoneme", "vehicle", "visualizing_soil", "cpu_act", "Moneyball"], -1.0),
    "smooth model, metric judged on unseen rows": ("S_fn_smooth_pick", ["S_fn_smooth_lin", "S_fn_smooth"], ["wilt", "phoneme", "MagicTelescope"], -0.5),
    "the same, logistic": ("S_fn_smooth_logit", ["S_fn_smooth_pick"], ["segment", "vehicle", "first_order_theorem"], -0.5),
    "curves": ("S_fn_curves", [], ["colleges", "house_sales", "houses", "california_cls", "us_crime", "qsar_biodeg", "segment"], -0.5),
    "curves and levels": ("S_fn_curves_lev", ["S_fn_curves"], ["Moneyball", "colleges", "eucalyptus", "house_sales", "connect_4"], -0.5),
    "level sets": ("S_fn_cat", [], ["electricity", "connect_4", "churn"], -1.0),
    "levels by evidence": ("S_fn_cats_nocross", ["S_fn_sets"], ["connect_4", "Moneyball", "colleges", "churn", "SGEMM_GPU", "electricity", "house_sales", "covertype", "Allstate_Claims"], -1.0),
    "levels by evidence and crosses": ("S_fn_cats", ["S_fn_sets", "S_fn_cats_nocross"], ["connect_4", "Moneyball", "colleges", "churn", "SGEMM_GPU", "electricity", "house_sales", "covertype", "Allstate_Claims"], -1.0),
    "kept pairs": ("S_fn_pool", ["S_fn_keep"], ["covertype", "MagicTelescope", "houses", "sylvine", "california_cls", "eye_movements"], -1.0),
    "kept pairs and sets": ("S_fn_pool_cat", ["S_fn_pool", "S_fn_cat"], ["covertype", "MagicTelescope", "houses", "sylvine", "california_cls", "eye_movements"], -1.0),
    "slope cuts": ("S_fn_slope", [], ["SGEMM_GPU", "visualizing_soil", "kin8nm"], -0.5),
    "slope cuts, drawn column": ("S_fn_slope_draw", ["S_fn_slope"], ["wilt", "phoneme", "sylvine", "segment"], -0.5),
    "all": ("S_fn_all", ["S_fn_smooth", "S_fn_curves_lev", "S_fn_pool_cat"], [], None),
    "all and slope cuts": ("S_fn_all_slope", ["S_fn_all"], [], None),
    "all, slope cuts, categories": ("S_fn_all_cats", ["S_fn_all_slope", "S_fn_cats"], [], None),
}


def verdict(df, arm, named, bar):
    """PASS on all tables by the rule of e2; "part" when only the named tables gain as said, on both splits, and the mean is not above zero."""
    if passes(df, arm, REF):
        return "PASS"
    keep = set(named) & set(df.dataset)
    if keep and max(compare(df, arm, REF, keep)["seeds"]) <= bar and compare(df, arm, REF)["mean"] <= 0:
        return "part"
    return "  no"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+", help="f2 results; add f1 for L_full_node and CatBoost")
    df = A.load(ap.parse_args().paths)
    assert set(df.seed) <= {3, 4}, "new splits only"
    tables, n = set(df.dataset), df.groupby("dataset").n.first()
    print("tables", len(tables), "cells", df[df.arm == REF].groupby(["dataset", "seed"]).ngroups)
    groups = {"regression": set(df.dataset[df.task == "regression"]), "binary": set(df.dataset[df.task == "binary"]), "multiclass": set(df.dataset[df.task == "multiclass"]),
              "n < 2000": set(n.index[n < 2000]), "n >= 6000": set(n.index[n >= 6000]), "categorical": tables & CATEGORICAL}
    for name, (arm, others, named, bar) in PARTS.items():
        print(verdict(df, arm, named, bar), name, f"({arm})")
        for ref in [REF, *others]:
            print(line(ref, compare(df, arm, ref)))
        for k, keep in {**({f"named, bar {bar}": set(named) & tables} if named else {}), **groups}.items():
            if keep:
                print(line(k, compare(df, arm, REF, keep)))


if __name__ == "__main__":
    main()
