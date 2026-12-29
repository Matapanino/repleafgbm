"""Read sv4 by the rules in LOG.md: python verdict_sv4.py results.jsonl"""
import sys

import pandas as pd
from verdict_sv1 import load
from verdict_sv3 import read

ONE, DRAW, BOTH, SECOND, EIGHT = "start_rotate", "rotate_placebo", "rotate_two_heads", "cv_two_heads", "rotate_eight"  # ONE and DRAW are two draws of one method
PAIRS = [(ONE, "start"), (DRAW, "start"), (ONE, "ridge_all"), (DRAW, "ridge_all"), (DRAW, ONE), (ONE, DRAW), (BOTH, "start"), (BOTH, "ridge_all"), (BOTH, ONE), (BOTH, DRAW), (BOTH, SECOND), (SECOND, BOTH),
         (SECOND, "start"), (SECOND, "ridge_all"), (SECOND, ONE), (SECOND, DRAW), (EIGHT, "start"), (EIGHT, "ridge_all"), (EIGHT, ONE), (EIGHT, DRAW)]
WORTH = -0.1  # dI for which twice the training time is paid; set by hand before the run


def decide(t):
    """The branches of LOG.md, from the table of ``read``."""
    chance = bool(t.loc[(DRAW, ONE, "all"), "beats"] or t.loc[(ONE, DRAW, "all"), "beats"])
    draws = [ONE, DRAW] if chance else [ONE]
    ask = lambda what, a, group="all": all(bool(t.loc[(a, b, group), what]) for b in draws)  # noqa: E731
    good = lambda a: bool(t.loc[(a, "start", "all"), "beats"] and t.loc[(a, "ridge_all", "all"), "beats"])  # noqa: E731
    harm = lambda a: any(bool(t.loc[(a, b, g), "worse"]) for b in draws for g in ("<500", ">=500"))  # noqa: E731
    out = []
    if good(BOTH) and ask("beats", BOTH) and not harm(BOTH):
        behind = bool(t.loc[(SECOND, BOTH, "all"), "beats"])
        out.append("1: the second score is an option " + ("of one model on all rows" if behind else "of the mean of the fold models"))
    elif good(SECOND) and ask("beats", SECOND) and not harm(SECOND):
        out.append("2: the second score is an option of one model on all rows")
    else:
        out.append("3: no second score in the library")
    out.append("4: " + ("eight" if good(EIGHT) and ask("beats", EIGHT) and not harm(EIGHT) and all(t.loc[(EIGHT, b, "all"), "dI"] <= WORTH for b in draws) else "four") + " fold models are the default")
    out.append("5: the fold models " + ("stay confirmed" if good(ONE) and good(DRAW) else "are not confirmed: report before the library is changed"))
    out.append("6: chance " + ("is large: everything was asked of both draws" if chance else "is small: the two draws do not beat each other"))
    return out


if __name__ == "__main__":
    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 40)
    d = load(sys.argv[1:])
    f = d[d.failed].groupby(["arm", "table"]).size()
    print("failed fits:", {f"{a} on {t}": int(n) for (a, t), n in f.items()}, "of", len(d))
    table = read(d, PAIRS)
    print(table.drop(columns=["loC", "hiC", "dS"]).round(dict(dI=2, lo=2, hi=2, median=2, better=2, pI=4, pIworse=4, dC=2, pC=4, pCworse=4, worst=2)).to_string())
    print("\nslope of the repair and rounds", d.groupby("arm")[["slope", "rounds"]].mean().round(2).T.to_dict())
    print("\n".join(decide(table)))
