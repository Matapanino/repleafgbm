"""Turn the downloaded public tables into one format: X (numbers, category codes, NaN), cat (flags), y (time, minus if censored).

    python -I tables.py RAW_DIR LISTED_JSON OUT_DIR

Columns that reveal the outcome are dropped (see notes/survival-research/04-benchmark.md). Every table must have the numbers
of rows and events that were counted when it was chosen. No model is fitted and nothing about the outcome is printed.
"""
import bz2
import gzip
import hashlib
import json
import lzma
import struct
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def survset(raw, name, drop=()):
    d = pd.read_csv(raw / f"{name}.csv")
    X = d.drop(columns=["pid", "event", "time", *drop])
    X = X.drop(columns=[c for c in X if c.startswith("num_") and "fac_" + c[4:] in X])
    for c in X:
        if c.startswith("fac_"):
            X[c] = X[c].astype("string")
    return X, d.time, d.event > 0


def burk(raw, name, drop=()):
    d = pd.read_csv(raw / f"{name}.csv")
    return d.drop(columns=["time", "status", *drop]), d.time, d.status > 0


def rtable(raw, name, time, event, drop):
    d = pd.read_csv(raw / f"{name}.csv")
    return d.drop(columns=["rownames", time, *drop]), d[time], event(d)


def actg(raw, name):
    d = pd.read_csv(raw / f"{name}.csv")
    return d.drop(columns=["pidnum", "cid", "time", "cd420", "cd820", "offtrt"]), d.time, d.cid > 0


def tcga(raw, name):
    d = pd.read_excel(raw / f"{name}.xlsx", sheet_name="TCGA-CDR")
    d = d[d["OS.time"].notna() & d.OS.notna()]
    X = d[["type", "age_at_initial_pathologic_diagnosis", "gender", "race", "ajcc_pathologic_tumor_stage", "clinical_stage",
           "histological_type", "histological_grade", "initial_pathologic_dx_year", "menopause_status"]]
    return X.mask(X.apply(lambda c: c.astype(str).str.startswith("["))), d["OS.time"], d.OS > 0


def nhanes(raw, name):
    X = pd.read_csv(raw / f"{name}.csv", index_col=0)
    y = pd.read_csv(raw / f"{name}_1.csv", index_col=0).y
    return X, y.abs(), y > 0


def peakvo2(raw, name):
    d = r_frame((raw / f"{name}.rda").read_bytes())
    return d.drop(columns=["died", "ttodead"]), d.ttodead, d.died > 0


SURVSET = ("veteran lung_ncctg e1684 lungcancer_shedden prostate follic uis gbsg2 dataovarian1 colon_trial leuksurv aids2 unempdur smarto nwtco "
           "datadivat1 dialysis divorce cost trace framingham").split()
LOADERS = {n: (survset, ()) for n in SURVSET}
LOADERS |= {n: (burk, ()) for n in "aids_id metabric cat_adoption carpenterfdadata tumor std child".split()}
LOADERS |= dict(
    whas500=(survset, (["num_los"],)), grace=(survset, (["num_los"],)), flchain=(survset, (["fac_chapter"],)),
    support2=(survset, (["fac_sfdm2", "num_surv2m", "num_surv6m", "fac_dnr"],)),
    pbc=(rtable, ("time", lambda d: d.status == 2, ["id", "status"])),
    recid=(rtable, ("durat", lambda d: d.cens == 0, ["cens", "ldurat", "follow"])),
    rotterdam=(rtable, ("dtime", lambda d: d.death > 0, ["pid", "rtime", "recur", "death"])),
    nafld1=(rtable, ("futime", lambda d: d.status > 0, ["id", "case.id", "status"])),
    actg_175=(actg, ()), tcga_cdr=(tcga, ()), nhanes_i_shap_copy=(nhanes, ()), peakvo2=(peakvo2, ()))


def r_frame(blob):
    """The only data frame in an R data file (version 2 or 3). Reads values only; nothing in the file is run."""
    unpack = gzip if blob[:2] == b"\x1f\x8b" else bz2 if blob[:3] == b"BZh" else lzma
    b, at, refs = unpack.decompress(blob), [7], []
    assert b[:5] in (b"RDX2\n", b"RDX3\n") and b[5:7] == b"X\n"

    def num():
        at[0] += 4
        return struct.unpack_from(">i", b, at[0] - 4)[0]

    def item():
        flag = num()
        kind, attr, tag = flag & 255, flag & 512, flag & 1024
        if kind in (241, 242, 251, 252, 253, 254):
            return None
        if kind == 255:
            return refs[(flag >> 8 or num()) - 1]
        if kind == 1:
            refs.append(item())
            return refs[-1]
        if kind == 9:
            n = num()
            if n < 0:
                return None
            at[0] += n
            return b[at[0] - n:at[0]].decode("utf8", "replace")
        if kind == 2:
            out = {}
            while kind == 2:
                if attr:
                    item()
                key = item() if tag else None
                out[key] = item()
                flag = num()
                kind, attr, tag = flag & 255, flag & 512, flag & 1024
            return out
        n = num()
        if kind in (10, 13):
            v = [None if x == -2147483648 else x for x in struct.unpack_from(f">{n}i", b, at[0])]
            at[0] += 4 * n
        elif kind == 14:
            v = list(struct.unpack_from(f">{n}d", b, at[0]))
            at[0] += 8 * n
        elif kind in (16, 19):
            v = [item() for _ in range(n)]
        else:
            raise ValueError(f"unknown R type {kind}")
        return v, item() if attr else {}

    version = num()
    num(), num()
    if version == 3:
        n = num()  # on its own line: num() moves at[0] as well
        at[0] += n
    columns, attributes = next(iter(item().values()))
    out = {}
    for name, (values, more) in zip(attributes["names"][0], columns):
        levels = more["levels"][0] if "levels" in more else None
        out[name] = values if levels is None else [None if v is None else levels[v - 1] for v in values]
    return pd.DataFrame(out)


def encode(X):
    """Numbers stay; everything else becomes codes in alphabetical order. Constant columns go."""
    out, cat, names = [], [], []
    for c in X:
        x = X[c]
        if x.nunique(dropna=True) <= 1:
            continue
        text = not pd.api.types.is_numeric_dtype(x) or pd.api.types.is_bool_dtype(x)
        if text:
            x = x.astype("object").where(x.notna(), None).map(lambda v: None if v is None else str(v))
            codes = pd.Categorical(x, categories=sorted(set(x.dropna()))).codes.astype(float)
            out.append(np.where(codes < 0, np.nan, codes))
        else:
            out.append(pd.to_numeric(x).to_numpy(float, na_value=np.nan))
        cat.append(text), names.append(c)
    return np.column_stack(out), np.array(cat), names


def main(raw, listed, out):
    manifest = []
    for want in json.loads(Path(listed).read_text()):
        name = want["name"]
        load, args = LOADERS[name]
        X, t, e = load(Path(raw), name, *args)
        t, e = pd.to_numeric(t).to_numpy(float), np.asarray(e, bool)
        known = np.isfinite(t)
        X, t, e = X[known], t[known], e[known]
        assert (t >= 0).all(), name
        zero = int((t == 0).sum())
        if zero:  # a loss that writes censored times as negative numbers cannot hold an event at time 0
            t = t + t[t > 0].min() / 2
        A, cat, names = encode(X)
        assert (len(t), int(e.sum())) == (want["rows"], want["events"]), (name, len(t), int(e.sum()), want["rows"], want["events"])
        folder = Path(out) / want["role"]
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{name}.npz"
        np.savez_compressed(path, X=A.astype(np.float32), cat=cat, y=np.where(e, t, -t))
        digest = hashlib.sha256(A.tobytes() + cat.tobytes() + t.tobytes() + e.tobytes()).hexdigest()
        manifest.append(dict(name=name, role=want["role"], n=len(t), d=A.shape[1], n_cat=int(cat.sum()), events=int(e.sum()), listed_d=want["features"], sha=digest,
                             zero_times=zero, distinct_event_times=int(np.unique(t[e]).size), missing=round(float(np.isnan(A).mean()), 4), levels=int(np.nanmax(A[:, cat], initial=-1)) + 1))
    (Path(out) / "survival.json").write_text(json.dumps(manifest, indent=0))
    print(pd.DataFrame(manifest).drop(columns="sha").to_string())


if __name__ == "__main__":
    main(*sys.argv[1:])
