"""Fetch the second development set from OpenML and freeze it as npz, in the format of repleaf-strong-data-1222 (no model fitting).

Needs internet and the first data kernel as an input. Writes data/<name>.npz, manifest.json (one record per table), overlap.json
(comparison of the values with the 91 first tables) and dev2.json (the final list: roles, measured n, d, sha and cost; `push.py --manifest dev2.json`).
A table that fails a rule below is replaced by the first free reserve of its cell. The rules were written before any result.
"""
import hashlib, json, os, sys, time, traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np, pandas as pd

R, B, M = "regression", "binary", "multiclass"
MAX_ROWS, STUMP, MIN_CLASS, MIN_TRAIN = 20000, 0.01, 20, 400
# id, name, task, role, cell (task and size band); copied from the planned dev2.json, reserves in the order in which they are used.
SPECS = [
 (44994, "cars", R, "dev", "reg-A"),
 (46954, "QSAR_fish_toxicity", R, "dev", "reg-A"),
 (44965, "geographical_origin_of_music", R, "dev", "reg-A"),
 (44987, "socmob", R, "reserve", "reg-A"),
 (46917, "concrete_compressive_strength", R, "reserve", "reg-A"),
 (44958, "auction_verification", R, "dev", "reg-B"),
 (44981, "pumadyn32nh", R, "dev", "reg-C"),
 (44973, "grid_stability", R, "dev", "reg-C"),
 (44969, "naval_propulsion_plant", R, "dev", "reg-C"),
 (44027, "year", R, "dev", "reg-D"),
 (44992, "fps_benchmark", R, "dev", "reg-D"),
 (46949, "physiochemical_protein", R, "dev", "reg-D"),
 (44976, "sarcos", R, "dev", "reg-D"),
 (44974, "video_transcoding", R, "dev", "reg-D"),
 (46928, "Food_Delivery_Time", R, "dev", "reg-D"),
 (44984, "cps88wages", R, "dev", "reg-D"),
 (44993, "health_insurance", R, "reserve", "reg-D"),
 (45012, "fifa", R, "reserve", "reg-D"),
 (46913, "blood_transfusion_service_center", B, "dev", "bin-A"),
 (29, "credit_approval", B, "dev", "bin-A"),
 (15, "breast_w", B, "reserve", "bin-A"),
 (1462, "banknote_authentication", B, "reserve", "bin-A"),
 (3, "kr_vs_kp", B, "dev", "bin-B"),
 (44, "spambase", B, "dev", "bin-B"),
 (46940, "Marketing_Campaign", B, "dev", "bin-B"),
 (46938, "Is_this_a_good_customer", B, "dev", "bin-B"),
 (46956, "seismic_bumps", B, "reserve", "bin-B"),
 (46930, "hazelnut_spread_contaminant_dete", B, "reserve", "bin-B"),
 (4534, "PhishingWebsites", B, "dev", "bin-C"),
 (46950, "polish_companies_bankruptcy", B, "dev", "bin-C"),
 (46969, "NATICUSdroid", B, "dev", "bin-C"),
 (46911, "Bank_Customer_Churn", B, "dev", "bin-C"),
 (46947, "online_shoppers_intention", B, "dev", "bin-C"),
 (44124, "kdd_ipums_la_97_small", B, "dev", "bin-C"),
 (46937, "in_vehicle_coupon_recommendation", B, "dev", "bin-C"),
 (46916, "coil2000_insurance_policies", B, "dev", "bin-C"),
 (46924, "E_CommereShippingData", B, "reserve", "bin-C"),
 (46962, "taiwanese_bankruptcy_prediction", B, "reserve", "bin-C"),
 (46935, "HR_Analytics_Job_Change_of_Data", B, "dev", "bin-D"),
 (46920, "customer_satisfaction_in_airline", B, "dev", "bin-D"),
 (469, "analcatdata_dmft", M, "dev", "mul-A"),
 (46941, "maternal_health_risk", M, "dev", "mul-A"),
 (307, "vowel", M, "reserve", "mul-A"),
 (458, "analcatdata_authorship", M, "reserve", "mul-A"),
 (46960, "students_dropout_and_academic_su", M, "dev", "mul-B"),
 (46958, "splice", M, "dev", "mul-B"),
 (40982, "steel_plates_fault", M, "reserve", "mul-B"),
 (14, "mfeat_fourier", M, "reserve", "mul-B"),
 (1497, "wall_robot_navigation", M, "dev", "mul-C"),
 (32, "pendigits", M, "reserve", "mul-C"),
 (40499, "texture", M, "reserve", "mul-C"),
 (46955, "SDSS17", M, "dev", "mul-D"),
]


def fetch(did, **kw):
    from sklearn.datasets import fetch_openml

    for attempt in range(4):
        try:
            b = fetch_openml(data_id=did, as_frame=True, parser="auto", **kw)
            return b.data, b.target
        except Exception as e:
            err = e; time.sleep(10 * (attempt + 1))
    raise err


def prepare(X, y, task):
    """The rules of the first data kernel, unchanged: drop rows without a target, at most 20000 rows, factorized categories."""
    X = X.copy()
    if isinstance(y, pd.DataFrame): y = y.iloc[:, 0]
    ok = ~pd.isna(y).to_numpy(); X = X.loc[ok].reset_index(drop=True); y = y[ok].reset_index(drop=True)
    n0 = len(y)
    rng = np.random.default_rng(0)
    if n0 > MAX_ROWS:
        idx = np.sort(rng.choice(n0, MAX_ROWS, replace=False)); X = X.iloc[idx].reset_index(drop=True); y = y.iloc[idx].reset_index(drop=True)
    cols, cat = [], []
    for c in X.columns:
        s = X[c]
        if isinstance(s.dtype, pd.CategoricalDtype) or s.dtype == object or s.dtype == bool or pd.api.types.is_string_dtype(s):
            codes, _ = pd.factorize(s.astype(object).where(~s.isna(), None), sort=False)
            v = codes.astype(np.float64); v[codes < 0] = np.nan; is_cat = True
        else:
            v = pd.to_numeric(s, errors="coerce").to_numpy(np.float64, copy=True); is_cat = False
        v[~np.isfinite(v)] = np.nan
        if np.unique(v[~np.isnan(v)]).size < 2 and not np.isnan(v).any(): continue
        if is_cat and np.unique(v[~np.isnan(v)]).size > 0.5 * len(v): continue  # row ids / free text
        cols.append(v); cat.append(is_cat)
    A = np.column_stack(cols)
    if task == R:
        yy = pd.to_numeric(y).to_numpy(np.float64); k = 0
    else:
        yy, u = pd.factorize(y.astype(str), sort=True); k = len(u); yy = yy.astype(np.float64)
    return A, yy, np.array(cat, bool), k, n0


def one_split(A, y, cat, task):
    """What the best single split leaves over: error rate, or 1 - R2. Near 0 means a trivial table. A statistic of the data, not a model."""
    Y = (y - y.mean())[:, None] if task == R else np.eye(int(y.max()) + 1)[y.astype(int)]
    tot, n = Y.sum(0), len(y)
    gain = lambda L, nl: (L**2).sum(1) / nl + ((tot - L) ** 2).sum(1) / (n - nl) if task == R else L.max(1) + (tot - L).max(1)  # noqa: E731
    best = 0.0 if task == R else tot.max()
    for j in range(A.shape[1]):
        v = np.where(np.isnan(A[:, j]), -np.inf, A[:, j])
        u, inv, cnt = np.unique(v, return_inverse=True, return_counts=True)
        if len(u) < 2: continue
        S = np.stack([np.bincount(inv, Y[:, k], len(u)) for k in range(Y.shape[1])], 1)
        L, nl = (S, cnt) if cat[j] else (S.cumsum(0)[:-1], cnt.cumsum()[:-1])  # one category against the rest, or a threshold
        best = max(best, gain(L, nl).max())
    return float(1 - best / (Y**2).sum()) if task == R else float(1 - best / n)


def sig(v):
    """Values at six significant digits, so that a copy stored at another precision still matches."""
    with np.errstate(divide="ignore", invalid="ignore"):
        s = 10.0 ** (5 - np.floor(np.log10(np.abs(v))))
        return np.where(v == 0, 0.0, np.round(v * s) / s)


def columns(z):
    """Numeric columns, and the target of a regression, with at least 50 distinct values."""
    A, y, cat = z["X"], z["y"], z["cat"].astype(bool)
    out = [sig(A[:, j]) for j in np.flatnonzero(~cat)] + [sig(y)]
    return [v for v in out if np.unique(v[~np.isnan(v)]).size >= 50]


def shared_rows(P, Q, pairs, rng):
    """Largest share of the distinct value pairs of two matched columns of P found in Q, beyond what shuffled columns of Q give."""
    best = 0.0
    for a in range(len(pairs)):
        for b in range(a):
            (i, j), (k, l) = pairs[a], pairs[b]
            if i == k or j == l: continue
            p = P[i] + 1j * P[k]; p = np.unique(p[~np.isnan(p)])
            if not len(p): continue
            real, luck = (np.isin(p, Q[j] + 1j * q).mean() for q in (Q[l], rng.permutation(Q[l])))
            best = max(best, float(real - luck))
    return best


def overlap(new, old):
    """Pairs of tables that share columns (at least half of the distinct values) and, on two of them, rows. `new`, `old`: name -> arrays."""
    from scipy.sparse import csr_matrix

    rng, C, own = np.random.default_rng(0), {}, []
    for side, tabs in (("new", new), ("old", old)):
        for t, z in tabs.items():
            C[side, t] = columns(z); own += [(side, t, j) for j in range(len(C[side, t]))]
    vals = [np.unique(v[~np.isnan(v)]) for s, t, j in own for v in [C[s, t][j]]]
    if not vals: return []
    _, ids = np.unique(np.concatenate(vals), return_inverse=True)
    size = np.array([len(v) for v in vals]); row = np.repeat(np.arange(len(vals)), size)
    S = csr_matrix((np.ones(len(ids), np.float32), (row, ids)))
    isnew = np.array([s == "new" for s, _, _ in own])
    hit = (S[isnew] @ S.T).tocoo()
    ni = np.flatnonzero(isnew)[hit.row]; share = hit.data / np.minimum(size[ni], size[hit.col])
    pairs = {}
    for a, b, _ in sorted(((a, b, c) for a, b, c, s in zip(ni, hit.col, hit.data, share) if s >= 0.5), key=lambda t: -t[2]):  # most common values first
        (sa, ta, ja), (sb, tb, jb) = own[a], own[b]
        if (sa, ta) == (sb, tb) or (sb == "new" and tb >= ta): continue  # itself, or the mirrored pair
        pairs.setdefault((ta, sb, tb), []).append((ja, jb))
    out = []
    for (ta, sb, tb), p in pairs.items():
        r = shared_rows(C["new", ta], C[sb, tb], p[:8], rng) if len(p) > 1 else 0.0
        out.append(dict(new=ta, other=tb, side=sb, columns=len(p), rows=round(r, 4), same=bool(r >= 0.1)))
    return sorted(out, key=lambda r: -r["rows"])


def final(recs, over):
    """Apply the rules, fill gaps from the reserves of the same cell, and return the list in the format of splits.json."""
    bad = {}
    for r in recs:
        bad[r["name"]] = ("error" if "error" in r else "one split is almost perfect" if r["one_split"] <= STUMP else
                          "too few rows" if 0.6 * r["n"] < MIN_TRAIN else "a class is too small" if r["task"] != R and r["min_class"] < MIN_CLASS else None)
    for o in over:
        if o["same"] and o["side"] == "old":
            bad[o["new"]] = bad[o["new"]] or f"shares rows with {o['other']}"
    twins = {frozenset((o["new"], o["other"])) for o in over if o["same"] and o["side"] == "new"}
    out, kept = [], set()
    want = {c: sum(r["cell"] == c and r["role"] == "dev" for r in recs) for c in {r["cell"] for r in recs}}
    for r in sorted(recs, key=lambda r: r["role"] != "dev"):  # the draw order is kept inside a role
        why = bad[r["name"]] or next((f"shares rows with {k}" for k in kept if frozenset((k, r["name"])) in twins), None)
        role = "skipped" if why else "dev" if want[r["cell"]] > 0 else "reserve"
        if role == "dev": want[r["cell"]] -= 1; kept.add(r["name"])
        if "error" in r: r = dict(r, n=0, d=0, classes=0, sha=None)
        n = min(int(r["n"] * 0.6), 10000)
        out.append(dict(r, role=role, why=why, cost=n * r["d"] * (max(r["classes"], 2) if r["task"] == M else 1)))
    return out, {c: w for c, w in want.items() if w}


def main(work="/kaggle/working", old_dir="/kaggle/input"):
    data = Path(work) / "data"; data.mkdir(parents=True, exist_ok=True); t0 = time.time()

    def one(spec):
        did, name, task, role, cell = spec
        head = dict(name=name, id=did, task=task, role=role, cell=cell)
        try:
            A, yy, cat, k, n0 = prepare(*fetch(did), task)
            np.savez_compressed(data / f"{name}.npz", X=A, y=yy, cat=cat)
            e = np.sort((yy - yy.mean()) ** 2)[::-1]
            return dict(head, n_orig=n0, n=len(yy), d=A.shape[1], n_cat=int(cat.sum()), nan=float(np.isnan(A).mean()), classes=k,
                        sha=hashlib.sha256(A.tobytes() + yy.tobytes()).hexdigest()[:16], one_split=round(one_split(A, yy, cat, task), 5),
                        min_class=int(np.bincount(yy.astype(int)).min()) if k else None,
                        top1=round(float(e[:max(len(e) // 100, 1)].sum() / e.sum()), 4) if not k else None)  # heavy tails: variance held by 1% of rows
        except Exception:
            return dict(head, error=traceback.format_exc()[-300:])

    recs = []
    with ThreadPoolExecutor(4) as ex:
        for r in ex.map(one, SPECS):
            recs.append(r); print(round(time.time() - t0), json.dumps(r), flush=True)
            (Path(work) / "manifest.json").write_text(json.dumps(recs, indent=1))
    load = lambda p: dict(np.load(p))  # noqa: E731
    new = {r["name"]: load(data / f"{r['name']}.npz") for r in recs if "error" not in r}
    old = {p.stem: load(p) for p in Path(old_dir).rglob("*.npz")}
    assert len(old) == 91, f"the 91 first tables must be an input of this kernel, found {len(old)}"
    assert not set(new) & set(old), "a name is used twice"
    over = overlap(new, old)
    (Path(work) / "overlap.json").write_text(json.dumps(over, indent=1))
    rows, gaps = final(recs, over)
    (Path(work) / "dev2.json").write_text(json.dumps(rows, indent=1))
    print("same rows:", [o for o in over if o["same"]])
    print("replaced or left out:", {r["name"]: r["why"] for r in rows if r["why"]}, "cells still short:", gaps)
    print("dev tables", sum(r["role"] == "dev" for r in rows), "errors", sum("error" in r for r in recs), "seconds", round(time.time() - t0))


if __name__ == "__main__":
    main()
