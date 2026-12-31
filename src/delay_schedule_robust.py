"""Robustness of delay-aware fusion (post hoc; Sections 2.3 and 2.7).

1) Two-parameter rule learned from the same 16 participants: a(d) = clip(b (d - d0), 0, 1).
2) Consistent data stream: the time of the newest available kinematic sample cannot move backwards; age = t - max(t - d).
Delay grid 0-160 ms in 10-ms steps.
Usage: python src/delay_schedule_robust.py <folder for the error traces>
Output: results/delay_schedule/robust_{per_subject,tests,linear_params}.csv
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import delay_schedule as ds
import numpy as np
import pandas as pd
from data import JOINTS, SUBJECTS
from scipy.stats import wilcoxon

DL = list(range(0, 161, 10))
MI = list(range(0, 17, 2))
ARMS = ("w25", "w200")


def stage1(a):
    ds.DELAYS = DL            # in this process only
    ds.ARMS = {k: "preds" for k in ARMS}
    return ds.stage1(a)


def lin_rule(M):
    """M: (3, D) normalised moments averaged over participants -> best (b, d0) and the weights."""
    d = np.array(DL, float)
    best = (np.inf,)
    for d0 in np.arange(-20, 101, 2.0):
        for b in np.arange(0.001, 0.0201, 0.0002):
            a = np.clip(b * (d - d0), 0, 1)
            m = ((1 - a) ** 2 * M[0] + a ** 2 * M[1] + 2 * a * (1 - a) * M[2])[MI].mean()
            if m < best[0]:
                best = (m, b, d0, a)
    return best[1:]


def evaluate(Z, arm):
    rows, par, iso = [], [], 0
    for cond in ("SJ", "MJ"):
        for j, joint in enumerate(JOINTS[cond]):
            M = {s: np.mean([Z[s][f"mom|{cond}|{arm}|{f}"][:, :, j] / Z[s][f"var|{cond}|{f}"][j] for f in range(5)], 0)
                 for s in SUBJECTS}
            for si, s in enumerate(SUBJECTS):
                P = np.mean([M[o] for o in SUBJECTS if o != s], 0)
                g = ds.mse_grid(P[:, :, None])[:, :, 0]
                raw = ds.GRID[g.argmin(0)]
                a_s = ds.isotonic(raw)
                iso += int(not np.allclose(raw, a_s))
                b, d0, a_l = lin_rule(P)
                par.append(dict(arm=arm, condition=cond, joint=joint, held_out=s, b_per_100ms=b * 100, d0_ms=d0))
                own = [ds.GRID[ds.mse_grid(Z[s][f"mom|{cond}|{arm}|{f}"][:, :, j][:, :, None])[:, MI, 0].mean(1).argmin()]
                       for f in range(5)]
                W = {"kin": [np.zeros(17)] * 5, "fixed_pop": [np.full(17, ds.GRID[g[:, MI].mean(1).argmin()])] * 5,
                     "fixed_own": [np.full(17, o) for o in own], "sched": [a_s] * 5, "linear": [a_l] * 5}
                sse = {(sc, r): np.zeros(ds.N_SEQ) for sc in ("jump", "stream") for r in W}
                n, age = 0, []
                for i in range(10):
                    f = int(Z[s][f"fold|{cond}|{i}"])
                    Ek = Z[s][f"ek|{cond}|{i}"][:, :, j].astype(float)
                    Ee = Z[s][f"ee|{cond}|{arm}|{i}"][:, j].astype(float)
                    T = len(Ee); n += T; t = np.arange(T)
                    S = []
                    for q in range(ds.N_SEQ):
                        sq = np.array(MI)[ds.sequence(T, np.random.default_rng([q, si, i, cond == "MJ"]))]
                        st = t - np.maximum.accumulate(t - sq)     # age in 10-ms steps
                        S.append((sq, st)); age.append(st.mean() * 10)
                    for r in W:
                        e2 = ((1 - W[r][f]) * Ek + W[r][f] * Ee[:, None]) ** 2
                        for q, (sq, st) in enumerate(S):
                            sse["jump", r][q] += e2[t, sq].sum()
                            sse["stream", r][q] += e2[t, st].sum()
                rows += [dict(arm=arm, scenario=sc, condition=cond, joint=joint, subject=s, rule=r, mean_age=np.mean(age),
                              rmse=float(np.degrees(np.sqrt(v / n)).mean())) for (sc, r), v in sse.items()]
    return rows, par, iso


if __name__ == "__main__":
    ds.low_priority()
    tmp = sys.argv[1]; Path(tmp).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=8, initializer=ds.low_priority) as ex:
        list(ex.map(stage1, [(s, tmp) for s in SUBJECTS]))
    Z = {s: dict(np.load(Path(tmp) / f"err_{s}.npz")) for s in SUBJECTS}
    with ProcessPoolExecutor(max_workers=2, initializer=ds.low_priority) as ex:
        res = list(ex.map(evaluate, [Z] * 2, ARMS))
    R = pd.DataFrame([x for r in res for x in r[0]]); A = pd.DataFrame([x for r in res for x in r[1]])
    print("curves changed by the isotonic step (out of 51 each):", [r[2] for r in res])
    rng = np.random.default_rng(0); T = []
    for (arm, sc), x in R.groupby(["arm", "scenario"]):
        P = x.pivot_table(index=["condition", "joint", "subject"], columns="rule", values="rmse")
        fam = []
        for (c, jn), y in P.groupby(level=[0, 1]):
            for m, b in (("sched", "kin"), ("sched", "fixed_own"), ("sched", "fixed_pop"), ("linear", "kin"),
                         ("linear", "fixed_own"), ("linear", "fixed_pop"), ("sched", "linear")):
                dd = (y[m] - y[b]).values; pc = (y[m] / y[b] - 1).values * 100
                bs = np.median(rng.choice(pc, (10000, 17)), 1)
                fam.append(dict(arm=arm, scenario=sc, condition=c, joint=jn, method=m, versus=b, rmse_method=y[m].median(),
                                rmse_other=y[b].median(), pct=np.median(pc), ci_lo=np.percentile(bs, 2.5),
                                ci_hi=np.percentile(bs, 97.5), better=int((dd < 0).sum()), p=wilcoxon(dd).pvalue))
        fam = pd.DataFrame(fam); fam["p_holm"] = ds.holm(fam.p); T.append(fam)
    T = pd.concat(T, ignore_index=True)
    for name, df in (("robust_per_subject", R), ("robust_tests", T), ("robust_linear_params", A)):
        df.to_csv(ds.OUT / f"{name}.csv", index=False)
    pd.set_option("display.width", 220)
    print(T.drop(columns="p").round(4).to_string(index=False))
    print(A.groupby(["arm", "condition", "joint"])[["b_per_100ms", "d0_ms"]].agg(["min", "median", "max"]).round(3).to_string())
    print(R.groupby(["condition", "joint"]).mean_age.mean().round(1).to_string())
