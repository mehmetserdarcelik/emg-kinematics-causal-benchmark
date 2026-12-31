"""Additional analyses that were defined after the main result was known (post hoc; Sections 2.4, 2.6 and 2.7).

A) Share of the remaining kinematic error removed by EMG in the pre-specified linear test (W = 200 ms): dR2 / (1 - R2_kin).
B) invmse_pop: inverse-error weights from the validation errors of the other 16 participants.
C) Wrong delay (d + offset, limited to 0-160 ms) that determines both the kinematic model and the fusion weight.
Usage: python src/delay_schedule_extra.py <empty folder>
Output: results/delay_schedule/extra_{residual_share,per_subject,tests}.csv
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import delay_schedule as ds
import numpy as np
import pandas as pd
from data import JOINTS, ROOT, SUBJECTS
from scipy.stats import wilcoxon

DL = list(range(0, 161, 10))
MI = list(range(0, 17, 2))
OFFS = (-40, -20, 0, 20, 40)
ARM = "w25"


def setup():
    ds.DELAYS, ds.ARMS = DL, {ARM: "preds"}
    if os.environ.get("LF_TEST"):          # for code tests only
        ds.LF = Path(os.environ["LF_TEST"])


def stage(args):
    setup()
    subject, tmp = args
    ds.stage1(args)
    from k_checks import A_KIN, LAGS, Ridge, _stack
    from run_v2 import FOLDS, add_history, features
    F, K, S = features(subject), ds.K, {}
    for cond in ("SJ", "MJ"):
        q = {i: F[f"{cond}_{i}_q"] for i in range(10)}
        qd = {i: F[f"{cond}_{i}_qd"] for i in range(10)}
        H = {i: add_history(np.hstack([q[i], qd[i]]), LAGS) for i in range(10)}
        X, ref, y = {}, {}, {}
        for d in range(17):
            for i in range(10):
                ix = np.arange(d, len(qd[i]) - K)
                X[d, i], ref[d, i], y[d, i] = H[i][ix - d], qd[i][ix - d], qd[i][ix + K]
        for test, val in FOLDS:
            tr = [i for i in range(10) if i not in test and i != val]
            m = []
            for d in range(17):
                Xd = {i: X[d, i] for i in range(10)}
                inc = {i: y[d, i] - ref[d, i] for i in range(10)}
                m.append(Ridge().fit(_stack(Xd, tr), _stack(inc, tr), Xd[val], inc[val], A_KIN))
            for i in test:
                for off in OFFS:
                    e = [(ref[d, i] + m[min(max(d + off // 10, 0), 16)].predict(X[d, i]) - y[d, i])[16 - d:] for d in range(17)]
                    S[f"{cond}|{i}|{off}"] = np.stack(e, 1).astype(np.float32)
    np.savez(Path(tmp) / f"mis_{subject}.npz", **S)
    return subject


def evaluate(args):
    setup()
    cond, j, joint, tmp = args
    Z = {s: np.load(Path(tmp) / f"err_{s}.npz") for s in SUBJECTS}
    M = {s: np.mean([Z[s][f"mom|{cond}|{ARM}|{f}"][:, :, j] / Z[s][f"var|{cond}|{f}"][j] for f in range(5)], 0) for s in SUBJECTS}
    rows = []
    for si, s in enumerate(SUBJECTS):
        P = np.mean([M[o] for o in SUBJECTS if o != s], 0)
        a_s = ds.isotonic(ds.GRID[ds.mse_grid(P[:, :, None])[:, :, 0].argmin(0)])
        a_i = P[0] / (P[0] + P[1])
        own = [ds.GRID[ds.mse_grid(Z[s][f"mom|{cond}|{ARM}|{f}"][:, :, j][:, :, None])[:, MI, 0].mean(1).argmin()] for f in range(5)]
        mis = np.load(Path(tmp) / f"mis_{s}.npz")
        sse, n = {}, 0
        for i in range(10):
            f = int(Z[s][f"fold|{cond}|{i}"])
            Ee = Z[s][f"ee|{cond}|{ARM}|{i}"][:, j].astype(float)[:, None]
            Ek0 = Z[s][f"ek|{cond}|{i}"][:, :, j].astype(float)
            T = len(Ee); n += T; t = np.arange(T)
            sq = [np.array(MI)[ds.sequence(T, np.random.default_rng([k, si, i, cond == "MJ"]))] for k in range(ds.N_SEQ)]
            for off in OFFS:
                Ek = mis[f"{cond}|{i}|{off}"][:, :, j].astype(float)
                if off == 0:
                    assert np.allclose(Ek, Ek0, atol=1e-5), (s, cond, i)
                b = np.clip(np.arange(17) + off // 10, 0, 16)
                W = {"kin": np.zeros(17), "fixed_own": np.full(17, own[f]), "sched": a_s[b], "invmse_pop": a_i[b]}
                for r, a in W.items():
                    e2 = ((1 - a) * Ek + a * Ee) ** 2
                    sse[r, off] = sse.get((r, off), 0) + np.array([e2[t, x].sum() for x in sq])
        rows += [dict(condition=cond, joint=joint, subject=s, rule=r, offset_ms=off,
                      rmse=float(np.degrees(np.sqrt(v / n)).mean())) for (r, off), v in sse.items()]
    return rows


def boot(x, rng):
    b = np.median(rng.choice(x, (10000, len(x))), 1)
    return np.percentile(b, 2.5), np.percentile(b, 97.5)


def residual_share():
    D = pd.concat([pd.read_csv(ROOT / "results" / "k_checks" / f"{s}.csv") for s in SUBJECTS])
    k = ["subject", "condition", "joint", "delay_ms"]
    kin = D[D.kind == "kin"].set_index(k).r2
    fus = D[(D.kind == "fused") & (D.W == 200)].set_index(k).r2
    x = pd.DataFrame({"kin": kin, "fused": fus}).dropna()
    x["dr2"], x["share"] = x.fused - x.kin, (x.fused - x.kin) / (1 - x.kin) * 100
    rng, rows = np.random.default_rng(0), []
    for (c, jn, d), g in x.groupby(level=["condition", "joint", "delay_ms"]):
        lo, hi = boot(g.share.values, rng)
        rows.append(dict(condition=c, joint=jn, delay_ms=d, n=len(g), r2_kin=g.kin.median(), dr2=g.dr2.median(),
                         share_pct=g.share.median(), ci_lo=lo, ci_hi=hi, positive=int((g.share > 0).sum())))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ds.low_priority()
    out = Path(os.environ.get("OUT_TEST", ds.OUT)); out.mkdir(parents=True, exist_ok=True)
    rs = residual_share(); rs.to_csv(out / "extra_residual_share.csv", index=False)
    print(rs[rs.delay_ms.isin([0, 50, 100, 150])].round(4).to_string(index=False))
    tmp = Path(sys.argv[1]); tmp.mkdir(parents=True, exist_ok=True)
    assert not any(tmp.iterdir()), "the folder must be empty"
    with ProcessPoolExecutor(max_workers=6, initializer=ds.low_priority) as ex:
        list(ex.map(stage, [(s, str(tmp)) for s in SUBJECTS]))
        jobs = [(c, j, jn, str(tmp)) for c in ("SJ", "MJ") for j, jn in enumerate(JOINTS[c])]
        R = pd.DataFrame([r for x in ex.map(evaluate, jobs) for r in x])
    R.to_csv(out / "extra_per_subject.csv", index=False)
    rng, T = np.random.default_rng(0), []
    P = R.pivot_table(index=["condition", "joint", "subject"], columns=["rule", "offset_ms"], values="rmse")
    for fam, comps in (("rival", [(("sched", 0), ("invmse_pop", 0))]),
                       ("misreport", [(("sched", o), (r, o)) for o in (-40, -20, 20, 40) for r in ("kin", "fixed_own")]),
                       ("cost", [(("sched", o), ("sched", 0)) for o in (-40, -20, 20, 40)])):
        rows = []
        for (c, jn), x in P.groupby(level=[0, 1]):
            for a, b in comps:
                pc = (x[a] / x[b] - 1).values * 100
                lo, hi = boot(pc, rng)
                rows.append(dict(family=fam, condition=c, joint=jn, a=f"{a[0]}{a[1]:+d}", b=f"{b[0]}{b[1]:+d}", rmse_a=x[a].median(),
                                 rmse_b=x[b].median(), pct=np.median(pc), ci_lo=lo, ci_hi=hi, better=int((pc < 0).sum()),
                                 p=wilcoxon((x[a] - x[b]).values).pvalue))
        rows = pd.DataFrame(rows); rows["p_holm"] = ds.holm(rows.p); T.append(rows)
    T = pd.concat(T, ignore_index=True); T.to_csv(out / "extra_tests.csv", index=False)
    pd.set_option("display.width", 200)
    print(T.drop(columns="p").round(4).to_string(index=False))
