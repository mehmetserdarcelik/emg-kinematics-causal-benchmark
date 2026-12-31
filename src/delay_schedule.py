"""Delay-aware fusion: the EMG weight a(d) is learned from the other participants (CPU; Sections 2.3-2.5 and 2.7).

The kinematic ridge model is that of latefusion.py; the predictions of the EMG network are read from
results/latefusion/preds*_SXX.npz.
Rules: kin, emg, sched (delay-aware fusion), fixed_own, fixed_pop, own_per_delay, invvar (individual inverse-error
weighting) and sched_off<ms> (weight chosen for a wrong delay).
Usage: python src/delay_schedule.py [folder for the error traces]   (default: results/delay_schedule/err)
Output: results/delay_schedule/{per_subject,schedule,per_delay,tests}.csv
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")
import ctypes
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).parent))
from data import JOINTS, ROOT, SUBJECTS  # noqa: E402

OUT = ROOT / "results" / "delay_schedule"
LF = ROOT / "results" / "latefusion"
K = 10
DELAYS = [0, 20, 40, 50, 60, 80, 100, 120, 140, 150, 160]
MIX = [0, 20, 40, 60, 80, 100, 120, 140, 160]            # delays of the variable-delay test
MI = [DELAYS.index(d) for d in MIX]
DMAX = max(DELAYS) // 10
ARMS = {"w25": "preds", "w200": "preds", "seed1_w25": "preds2", "shift5_w25": "preds2"}
GRID = np.round(np.arange(0, 1.0001, 0.01), 2)
N_SEQ = 20


def low_priority():
    if os.name == "nt":
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        k.SetPriorityClass(k.GetCurrentProcess(), 0x4000)   # BELOW_NORMAL


def stage1(args):
    """One participant: validation error moments and test error traces (common time axis, t >= DMAX)."""
    subject, tmp = args
    f_out = Path(tmp) / f"err_{subject}.npz"
    if f_out.exists():
        return subject
    from k_checks import A_KIN, LAGS, Ridge, _stack
    from run_v2 import FOLDS, add_history, features
    P = {}
    for tag in ("preds", "preds2"):
        P.update(dict(np.load(LF / f"{tag}_{subject}.npz")))
    F = features(subject)
    S = {}
    for cond in ("SJ", "MJ"):
        nJ = len(JOINTS[cond])
        q = {i: F[f"{cond}_{i}_q"] for i in range(10)}
        qd = {i: F[f"{cond}_{i}_qd"] for i in range(10)}
        H = {i: add_history(np.hstack([q[i], qd[i]]), LAGS) for i in range(10)}
        ek = {}                                            # (fold, trial) -> (T, D, J)
        for d_ms in DELAYS:
            d = d_ms // 10
            idx = {i: np.arange(d, len(qd[i]) - K) for i in range(10)}
            X = {i: H[i][idx[i] - d] for i in range(10)}
            ref = {i: qd[i][idx[i] - d] for i in range(10)}
            y = {i: qd[i][idx[i] + K] for i in range(10)}
            inc = {i: y[i] - ref[i] for i in range(10)}
            for f, (test, val) in enumerate(FOLDS):
                tr = [i for i in range(10) if i not in test and i != val]
                m = Ridge().fit(_stack(X, tr), _stack(inc, tr), X[val], inc[val], A_KIN)
                for i in (val, *test):
                    e = (ref[i] + m.predict(X[i]) - y[i])[DMAX - d:]
                    ek.setdefault((f, i), []).append(e)
        for f, (test, val) in enumerate(FOLDS):
            for i in (val, *test):
                yy = qd[i][np.arange(DMAX, len(qd[i]) - K) + K]
                Ek = np.stack(ek[(f, i)], 1)
                assert len(Ek) == len(yy)
                for arm in ARMS:
                    Ee = P[f"{cond}|{arm}|f{f}|t{i}"][DMAX:, nJ:2 * nJ] - yy
                    assert Ee.shape == yy.shape
                    if i == val:
                        S[f"mom|{cond}|{arm}|{f}"] = np.stack([
                            np.mean(Ek ** 2, 0), np.repeat(np.mean(Ee ** 2, 0)[None], len(DELAYS), 0),
                            np.mean(Ek * Ee[:, None], 0)])      # (3, D, J): Skk, See, Ske
                        S[f"var|{cond}|{f}"] = yy.var(0)
                    else:
                        S[f"ee|{cond}|{arm}|{i}"] = Ee.astype(np.float32)
                if i != val:
                    S[f"ek|{cond}|{i}"] = Ek.astype(np.float32)
                    S[f"fold|{cond}|{i}"] = f
    np.savez(f_out, **S)
    return subject


def mse_grid(M):
    """M: (3, D, J) -> (G, D, J)."""
    a = GRID[:, None, None]
    return (1 - a) ** 2 * M[0] + a ** 2 * M[1] + 2 * a * (1 - a) * M[2]


def isotonic(v):
    """Non-decreasing fit (pool-adjacent-violators, equal weights)."""
    blk = []
    for x in v:
        blk.append([x, 1])
        while len(blk) > 1 and blk[-2][0] > blk[-1][0]:
            b = blk.pop()
            blk[-1] = [(blk[-1][0] * blk[-1][1] + b[0] * b[1]) / (blk[-1][1] + b[1]), blk[-1][1] + b[1]]
    return np.concatenate([[b[0]] * b[1] for b in blk])


def sequence(n, rng):
    """Piecewise-constant delay sequence at 100 Hz (index into MIX); segments of 0.5-2 s."""
    out = np.empty(n, int)
    t = 0
    while t < n:
        L = rng.integers(50, 201)
        out[t:t + L] = rng.integers(len(MIX))
        t += L
    return out


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj, run = np.empty_like(p), 0
    for r, i in enumerate(o):
        run = max(run, (len(p) - r) * p[i])
        adj[i] = min(1, run)
    return adj


def evaluate(Z, arm, ctrl=None):
    """All fusion rules for one EMG configuration."""
    rows, rows_d, sched = [], [], []
    for cond in ("SJ", "MJ"):
        for j, joint in enumerate(JOINTS[cond]):
            # per participant: normalised validation MSE averaged over folds, on the weight grid (G, D)
            G = {s: np.mean([mse_grid(Z[s][f"mom|{cond}|{arm}|{f}"])[:, :, j] / Z[s][f"var|{cond}|{f}"][j]
                             for f in range(5)], 0) for s in SUBJECTS}
            for si, s in enumerate(SUBJECTS):
                pop = np.mean([G[o] for o in SUBJECTS if o != s], 0)
                a_s = isotonic(GRID[pop.argmin(0)])                     # (D,)
                a_f = GRID[pop[:, MI].mean(1).argmin()]
                sched += [dict(arm=arm, condition=cond, joint=joint, held_out=s, delay_ms=d, a=a)
                          for d, a in zip(DELAYS, a_s)]
                W = {}                                                   # rule -> fold -> (D,)
                for f in range(5):
                    M = Z[s][f"mom|{cond}|{arm}|{f}"][:, :, j]
                    g = mse_grid(M[:, :, None])[:, :, 0]
                    W.setdefault("fixed_own", []).append(np.full(len(DELAYS), GRID[g[:, MI].mean(1).argmin()]))
                    W.setdefault("own_per_delay", []).append(GRID[g.argmin(0)])
                    W.setdefault("invvar", []).append(M[0] / (M[0] + M[1]))
                for r, v in (("kin", np.zeros(11)), ("emg", np.ones(11)), ("sched", a_s), ("fixed_pop", np.full(11, a_f))):
                    W[r] = [v] * 5
                for off in (-40, -20, 20, 40):                           # wrong delay used for the weight only
                    W[f"sched_off{off:+d}"] = [np.interp(np.clip(np.add(DELAYS, off), 0, 160), DELAYS, a_s)] * 5
                sse, sse_d, n = {r: 0.0 for r in W}, {r: np.zeros(11) for r in W}, 0
                for i in range(10):
                    f = int(Z[s][f"fold|{cond}|{i}"])
                    Ek = Z[s][f"ek|{cond}|{i}"][:, :, j].astype(float)
                    Ee = Z[s][f"ee|{cond}|{arm}|{i}"][:, j].astype(float)
                    T = len(Ee)
                    n += T
                    seqs = [np.array(MI)[sequence(T, np.random.default_rng([q, si, i, cond == "MJ"]))] for q in range(N_SEQ)]
                    for r in W:
                        e2 = ((1 - W[r][f]) * Ek + W[r][f] * Ee[:, None]) ** 2
                        sse_d[r] += e2.sum(0)
                        sse[r] += np.array([e2[np.arange(T), sq].sum() for sq in seqs])
                for r in W:
                    rows.append(dict(arm=arm, condition=cond, joint=joint, subject=s, rule=r,
                                     rmse=float(np.degrees(np.sqrt(sse[r] / n)).mean())))
                    rows_d += [dict(arm=arm, condition=cond, joint=joint, subject=s, rule=r, delay_ms=d,
                                    rmse=float(np.degrees(np.sqrt(v / n)))) for d, v in zip(DELAYS, sse_d[r])]
    return rows, rows_d, sched


def main(tmp):
    low_priority()
    OUT.mkdir(parents=True, exist_ok=True)
    Path(tmp).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=8, initializer=low_priority) as ex:
        for s in ex.map(stage1, [(s, tmp) for s in SUBJECTS]):
            print(s, end=" ", flush=True)
    print()
    Z = {s: dict(np.load(Path(tmp) / f"err_{s}.npz")) for s in SUBJECTS}
    R, D, A = [], [], []
    with ProcessPoolExecutor(max_workers=4, initializer=low_priority) as ex:
        for r, d, a in ex.map(evaluate, [Z] * len(ARMS), list(ARMS)):
            R += r; D += d; A += a
    R, D, A = pd.DataFrame(R), pd.DataFrame(D), pd.DataFrame(A)
    rng = np.random.default_rng(0)
    T = []
    for arm in ARMS:
        P = R[R.arm == arm].pivot_table(index=["condition", "joint", "subject"], columns="rule", values="rmse")
        for fam, comps in (("primary", ["fixed_own", "kin"]),
                           ("secondary", ["fixed_pop", "own_per_delay", "invvar", "emg", "sched_off-40", "sched_off-20",
                                          "sched_off+20", "sched_off+40"])):
            rows = []
            for (c, jn), x in P.groupby(level=[0, 1]):
                for b in comps:
                    dd = (x["sched"] - x[b]).values
                    bs = np.median(rng.choice(dd, (10000, len(dd))), 1)
                    rows.append(dict(arm=arm, family=fam, condition=c, joint=jn, versus=b, rmse_sched=x["sched"].median(),
                                     rmse_other=x[b].median(), median_diff=np.median(dd), ci_lo=np.percentile(bs, 2.5),
                                     ci_hi=np.percentile(bs, 97.5), pct=np.median(dd / x[b].values) * 100,
                                     better=int((dd < 0).sum()), n=len(dd), p=wilcoxon(dd).pvalue if (dd != 0).any() else 1.0))
            rows = pd.DataFrame(rows)
            rows["p_holm"] = holm(rows.p)
            T.append(rows)
    T = pd.concat(T, ignore_index=True)
    for name, df in (("per_subject", R), ("per_delay", D), ("schedule", A), ("tests", T)):
        df.to_csv(OUT / f"{name}.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    for arm in ARMS:
        print("\n==", arm)
        print(T[T.arm == arm].drop(columns=["arm", "p"]).round(4).to_string(index=False))
    m = D[(D.arm == "w25") & D.rule.isin(["kin", "sched", "fixed_own", "fixed_pop", "invvar", "own_per_delay", "emg"])]
    print(m.pivot_table(index=["condition", "joint", "delay_ms"], columns="rule", values="rmse", aggfunc="median").round(2).to_string())
    h = D[(D.arm == "w25")].pivot_table(index=["condition", "joint", "delay_ms", "subject"], columns="rule", values="rmse")
    print("\nNo-harm criterion: median RMSE difference in %, (sched - kin) / kin")
    print(((h["sched"] / h["kin"] - 1) * 100).groupby(level=[0, 1, 2]).agg(["median", "max"]).unstack(2).round(2).to_string())
    print(A[A.arm == "w25"].groupby(["condition", "joint", "delay_ms"]).a.agg(["min", "median", "max"]).unstack(2)["median"].round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else OUT / "err")
