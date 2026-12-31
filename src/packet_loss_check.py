"""Short constant runs that the packet-loss detector does not flag (post hoc check).

The detector (emgfeat.dropout_mask) flags runs of >= 20 identical raw samples. The lengths of constant runs cluster at
15, 29, 43, 57, ... (1 + 14k) samples, as if the last value were held while packets of 14 samples were lost. Single lost
packets (15 samples) are therefore not flagged.
1) Distribution of run lengths -> results/extra/constant_runs.csv
2) Main comparison (W = 25 ms, variable delay, unchanged weights) on samples without a constant run of >= 5 samples in any
   channel: 'window' = 25-ms feature window, 'last200' = last 200 ms; 'affected' = samples with such a run in the feature
   window. At least 10 s of data are required -> results/delay_schedule/packet_loss.csv
Usage: python src/packet_loss_check.py [folder with err_SXX.npz]   (default: results/delay_schedule/err)
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).parent))
from data import CACHE_DIR, JOINTS, MUSCLES, SJ_MUSCLES, SUBJECTS  # noqa: E402
from delay_schedule import DMAX, GRID, MI, N_SEQ, OUT, holm, low_priority, mse_grid, sequence  # noqa: E402
from emgfeat import DECIM, _rsum  # noqa: E402

MIN_RUN, MIN_N, ARM = 5, 1000, "w25"
WIN = {"window": 50, "last200": 400}      # samples at 2 kHz
LMAX = 100


def subject_runs(s):
    """Run-length counts and, per trial, masks of samples with a constant run in the window (100 Hz)."""
    low_priority()
    z = np.load(CACHE_DIR / f"{s}.npz")
    H, near, tc = np.zeros(LMAX + 1, int), {}, np.zeros(LMAX + 1, int)
    for cond in ("SJ", "MJ"):
        for i in range(10):
            X = z[f"{cond}_{i}_emg_raw"]
            M = np.zeros((len(X), 1))
            for m in (SJ_MUSCLES if cond == "SJ" else MUSCLES):
                x = X[:, MUSCLES.index(m)]
                st = np.flatnonzero(np.r_[True, x[1:] != x[:-1]])
                L = np.diff(np.r_[st, len(x)])
                np.add.at(H, np.minimum(L, LMAX), 1)
                tc[np.unique(np.minimum(L, LMAX))] += 1
                M[np.repeat(L >= MIN_RUN, L), 0] = 1
            near[f"{cond}|{i}"] = {k: _rsum(M.copy(), w)[::DECIM, 0] > 0 for k, w in WIN.items()}
            for k, w in WIN.items():
                near[f"{cond}|{i}"][k][:w // DECIM] = True          # samples without a complete window are excluded
    return s, H, near, tc


def evaluate(s, si, Z, near, sched):
    rows = []
    for cond in ("SJ", "MJ"):
        for j, joint in enumerate(JOINTS[cond]):
            a_s = sched.loc[(cond, joint, s)].sort_index().values
            acc = {}
            for i in range(10):
                f = int(Z[f"fold|{cond}|{i}"])
                M = Z[f"mom|{cond}|{ARM}|{f}"][:, :, j]
                own = GRID[mse_grid(M[:, :, None])[:, :, 0][:, MI].mean(1).argmin()]
                Ek = Z[f"ek|{cond}|{i}"][:, :, j].astype(float)
                Ee = Z[f"ee|{cond}|{ARM}|{i}"][:, j].astype(float)
                T = len(Ee)
                b = {k: v[DMAX:DMAX + T] for k, v in near[f"{cond}|{i}"].items()}
                seqs = [np.array(MI)[sequence(T, np.random.default_rng([q, si, i, cond == "MJ"]))] for q in range(N_SEQ)]
                for r, w in (("kin", np.zeros(11)), ("emg", np.ones(11)), ("fixed_own", np.full(11, own)), ("sched", a_s)):
                    e2 = ((1 - w) * Ek + w * Ee[:, None]) ** 2
                    for sub, k in (("all", np.ones(T, bool)), ("window", ~b["window"]), ("last200", ~b["last200"]), ("affected", b["window"])):
                        t = np.flatnonzero(k)
                        v = acc.setdefault((sub, r), [np.zeros(N_SEQ), 0])
                        v[0] += [e2[t, sq[t]].sum() for sq in seqs]
                        v[1] += len(t)
            rows += [dict(subject=s, condition=cond, joint=joint, subset=sub, rule=r, n=n,
                          rmse=float(np.degrees(np.sqrt(sse / n)).mean()) if n >= MIN_N else np.nan)
                     for (sub, r), (sse, n) in acc.items()]
    return rows


def main(tmp):
    low_priority()
    with ProcessPoolExecutor(max_workers=8, initializer=low_priority) as ex:
        R = list(ex.map(subject_runs, SUBJECTS))
    H = sum(r[1] for r in R)
    tc = sum(r[3] for r in R)
    pd.DataFrame([dict(length=L, runs=int(n), trial_channels=int(tc[L])) for L, n in enumerate(H) if n]).to_csv(
        OUT.parent / "extra" / "constant_runs.csv", index=False)      # last row: >= LMAX
    print("runs of 15 samples:", H[15], "| >= 20:", H[20:].sum(), "| trial-channels with runs of 15:", tc[15])
    long = H[20:LMAX]
    print("share of runs of 20-99 samples with length 1 + 14k (+0/+1): %.4f" % (sum(H[L] for L in range(20, LMAX) if (L - 1) % 14 in (0, 1)) / long.sum()))
    A = pd.read_csv(OUT / "schedule.csv")
    A = A[A.arm == ARM].set_index(["condition", "joint", "held_out", "delay_ms"]).a.sort_index()
    rows = []
    for si, s in enumerate(SUBJECTS):
        rows += evaluate(s, si, dict(np.load(Path(tmp) / f"err_{s}.npz")), R[si][2], A)
    P = pd.DataFrame(rows)
    X = P.pivot_table(index=["subset", "condition", "joint", "subject"], columns="rule", values="rmse").dropna()
    N = P[P.rule == "sched"].set_index(["subset", "condition", "joint", "subject"]).n
    out = []
    for (sub, c, jn), x in X.groupby(level=[0, 1, 2]):
        share = (N.loc[(sub, c, jn)] / N.loc[("all", c, jn)]).median()
        for b in ("kin", "fixed_own", "emg"):
            d = x["sched"] - x[b]
            out.append(dict(subset=sub, condition=c, joint=jn, versus=b, n=len(d), share=share, rmse_sched=x["sched"].median(),
                            rmse_other=x[b].median(), pct=np.median(d / x[b]) * 100, better=int((d < 0).sum()), p=wilcoxon(d).pvalue))
    T = pd.DataFrame(out)
    T["p_holm"] = np.nan
    k = (T.subset != "all") & (T.versus != "emg")
    T.loc[k, "p_holm"] = holm(T.loc[k, "p"])                           # 18 comparisons
    T.to_csv(OUT / "packet_loss.csv", index=False)
    print(T.round(4).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else OUT / "err")
