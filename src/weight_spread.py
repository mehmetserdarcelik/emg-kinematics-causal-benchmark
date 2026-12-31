"""Weights that are optimal for the individual participants, from their own validation trials (W = 25 ms; post hoc, descriptive).

Leave-one-out curves share 15 participants, so their similarity does not show similarity between participants.
Usage: python src/weight_spread.py [folder with err_SXX.npz]   (default: results/delay_schedule/err)
Output: results/delay_schedule/weight_spread.csv
"""
import sys
from pathlib import Path

import delay_schedule as ds
import numpy as np
import pandas as pd
from data import JOINTS, SUBJECTS

tmp = Path(sys.argv[1]) if len(sys.argv) > 1 else ds.OUT / "err"
rows = []
for cond in ("SJ", "MJ"):
    for j, joint in enumerate(JOINTS[cond]):
        for s in SUBJECTS:
            Z = np.load(tmp / f"err_{s}.npz")
            M = np.mean([Z[f"mom|{cond}|w25|{f}"][:, :, j] / Z[f"var|{cond}|{f}"][j] for f in range(5)], 0)
            a = ds.GRID[ds.mse_grid(M[:, :, None])[:, :, 0].argmin(0)]
            rho = M[2] / np.sqrt(M[0] * M[1])          # correlation between the errors of the two predictors (uncentred)
            rows += [dict(condition=cond, joint=joint, subject=s, delay_ms=d, a_own=x, err_corr=r)
                     for d, x, r in zip(ds.DELAYS, a, rho)]
R = pd.DataFrame(rows)
R.to_csv(ds.OUT / "weight_spread.csv", index=False)
g = R.groupby(["condition", "joint", "delay_ms"])
q = g.a_own.quantile([0, .25, .5, .75, 1]).unstack().round(2)
q["err_corr_med"] = g.err_corr.median().round(2)
print(q.to_string())
