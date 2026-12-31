"""Tables 1 and 2 -> paper_fusion/tables.md, from results/delay_schedule/*.csv.
Usage: python src/fusion_tables.py
"""
import math
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "results" / "delay_schedule"
T3 = [("MJ", "elbow_flexion", "MJ elbow"), ("MJ", "shoulder_elv", "MJ shoulder"), ("SJ", "elbow_flexion", "SJ elbow")]
T = pd.read_csv(D / "tests.csv").set_index(["arm", "condition", "joint", "versus"])
R = pd.read_csv(D / "robust_tests.csv").set_index(["arm", "scenario", "condition", "joint", "method", "versus"])
X = pd.read_csv(D / "extra_tests.csv").set_index(["condition", "joint", "a", "b"])


def num(x, n=2):
    s = f"{x:.{n}f}"
    return "0." + "0" * n if float(s) == 0 else s.replace("-", "−")


def pv(p):
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


out = ["# Tables", "",
       "**Table 1** Prediction error 100 ms ahead under variable delay (0–160 ms). Differences are delay-aware fusion minus the alternative; "
       "negative values favour delay-aware fusion", "",
       "| Target (RMSE of delay-aware fusion, °/s) | Alternative | RMSE of the alternative (°/s) | Median paired difference [95% CI] (°/s) | Median change (%) | Improved participants | Holm p |",
       "|---|---|---|---|---|---|---|"]
for c, j, lab in T3:
    for i, (k, n) in enumerate((("kin", "Kinematics alone†"), ("fixed_own", "Individual fixed weight†"), ("fixed_pop", "Group fixed weight"),
                                ("own_per_delay", "Individual weight per delay"), ("invvar", "Individual inverse-error weight"))):
        r = T.loc[("w25", c, j, k)]
        out.append(f"| {f'{lab} ({r.rmse_sched:.2f})' if i == 0 else ''} | {n} | {r.rmse_other:.2f} | {num(r.median_diff, 3)} [{num(r.ci_lo, 3)}, {num(r.ci_hi, 3)}] | "
                   f"{num(r.pct, 1)} | {int(r.better)}/17 | {pv(r.p_holm)} |")
out += ["", "RMSE values are medians across 17 participants (25-ms EMG window). The change is the median of the within-participant percentage differences. CI: bootstrap confidence interval. "
        "p: exact two-sided Wilcoxon signed-rank test with Holm correction. †Primary comparisons (six tests).", "",
        "**Table 2** Robustness of delay-aware fusion under variable delay. Cells show the median within-participant change in RMSE (%) and, in parentheses, the number of improved participants out of 17", "",
        "| Condition | MJ elbow vs. kinematics | MJ elbow vs. fixed weight | MJ shoulder vs. kinematics | MJ shoulder vs. fixed weight | SJ elbow vs. kinematics | SJ elbow vs. fixed weight |",
        "|---|---|---|---|---|---|---|"]
ps = []


def row(name, get, keep=True):
    cells = []
    for c, j, _ in T3:
        for k in ("kin", "fixed_own"):
            r = get(c, j, k)
            cells.append(f"{num(r.pct, 1)} ({int(r.better)})")
            if keep:
                ps.append((r.p_holm, name, c, j, k))
    out.append(f"| {name} | " + " | ".join(cells) + " |")


row("Main analysis (25-ms window)", lambda c, j, k: T.loc[("w25", c, j, k)])
row("Second network initialisation", lambda c, j, k: T.loc[("seed1_w25", c, j, k)])
row("200-ms EMG window", lambda c, j, k: T.loc[("w200", c, j, k)])
row("Consistent data stream‡", lambda c, j, k: R.loc[("w25", "stream", c, j, "sched", k)])
for o in (-40, -20, 20, 40):
    row(f"Assumed delay {'−' if o < 0 else '+'}{abs(o)} ms‡", lambda c, j, k, o=o: X.loc[(c, j, f"sched{o:+d}", f"{k}{o:+d}")])
row("Time-shifted EMG (negative control)", lambda c, j, k: T.loc[("shift5_w25", c, j, k)], keep=False)
m = max(ps)


def g(c, j, k):
    return T.loc[("shift5_w25", c, j, k)]


out += ["", f"Fixed weight: individually optimised. For the assumed-delay rows, the wrong delay determined the kinematic model of every method and the weight of delay-aware fusion. All comparisons outside the negative control had Holm p ≤ {math.ceil(m[0] * 1000) / 1000:.3f}. With time-shifted EMG, fusion matched kinematics alone exactly for both elbow targets and showed no significant improvement for the shoulder (Holm p = {g('MJ', 'shoulder_elv', 'kin').p_holm:.2f}); it was slightly better than the fixed weight for all targets (Holm p ≤ {math.ceil(max(g(c, j, 'fixed_own').p_holm for c, j, _ in T3) * 1000) / 1000:.3f}). ‡Post hoc."]
(ROOT / "paper_fusion").mkdir(exist_ok=True)
(ROOT / "paper_fusion" / "tables.md").write_text("\n".join(out) + "\n", encoding="utf-8")
print("\n".join(out)); print(m)
