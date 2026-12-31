"""Supplementary material of the delay-aware fusion article -> paper_fusion/supplementary.md.

All numbers come from results/. S1 and S2 are shared with the earlier benchmark (src/supplement.py) and need the dataset.
Usage: python src/fusion_supplement.py
"""
import re

import numpy as np
import pandas as pd
import supplement as old
from data import SUBJECTS

ROOT, R = old.ROOT, old.R
D, L = R / "delay_schedule", R / "latefusion"
OUT = ROOT / "paper_fusion" / "supplementary.md"
T3 = [("MJ", "elbow_flexion", "MJ elbow"), ("MJ", "shoulder_elv", "MJ shoulder"), ("SJ", "elbow_flexion", "SJ elbow")]
K = ["condition", "joint"]
RNG = 10000


def num(x, n=3):
    s = f"{x:.{n}f}"
    return (s.lstrip("-") if float(s) == 0 else s).replace("-", "−")


def rng(a, b, n=2):
    return num(a, n) if num(a, n) == num(b, n) else f"{num(a, n)} to {num(b, n)}"


def ci(x):
    x = np.asarray(x, float)
    b = np.median(np.random.default_rng(0).choice(x, (RNG, len(x))), 1)
    return np.percentile(b, [2.5, 97.5])


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def pv(p):
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


S3 = """# S3. Decision rules, deviations and corrections

**S3.1 Linear test of the EMG contribution (Section 2.6).** The rules were written and frozen on 14 October 2026, after earlier exploratory analyses of the same data (including networks that received EMG and delayed kinematics together at d = 0, 50, 100 and 150 ms) but before this test was run. They were documented internally and were not publicly registered.

- *Outcome:* angular velocity 100 ms ahead for the SJ elbow, MJ shoulder and MJ elbow at nominal delays of 0, 50, 100 and 150 ms; one Holm family of 12 tests; participant-level median ΔR² with 95% bootstrap confidence interval.
- *Rule:* the contribution is positive if the median ΔR² ≥ 0.01 and the Holm-corrected p < 0.05, and negligible if the confidence interval lies within ±0.01; otherwise the result is inconclusive.
- *Specificity:* the delay finding was to be withdrawn if, at d = 150 ms and for at least two of the three targets, EMG shifted circularly by 5, 7 or 9 s (any of the three) gained as much as aligned EMG (difference < 0.01) or gained ΔR² ≥ 0.03 over kinematics alone.

The delays between these four values and the relative measure ΔR²/(1 − R²_{kin}) were added later and are descriptive.

**S3.2 Delay-aware fusion (Sections 2.3–2.5).** The plan was written before the variable-delay analysis was run, but after the dataset and the weights selected separately at each delay had been examined. The analysis is therefore exploratory. These earlier results are public (code repository, version 1.1.0, https://doi.org/10.5281/zenodo.23690468). The plan fixed the fusion rule, the comparators, the delay sequences and the following criteria.

- *Primary comparison:* RMSE under variable delay against kinematics alone and against the individual fixed weight, for three targets; one Holm family of six tests.
- *No-harm criterion:* median within-participant increase in RMSE over kinematics alone of no more than 1% at d = 0 and at d = 40 ms.
- *Decision:* the rule is presented as a method only if all six comparisons favour it (Holm p < 0.05) and the no-harm criterion is met; if it did not outperform the fixed weight, only the relation between delay and EMG contribution was to be reported; if inverse-error weighting was clearly better, that simpler rule was to be put forward.

**S3.3 Additions after the main result was known (post hoc).** The two-parameter rule, group inverse-error weighting, the consistent data stream, the wrong delay that also determined the kinematic model, the distribution of the individual optimal weights, the correlation between the errors of the two predictors, the relative measure in S3.1, and the analysis of undetected packet loss (Table S8.5).

**Deviation.** For the delay at which kinematics alone and EMG alone are equally accurate, the original plan specified a network trained on kinematics and the 200-ms EMG window. Section 3.1 uses the more accurate ridge regression (S6.1) and the 25-ms window, and reports the first tested delay at which the median RMSE of kinematics alone exceeded that of EMG alone. This comparison is descriptive.

**S3.4 Correction.** While this analysis was being prepared, an error was found in the handling of the first feature window of each trial: for window lengths of 25 and 75 ms, the first feature vector was computed from an incompletely filled window instead of being marked as invalid. The error was corrected and all networks and ridge models with these windows were computed again. For delay-aware fusion itself, the RMSE under variable delay changed by at most 0.45% in any participant (1.0% with the second initialisation), and no primary or secondary comparison of the main analysis changed its conclusion. One comparison of the negative control changed: the cost of a delay reported 40 ms too long for the MJ shoulder, a difference of 0.03%, was no longer significant. All results in this article come from the corrected networks."""


def s4():
    v = pd.read_csv(R / "v2" / "summary_by_subject.csv")
    v = v[(v.model == "tcn") & (v.target == "qd")].set_index(K + ["subject"]).r2
    P = pd.concat([pd.read_csv(p) for p in sorted((R / "v2_loso").glob("metrics_S*.csv"))]
                  + [pd.read_csv(p) for p in sorted((R / "extra").glob("loso_seeds_S*.csv"))])
    P = P[(P.model == "tcn") & (P.target == "qd")].groupby(K + ["subject", "variant"]).r2.mean().unstack("variant")
    rows = []
    for c, j, lab in T3:
        r = [lab]
        for x in (v.loc[(c, j)], P.loc[(c, j)]["none"], P.loc[(c, j)]["calib30s"]):
            lo, hi = ci(x.values); r.append(f"{num(x.median())} [{num(lo)}, {num(hi)}]")
        r.append(f"{(v.loc[(c, j)] > P.loc[(c, j)]['none']).sum()}/17"); rows.append(r)
    return f"""# S4. Networks trained on other participants

The EMG predictor of the article was trained for each participant. To show why, networks trained on the other 16 participants (leave-one-subject-out) were compared with participant-specific networks for the *current* angular velocity (horizon 0, 200-ms window, three initialisations averaged). In a second variant, the features of every participant, including the new one, were normalised with the EMG of that participant's first trial (about 30 s, without kinematics). The first trial of the new participant was not used for testing in either variant; the participant-specific networks were tested on all ten trials by cross-validation. This comparison was not repeated for prediction 100 ms ahead.

**Table S4.1.** Median R² [95% confidence interval] of the current angular velocity.

{table(["Target", "Participant-specific", "Other participants", "Other participants, 30-s normalisation", "Participant-specific better than other participants"], rows)}"""


def s5():
    w = pd.read_csv(R / "extra" / "wsweep_all.csv"); w = w[w.target == "qd"]
    g = w.groupby(["h"] + K + ["window_ms"]).r2.median().unstack()
    rows = [[f"{h} ms", lab] + [num(g.loc[(h, c, j)][k]) for k in g.columns] for h in (0, 100) for c, j, lab in T3]
    t = table(["Horizon", "Target"] + [f"{k} ms" for k in g.columns], rows)
    wd = pd.read_csv(L / "window_dropout_tests.csv"); wd = wd[wd.target == "qd"].set_index(["subset"] + K)
    rows = []
    for k, lab_ in (("all", "All samples"), ("dropout_free", "No detected loss in the last 200 ms"), ("dropout_free_rf", "No detected loss in the whole network context")):
        for c, j, lab in T3:
            r = wd.loc[(k, c, j)]
            rows.append([lab_, lab, num(r.r2_w25), num(r.r2_w200), f"{num(r.gain)} [{num(r.ci_lo)}, {num(r.ci_hi)}]", f"{int(r.wins)}/{int(r.n)}"])
    return f"""# S5. Length of the EMG window

The 25-ms window was selected in an exploratory sweep on the same participants (Table S5.1; one initialisation). Because detected packet loss invalidates every window that contains it, longer windows lose more samples. The comparison between 25 and 200 ms was therefore repeated on samples without detected packet loss, both in the last 200 ms and in the whole network context (about 2.7 s; the first 2.7 s of each trial and participants with less than 10 s of such data were excluded). The advantage of the short window for velocity remained (Table S5.2). Suspected single-packet losses, which were not detected (S1.3), were still present in these samples, so that they may have contributed to this advantage.

**Table S5.1.** Median R² of the angular velocity predicted from EMG alone, by window length.

{t}

**Table S5.2.** Prediction of velocity 100 ms ahead from EMG alone with 25- and 200-ms windows, with and without samples affected by detected packet loss. Gain: median paired difference in R² [95% confidence interval].

{table(["Samples", "Target", "R², 25 ms", "R², 200 ms", "Gain", "Better with 25 ms"], rows)}"""


def s6():
    S = pd.read_csv(L / "summary.csv").pivot_table(index=K + ["delay_ms"], columns="arm", values="r2")
    a = [[lab, d] + [num(S.loc[(c, j, d)][k]) for k in ("kin", "emg_kintcn0", "emg_kintcn")] for c, j, lab in T3 for d in (100, 150)]
    P = pd.concat([pd.read_csv(R / "k_checks" / f"{s}.csv") for s in SUBJECTS]); k = K + ["delay_ms", "subject"]
    kin = P[P.kind == "kin"].set_index(k).r2; fus = P[(P.kind == "fused") & (P.W == 200)].set_index(k).r2
    x = pd.DataFrame(dict(kin=kin, g=fus - kin, s=100 * (fus - kin) / (1 - kin))).dropna().sort_index()
    lin = pd.read_csv(R / "k_checks" / "linear_test.csv"); lin["d"] = lin.b.str.extract(r"_d(\d+)$").astype(int); lin = lin.set_index(K + ["d"]).p_holm
    b = []
    for c, j, lab in T3:
        for d in sorted(x.loc[(c, j)].index.unique(0)):
            y = x.loc[(c, j, d)]; lo, hi = ci(y.g.values); sl, sh = ci(y.s.values)
            b.append([lab, f"{d}{'*' if d in (0, 50, 100, 150) else ''}", num(y.kin.median()), f"{num(y.g.median(), 4)} [{num(lo, 4)}, {num(hi, 4)}]", f"{(y.g > 0).sum()}/17", pv(lin[(c, j, d)]) if (c, j, d) in lin.index else "–", f"{num(y.s.median(), 1)} [{num(sl, 1)}, {num(sh, 1)}]"])
    k4 = pd.read_csv(R / "k_checks" / "K4_tests.csv"); q = []
    for r in k4[k4.a.str.contains("d150") | k4.b.str.contains("d150")].itertuples():
        lab = next(z for c, j, z in T3 if (c, j) == (r.condition, r.joint)); q.append((r.family, lab, r))
    fam = sorted({f for f, _, _ in q}); cc = []
    name = lambda s_: (f"EMG shifted by {re.search(r'shift(\d)', s_).group(1)} s" if "shift" in s_ else "aligned EMG" if "fused" in s_ else "kinematics alone")
    for f in fam:
        for _, lab, r in sorted((z for z in q if z[0] == f), key=lambda z: ([t[2] for t in T3].index(z[1]), z[2].a, z[2].b)):
            cc.append([f"{name(r.a)} − {name(r.b)}", lab, f"{num(r.median, 4)} [{num(r.ci_lo, 4)}, {num(r.ci_hi, 4)}]", f"{r.wins}/17", pv(r.p_holm)])
    C = pd.read_csv(L / "causal_kin.csv").pivot_table(index=K + ["delay_ms", "subject"], columns="arm", values="r2"); e = []
    for c, j, lab in T3:
        for d in sorted(C.loc[(c, j)].index.unique(0)):
            y = C.loc[(c, j, d)]; g = y.late_causal_w25 - y.kin_causal; lo, hi = ci(g.values)
            e.append([lab, d, num(y.kin_causal.median()), num(y.late_causal_w25.median()), f"{num(g.median())} [{num(lo)}, {num(hi)}]", f"{(g > 0).sum()}/17"])
    return f"""# S6. Kinematic predictor and contribution of EMG at constant delays

**S6.1 Choice of the kinematic predictor.** Temporal convolutional networks with the architecture of the EMG network were trained on the delayed angle and velocity (increment target), with and without the input noise used for EMG. The ridge regression was more accurate (Table S6.1) and was therefore used as the kinematic predictor, so that EMG was compared with the strongest kinematic model available.

**Table S6.1.** Median R² of the velocity predicted 100 ms ahead from delayed kinematics alone.

{table(["Target", "Delay (ms)", "Ridge", "Network without input noise", "Network with input noise"], a)}

**S6.2 Linear test at every delay.** Asterisks mark the four pre-specified delays, whose 12 comparisons form one Holm family; the other delays are descriptive.

**Table S6.2.** Gain from adding EMG to the kinematic prediction by residual fusion (200-ms window). Medians [95% confidence intervals]; error removed: 100 × ΔR²/(1 − R²_{{kin}}).

{table(["Target", "Delay (ms)", "R², kinematics alone", "ΔR²", "ΔR² > 0", "Holm p", "Error removed (%)"], b)}

**S6.3 Shifted EMG.** EMG was shifted circularly within each trial, which preserves its statistics but destroys its alignment with the movement.

**Table S6.3.** Negative controls at d = 150 ms. Median paired difference in R² [95% confidence interval]; Holm correction over the nine comparisons of each block.

{table(["Comparison", "Target", "Difference in R²", "Positive", "Holm p"], cc)}

**S6.4 Additional causal filter.** The provided angles and velocities were passed once more through the stated fourth-order 3-Hz Butterworth filter, in the forward direction only, before they entered the kinematic model; the target was unchanged. The weight of EMG (25-ms window) was selected for each participant and delay on the validation trial. The filter changes both the phase and the magnitude of the inputs and does not remove the information from the future that they already contain.

**Table S6.4.** Fusion with additionally filtered kinematics. Median R² and median paired gain [95% confidence interval].

{table(["Target", "Delay (ms)", "Kinematics alone", "Fusion", "Gain", "Gain > 0"], e)}"""


S7 = """# S7. Signal processing and training

- **Muscles.** Anterior, medial and posterior deltoid; pectoralis major; latissimus dorsi; long, lateral and medial triceps; long and short biceps; brachialis; brachioradialis. The seven elbow muscles were used in SJ.
- **Filters.** Notch filter at 50 Hz (Q = 30) and Butterworth band-pass of 20–450 Hz (fourth-order prototype, eighth order overall), each applied in a single forward pass with initial states set from the first sample. The 20-Hz cutoff follows [DeLuca2010].
- **Features.** Six per channel, computed at 2 kHz in a sliding window that ends at the current sample, and sampled at 100 Hz. The threshold for zero crossings and slope sign changes was 2% of a causal exponential moving estimate of the root mean square of the channel (time constant 5 s). Mean absolute value, root mean square, waveform length and difference absolute standard deviation were log-transformed before standardisation.
- **Packet loss.** A run of at least 20 identical raw samples (10 ms) was marked as packet loss as soon as this length was reached. Shorter constant runs, including the frequent runs of 15 samples (S1.3), were not marked. Marked samples were set to zero after filtering. Features whose window contained marked samples were replaced by the last valid value; windows without a preceding valid value, including the incompletely filled windows at the start of each trial, were set to the training mean.
- **Kinematic predictor.** Ridge regression on the angles and velocities of the condition's joints at t − d and at ten earlier times (50-ms steps); regularisation selected on the validation trial.
- **EMG network.** A 1 × 1 input convolution (64 channels), six residual blocks of two causal dilated convolutions each (kernel 3; dilations 1–32; GELU; dropout 0.2) and a 1 × 1 output layer; receptive field 253 samples (2.53 s), about 151 000 parameters. The angles and velocities of the condition were predicted together at t + 100 ms.
- **Training.** AdamW [Loshchilov2017], learning rate 2·10^{−3} (halved on plateaus), weight decay 10^{−3}; random 6-s segments, batch size 64, 50 steps per epoch, at most 60 epochs; Gaussian input noise (σ = 0.1 of the standardised features); mean squared error of the standardised targets, ignoring the first 253 samples of each segment; early stopping on the complete validation trial (patience 8). Features and targets were standardised with the training trials. No hyperparameter was changed for the fusion analysis.
- **Causality.** For every window length, the raw EMG after a time t* was replaced by noise; the features and the network outputs up to t* were unchanged.
- **Computation.** On one core of a desktop CPU (AMD Ryzen 9 3950X), a network prediction with its full context took a median of 5.9 ms and the features about 0.04 ms per 10 ms of signal. These are computation times and not an end-to-end latency."""


def s8():
    A = pd.read_csv(D / "schedule.csv"); A = A[A.arm == "w25"]
    P = pd.read_csv(D / "per_delay.csv"); P = P[P.arm == "w25"].pivot_table(index=K + ["delay_ms", "subject"], columns="rule", values="rmse")
    a = []
    for c, j, lab in T3:
        for d in sorted(P.loc[(c, j)].index.unique(0)):
            y = P.loc[(c, j, d)]; w = A[(A.condition == c) & (A.joint == j) & (A.delay_ms == d)].a
            ch = lambda k_: (y[k_] / y.kin - 1) * 100
            a.append([lab, d, rng(w.min(), w.max()), num(y.kin.median(), 2), num(ch("sched").median(), 1), num(ch("sched").max(), 1), num(ch("fixed_own").median(), 1), num(ch("invvar").median(), 1), num(ch("own_per_delay").median(), 1)])
    W = pd.read_csv(D / "weight_spread.csv"); s = []
    for c, j, lab in T3:
        for d in (0, 40, 80, 120, 160):
            y = W[(W.condition == c) & (W.joint == j) & (W.delay_ms == d)]; q = y.a_own.quantile([0, .25, .5, .75, 1]).values
            s.append([lab, d, num(q[2], 2), f"{num(q[1], 2)} to {num(q[3], 2)}", f"{num(q[0], 2)} to {num(q[4], 2)}", num(y.err_corr.median(), 2)])
    B = pd.read_csv(D / "robust_linear_params.csv"); T = pd.read_csv(D / "robust_tests.csv").set_index(["arm", "scenario"] + K + ["method", "versus"]).sort_index(); l = []
    for arm, an in (("w25", "25 ms"), ("w200", "200 ms")):
        for c, j, lab in T3:
            y = B[(B.arm == arm) & (B.condition == c) & (B.joint == j)]; r1, r2 = (T.loc[(arm, "jump", c, j, "linear", v)] for v in ("kin", "fixed_own")); r3 = T.loc[(arm, "jump", c, j, "sched", "linear")]
            l.append([an, lab, f"{num(y.b_per_100ms.median(), 2)} ({rng(y.b_per_100ms.min(), y.b_per_100ms.max())})", f"{num(y.d0_ms.median(), 0)} ({rng(y.d0_ms.min(), y.d0_ms.max(), 0)})",
                      f"{num(r1.pct, 1)} ({int(r1.better)})", f"{num(r2.pct, 1)} ({int(r2.better)})", f"{num(r3.pct, 2)} ({int(r3.better)}); {pv(r3.p_holm)}"])
    Q = pd.read_csv(D / "per_subject.csv"); Q = Q[Q.arm == "w25"].pivot_table(index=K + ["subject"], columns="rule", values="rmse")
    X = pd.read_csv(D / "extra_tests.csv"); X = X[X.family == "cost"].set_index(K + ["a"]); m = []
    for c, j, lab in T3:
        for o in (-40, -20, 20, 40):
            w = ((Q[f"sched_off{o:+d}"] / Q.sched - 1) * 100).loc[(c, j)]; lo, hi = ci(w.values); r = X.loc[(c, j, f"sched{o:+d}")]
            m.append([lab, f"{'−' if o < 0 else '+'}{abs(o)}", f"{num(w.median(), 1)} [{num(lo, 1)}, {num(hi, 1)}]", f"{num(r.pct, 1)} [{num(r.ci_lo, 1)}, {num(r.ci_hi, 1)}]"])
    V = pd.read_csv(D / "packet_loss.csv").set_index(["subset"] + K + ["versus"]); h = []
    for u, un in (("all", "All samples"), ("window", "No overlap with the 25-ms window"), ("last200", "No overlap with the last 200 ms")):
        for c, j, lab in T3:
            r1, r2 = (V.loc[(u, c, j, v)] for v in ("kin", "fixed_own"))
            h.append([un, lab, num(100 * r1.share, 0), int(r1.n), f"{num(r1.pct, 1)} ({int(r1.better)})", f"{num(r2.pct, 1)} ({int(r2.better)})"])
    hp = [V.loc[u].p_holm.max() for u in ("window", "last200")]
    return f"""# S8. Additional results of delay-aware fusion

All results refer to the 25-ms window unless stated otherwise.

**Table S8.1.** Constant delays: weight learned from the other participants (range across the 17 held-out participants), RMSE of kinematics alone, and median within-participant change in RMSE relative to kinematics alone for delay-aware fusion (and its largest value in any participant) and for three individual rules.

{table(["Target", "Delay (ms)", "Weight a(d)", "RMSE, kinematics alone (°/s)", "Delay-aware (%)", "Delay-aware, largest (%)", "Fixed weight (%)", "Inverse-error weight (%)", "Weight per delay (%)"], a)}

**Table S8.2.** Weight that was optimal for each participant on the validation trials, and uncentred correlation between the errors of the two predictors (post hoc, descriptive).

{table(["Target", "Delay (ms)", "Median weight", "Interquartile range", "Range", "Median error correlation"], s)}

**Table S8.3.** Two-parameter rule a(d) = b(d − d_{{0}}), limited to 0–1 (post hoc), under variable delay. Parameters: median (range) across held-out participants. Changes in RMSE: median (number of participants with a lower error, out of 17).

{table(["Window", "Target", "b (per 100 ms)", "d_{0} (ms)", "Change vs. kinematics alone (%)", "Change vs. individual fixed weight (%)", "Learned curve vs. two-parameter rule (%); Holm p"], l)}

**Table S8.4.** Increase in RMSE under variable delay when the assumed delay was wrong (assumed minus true delay), relative to delay-aware fusion with the correct delay. Medians [95% confidence intervals].

{table(["Target", "Error of the delay (ms)", "Wrong weight only (%)", "Wrong kinematic model and weight (post hoc) (%)"], m)}

**Undetected packet loss (post hoc).** The main comparison was repeated without retraining, and with unchanged weights, on samples for which the 25-ms feature window or, more strictly, the last 200 ms did not overlap a constant run of at least five raw samples in any analysed channel. For the stricter criterion, samples in the first 200 ms of a trial were excluded. Participants with less than 10 s of such data were excluded. Earlier parts of the 2.5-s network context could still contain such runs. In both subsets, the median differences favoured delay-aware fusion for all targets (Holm p {pv(hp[0]) if hp[0] < 0.001 else "≤ " + f"{np.ceil(hp[0] * 1000) / 1000:.3f}"} and ≤ {np.ceil(hp[1] * 1000) / 1000:.3f}, respectively; 18 comparisons, including those on the affected samples).

**Table S8.5.** Delay-aware fusion on samples without short constant runs (variable delay). Share of samples: median across all 17 participants, before exclusions. Changes in RMSE: median (number of participants with a lower error).

{table(["Samples", "Target", "Share of samples (%)", "Participants", "Change vs. kinematics alone (%)", "Change vs. individual fixed weight (%)"], h)}"""


HEADERS = [
    ("| joint                     |   ratio_min |   ratio_median |   ratio_max |   r_median |", "| Joint | Smallest ratio | Median ratio | Largest ratio | Median correlation |"),
    ("|   SJ trial–channels |   SJ segments |   SJ duration (s) |   SJ affected samples (%) |   MJ trial–channels |   MJ segments |   MJ duration (s) |   MJ affected samples (%) |   MJ elbow > 129.5° (%) |",
     "| SJ pairs | SJ segments | SJ time (s) | SJ affected (%) | MJ pairs | MJ segments | MJ time (s) | MJ affected (%) | MJ elbow > 129.5° (%) |"),
    ("**Table S1.2.** Dropouts and angle saturation per participant.",
     "**Table S1.2.** Dropouts and angle saturation per participant. Pairs: affected trial–channel pairs; time: total duration of the segments; affected: share of 100-Hz samples."),
]


def main():
    s2 = old.s2()
    s2, n = re.subn(r"\(Sections? 2\.\d and \d\.\d\)", "(Sections 2.1 and 4.4)", s2)
    assert n == 1, n
    txt = "# Supplementary material\n\nParticipants: n = 17. SJ: single-joint; MJ: multi-joint; d: nominal delay of the kinematic feedback.\n\n" + \
        "\n\n".join([old.s1().strip(), s2.strip(), S3, s4(), s5(), s6(), S7, s8()]) + "\n"
    txt = re.sub(r"(?<=\d) %", "%", txt).replace("Wireless sensor dropouts and S1.4 angle saturation", "Packet loss and angle saturation")
    txt = re.sub(r"(?<=\d),(?=\d{3}\b)", " ", txt)
    for x, y in HEADERS:   # column names of the shared tables
        assert txt.count(x) == 1, x
        txt = txt.replace(x, y)
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(txt.rstrip() + old.references(txt), encoding="utf-8")
    print(OUT)


if __name__ == "__main__":
    main()
