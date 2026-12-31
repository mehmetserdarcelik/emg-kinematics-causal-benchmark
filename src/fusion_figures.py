"""Figures 1-4 and the graphical abstract -> paper_fusion/figures/.

Colours follow the method (kinematics blue, EMG orange, delay-aware fusion green, fixed weight yellow, inverse-error
weighting purple); targets are separated by panels or markers. Fig. 1b needs the dataset; the error traces of the example
participant are computed if they do not exist.
Usage: python src/fusion_figures.py [folder with err_SXX.npz]   (default: results/delay_schedule/err)
"""
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import delay_schedule as ds  # noqa: E402
from data import SUBJECTS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
D, OUT = ROOT / "results" / "delay_schedule", ROOT / "paper_fusion" / "figures"
KIN, EMG, FUS, FIX, INV = "#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2"
INK, INK2, GRIDC = "#191919", "#666666", "#e6e6e6"
T3 = [("MJ", "elbow_flexion", "MJ elbow"), ("MJ", "shoulder_elv", "MJ shoulder"), ("SJ", "elbow_flexion", "SJ elbow")]
W_IN = 6.85                                                   # 174 mm
plt.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "axes.linewidth": 0.6, "xtick.color": INK2, "ytick.color": INK2, "xtick.labelcolor": INK,
                     "ytick.labelcolor": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRIDC, "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
                     "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
                     "pdf.fonttype": 42, "ps.fonttype": 3, "lines.solid_capstyle": "round"})


def tint(c, a):
    """EPS has no transparency: mix the colour with white."""
    return tuple(1 - a * (1 - v) for v in matplotlib.colors.to_rgb(c))


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for _ in range(8):                                        # until the cropped width is 174 mm
        fig.canvas.draw(); w = fig.get_tightbbox(fig.canvas.get_renderer()).width + 0.06
        fig.set_size_inches(fig.get_size_inches() * 174 / 25.4 / w)
    fig.savefig(OUT / f"{name}.png", dpi=600, bbox_inches="tight", pad_inches=0.03)
    for e in ("pdf", "eps"):
        fig.savefig(OUT / f"{name}.{e}", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def head(ax, letter, text, dx=0.0):
    ax.set_title(f"{letter}  {text}" if letter else text, loc="left", fontsize=8.5, color=INK, fontweight="bold", x=dx)


def boot(x, n=10000):
    b = np.median(np.random.default_rng(0).choice(x, (n, len(x))), 1)
    return np.percentile(b, [2.5, 97.5])


# ---------------------------------------------------------------- Fig. 1
def fig1(tmp):
    fig = plt.figure(figsize=(W_IN, 5.0))
    gs = fig.add_gridspec(3, 1, height_ratios=[2.5, 0.6, 1.7], hspace=0.36)
    ax = fig.add_subplot(gs[0]); ax.set(xlim=(-0.4, 100.4), ylim=(0, 36)); ax.axis("off")
    bb = ax.get_window_extent(); asp = (bb.width / 100.8) / (bb.height / 36)      # keep the circles round
    head(ax, "a", "Delay-aware fusion")

    def box(x, y, w, h, txt, col, tint):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.1", fc=tint, ec=col, lw=1.1))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=8, color=INK, linespacing=1.25)

    def arr(p, q, col=INK2, style="-", rad=0):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=8, lw=1.1, color=col, linestyle=style,
                                     shrinkA=0, shrinkB=0, connectionstyle=f"arc3,rad={rad}"))
    box(0, 25, 21, 9, "Joint angle, velocity\nat time t − d", KIN, "#e9f2fc")
    box(28, 25, 21, 9, "Ridge model\nfor delay d", KIN, "#e9f2fc")
    box(0, 1.5, 21, 9, "Surface EMG\nup to time t", EMG, "#fef0e9")
    box(28, 1.5, 21, 9, "Causal features\nand TCN", EMG, "#fef0e9")
    box(28, 12.25, 21, 11, "Weight curve a(d)\nlearned from the\nother 16 participants", FUS, "#e3f7f2")
    R = 1.75
    for y, col in ((29.5, KIN), (6, EMG)):
        arr((21, y), (28, y), col); arr((49, y), (64.6 - R, y), col)
        ax.add_patch(Ellipse((64.6, y), 2 * R, 2 * R * asp, fc="white", ec=col, lw=1.1)); ax.text(64.6, y - 0.1, "×", ha="center", va="center", fontsize=9)
    ax.text(56, 31, "prediction", ha="center", fontsize=8, color=INK2); ax.text(56, 7.5, "prediction", ha="center", fontsize=8, color=INK2)
    ax.plot([10, 10], [25, 17.75], color=FUS, lw=1.1); arr((10, 17.75), (28, 17.75), FUS)
    ax.text(19, 19, "delay d", ha="center", fontsize=8, color=INK2)
    ax.plot([49, 64.6], [17.75, 17.75], color=FUS, lw=1.1)
    arr((64.6, 17.75), (64.6, 29.5 - R * asp), FUS); arr((64.6, 17.75), (64.6, 6 + R * asp), FUS)
    ax.text(65.8, 22.3, "1 − a(d)", fontsize=8, va="center"); ax.text(65.8, 13, "a(d)", fontsize=8, va="center")
    ax.add_patch(Ellipse((78, 17.75), 2 * R, 2 * R * asp, fc="white", ec=INK2, lw=1.1)); ax.text(78, 17.65, "+", ha="center", va="center", fontsize=9)
    ax.plot([64.6 + R, 78], [29.5, 29.5], color=KIN, lw=1.1); arr((78, 29.5), (78, 17.75 + R * asp), KIN)
    ax.plot([64.6 + R, 78], [6, 6], color=EMG, lw=1.1); arr((78, 6), (78, 17.75 - R * asp), EMG)
    arr((78 + R, 17.75), (84, 17.75)); box(84, 13, 16, 9.5, "Joint velocity\nat t + 100 ms", INK2, "#f5f5f5")

    # b: SJ elbow, participant closest to the median improvement, first trial, first delay sequence
    P = pd.read_csv(D / "per_subject.csv"); P = P[(P.arm == "w25") & (P.condition == "SJ")].pivot_table(index="subject", columns="rule", values="rmse")
    g = P.sched / P.kin - 1; s = (g - g.median()).abs().idxmin(); si = SUBJECTS.index(s)
    from run_v2 import features
    Path(tmp).mkdir(parents=True, exist_ok=True); ds.stage1((s, tmp))            # error traces; skipped if they exist
    qd = features(s)["SJ_0_qd"][:, 0]; Z = np.load(Path(tmp) / f"err_{s}.npz")
    Ek, Ee = Z["ek|SJ|0"][:, :, 0], Z["ee|SJ|w25|0"][:, 0]; T = len(Ee)
    y = qd[ds.DMAX + ds.K:][:T]
    sq = np.array(ds.MI)[ds.sequence(T, np.random.default_rng([0, si, 0, False]))]
    a = pd.read_csv(D / "schedule.csv"); a = a[(a.arm == "w25") & (a.condition == "SJ") & (a.held_out == s)].sort_values("delay_ms").a.values
    t = (np.arange(T) + ds.DMAX + ds.K) / 100; m = np.ones(T, bool); r = np.arange(T)          # complete trial
    dd = np.array(ds.DELAYS)[sq]; kin = y + Ek[r, sq]; fus = y + (1 - a[sq]) * Ek[r, sq] + a[sq] * Ee
    ax = fig.add_subplot(gs[1]); head(ax, "b", "Example of a variable delay (one participant, SJ elbow)")
    ax.step(t[m], dd[m], where="post", color=INK, lw=1.2); ax.set(ylabel="Delay\n(ms)", ylim=(-10, 175), yticks=[0, 80, 160], xlim=(0, t[-1])); ax.tick_params(labelbottom=False)
    ax2 = fig.add_subplot(gs[2], sharex=ax)
    ax2.plot(t[m], np.degrees(y[m]), color=INK, lw=1.3, label="Measured")
    ax2.plot(t[m], np.degrees(kin[m]), color=KIN, lw=0.9, label="Kinematics alone")
    ax2.plot(t[m], np.degrees(fus[m]), color=FUS, lw=1.0, label="Delay-aware fusion")
    lo, hi = ax2.get_ylim(); ax2.set(ylabel="Velocity (°/s)", xlabel="Time (s)", ylim=(lo, hi + 0.22 * (hi - lo)))
    ax2.legend(ncol=3, loc="upper left", fontsize=8, handlelength=1.6, borderaxespad=0.1)
    fig.align_ylabels([ax, ax2]); save(fig, "Fig1")
    q = lambda x: np.degrees(np.sqrt((x ** 2).mean()))
    print("RMSE of the example trial: kinematics %.2f, fusion %.2f" % (q(kin - y), q(fus - y)))
    print("Example of Fig. 1:", s, "change %.1f" % (g[s] * 100), "median %.1f" % (g.median() * 100))


# ---------------------------------------------------------------- Fig. 2
def fig2():
    P = pd.read_csv(D / "per_delay.csv"); P = P[P.arm == "w25"]
    K = pd.concat([pd.read_csv(ROOT / "results" / "k_checks" / f"{s}.csv") for s in SUBJECTS])
    k = ["condition", "joint", "delay_ms", "subject"]
    kin = K[K.kind == "kin"].set_index(k).r2; fus = K[(K.kind == "fused") & (K.W == 200)].set_index(k).r2
    x = pd.DataFrame({"dr2": fus - kin, "share": (fus - kin) / (1 - kin) * 100}).dropna().sort_index()
    fig = plt.figure(figsize=(W_IN, 4.6)); g0 = fig.add_gridspec(2, 1, hspace=0.5)
    top, bot = g0[0].subgridspec(1, 3, wspace=0.12), g0[1].subgridspec(1, 2, wspace=0.28)
    ax0 = None
    for i, (c, j, lab) in enumerate(T3):
        ax = fig.add_subplot(top[i], sharey=ax0); ax0 = ax0 or ax
        for rule, col, mk, name in (("kin", KIN, "o", "Kinematics alone"), ("emg", EMG, "s", "EMG alone")):
            q = P[(P.condition == c) & (P.joint == j) & (P.rule == rule)].groupby("delay_ms").rmse.quantile([.25, .5, .75]).unstack()
            ax.fill_between(q.index, q[.25], q[.75], fc=tint(col, 0.16), lw=0, zorder=0.3)
            for e in (.25, .75): ax.plot(q.index, q[e], color=tint(col, 0.6), lw=0.7, zorder=1.5)
            ax.plot(q.index, q[.5], color=col, marker=mk, ms=3.6, lw=1.6, mec="white", mew=0.5, label=name)
        head(ax, "a" if i == 0 else "", lab); ax.set(xticks=[0, 40, 80, 120, 160], ylim=(0, 23), xlabel="Nominal delay (ms)")
        if i: ax.tick_params(labelleft=False)
        else: ax.set_ylabel("RMSE (°/s)"); ax.legend(loc="upper left", fontsize=8, handlelength=1.8, borderaxespad=0.1)
    sty = {"MJ elbow": ("o", "-", "#191919"), "MJ shoulder": ("^", "-", "#6b6b6b"), "SJ elbow": ("s", "-", "#a3a3a3")}
    for i, (col, yl, ttl) in enumerate((("dr2", "Gain in R² (ΔR²)", "Contribution of EMG, linear test"), ("share", "Error removed (%)", "Share of the remaining error (post hoc)"))):
        ax = fig.add_subplot(bot[i])
        for o, (c, j, lab) in enumerate(T3):
            v = x.loc[(c, j)][col]; ds_ = sorted(v.index.unique(0)); med = [v.loc[d].median() for d in ds_]; ci = np.array([boot(v.loc[d].values) for d in ds_])
            mk, ls, cc = sty[lab]; xx = np.array(ds_) + (o - 1) * 1.6
            ax.errorbar(xx, med, yerr=[np.array(med) - ci[:, 0], ci[:, 1] - np.array(med)], color=cc, lw=1.2, ls=ls, elinewidth=0.8)
            pre = np.isin(ds_, [0, 50, 100, 150]) & (col == "dr2")
            for u, m_, f_ in zip(xx, med, pre):
                ax.plot(u, m_, marker=mk, ms=4.4, color=cc, mfc=cc if f_ or col != "dr2" else "white", mew=0.9, ls="none", zorder=4)
            ax.plot([], [], color=cc, marker=mk, ms=4.4, lw=1.2, label=lab)
        if col == "dr2":
            ax.axhline(0.01, color=INK2, lw=1, ls=(0, (6, 4)), zorder=1); ax.text(-4, 0.0106, "criterion 0.01", fontsize=8, color=INK2)
        head(ax, "bc"[i], ttl); ax.set(xticks=[0, 40, 80, 120, 160], xlabel="Nominal delay (ms)", ylabel=yl); ax.set_ylim(bottom=-0.0009 if col == "dr2" else -0.4)
        ax.legend(loc="upper left", fontsize=8, borderaxespad=0.1, bbox_to_anchor=(0, 1.0) if i else (0, 1.0))
    save(fig, "Fig2")


# ---------------------------------------------------------------- Fig. 3
def fig3():
    A = pd.read_csv(D / "schedule.csv"); A = A[A.arm == "w25"]
    S = pd.read_csv(D / "weight_spread.csv"); L = pd.read_csv(D / "robust_linear_params.csv"); L = L[L.arm == "w25"]
    P = pd.read_csv(D / "per_delay.csv"); P = P[P.arm == "w25"].pivot_table(index=["condition", "joint", "delay_ms", "subject"], columns="rule", values="rmse")
    fig, axs = plt.subplots(2, 3, figsize=(W_IN, 4.4), sharex=True, sharey="row", gridspec_kw=dict(hspace=0.34, wspace=0.12))
    for i, (c, j, lab) in enumerate(T3):
        ax = axs[0, i]
        w = S[(S.condition == c) & (S.joint == j)].pivot_table(index="delay_ms", columns="subject", values="a_own")
        for n, s in enumerate(w): ax.plot(w.index, w[s], color="#bdbdbd", lw=0.6, label="Individual optimum" if n == 0 else None)
        g = A[(A.condition == c) & (A.joint == j)].groupby("delay_ms").a.median()
        ax.plot(g.index, g, color=FUS, lw=2, marker="o", ms=3.8, mec="white", mew=0.5, label="Learned group curve")
        b, d0 = L[(L.condition == c) & (L.joint == j)][["b_per_100ms", "d0_ms"]].median(); u = np.arange(0, 161)
        ax.plot(u, np.clip(b / 100 * (u - d0), 0, 1), color=INK, lw=1, ls=(0, (4, 2)), label="Two-parameter rule")
        head(ax, "a" if i == 0 else "", lab); ax.set(ylim=(-0.02, 1.02)); ax = axs[1, i]
        ax.axhline(0, color=KIN, lw=1.4, label="Kinematics alone", zorder=2)
        for rule, col, mk, name in (("fixed_own", FIX, "s", "Individual fixed weight"), ("invvar", INV, "^", "Individual inverse-error weight"), ("sched", FUS, "o", "Delay-aware fusion")):
            v = ((P[rule] / P.kin - 1) * 100).loc[(c, j)].groupby("delay_ms").median()
            ax.plot(v.index, v, color=col, marker=mk, ms=3.8, lw=1.6, mec="white", mew=0.5, label=name, zorder=3)
        ax.set(xticks=[0, 40, 80, 120, 160], xlabel="Nominal delay (ms)"); head(ax, "b" if i == 0 else "", lab)
    axs[0, 0].set_ylabel("Weight of EMG, a(d)"); axs[1, 0].set_ylabel("RMSE change versus\nkinematics alone (%)")
    axs[0, 0].legend(loc="upper left", fontsize=8, handlelength=2, borderaxespad=0.1); fig.legend(*axs[1, 0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.51, 0.035), ncol=4, fontsize=8, handlelength=2, columnspacing=1.6)
    fig.align_ylabels(axs[:, 0]); save(fig, "Fig3")


# ---------------------------------------------------------------- Fig. 4
def fig4():
    P = pd.read_csv(D / "per_subject.csv"); P = P[P.arm == "w25"].pivot_table(index=["condition", "joint", "subject"], columns="rule", values="rmse")
    E = pd.read_csv(D / "extra_per_subject.csv"); E = E[(E.rule == "invmse_pop") & (E.offset_ms == 0)].set_index(["condition", "joint", "subject"]).rmse
    P["invmse_pop"] = E
    rows = [("kin", "Kinematics alone"), ("fixed_own", "Individual fixed weight"), ("fixed_pop", "Group fixed weight"),
            ("own_per_delay", "Individual weight per delay"), ("invvar", "Individual inverse-error"), ("invmse_pop", "Group inverse-error (post hoc)")]
    fig, axs = plt.subplots(1, 3, figsize=(W_IN, 2.75), sharey=True, sharex=True, gridspec_kw=dict(wspace=0.08))
    for i, (c, j, lab) in enumerate(T3):
        ax = axs[i]; ax.axvline(0, color=INK2, lw=1)
        for y, (r, _) in enumerate(rows):
            v = ((P["sched"] / P[r] - 1) * 100).loc[(c, j)].values; jit = np.random.default_rng(y).uniform(-0.2, 0.2, len(v))
            ax.scatter(v, y + jit, s=12, color=tint(FUS, 0.5), ec="white", lw=0.35); lo, hi = boot(v)
            ax.errorbar(np.median(v), y, xerr=[[np.median(v) - lo], [hi - np.median(v)]], color=INK, marker="o", ms=2.6, lw=1.1, capsize=4.2, capthick=1.1, zorder=5)
            ax.text(12.6, y, f"{(v < 0).sum()}/17", ha="right", va="center", fontsize=8, color=INK2)
        head(ax, "abc"[i], lab); ax.set(xlim=(-24, 13), xticks=[-20, -15, -10, -5, 0, 5], ylim=(len(rows) - 0.5, -0.5)); ax.grid(axis="y", visible=False)
    axs[0].set_yticks(range(len(rows)), [n for _, n in rows]); axs[1].set_xlabel("RMSE change with delay-aware fusion relative to each alternative (%)")
    save(fig, "Fig4")


# ---------------------------------------------------------------- Graphical abstract
def graphical_abstract():
    """Size required by the journal: 32.93 x 37.63 mm."""
    A = pd.read_csv(D / "schedule.csv"); A = A[(A.arm == "w25") & (A.condition == "SJ")].groupby("delay_ms").a.median()
    T = pd.read_csv(D / "tests.csv"); T = -T[(T.arm == "w25") & (T.family == "primary") & (T.versus == "kin")].pct
    fig = plt.figure(figsize=(32.93 / 25.4, 37.63 / 25.4)); ax = fig.add_axes([0.04, 0.4, 0.92, 0.36])
    fig.text(0.5, 0.985, "Older motion data,\nmore weight on EMG", ha="center", va="top", fontsize=7.6, fontweight="bold", color=INK, linespacing=1.1)
    for i, d in enumerate((0, 100, 160)):
        w = A[d] * 100
        ax.bar(i, 100 - w, 0.86, color=KIN); ax.bar(i, w, 0.86, bottom=100 - w, color=EMG)
        if w > 20: ax.text(i, 100 - w / 2, "EMG", ha="center", va="center", fontsize=7, color=INK)
        if w < 80: ax.text(i, (100 - w) / 2, "Motion", ha="center", va="center", fontsize=7, color="white")
    ax.set(xticks=range(3), xticklabels=["0", "100", "160"], yticks=[], xlim=(-0.46, 2.46), ylim=(0, 100)); ax.grid(False)
    ax.tick_params(labelsize=7, length=0, pad=1.5); ax.spines[["left", "bottom"]].set_visible(False)
    fig.text(0.5, 0.315, "Motion delay (ms)", ha="center", va="top", fontsize=7, color=INK)
    fig.text(0.5, 0.2, f"{T.min():.0f}–{T.max():.0f}% lower error", ha="center", va="top", fontsize=8.4, fontweight="bold", color="#007a63")
    fig.text(0.5, 0.095, "than motion data alone", ha="center", va="top", fontsize=7, color=INK)
    n = OUT / "Graphical_Abstract_Celik"
    fig.savefig(f"{n}.png", dpi=600); fig.savefig(f"{n}.pdf"); fig.savefig(f"{n}.tiff", dpi=600, pil_kwargs={"compression": None}); plt.close(fig)


if __name__ == "__main__":
    fig1(sys.argv[1] if len(sys.argv) > 1 else D / "err"); fig2(); fig3(); fig4(); graphical_abstract()
