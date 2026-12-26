"""Figures, tables and numbers of the second revision round.

Inputs  revision/results, revision/results_pu3   (r5 --only_extended, r9-r15)
Outputs revision/figures/figs/*_r2.pdf, png/*_r2.png   figures (style of the paper)
        revision/figures/tables/*_r2.tex                 table bodies
        revision/figures/numbers_round2.tex              \\newcommand macros (prefix \\Rtwo)
        revision/figures/figures_report_round2.md        what each figure/table shows + the numbers

    python analysis/make_figures_round2.py            # run from revision

Normalized gap: (y - y*) / (y_rand - y*), y* = best configuration found on the
instance by any run (all implementations and the long reference runs).  Times
exclude CUDA-graph capture and Triton compilation.  "Time to reach": median time
at the first budget whose median gap is at or below the target (as in
analysis_round2.md, section C3).
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

INK, INK2, GRID = "#0b0b0b", "#52514e", "#d9d8d3"
plt.rcParams.update({
    "font.size": 8, "font.family": "serif", "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.5, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 1.4, "lines.markersize": 4.5, "legend.fontsize": 6.5,
    "legend.frameon": False, "figure.dpi": 150, "pdf.fonttype": 42})
W1, W2 = 3.5, 7.16
IMPL = {"eager": ("#9a9890", ":"), "graph": ("#eda100", "--"), "fused": ("#2a78d6", "-")}
METH = {"MPR": ("#eb6834", "^"), "SR": ("#1baf7a", "s"), "MPR+SR": ("#2a78d6", "o")}
FLOOR = 1e-4

NUM, REPORT = {}, []
OUT = None


def num(name, value, fmt="{:.2f}"):
    NUM[name] = value if isinstance(value, str) else fmt.format(value)
    return NUM[name]


def rep(*lines):
    REPORT.extend(lines)


def load(dirs, pattern):
    files = []
    for d in dirs:
        files += sorted(glob.glob(os.path.join(d, pattern)))
    out = []
    for f in files:
        e = pd.read_csv(f)
        e["src"] = os.path.basename(f)
        out.append(e)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def dev_label(hw):
    hw = str(hw)
    return "GH200" if "GH200" in hw else ("RTX PRO 6000" if "RTX" in hw else hw)


def save(fig, name):
    fig.savefig(os.path.join(OUT, "figs", name + ".pdf"))
    fig.savefig(os.path.join(OUT, "png", name + ".png"), dpi=200)
    plt.close(fig)
    print("  fig", name)


def tex_write(fname, lines):
    with open(os.path.join(OUT, "tables", fname), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("  table", fname)


def ms(v):
    return f"{1e3 * v:.1f}" if v < 0.1 else f"{1e3 * v:.0f}"


# ============================================================ implementations
def scaling(R, R3):
    d = pd.concat([load([R], "r9_scaling_r9s2_*.csv"), load([R3], "r9_scaling_r9s2_*.csv")], ignore_index=True)
    d["dev"] = d.hw.map(dev_label)
    t = d[d.op.isin(["mpr_T300", "sr_sweep"])].pivot_table(index=["dev", "N"], columns=["op", "impl"],
                                                            values="time_s")
    k = d[d.op.str.startswith("kernels")].pivot_table(index="dev", columns=["op", "impl"], values="kernels",
                                                      aggfunc="median")
    agree = d[d.op.isin(["mpr_T300", "sr_sweep"])].agree_eager.min()

    fig, ax = plt.subplots(1, 2, figsize=(W2, 2.3), sharey=True)
    for j, (op, title) in enumerate((("mpr_T300", "MPR relaxation, $T=300$"), ("sr_sweep", "one SR sweep"))):
        for dev, mk_ls in (("RTX PRO 6000", "-"), ("GH200", "--")):
            if dev not in t.index.get_level_values(0):
                continue
            g = t.loc[dev]
            for impl in ("eager", "graph", "fused"):
                c, _ = IMPL[impl]
                ax[j].loglog(g.index, g[(op, impl)], mk_ls, color=c, marker="o" if dev.startswith("RTX") else "s",
                             mfc="white" if dev == "GH200" else c,
                             label=f"{impl}, {dev}")
        ax[j].set_title(title, fontsize=7.5)
        ax[j].set_xlabel("$N$")
    ax[0].set_ylabel("time (s)")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=6, loc="upper center", fontsize=6, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.9))
    save(fig, "impl_timing_r2")

    lines = []
    for dev in ("RTX PRO 6000", "GH200"):
        if dev not in t.index.get_level_values(0):
            continue
        g = t.loc[dev]
        for N, r in g.iterrows():
            lines.append(f"{dev} & {N} & " + " & ".join(ms(r[("mpr_T300", i)]) for i in ("eager", "graph", "fused"))
                         + " & " + " & ".join(ms(r[("sr_sweep", i)]) for i in ("eager", "graph", "fused"))
                         + f" & {r[('mpr_T300', 'fused')] / r[('sr_sweep', 'fused')]:.1f} \\\\")
    tex_write("impl_timing_r2.tex", lines)

    g = t.loc["RTX PRO 6000"]
    for N, tag in ((2025, "Mid"), (65536, "Big"), (1024, "Small")):
        num(f"RtwoMPReager{tag}", 1e3 * g.loc[N, ("mpr_T300", "eager")], "{:.0f}")
        num(f"RtwoMPRgraph{tag}", 1e3 * g.loc[N, ("mpr_T300", "graph")], "{:.0f}")
        num(f"RtwoMPRfused{tag}", 1e3 * g.loc[N, ("mpr_T300", "fused")], "{:.1f}" if N < 65536 else "{:.0f}")
        num(f"RtwoSReager{tag}", 1e3 * g.loc[N, ("sr_sweep", "eager")], "{:.0f}")
        num(f"RtwoSRgraph{tag}", 1e3 * g.loc[N, ("sr_sweep", "graph")], "{:.0f}")
        num(f"RtwoSRfused{tag}", 1e3 * g.loc[N, ("sr_sweep", "fused")], "{:.1f}" if N < 65536 else "{:.0f}")
        num(f"RtwoSweepsPerRelax{tag}", g.loc[N, ("mpr_T300", "fused")] / g.loc[N, ("sr_sweep", "fused")], "{:.1f}")
    num("RtwoSRfusedSpeedupMid", g.loc[2025, ("sr_sweep", "eager")] / g.loc[2025, ("sr_sweep", "fused")], "{:.0f}")
    num("RtwoMPRfusedSpeedupMid", g.loc[2025, ("mpr_T300", "eager")] / g.loc[2025, ("mpr_T300", "fused")], "{:.0f}")
    kr = k.loc["RTX PRO 6000"]
    num("RtwoKernMPReager", kr[("kernels_per_mpr_iter", "eager")], "{:.0f}")
    num("RtwoKernMPRfused", kr[("kernels_per_mpr_iter", "fused")], "{:.0f}")
    num("RtwoKernSRelem", kr[("kernels_per_sr_element", "eager")], "{:.0f}")
    num("RtwoKernSRfused", kr[("kernels_per_sr_sweep", "fused")], "{:.0f}")
    rep("## Fig. impl_timing_r2, Table impl_timing_r2.tex (R1-4, R2-M9)", "",
        "RIS instance of e5 (M=192), practical 3-bit codebook, P=64, complex64. Left: one MPR relaxation (T=300); "
        "right: one SR sweep; eager (paper), CUDA graph and fused (Triton) implementations; RTX PRO 6000 (filled, "
        "solid) and GH200 (open, dashed). Table columns: device, N, MPR eager/graph/fused (ms), SR sweep "
        "eager/graph/fused (ms), fused SR sweeps per fused relaxation.", "",
        f"All implementations return the eager states (smallest agreement {agree:.3f}).", "",
        t.round(5).to_string(), "", "GPU operations (profiler):", "", k.to_string(), "")


# ============================================================ anytime
def load_anytime(R, R3):
    d = pd.concat([load([R], "r9_anytime_*.csv"), load([R3], "r9_anytime_*.csv")], ignore_index=True)
    d["dev"] = d.hw.map(dev_label)
    inst = ["dev", "scenario", "N", "K", "seed"]
    yb = d.groupby(inst).y.transform("min")
    d["gap"] = ((d.y - yb) / (d.y_rand - yb)).clip(lower=0)
    d["curve"] = d.method + " [" + d.impl + "]"
    return d


def curve(g, name):
    c = g[g.curve == name].groupby("budget").agg(t=("time_s", "median"), g=("gap", "median"),
                                                  lo=("gap", lambda s: s.quantile(.25)),
                                                  hi=("gap", lambda s: s.quantile(.75)))
    return c.sort_index()


def time_to(c, target):
    ok = c[c.g <= target]
    return (np.nan, np.nan) if ok.empty else (ok.t.iloc[0], ok.index[0])


def anytime(d):
    panels = (("RTX PRO 6000", "array", 2025, 3, "array, ideal 3-bit, $N=2025$"),
              ("RTX PRO 6000", "ris_practical", 2025, 3, "RIS, practical 3-bit, $N=2025$"),
              ("RTX PRO 6000", "ris_practical", 65536, 3, "RIS, practical 3-bit, $N=65536$"))
    fig, ax = plt.subplots(1, 3, figsize=(W2, 2.4))
    show = (("MPR [fused]", "MPR, fused", METH["MPR"][0], "^", "-", 1.0),
            ("SR [fused]", "SR, fused", METH["SR"][0], "s", "-", 1.0),
            ("MPR+SR [fused]", "MPR ($T=100$) + SR, fused", METH["MPR+SR"][0], "o", "-", 1.0),
            ("MPR [eager]", "MPR, eager", METH["MPR"][0], "^", ":", 0.45),
            ("SR [eager]", "SR, eager", METH["SR"][0], "s", ":", 0.45))
    for j, (dev, sc, N, K, title) in enumerate(panels):
        g = d[(d.dev == dev) & (d.scenario == sc) & (d.N == N) & (d.K == K)]
        for name, lab, c, mk, ls, al in show:
            cv = curve(g, name)
            if cv.empty:
                continue
            ax[j].plot(cv.t, np.maximum(1e3 * cv.g, FLOOR), ls, color=c, marker=mk, alpha=al, label=lab,
                       markersize=3.5)
            if al == 1.0:
                ax[j].fill_between(cv.t, np.maximum(1e3 * cv.lo, FLOOR), np.maximum(1e3 * cv.hi, FLOOR), color=c,
                                   alpha=0.12, lw=0)
        ax[j].set_xscale("log")
        ax[j].set_yscale("log")
        ax[j].set_title(title, fontsize=7.5)
        ax[j].set_xlabel("wall-clock time (s)")
    ax[0].set_ylabel(r"median normalized gap ($10^{-3}$)")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=5, loc="upper center", fontsize=6, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.9))
    save(fig, "anytime_fused_r2")

    # time to reach the median gap of MPR (T=300), all groups
    rows = []
    for (dev, sc, N, K), g in d.groupby(["dev", "scenario", "N", "K"]):
        mp = {i: curve(g, f"MPR [{i}]") for i in ("eager", "graph", "fused")}
        if 300 not in mp["eager"].index:
            continue
        target = mp["eager"].loc[300].g
        r = dict(dev=dev, scenario=sc, N=N, K=K, n=g.seed.nunique(), target=target)
        for i in ("eager", "graph", "fused"):
            sr = curve(g, f"SR [{i}]")
            ts, sw = time_to(sr, target)
            tm = mp[i].loc[300].t if 300 in mp[i].index else np.nan
            tmf, tf = time_to(mp[i], target) if not mp[i].empty else (np.nan, np.nan)
            r[f"t_MPR_{i}"] = tm
            r[f"t_SR_{i}"] = ts
            r[f"sw_SR_{i}"] = sw
            r[f"ratio_{i}"] = ts / tm
            r[f"T_first_{i}"] = tf
            r[f"ratio_first_{i}"] = ts / tmf
        rows.append(r)
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(OUT, "tables", "time_to_target_r2.csv"), index=False)

    # figure: ratio vs N (RIS, K=3, RTX)
    fig, axx = plt.subplots(figsize=(W1, 2.9))
    for sc, mk, lab in (("ris_practical", "o", "practical"), ("ris_lut", "s", "measured LUT")):
        e = T[(T.dev == "RTX PRO 6000") & (T.scenario == sc) & (T.K == 3)].sort_values("N")
        for i in ("eager", "graph", "fused"):
            c, ls = IMPL[i]
            axx.loglog(e.N, e[f"ratio_{i}"], ls, color=c, marker=mk, mfc="white" if sc == "ris_lut" else c,
                       label=f"{i}, {lab}")
    axx.axhline(1.0, color=INK, lw=0.7)
    Ns = sorted(T[(T.dev == "RTX PRO 6000") & (T.scenario != "array")].N.unique())
    axx.set_xticks(Ns)
    axx.set_xticklabels([str(n) for n in Ns])
    axx.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    axx.set_xlabel("$N$")
    axx.set_ylabel("SR time / MPR time\n(same median gap)")
    h, l = axx.get_legend_handles_labels()
    fig.legend(h, l, ncol=2, loc="lower center", fontsize=5.8, bbox_to_anchor=(0.55, 0.0))
    fig.tight_layout(pad=0.3, rect=(0, 0.2, 1, 1))
    save(fig, "speed_ratio_vs_N_r2")

    lines = []
    for _, r in T.sort_values(["dev", "scenario", "K", "N"]).iterrows():
        sc = {"array": "array", "ris_practical": "RIS, practical", "ris_lut": "RIS, measured LUT"}[r.scenario]
        f1 = f"{r.ratio_fused:.2f}"
        if r.ratio_first_fused > r.ratio_fused * 1.01:
            f1 += f" ({r.ratio_first_fused:.2f})"
        lines.append(f"{r.dev} & {sc} & {r.N} & {r.K} & {r.ratio_eager:.1f} & {r.ratio_graph:.1f} & {f1} & "
                     f"{int(r.sw_SR_fused) if not np.isnan(r.sw_SR_fused) else '--'} \\\\")
    tex_write("time_to_target_r2.tex", lines)

    rtx = T[T.dev == "RTX PRO 6000"]
    small = rtx[rtx.N <= 4096]
    num("RtwoRatioEagerMin", rtx.ratio_eager.min(), "{:.0f}")
    num("RtwoRatioEagerMax", rtx.ratio_eager.max(), "{:.0f}")
    num("RtwoRatioEagerMidMin", rtx[rtx.N == 2025].ratio_eager.min(), "{:.0f}")
    num("RtwoRatioEagerMidMax", rtx[rtx.N == 2025].ratio_eager.max(), "{:.0f}")
    num("RtwoRatioGraphMin", rtx.ratio_graph.min(), "{:.0f}")
    num("RtwoRatioGraphMax", rtx.ratio_graph.max(), "{:.0f}")
    num("RtwoRatioFusedSmallMin", small.ratio_fused.min())
    num("RtwoRatioFusedSmallMax", small.ratio_fused.max())
    for N, tag in ((16384, "Sixteen"), (65536, "Big")):
        e = rtx[rtx.N == N]
        num(f"RtwoRatioFused{tag}Min", e.ratio_fused.min(), "{:.1f}")
        num(f"RtwoRatioFused{tag}Max", e.ratio_fused.max(), "{:.1f}")
    a12 = rtx[(rtx.scenario == "array") & (rtx.K <= 2)]
    num("RtwoRatioFusedArrLowKMin", a12.ratio_first_fused.min(), "{:.1f}")
    num("RtwoRatioFusedArrLowKMax", a12.ratio_first_fused.max(), "{:.1f}")
    num("RtwoSweepsMin", rtx.sw_SR_fused.min(), "{:.0f}")
    num("RtwoSweepsMax", rtx.sw_SR_fused.max(), "{:.0f}")
    gh = T[(T.dev == "GH200")]
    if not gh.empty:
        num("RtwoRatioFusedGhMin", gh.ratio_fused.min())
        num("RtwoRatioFusedGhMax", gh.ratio_fused.max())
    rep("## Fig. anytime_fused_r2 (R1-1, R1-4, R2-M6)", "",
        "Median normalized gap against wall-clock time, RTX PRO 6000. Solid: fused implementations; dotted: the "
        "paper's eager implementations. MPR: T = 10 ... 600 (25 ... 600 at N=65536); SR: 1 ... 30 sweeps; MPR+SR: "
        "T=100 followed by 1 ... 20 sweeps. Bands: interquartile range.", "",
        "## Fig. speed_ratio_vs_N_r2, Table time_to_target_r2.tex", "",
        "SR time to reach the median gap of the T=300 relaxation, divided by the time of that relaxation, with both "
        "solvers in the same implementation. Table columns: device, scenario, N, K, ratio eager, graph, fused "
        "(in brackets: against the first MPR budget that reaches the target, if earlier than T=300), fused SR "
        "sweeps needed.", "",
        T[["dev", "scenario", "N", "K", "n", "ratio_eager", "ratio_graph", "ratio_fused", "ratio_first_fused",
           "sw_SR_fused", "t_MPR_fused", "t_SR_fused"]].round(3).to_string(index=False), "")

    # quality at matched sweeps (fused)
    rows = []
    for (dev, sc, N, K), g in d.groupby(["dev", "scenario", "N", "K"]):
        a = g[(g.curve == "SR [fused]") & (g.budget == 10)]
        b = g[(g.curve == "MPR+SR [fused]") & (g.budget == 10)]
        if a.empty or b.empty:
            continue
        rows.append(dict(dev=dev, scenario=sc, N=N, K=K, sr=1e3 * a.gap.mean(), mprsr=1e3 * b.gap.mean(),
                         t_sr=a.time_s.median(), t_mprsr=b.time_s.median()))
    Q = pd.DataFrame(rows)
    lines = []
    for _, r in Q.sort_values(["dev", "scenario", "K", "N"]).iterrows():
        sc = {"array": "array", "ris_practical": "RIS, practical", "ris_lut": "RIS, measured LUT"}[r.scenario]
        lines.append(f"{r.dev} & {sc} & {r.N} & {r.K} & {r.sr:.2g} & {r.mprsr:.2g} & {ms(r.t_sr)} & {ms(r.t_mprsr)} \\\\")
    tex_write("quality_fused_r2.tex", lines)
    better = (Q.mprsr < Q.sr * 0.98).sum()
    num("RtwoQualBetter", f"{better}")
    num("RtwoQualCases", f"{len(Q)}")
    rep("## Table quality_fused_r2.tex", "",
        "Mean normalized gap (x1e-3) after 10 fused SR sweeps from random starts and from the rounded relaxation "
        "(T=100), with median times (ms).", "", Q.round(4).to_string(index=False), "",
        f"MPR+SR lower in {better} of {len(Q)} groups.", "")


# ============================================================ exact reference
def exact(R, R3):
    c = load([R], "r10_check_*.csv")
    L = pd.concat([load([R], "r10_large_*.csv"), load([R3], "r10_large_*.csv")], ignore_index=True)
    m = L[L.method != "exact"].copy()
    m["method"] = m.method.str.replace("[fused]", "", regex=False)
    t = m.groupby(["N", "method"]).agg(loss_max=("loss_dB", "max"), within=("loss_dB", lambda x: (x <= 1e-4).mean()),
                                       n=("loss_dB", "size"))
    ex = L[L.method == "exact"].groupby("N").t_exact_s.agg(["min", "max"])
    lines = []
    for N in sorted(m.N.unique()):
        cells = []
        for meth in ("CQ", "CQ+SR", "SR", "MPR", "MPR+SR"):
            if (N, meth) in t.index:
                r = t.loc[(N, meth)]
                cells.append(f"{r.loss_max:.2g} & {100 * r.within:.0f}")
            else:
                cells.append("-- & --")
        lines.append(f"{N} & " + " & ".join(cells) + f" & {ex.loc[N, 'min']:.2g}--{ex.loc[N, 'max']:.2g} \\\\")
    tex_write("exact_large_r2.tex", lines)
    num("RtwoExactChecks", f"{len(c)}")
    num("RtwoExactMaxRel", c.rel_diff.abs().max(), "{:.1e}")
    for N, tag in ((16384, "Sixteen"), (65536, "Big"), (262144, "Huge")):
        e = t.xs(N, level="N")
        ref = e.drop(index=[x for x in ("CQ", "MPR") if x in e.index])
        num(f"RtwoExactRefinedMax{tag}", ref.loss_max.max(), "{:.2g}")
        num(f"RtwoExactTimeMin{tag}", ex.loc[N, "min"], "{:.2g}")
        num(f"RtwoExactTimeMax{tag}", ex.loc[N, "max"], "{:.2g}")
    cq = m[(m.method == "CQ") & (m.codebook != "ideal")].loss_dB
    num("RtwoExactCQMin", cq.min(), "{:.2f}")
    num("RtwoExactCQMax", cq.max(), "{:.1f}")
    rep("## Table exact_large_r2.tex (R2-M11, R1-3)", "",
        "Single receiver (e11 instances), codebooks ideal 3-bit, practical 3- and 5-bit, measured 3-bit LUT, "
        "measured 4-bit at 4 GHz. Per N: largest loss to the exact optimum (dB) and share (%) of cases within 1e-4 dB "
        "for CQ, CQ+SR, SR, MPR, MPR+SR (at 262144 SR and MPR+SR use the fused sweep, at 16384 and 65536 both "
        "implementations give the same states), and the range of times of the exact sweep (s).", "",
        f"Check against the paper's sweep: {len(c)} instance-codebook pairs, largest relative difference "
        f"{c.rel_diff.abs().max():.1e}, identical optimal state in {100 * c.same_state.mean():.0f}%.", "",
        t.round(5).to_string(), "", ex.to_string(), "")


# ============================================================ gap reference, enumeration
def reference(R, R3):
    d = load([R], "r11_refstab_*.csv")
    inst = ["scenario", "K", "seed"]
    paper = d[d.method.isin(["SR", "MPR", "MPR+SR"])].groupby(inst).y.min()
    allr = d.groupby(inst).y.min()
    yr = d.groupby(inst).y_rand.first()
    shift = (paper - allr) / (yr - allr)
    s = shift.groupby(level=["scenario", "K"]).agg(["median", "max"])
    imp = ((paper - allr) > 1e-9 * allr.abs()).groupby(level=["scenario", "K"]).mean()
    lines = [f"{sc} & {K} & {100 * imp.loc[(sc, K)]:.0f} & {s.loc[(sc, K), 'median']:.1e} & "
             f"{s.loc[(sc, K), 'max']:.1e} \\\\" for sc, K in s.index]
    tex_write("refstab_r2.tex", lines)
    num("RtwoRefArrMax", shift.xs("array", level="scenario").max(), "{:.1e}")
    num("RtwoRefRisMedMin", s.xs("ris").loc[:, "median"].min(), "{:.0e}")
    num("RtwoRefRisMedMax", s.xs("ris").loc[:, "median"].max(), "{:.0e}")
    num("RtwoRefRisMax", shift.xs("ris", level="scenario").max(), "{:.1e}")
    num("RtwoRefRisImpMin", 100 * imp.xs("ris").min(), "{:.0f}")
    num("RtwoRefRisImpMax", 100 * imp.xs("ris").max(), "{:.0f}")
    rep("## Table refstab_r2.tex (R1-3)", "",
        "45x45, 20 instances per K. Columns: scenario, K, share (%) of instances in which the long searches improve "
        "the reference, median and largest shift of the reference in normalized-gap units.", "", s.to_string(), "",
        imp.to_string(), "")

    e = load([R3], "r5_exhaustive_*.csv")
    e = e[e.bits >= 27]
    key = ["scenario", "codebook", "Nx", "Ny", "K", "seed"]
    best = e.groupby(key).gap_true.min()
    hit = e.groupby(["scenario", "codebook", "Nx", "Ny", "K", "method"]).hit.mean().unstack("method")
    cases = (best <= 1e-12).groupby(level=["scenario", "codebook", "Nx", "Ny", "K"]).agg(["sum", "count"])
    lines = []
    for idx, r in cases.iterrows():
        sc, cb, nx, ny, K = idx
        h = hit.loc[idx]
        lines.append(f"{sc} & {cb} & ${nx}\\times{ny}$ & {K} & {nx * ny * K} & {int(r['sum'])}/{int(r['count'])} & "
                     f"{100 * h['MPR+SR']:.0f} & {100 * h['SR']:.0f} & {100 * h['CQ+SR']:.0f} & "
                     f"{100 * h['SMR+SR']:.0f} \\\\")
    tex_write("exhaustive28_r2.tex", lines)
    num("RtwoExhOk", f"{int((best <= 1e-12).sum())}")
    num("RtwoExhCases", f"{len(best)}")
    num("RtwoExhMaxGap", best.max(), "{:.3f}")
    num("RtwoExhMPRSRMin", 100 * hit["MPR+SR"].min(), "{:.0f}")
    num("RtwoExhMPRSRMax", 100 * hit["MPR+SR"].max(), "{:.0f}")
    num("RtwoExhSRMin", 100 * hit["SR"].min(), "{:.0f}")
    num("RtwoExhSRMax", 100 * hit["SR"].max(), "{:.0f}")
    rep("## Table exhaustive28_r2.tex (R1-3)", "",
        "27-28 control bits, 50 instances per case; columns as exhaustive.tex of the first round.", "",
        cases.to_string(), "", (100 * hit).round(0).to_string(), "")


# ============================================================ other experiments (numbers only)
def others(R, R3):
    w = load([R], "r13_warmstart_*.csv")
    w = w[w.frame >= 1]
    key = ["seed", "speed_kmh", "frame"]
    o = w[w.method == "oracle"].set_index(key).user_mean_dB_next.rename("o")
    w = w.join(o, on=key)
    w["d"] = w.user_mean_dB_next - w.o
    s = w.groupby(["speed_kmh", "method"]).agg(d=("d", "median"), t=("time_s", "median"))
    for v, tag in ((3.0, "Slow"), (30.0, "Fast")):
        num(f"RtwoWarmStatic{tag}", -s.loc[(v, "static"), "d"], "{:.2f}" if v < 10 else "{:.0f}")
        num(f"RtwoWarmColdSR{tag}", -s.loc[(v, "cold-MPR+SR2"), "d"], "{:.4f}")
        num(f"RtwoWarmSRone{tag}", -s.loc[(v, "warm-SR1[fused]"), "d"], "{:.3f}")
    num("RtwoWarmColdSRtime", 1e3 * s.loc[(3.0, "cold-MPR+SR2"), "t"], "{:.0f}")
    num("RtwoWarmSRonetime", 1e3 * s.loc[(3.0, "warm-SR1[fused]"), "t"], "{:.1f}")
    rep("## Moving channel (r13): median loss of next-frame mean user power to the oracle (dB), time (s)", "",
        s.round(4).to_string(), "")

    cp = load([R], "r14_coupling_*.csv")
    inst = ["K", "seed", "c"]
    cp["d"] = cp.user_mean_dB - cp.groupby(inst).user_mean_dB.transform("max")
    cp["perr"] = cp.user_mean_dB_uncoupled_model - cp.user_mean_dB
    s = cp.groupby(["c", "method"]).agg(d=("d", "median"), dmin=("d", "min"), perr=("perr", "median"))
    num("RtwoCoupNomLossMax", -s.loc[(0.2, "nominal"), "d"], "{:.2f}")
    num("RtwoCoupNomLossWorst", -s.loc[(0.2, "nominal"), "dmin"], "{:.2f}")
    num("RtwoCoupPredErrMin", abs(s.loc[(0.02, "nominal"), "perr"]), "{:.2f}")
    num("RtwoCoupPredErrMax", abs(s.loc[(0.2, "nominal"), "perr"]), "{:.2f}")
    rep("## Coupling (r14): user power minus best method (dB), prediction error of the uncoupled model (dB)", "",
        s.round(4).to_string(), "")

    ce = load([R], "r15_codebook_error_*.csv")
    key = ["N", "codebook", "seed", "error", "phase_std_deg", "amp_std"]
    o = ce[ce.method == "oracle"].set_index(key).user_mean_dB.rename("o")
    ce = ce.join(o, on=key)
    ce["loss"] = ce.o - ce.user_mean_dB
    s = ce[ce.method != "oracle"].groupby(["codebook", "phase_std_deg", "method"]).loss.median().unstack("method")
    direct = s[["MPR", "MPR+SR", "SR", "CQ+SR"]]
    for ph, tag in ((2.0, "Two"), (5.0, "Five"), (10.0, "Ten")):
        v = direct.xs(ph, level="phase_std_deg")
        num(f"RtwoErr{tag}Min", v.values.min(), "{:.2f}")
        num(f"RtwoErr{tag}Max", v.values.max(), "{:.2f}")
    rep("## Table errors (r15): median loss to the oracle design (dB)", "", s.round(3).to_string(), "")


def main():
    global OUT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=os.path.join(ROOT, "results"))
    ap.add_argument("--results_pu3", default=os.path.join(ROOT, "results_pu3"))
    ap.add_argument("--out", default=os.path.join(ROOT, "figures"))
    a = ap.parse_args()
    OUT = a.out
    for s in ("figs", "png", "tables"):
        os.makedirs(os.path.join(OUT, s), exist_ok=True)
    R, R3 = a.results, a.results_pu3
    rep("# Figures, tables and numbers of the second revision round", "",
        "Generated by analysis/make_figures_round2.py. Figures: figs/*_r2.pdf (previews png/*_r2.png); tables: "
        "tables/*_r2.tex; macros: numbers_round2.tex.", "")
    scaling(R, R3)
    anytime(load_anytime(R, R3))
    exact(R, R3)
    reference(R, R3)
    others(R, R3)
    with open(os.path.join(OUT, "numbers_round2.tex"), "w") as f:
        f.write("% generated by revision/analysis/make_figures_round2.py -- do not edit by hand\n")
        for k in sorted(NUM):
            f.write(f"\\newcommand{{\\{k}}}{{{NUM[k]}}}\n")
    rep("## All macros", "", *[f"- `\\{k}` = {NUM[k]}" for k in sorted(NUM)], "")
    with open(os.path.join(OUT, "figures_report_round2.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(REPORT))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
