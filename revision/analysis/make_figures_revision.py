"""Revised figures, tables and numbers for the revised paper.

Inputs  revision/results, revision/results_pu3     (revision runs)
        ../results              (archived results of the submitted paper)
Outputs revision/figures/figs/*.pdf      figures (same style as the paper)
        revision/figures/png/*.png       previews
        revision/figures/tables/*.tex    table bodies
        revision/figures/numbers_revision.tex   \\newcommand macros for the new numbers
        revision/figures/figures_report.md     what each figure/table shows + the numbers

    python revision/analysis/make_figures_revision.py [--archive DIR] [--out DIR]

Needs numpy, pandas and matplotlib.  Normalized gap: (y - y*)/(mean y_rand - y*),
y* = best found by any method on the instance (archived and new runs together).
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))       # revision/analysis
ROOT = os.path.dirname(HERE)                             # revision

INK, INK2, GRID = "#0b0b0b", "#52514e", "#d9d8d3"
plt.rcParams.update({
    "font.size": 8, "font.family": "serif", "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.5, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 1.4, "lines.markersize": 4.5, "legend.fontsize": 6.5,
    "legend.frameon": False, "figure.dpi": 150, "pdf.fonttype": 42})
W1, W2 = 3.5, 7.16
STYLE = {"MPR+SR": ("#2a78d6", "o", "-"), "MPR": ("#eb6834", "^", "-"),
         "SR": ("#1baf7a", "s", "--"), "CQ+SR": ("#eda100", "D", "--"),
         "CQ": ("#e87ba4", "x", ":"), "GA": ("#008300", "v", ":"),
         "MO": ("#4a3aa7", "P", ":"), "MO+SR": ("#e34948", "*", "--"),
         "MPR+SR-dedup": ("#0d3b78", "p", "-"),
         "SMR": ("#8c564b", "<", "-."), "SMR+SR": ("#5b3a29", ">", "-."),
         "GA-T": ("#008300", "v", "--"), "GA-T+SR": ("#66a61e", "^", "--"),
         "ideal-design": ("#52514e", "h", "-."), "ideal-rot": ("#9a9890", "H", "-."),
         "ideal-design-excl": ("#7f7f7f", "d", ":"), "ideal-rot-excl": ("#b0aea6", "d", ":"),
         "CQ-excl": ("#c45a85", "x", "--")}
ORDER = ["CQ", "CQ+SR", "CQ-excl", "MO", "MO+SR", "GA", "GA-T", "GA-T+SR", "SR", "SMR", "SMR+SR",
         "MPR", "MPR+SR", "MPR+SR-dedup", "ideal-design", "ideal-rot", "ideal-design-excl", "ideal-rot-excl"]
PAPER = ["CQ", "CQ+SR", "MO", "MO+SR", "GA", "SR", "MPR", "MPR+SR"]
FLOOR = 1e-4

NUM, REPORT = {}, []
OUT = None


def num(name, value, fmt="{:.2f}"):
    NUM[name] = value if isinstance(value, str) else fmt.format(value)
    return NUM[name]


def rep(*lines):
    REPORT.extend(lines)


def style(m):
    return STYLE.get(m, (INK2, "o", "-"))


def ordered(ms):
    s = set(ms)
    return [m for m in ORDER if m in s] + sorted(m for m in s if m not in ORDER)


def load(dirs, pattern):
    files = []
    for d in dirs:
        files += sorted(glob.glob(os.path.join(d, pattern)))
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True) if files else None


def gap(df, keys):
    df = df.copy()
    b = df.groupby(keys)["y"].transform("min")
    df["gap"] = ((df["y"] - b) / (df["y_rand"] - b)).clip(lower=0)
    return df


def save(fig, name):
    if not fig.legends:
        fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(OUT, "figs", name + ".pdf"))
    fig.savefig(os.path.join(OUT, "png", name + ".png"), dpi=200)
    plt.close(fig)
    print("  fig", name)


def time_to_reach(curve, target):
    c = curve.sort_values("t")
    t, g = c.t.values, np.maximum(c.g.values, 1e-12)
    if g[0] <= target:
        return t[0]
    for i in range(1, len(t)):
        if g[i] <= target:
            f = (np.log(target) - np.log(g[i - 1])) / (np.log(g[i]) - np.log(g[i - 1]))
            return float(np.exp(np.log(t[i - 1]) + f * (np.log(t[i]) - np.log(t[i - 1]))))
    return np.nan


def merged(A, R, arch_name, new_pat, keys, cols, sub="main"):
    """archived paper results + new rows; reruns of archived methods get a '*'."""
    arch = load([os.path.join(A, sub)], arch_name)
    new = load([R], new_pat).copy()
    rerun = new.method.isin(arch.method.unique())
    new.loc[rerun, "method"] = new.loc[rerun, "method"] + "*"
    arch = arch[arch.seed.isin(new.seed.unique())]
    c = [k for k in cols if k in arch.columns and k in new.columns]
    return gap(pd.concat([arch[c], new[c]], ignore_index=True), keys), new


def legend_top(fig, ax, ncol=None, y=1.0):
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, ncol=ncol or len(l), loc="upper center", fontsize=6, bbox_to_anchor=(0.5, y))


# ===================================================================== R2-M1: gradient cost
def fig_scaling(R, R3):
    g = pd.read_csv(os.path.join(R, "r1_grad_r1_gpu.csv"))
    d = g[(g.K == 5) & (g.P == 64)].sort_values("N")
    fig, ax = plt.subplots(1, 3, figsize=(W2, 2.3))
    lines = (("cf", "closed form", "#2a78d6", "o", "-"),
             ("adf", "AD, factorized computation", "#eb6834", "^", "--"),
             ("adt", "AD, term-wise (submitted version)", INK2, "s", ":"))
    for key, lab, c, mk, ls in lines:
        e = d[d[f"t_{key}_ms"].notna()]
        ax[0].loglog(e.N, e[f"t_{key}_ms"], ls, color=c, marker=mk, label=lab)
        e = d[d[f"mem_{key}_MB"].notna()]
        ax[1].loglog(e.N, e[f"mem_{key}_MB"], ls, color=c, marker=mk)
    e = d[d.t_relax_cf_s.notna()]
    ax[2].loglog(e.N, e.t_relax_cf_s, "-", color="#2a78d6", marker="o", label="relaxation, closed form")
    ax[2].loglog(e.N, e.t_relax_adf_s, "--", color="#eb6834", marker="^", label="relaxation, AD")
    ax[2].loglog(e.N, e.t_sr_sweep_s, "-.", color="#1baf7a", marker="s", label="SR, one sweep")
    ax[0].set_ylabel("time per evaluation (ms)"); ax[0].set_title("(a) gradient", fontsize=7.5)
    ax[1].set_ylabel("extra GPU memory (MiB)"); ax[1].set_title("(b) memory per evaluation", fontsize=7.5)
    ax[2].set_ylabel("time (s)"); ax[2].set_title("(c) relaxation ($T=300$) and SR", fontsize=7.5)
    for a in ax:
        a.set_xlabel("elements $N$")
    ax[2].legend(fontsize=5.5, loc="upper left")
    legend_top(fig, ax[0])
    fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.88))
    save(fig, "scaling_rev")

    # ratio AD(factorized)/closed form on every device
    fig, a = plt.subplots(figsize=(W1, 2.2))
    srcs = [(R, "r1_grad_r1_gpu.csv", "RTX PRO 6000", "#2a78d6", "o"),
            (R3, "r1_grad_gh200.csv", "GH200", "#eb6834", "^"),
            (R, "r1_grad_r1_cpu8.csv", "x86, 8 threads", "#1baf7a", "s"),
            (R3, "r1_grad_gh200_cpu8.csv", "Grace (ARM), 8 threads", "#4a3aa7", "D")]
    for d0, f, lab, c, mk in srcs:
        p = os.path.join(d0, f)
        if not os.path.exists(p):
            continue
        e = pd.read_csv(p)
        for K, ls in ((5, "-"), (3, "--")):
            s = e[(e.K == K) & (e.P == 64)].sort_values("N")
            a.semilogx(s.N, s.t_adf_ms / s.t_cf_ms, ls, color=c, marker=mk, ms=3,
                       label=f"{lab}" if K == 5 else None)
    a.axhline(1, color=INK2, lw=0.6)
    a.set_xlabel("elements $N$"); a.set_ylabel("time ratio AD / closed form")
    a.set_title("$P=64$; solid $K=5$, dashed $K=3$", fontsize=7)
    a.legend(fontsize=5.5)
    save(fig, "scaling_devices")

    # numbers
    small, big64 = g[g.N <= 4096], g[(g.N >= 16384) & (g.P == 64)]
    r_s, r_b = small.t_adf_ms / small.t_cf_ms, big64.t_adf_ms / big64.t_cf_ms
    num("RevGradCfMin", small.t_cf_ms.min()); num("RevGradCfMax", small.t_cf_ms.max())
    num("RevGradAdfMin", small.t_adf_ms.min()); num("RevGradAdfMax", small.t_adf_ms.max())
    num("RevRatioSmallMin", r_s.min(), "{:.1f}"); num("RevRatioSmallMax", r_s.max(), "{:.1f}")
    num("RevRatioBigMin", r_b.min(), "{:.1f}"); num("RevRatioBigMax", r_b.max(), "{:.1f}")
    num("RevAdtKthree", small[small.K == 3].t_adt_ms.median(), "{:.1f}")
    num("RevAdtKfive", small[small.K == 5].t_adt_ms.median(), "{:.1f}")
    t = g[(g.K == 5) & (g.P == 64)].set_index("N")
    Nb = int(t.index.max())
    num("RevNbig", f"{Nb}")
    num("RevCfNbig", t.loc[Nb, "t_cf_ms"], "{:.1f}"); num("RevAdfNbig", t.loc[Nb, "t_adf_ms"], "{:.1f}")
    num("RevMemCfNbig", t.loc[Nb, "mem_cf_MB"] / 1024, "{:.1f}"); num("RevMemAdfNbig", t.loc[Nb, "mem_adf_MB"] / 1024, "{:.1f}")
    m64 = g[g.P == 64]
    less = 100 * (1 - m64.mem_cf_MB / m64.mem_adf_MB)
    num("RevMemLessMin", less.min(), "{:.0f}"); num("RevMemLessMax", less.max(), "{:.0f}")
    num("RevMemRatioPeightMax", (g[g.P == 8].mem_adf_MB / g[g.P == 8].mem_cf_MB).max(), "{:.1f}")
    num("RevRelaxCfSmall", t[t.index <= 4096].t_relax_cf_s.mean()); num("RevRelaxAdfSmall", t[t.index <= 4096].t_relax_adf_s.mean())
    Nr = int(t.t_relax_cf_s.dropna().index.max())
    num("RevRelaxNmax", f"{Nr}")
    num("RevRelaxCfNmax", t.loc[Nr, "t_relax_cf_s"]); num("RevRelaxAdfNmax", t.loc[Nr, "t_relax_adf_s"])
    num("RevSRsweepPerKelem", 1e3 * (t.t_sr_sweep_s / t.index).dropna().median()); num("RevSRsweepNmax", t.loc[Nr, "t_sr_sweep_s"], "{:.1f}")
    errs = [pd.read_csv(os.path.join(d0, f)).rel_err_adf.max() for d0, f, *_ in srcs if os.path.exists(os.path.join(d0, f))]
    num("RevRelErrMax", max(errs), "{:.1e}")
    same = (g.y_relax_cf == g.y_relax_adf) | g.y_relax_cf.isna()
    num("RevSameRelax", f"{int(same.sum())}"); num("RevSameRelaxOf", f"{len(g)}")
    hw = {}
    for d0, f, lab, *_ in srcs:
        p = os.path.join(d0, f)
        if os.path.exists(p):
            e = pd.read_csv(p)
            r = e.t_adf_ms / e.t_cf_ms
            hw[lab] = (r[e.N <= 4096].min(), r[e.N <= 4096].max(), r.min(), r.max())
    if "GH200" in hw:
        num("RevGhRatioMin", hw["GH200"][0], "{:.1f}"); num("RevGhRatioMax", hw["GH200"][1], "{:.1f}")
        e = pd.read_csv(os.path.join(R3, "r1_grad_gh200.csv"))
        num("RevGhCfMin", e[e.N <= 4096].t_cf_ms.min()); num("RevGhCfMax", e[e.N <= 4096].t_cf_ms.max())
    cpu = [v for k, v in hw.items() if "threads" in k]
    if cpu:
        num("RevCpuRatioMin", min(v[2] for v in cpu)); num("RevCpuRatioMax", max(v[3] for v in cpu), "{:.1f}")
    rep("## Fig. scaling_rev / scaling_devices (R2-M1, R2-M9)", "",
        "Dense random instances (Gaussian a, B), M=500. scaling_rev: K=5, P=64 on the RTX PRO 6000; "
        "scaling_devices: ratio AD(factorized)/closed form on four devices.", "",
        d[["N", "t_cf_ms", "t_adf_ms", "t_adt_ms", "mem_cf_MB", "mem_adf_MB", "t_relax_cf_s", "t_relax_adf_s",
           "t_sr_sweep_s"]].round(4).to_string(index=False), "",
        "ratio ranges per device (N<=4096 min, max; all N min, max): " +
        "; ".join(f"{k}: {v[0]:.2f}-{v[1]:.2f}, {v[2]:.2f}-{v[3]:.2f}" for k, v in hw.items()), "")


# ===================================================================== R2-M6, R1-1: anytime
def fig_anytime(A, R):
    scen = (("array", "array, ideal 3-bit", ("gain_dB", "median shortfall in gain (dB)")),
            ("ris_practical", "RIS, practical 3-bit", ("user_mean_dB", "median shortfall in\nmean user power (dB)")))
    fig, axes = plt.subplots(2, 2, figsize=(W2, 4.3), sharex="col")
    curves = {}
    for j, (sc, title, (col, ylab)) in enumerate(scen):
        e = load([R], f"r6_anytime_{sc}_*.csv")
        e = gap(e, ["scenario", "seed"])
        e["short"] = e.groupby("seed")[col].transform("max") - e[col]
        for m in ordered(e.method.unique()):
            d = e[e.method == m]
            g = d.groupby("budget").agg(t=("time_s", "median"), g=("gap", "median"),
                                        lo=("gap", lambda s: s.quantile(.25)), hi=("gap", lambda s: s.quantile(.75)),
                                        v=(col, "median"), s=("short", "median")).sort_values("t")
            curves[(sc, m)] = g
            c, mk, ls = style(m)
            axes[0][j].plot(g.t, np.maximum(1e3 * g.g, FLOOR), ls, color=c, marker=mk, label=m)
            axes[0][j].fill_between(g.t, np.maximum(1e3 * g.lo, FLOOR), np.maximum(1e3 * g.hi, FLOOR),
                                    color=c, alpha=0.12, lw=0)
            axes[1][j].plot(g.t, np.maximum(g.s, FLOOR), ls, color=c, marker=mk)
        for a in axes[:, j]:
            a.set_xscale("log"); a.set_yscale("log")
        axes[1][j].axhline(0.01, color=INK2, lw=0.6, ls=":")
        axes[0][j].set_title(title, fontsize=7.5)
        axes[1][j].set_xlabel("wall-clock time (s)"); axes[1][j].set_ylabel(ylab)
    axes[0][0].set_ylabel(r"median normalized gap ($10^{-3}$)")
    legend_top(fig, axes[0][0], ncol=11)
    fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.94))
    save(fig, "anytime_rev")

    rows = []
    for sc, tag in (("array", "Arr"), ("ris_practical", "Ris")):
        mp, sr = curves[(sc, "MPR")], curves[(sc, "SR")]
        r300 = mp.loc[300]
        t_sr = time_to_reach(sr, r300.g)
        num(f"RevAny{tag}MPRtime", r300.t, "{:.3f}"); num(f"RevAny{tag}MPRgap", 1e3 * r300.g, "{:.2g}")
        num(f"RevAny{tag}SRtime", t_sr, "{:.1f}"); num(f"RevAny{tag}Speedup", t_sr / r300.t, "{:.0f}")
        r100 = mp.loc[100]
        num(f"RevAny{tag}MPRhundredTime", 1e3 * r100.t, "{:.0f}")
        num(f"RevAny{tag}MPRhundredGap", 1e3 * r100.g, "{:.2g}")
        s10 = sr.loc[10]
        num(f"RevAny{tag}SRtenTime", s10.t, "{:.1f}")
        if (sc, "SMR") in curves:
            num(f"RevAny{tag}SMRhundredGap", 1e3 * curves[(sc, "SMR")].loc[100].g, "{:.2g}")
        for m in ordered([k[1] for k in curves if k[0] == sc]):
            g = curves[(sc, m)]
            for b, r in g.iterrows():
                rows.append(dict(scenario=sc, method=m, budget=b, time_s=r.t, gap_x1e3=1e3 * r.g, metric=r.v))
    # engineering metrics at matched budgets (text of the change list, 10.4)
    e = load([R], "r6_anytime_array_*.csv")
    q = lambda df, m, b, c: df[(df.method == m) & (df.budget == b)][c].median()   # noqa: E731
    num("RevArrMPRhundredGain", q(e, "MPR", 100, "gain_dB"), "{:.3f}"); num("RevArrMPRhundredPSL", q(e, "MPR", 100, "psl_dB"), "{:.2f}")
    num("RevArrSRtenGain", q(e, "SR", 10, "gain_dB"), "{:.3f}"); num("RevArrSRtenPSL", q(e, "SR", 10, "psl_dB"), "{:.2f}")
    e = load([R], "r6_anytime_ris_practical_*.csv")
    num("RevRisMPRthreeUser", q(e, "MPR", 300, "user_mean_dB")); num("RevRisMPRthreeLeak", q(e, "MPR", 300, "leak_mean_dB"))
    num("RevRisSRtenUser", q(e, "SR", 10, "user_mean_dB")); num("RevRisSRtenLeak", q(e, "SR", 10, "leak_mean_dB"))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "tables", "anytime_rev.csv"), index=False)
    # the archived e5 numbers (Fig. 3 of the submitted paper) for comparison
    a5 = gap(load([os.path.join(A, "main")], "e5_anytime.csv"), ["scenario", "seed"])
    old = []
    for sc in ("array", "ris_practical"):
        cv = lambda m: a5[(a5.scenario == sc) & (a5.method == m)].groupby("budget").agg(  # noqa: E731
            t=("time_s", "median"), g=("gap", "median"))
        mp, sr = cv("MPR"), cv("SR")
        t_sr = time_to_reach(sr, mp.loc[300].g)
        old.append(f"{sc}: archived e5 MPR T=300 {mp.loc[300].t:.3f} s gap {1e3 * mp.loc[300].g:.4f}e-3, SR {t_sr:.2f} s "
                   f"({t_sr / mp.loc[300].t:.0f}x)")
    rep("## Fig. anytime_rev (R2-M6, R1-1)", "",
        "Same instances and budget ladders as Fig. 3 (e5), rerun with SMR and with gain/PSL and user power recorded "
        "(r6). Top: median normalized gap; bottom: median shortfall to the best value found on the instance, in "
        "array gain and in RIS mean user power (dotted line: 0.01 dB). Full table: "
        "tables/anytime_rev.csv.", "",
        f"- array: MPR T=300 {NUM['RevAnyArrMPRtime']} s, gap {NUM['RevAnyArrMPRgap']}e-3; SR reaches it in "
        f"{NUM['RevAnyArrSRtime']} s ({NUM['RevAnyArrSpeedup']}x)",
        f"- RIS: MPR T=300 {NUM['RevAnyRisMPRtime']} s, gap {NUM['RevAnyRisMPRgap']}e-3; SR reaches it in "
        f"{NUM['RevAnyRisSRtime']} s ({NUM['RevAnyRisSpeedup']}x)",
        *[f"- {s}" for s in old],
        f"- array, MPR T=100: gain {NUM['RevArrMPRhundredGain']} dB, PSL {NUM['RevArrMPRhundredPSL']} dB; "
        f"SR 10 sweeps: {NUM['RevArrSRtenGain']} dB, {NUM['RevArrSRtenPSL']} dB",
        f"- RIS, MPR T=300: user {NUM['RevRisMPRthreeUser']} dB, leakage {NUM['RevRisMPRthreeLeak']} dB; "
        f"SR 10 sweeps: {NUM['RevRisSRtenUser']} dB, {NUM['RevRisSRtenLeak']} dB", "")


# ===================================================================== R2-M6, R2-M10: gap vs K, Tables 2/3
def write_table(d, fname, cols):
    with open(os.path.join(OUT, "tables", fname), "w") as f:
        for m in [m for m in PAPER if m in set(d.method)]:
            e = d[d.method == m]
            g = 1e3 * e.gap
            fmt = "{:.2g}" if g.mean() < 10 else "{:.0f}"
            cells = [(fmt + r" $\pm$ " + fmt).format(g.mean(), g.std())]
            cells += [f"${e[c].mean():.2f}$" for c in cols]
            cells += [f"{e.time_s.mean():.2f}"]
            name = r"\textbf{" + m + "}" if m.startswith("MPR") else m
            f.write(name + " & " + " & ".join(cells) + " \\\\\n")
    print("  table", fname)


def fig_gapK_tables(A, R):
    da, _ = merged(A, R, "e2_array.csv", "r2_array_*.csv", ["N", "K", "seed"],
                   ["N", "K", "seed", "method", "y", "y_rand", "time_s", "gain_dB", "psl_dB"])
    dr, _ = merged(A, R, "e3_ris.csv", "r2_ris_*.csv", ["N", "K", "codebook", "seed"],
                   ["N", "K", "codebook", "seed", "method", "y", "y_rand", "time_s", "user_mean_dB", "user_min_dB",
                    "leak_mean_dB"])
    panels = (("array, ideal codebook", da), ("RIS, ideal codebook", dr[dr.codebook == "ideal"]),
              ("RIS, practical codebook", dr[dr.codebook == "practical"]))
    fig, axes = plt.subplots(1, 3, figsize=(W2, 2.3), sharey=True)
    for ax, (title, df) in zip(axes, panels):
        d = df[(df.N == df.N.max()) & ~df.method.str.endswith("*") & (df.method != "GA")]
        for m in ordered(d.method.unique()):
            c, mk, ls = style(m)
            g = d[d.method == m].groupby("K").gap.mean() * 1e3
            ax.semilogy(g.index, np.maximum(g.values, FLOOR), ls, color=c, marker=mk, label=m)
        ax.set_title(f"{title}, $N={d.N.max()}$", fontsize=7.5)
        ax.set_xlabel("bits per element $K$"); ax.set_xticks(sorted(d.K.unique()))
    axes[0].set_ylabel(r"mean normalized gap ($10^{-3}$)")
    legend_top(fig, axes[0])
    fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.9))
    save(fig, "gap_vs_K_rev")

    # Tables 2/3 over K=2..5 from the archived results alone (as in the paper)
    e2 = gap(load([os.path.join(A, "main")], "e2_array.csv"), ["N", "K", "seed"])
    e3 = gap(load([os.path.join(A, "main")], "e3_ris.csv"), ["N", "K", "codebook", "seed"])
    D2 = e2[(e2.N == e2.N.max()) & (e2.K >= 2)]
    D3 = e3[(e3.N == e3.N.max()) & (e3.K >= 2) & (e3.codebook == "practical")]
    write_table(D2, "array_K2to5.tex", ["gain_dB", "psl_dB"])
    write_table(D3, "ris_K2to5.tex", ["user_mean_dB", "user_min_dB", "leak_mean_dB"])
    G2 = D2.groupby("method").agg(g=("gap", "mean"), t=("time_s", "mean"))
    G3 = D3.groupby("method").agg(g=("gap", "mean"), t=("time_s", "mean"), u=("user_mean_dB", "mean"))
    num("RevArrGapMPRSR", 1e3 * G2.g["MPR+SR"], "{:.2g}"); num("RevArrGapSR", 1e3 * G2.g["SR"], "{:.2g}")
    num("RevArrGapMPR", 1e3 * G2.g["MPR"], "{:.2g}"); num("RevArrTimeMPR", G2.t["MPR"])
    num("RevRisGapMPRSR", 1e3 * G3.g["MPR+SR"], "{:.2g}"); num("RevRisGapSR", 1e3 * G3.g["SR"], "{:.2g}")
    num("RevRisGapMPR", 1e3 * G3.g["MPR"], "{:.2g}")
    num("RevRisCQUserLoss", G3.u["MPR+SR"] - G3.u["CQ"], "{:.1f}")
    K1 = e2[(e2.N == e2.N.max()) & (e2.K == 1) & e2.method.isin(["CQ+SR", "MO+SR", "SR", "MPR", "MPR+SR"])]
    num("RevArrKonePSL", K1.psl_dB.mean(), "{:.1f}"); num("RevArrKoneGain", K1.gain_dB.mean())
    rep("## Fig. gap_vs_K_rev and Tables 2/3 over K=2..5 (R2-M6, R2-M10)", "",
        "gap_vs_K_rev: as Fig. 5, with SMR and SMR+SR added (gap reference = best over archived + new runs). "
        "Tables array_K2to5.tex and ris_K2to5.tex: N=2025, K=2..5, archived results.", "",
        "array, K=2..5:", "", D2.groupby("method").agg(gap_x1e3=("gap", lambda s: 1e3 * s.mean()),
                                                         sd_x1e3=("gap", lambda s: 1e3 * s.std()),
                                                         gain=("gain_dB", "mean"), psl=("psl_dB", "mean"),
                                                         time=("time_s", "mean")).round(4).to_string(), "",
        "RIS practical, K=2..5:", "", D3.groupby("method").agg(gap_x1e3=("gap", lambda s: 1e3 * s.mean()),
                                                                 sd_x1e3=("gap", lambda s: 1e3 * s.std()),
                                                                 user=("user_mean_dB", "mean"),
                                                                 umin=("user_min_dB", "mean"),
                                                                 leak=("leak_mean_dB", "mean"),
                                                                 time=("time_s", "mean")).round(4).to_string(), "",
        f"K=1 (refined methods, N=2025): mean PSL {NUM['RevArrKonePSL']} dB, gain {NUM['RevArrKoneGain']} dB", "")

    # softmax relaxation summary table (N=2025, K=2..5)
    rows = []
    for lab, df in (("array", da), ("RIS ideal", dr[dr.codebook == "ideal"]), ("RIS practical", dr[dr.codebook == "practical"])):
        D = df[(df.N == df.N.max()) & (df.K >= 2)]
        G = D.groupby("method").gap.mean() * 1e3
        rows.append(dict(scenario=lab, MPR=G["MPR*"], SMR=G["SMR"], MPRSR=G["MPR+SR*"], SMRSR=G["SMR+SR"]))
    S = pd.DataFrame(rows).set_index("scenario")
    o = load([R], "r2_optimal_*.csv")
    o = o[o.N == o.N.max()]
    fr = o.assign(ok=o.loss_dB < 1e-4).groupby("method").ok.mean()
    with open(os.path.join(OUT, "tables", "smr.tex"), "w") as f:
        for sc, r in S.iterrows():
            f.write(f"{sc} & {r.MPR:.2g} & {r.SMR:.2g} & {r.MPRSR:.2g} & {r.SMRSR:.2g} \\\\\n")
        f.write(f"single receiver, within $10^{{-4}}$\\,dB & {100 * fr['MPR']:.0f}\\% & {100 * fr['SMR']:.0f}\\% & "
                f"{100 * fr['MPR+SR']:.0f}\\% & {100 * fr['SMR+SR']:.0f}\\% \\\\\n")
    print("  table smr.tex")
    num("RevSmrArrRelax", S.loc["array", "SMR"], "{:.2g}"); num("RevMprArrRelax", S.loc["array", "MPR"], "{:.2g}")
    num("RevSmrRisRelax", S.loc["RIS practical", "SMR"], "{:.2g}"); num("RevMprRisRelax", S.loc["RIS practical", "MPR"], "{:.2g}")
    num("RevSmrArrRef", S.loc["array", "SMRSR"], "{:.2g}"); num("RevMprArrRef", S.loc["array", "MPRSR"], "{:.2g}")
    num("RevSmrRisRef", S.loc["RIS practical", "SMRSR"], "{:.2g}"); num("RevMprRisRef", S.loc["RIS practical", "MPRSR"], "{:.2g}")
    rep("## Table smr.tex (R2-M10)", "",
        "Columns: MPR, SMR (relaxation + rounding), MPR+SR, SMR+SR; mean normalized gap x1e3 at N=2025 over K=2..5 "
        "(gap reference = best over archived + new runs); last row: share of single-receiver cases (all codebooks, "
        "N=2025) within 1e-4 dB of the exact optimum.", "", S.round(4).to_string(), "",
        "single receiver within 1e-4 dB: " + ", ".join(f"{m} {100 * v:.0f}%" for m, v in fr.items()), "")


# ===================================================================== R1-3: exact optimum by enumeration
def table_exhaustive(R):
    e = load([R], "r5_exhaustive_*.csv")
    key = ["scenario", "codebook", "Nx", "Ny", "K", "seed"]
    pm = e[e.method.isin(PAPER)]
    best = pm.groupby(key).agg(y=("y", "min"), yo=("y_opt", "first"), yr=("y_rand", "first"))
    best["ok"] = best.y - best.yo <= 1e-9 * best.yo.abs() + 1e-12
    best["g"] = ((best.y - best.yo) / (best.yr - best.yo)).clip(lower=0)
    hit = e.groupby(["scenario", "codebook", "Nx", "Ny", "K", "method"]).hit.mean().unstack("method")
    cases = best.groupby(level=["scenario", "codebook", "Nx", "Ny", "K"]).ok.agg(["sum", "count"])
    with open(os.path.join(OUT, "tables", "exhaustive.tex"), "w") as f:
        for idx, r in cases.iterrows():
            sc, cb, nx, ny, K = idx
            h = hit.loc[idx]
            f.write(f"{sc} & {cb} & ${nx}\\times{ny}$ & {K} & {nx * ny * K} & {int(r['sum'])}/{int(r['count'])} & "
                    f"{100 * h['MPR+SR']:.0f} & {100 * h['SR']:.0f} & {100 * h['CQ+SR']:.0f} & {100 * h['SMR+SR']:.0f} \\\\\n")
    print("  table exhaustive.tex")
    num("RevExhOk", f"{int(best.ok.sum())}"); num("RevExhCases", f"{len(best)}")
    miss = best[~best.ok].g
    num("RevExhMissGaps", ", ".join(f"{v:.1e}" for v in sorted(miss, reverse=True)) if len(miss) else "--")
    ov = e.groupby("method").hit.mean()
    for m, k in (("MPR+SR", "MPRSR"), ("SR", "SR"), ("CQ+SR", "CQSR"), ("SMR+SR", "SMRSR")):
        num(f"RevExhHit{k}", 100 * ov[m], "{:.0f}")
    rep("## Table exhaustive.tex (R1-3)", "",
        "Columns: scenario, codebook, aperture, K, control bits, cases in which the best configuration of the paper's "
        "methods is the exact optimum, and the share (%) of instances in which MPR+SR, SR, CQ+SR and SMR+SR reach it.", "",
        cases.to_string(), "", (100 * hit).round(0).to_string(), "",
        f"best found = exact optimum in {NUM['RevExhOk']}/{NUM['RevExhCases']} cases; other gaps: {NUM['RevExhMissGaps']}", "")


# ===================================================================== R2-M12: GA with equal time
def table_ga(A, R):
    rows = []
    for part, arch, keys in (("array", "e2_array.csv", ["N", "K", "seed"]),
                             ("ris", "e3_ris.csv", ["N", "K", "codebook", "seed"])):
        d, new = merged(A, R, arch, f"r4_ga_{part}_*.csv", keys, keys + ["method", "y", "y_rand", "time_s"])
        d = d[(d.N == new.N.max()) & d.method.isin(["GA", "GA-T", "GA-T+SR", "MPR+SR"])]
        by = ["K"] if part == "array" else ["codebook", "K"]
        G = d.groupby(by + ["method"]).gap.mean().unstack("method") * 1e3
        T = d.groupby(by + ["method"]).time_s.median().unstack("method")
        gens = new[new.N == new.N.max()].groupby(by + ["method"]).gens.median().unstack("method")
        for idx in G.index:
            idx_t = idx if isinstance(idx, tuple) else (idx,)
            lab = part if part == "array" else f"RIS {idx_t[0]}"
            rows.append(dict(scenario=lab, K=idx_t[-1], GA=G.loc[idx, "GA"], GAT=G.loc[idx, "GA-T"],
                             GATSR=G.loc[idx, "GA-T+SR"], MPRSR=G.loc[idx, "MPR+SR"],
                             t=T.loc[idx, "GA-T"], gens=gens.loc[idx, "GA-T"]))
    S = pd.DataFrame(rows)
    with open(os.path.join(OUT, "tables", "ga.tex"), "w") as f:
        for _, r in S.iterrows():
            f.write(f"{r.scenario} & {int(r.K)} & {r.GA:.3g} & {r.GAT:.3g} & {r.GATSR:.2g} & {r.MPRSR:.2g} & "
                    f"{r.t:.1f} & {int(r.gens)} \\\\\n")
    print("  table ga.tex")
    rep("## Table ga.tex (R2-M12)", "",
        "N=2025, mean normalized gap x1e3: GA (500 generations, paper), GA-T (wall-clock time of MPR+SR), "
        "GA-T+SR (GA for the relaxation time, then SR), MPR+SR; time of GA-T (s) and its generations (median).", "",
        S.round(4).to_string(index=False), "")


# ===================================================================== R2-M5, R2-M7: measured tables
def paired(df, keys):
    P = df.pivot_table(index=keys, columns="method", values="user_mean_dB", aggfunc="first")
    return P.rsub(P["MPR+SR"], axis=0).drop(columns=["MPR+SR"])


def _loss_panel(ax, L_arch, L_new, Ns, show):
    cols = [m for m in show if m in L_arch.columns or m in L_new.columns]
    for i, m in enumerate(cols):
        L = L_arch if m in L_arch.columns else L_new
        c, mk, ls = style(m)
        g = L[m].groupby(level="N")
        med, lo, hi, mean = g.median(), g.quantile(.25), g.quantile(.75), g.mean()
        x = np.arange(len(Ns)) + (i - (len(cols) - 1) / 2) * 0.07
        ax.errorbar(x, med.reindex(Ns).values, yerr=[(med - lo).reindex(Ns).values, (hi - med).reindex(Ns).values],
                    fmt=mk, color=c, ms=4, capsize=1.5, lw=1, label=m)
        ax.plot(x, mean.reindex(Ns).values, mk, mfc="none", color=c, ms=5.5, mew=0.8)
    ax.axhline(0, color=INK2, lw=0.6)
    ax.set_xticks(range(len(Ns))); ax.set_xticklabels([str(n) for n in Ns]); ax.set_xlabel("elements $N$")


def fig_measured(A, R):
    show = ["CQ", "MO", "CQ+SR", "MO+SR", "SR", "MPR", "ideal-design", "ideal-rot"]
    e6 = load([os.path.join(A, "main")], "e6_measured.csv")
    r7 = load([R], "r7_ideal_*.csv")
    keys = ["codebook", "N", "seed"]
    La = paired(e6, keys)
    Ln = paired(r7[r7.codebook == "measured-LUT-3bit"], keys)
    Ln = Ln[[c for c in Ln.columns if c not in La.columns]]
    Ns = sorted(e6.N.unique())
    fig, ax = plt.subplots(figsize=(W1, 2.5))
    _loss_panel(ax, La.droplevel("codebook"), Ln.droplevel("codebook"), Ns, show)
    ax.set_ylabel("loss in mean user power\nvs. MPR+SR (dB)")
    ax.legend(ncol=4, fontsize=5.2, loc="upper right")
    ax.set_ylim(-0.3, 4.4)
    ax.set_title("filled: median and IQR; open: mean", fontsize=6.5)
    save(fig, "measured_results_rev")
    LL = pd.concat([La, Ln], axis=1)
    st = LL.groupby(level="N").agg(["median", "mean", "max"]).round(2)
    Nm = max(Ns)
    for m, k in (("ideal-design", "Ideal"), ("ideal-rot", "IdealRot"), ("ideal-design-excl", "IdealExcl"),
                 ("CQ", "CQ"), ("MO", "MO")):
        s = LL[m].groupby(level="N")
        num(f"RevMeas{k}MedMin", s.median().min()); num(f"RevMeas{k}MedMax", s.median().max())
        num(f"RevMeas{k}MeanMin", s.mean().min()); num(f"RevMeas{k}MeanMax", s.mean().max())
        num(f"RevMeas{k}MedNmax", s.median().loc[Nm]); num(f"RevMeas{k}MeanNmax", s.mean().loc[Nm])
    rot = r7[(r7.codebook == "measured-LUT-3bit") & (r7.method == "ideal-rot")].phi0_deg.iloc[0]
    num("RevMeasRotDeg", rot, "{:.0f}")
    rep("## Fig. measured_results_rev (R2-M5, R2-M7)", "",
        "As Fig. 6 (measured 3-bit LUT), with the ideal-phase design on a grid rotated to the measured phases "
        f"({rot:.1f} deg) added from r7; filled = median and IQR, open = mean.", "",
        "paired loss vs MPR+SR (dB), median / mean / max:", "", st.to_string(), "")

    e6t = load([os.path.join(A, "measured")], "e6_measured_table.csv")
    books = sorted(e6t.codebook.unique(), key=lambda b: float(b.split("-")[-1].replace("GHz", "")))
    fig, axes = plt.subplots(1, len(books), figsize=(W2 * 0.75, 2.3), sharey=True, squeeze=False)
    out = []
    for ax, b in zip(axes[0], books):
        La = paired(e6t[e6t.codebook == b], ["N", "seed"])
        Ln = paired(r7[r7.codebook == b], ["N", "seed"])
        Ln = Ln[[c for c in Ln.columns if c not in La.columns]]
        _loss_panel(ax, La, Ln, sorted(e6t.N.unique()), show)
        ax.set_title(f"measured 4-bit cell, {b.split('-')[-1].replace('GHz', ' GHz')}", fontsize=7.5)
        LL = pd.concat([La, Ln], axis=1)
        s = LL.groupby(level="N").agg(["median", "mean"]).round(3)
        out += [f"### {b}", "", s.to_string(), ""]
        tag = "A" if b == books[0] else "B"
        for m, k in (("ideal-design", "Ideal"), ("ideal-rot", "IdealRot"), ("CQ", "CQ"), ("MO", "MO")):
            g = LL[m].groupby(level="N")
            num(f"RevMfour{tag}{k}Med", g.median().loc[max(e6t.N)]); num(f"RevMfour{tag}{k}Mean", g.mean().loc[max(e6t.N)])
    axes[0][0].set_ylabel("loss in mean user power\nvs. MPR+SR (dB)")
    axes[0][0].legend(ncol=2, fontsize=5.2, loc="upper left")
    save(fig, "measured4_results_rev")
    rep("## Fig. measured4_results_rev (R2-M5, R2-M7)", "", "As Fig. 8, with ideal-rot added; filled = median, open = mean.", "", *out)


# ===================================================================== R2-M8: dual band
def fig_dualband(R):
    e = load([R], "r3_dualband_*.csv")
    bands = sorted(e.band.unique(), key=lambda b: float(b.replace("GHz", "")))
    designs = [f"{bands[0]}-only", f"{bands[1]}-only", "joint-sum"] + \
        sorted([d for d in e.design.unique() if d.startswith("joint-softmin")],
               key=lambda d: -float(d.split("-")[-1]))
    Nm = e.N.max()
    d = e[e.N == Nm]
    m = d.groupby(["design", "band"]).user_mean_dB.mean().unstack("band").reindex(designs)
    fig, ax = plt.subplots(figsize=(W1, 2.3))
    x = np.arange(len(designs))
    for b, c, mk in zip(bands, ("#2a78d6", "#eb6834"), ("o", "s")):
        ax.plot(x, m[b].values, mk, color=c, ms=5, label=b.replace("GHz", " GHz"))
    ax.vlines(x, m.min(axis=1), m.max(axis=1), color=INK2, lw=0.8)
    lab = [s.replace("joint-softmin-", r"soft-min $\tau$=").replace("-only", " only").replace("GHz", " GHz")
           for s in designs]
    ax.set_xticks(x); ax.set_xticklabels(lab, rotation=30, ha="right", fontsize=6)
    ax.set_ylabel("mean user power (dB)"); ax.legend(fontsize=6)
    ax.set_title(f"dual-band design, $N={Nm}$, mean over {d.seed.nunique()} instances", fontsize=7)
    save(fig, "dualband_softmin")
    P = e.pivot_table(index=["N", "seed", "band"], columns="design", values="user_mean_dB")
    loss = []
    for (n, s, b), r in P.iterrows():
        for dsg in designs:
            loss.append(dict(N=n, band=b, design=dsg, loss=r[f"{b}-only"] - r[dsg]))
    L = pd.DataFrame(loss).groupby(["N", "design", "band"]).loss.mean().unstack("band")
    W = e.groupby(["N", "design"]).worst_band_user_mean_dB.mean().unstack("design")
    with open(os.path.join(OUT, "tables", "dualband.tex"), "w") as f:
        for dsg in designs:
            r = m.loc[dsg]
            l = L.loc[(Nm, dsg)]
            f.write(f"{lab[designs.index(dsg)]} & ${r[bands[0]]:.2f}$ & ${r[bands[1]]:.2f}$ & "
                    f"{l[bands[0]]:.2f} & {l[bands[1]]:.2f} \\\\\n")
    print("  table dualband.tex")
    tau = min(float(s.split("-")[-1]) for s in designs if s.startswith("joint-softmin"))
    sm = f"joint-softmin-{tau:g}"
    num("RevDualWorstSum", W.loc[Nm, "joint-sum"], "{:.1f}"); num("RevDualWorstSoft", W.loc[Nm, sm], "{:.1f}")
    num("RevDualGain", W.loc[Nm, sm] - W.loc[Nm, "joint-sum"], "{:.1f}")
    num("RevDualSoftCostA", L.loc[(Nm, sm), bands[0]], "{:.1f}"); num("RevDualSoftCostB", L.loc[(Nm, sm), bands[1]], "{:.1f}")
    num("RevDualTau", f"{tau:g}")
    lk = e[e.N == Nm].groupby("design").leak_mean_dB.mean()
    num("RevDualLeakDiff", lk["joint-sum"] - lk[sm], "{:.1f}")
    rep("## Fig. dualband_softmin, Table dualband.tex (R2-M8)", "",
        f"N={Nm}: mean user power per band for single-band, joint-sum and soft-min designs; the table also gives the "
        "loss at each band relative to the single-band design.", "",
        m.round(2).to_string(), "", "loss vs single-band design (dB):", "", L.round(2).to_string(), "",
        "worse band, mean user power (dB):", "", W.round(2).to_string(), "")


# ===================================================================== R2-M3: BRISC Fig. 9
def fig_brisc(A):
    M = os.path.join(A, "measured")
    df = load([M], "e12_brisc.csv")
    fit = load([M], "e12_brisc_fit.csv").sort_values("pos").set_index("pos")
    sc = load([M], "e12_brisc_scatter.csv")
    W = df[df.task == "wb-max"]
    per = W[(W.method != "best-measured") & (W.seed >= 0)].groupby(["pos", "method"]).p_dB.median().unstack()
    bm = W[W.method == "best-measured"].groupby("pos")[["p_dB", "p_meas_dB"]].first()
    fig, axes = plt.subplots(1, 3, figsize=(W2, 2.4), gridspec_kw=dict(width_ratios=[1, 1.4, 1.2]))
    ax = axes[0]
    if sc is not None:
        ax.scatter(sc.meas_dB, sc.pred_dB, s=1.2, color="#2a78d6", alpha=0.2, lw=0, rasterized=True)
        lo, hi = np.nanpercentile(np.r_[sc.meas_dB, sc.pred_dB], [0.1, 99.9])
        ax.plot([lo, hi], [lo, hi], color=INK2, lw=0.8)
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel("measured (dB)"); ax.set_ylabel("predicted (dB)")
    ax.set_title("(a) unseen configurations", fontsize=7.5)
    ax = axes[1]
    pos = list(bm.index)
    x = np.arange(len(pos))
    p90 = fit.perr_p90_dB.reindex(pos).values
    ax.bar(x, 2 * p90, bottom=-p90, width=0.6, color="#d9d8d3", lw=0, label="held-out error, p90")
    for i, m in enumerate(("MPR+SR", "SR")):
        c, mk, _ = style(m)
        off = (i - 0.5) * 0.22
        ax.plot(x + off, (per[m] - bm.p_meas_dB).reindex(pos).values, mk, color=c, ms=4, ls="none",
                label=f"{m}, vs. measured")
        ax.plot(x + off, (per[m] - bm.p_dB).reindex(pos).values, mk, mfc="none", color=c, ms=4.5, ls="none",
                label=f"{m}, vs. predicted")
    ax.axhline(0, color=INK2, lw=0.6)
    ax.set_xticks(x); ax.set_xticklabels([str(p) for p in pos])
    ax.set_xlabel("TX position"); ax.set_ylabel("gain over best measured (dB)")
    ax.set_title("(b) wideband power, 242 subcarriers", fontsize=7.5)
    ax.set_ylim(-3, 14)
    ax.legend(fontsize=5.2, loc="upper right", handletextpad=0.2)
    ax = axes[2]
    S = df[df.task == "sc-max"].copy()
    S["loss_dB"] = S.loss_dB.clip(lower=0)
    mm = [m for m in ORDER if m in set(S.method)] + ["best-measured"]
    for i, m in enumerate(mm):
        c, mk, _ = style(m) if m != "best-measured" else (INK, "s", "--")
        v = S[S.method == m].loss_dB
        med, lo_, hi_ = v.median(), v.quantile(.25), v.quantile(.75)
        ax.errorbar(i, med, yerr=[[med - lo_], [hi_ - med]], fmt=mk, color=c, ms=4, capsize=1.5, lw=1)
        ax.plot(i, v.max(), mk, mfc="none", color=c, ms=4)
    ax.set_xticks(range(len(mm))); ax.set_xticklabels(mm, rotation=60, fontsize=5.5, ha="right")
    ax.set_yscale("symlog", linthresh=1e-3, linscale=0.6); ax.set_ylim(-1e-4, 30)
    ax.set_ylabel("loss to global optimum (dB)")
    ax.set_title("(c) one subcarrier", fontsize=7.5)
    save(fig, "brisc_rev")
    t = pd.DataFrame({"best_meas_measured": bm.p_meas_dB, "best_meas_predicted": bm.p_dB,
                      "model_err_at_best": bm.p_dB - bm.p_meas_dB,
                      "MPR+SR_pred": per["MPR+SR"], "MPR+SR_minus_meas": per["MPR+SR"] - bm.p_meas_dB,
                      "MPR+SR_minus_pred": per["MPR+SR"] - bm.p_dB, "SR_minus_pred": per["SR"] - bm.p_dB,
                      "heldout_p90": fit.perr_p90_dB})
    t.round(3).to_csv(os.path.join(OUT, "tables", "brisc_fig9b.csv"))
    rep("## Fig. brisc_rev (R2-M3)", "",
        "Panel (b): filled markers = optimized prediction minus the measured power of the best measured configuration "
        "(as in the paper); open markers = minus the model's prediction for that configuration; grey bars = +-90th "
        "percentile of the held-out prediction error at the position. Panels (a), (c) unchanged. Data: "
        "tables/brisc_fig9b.csv.", "", t.round(2).to_string(), "")


# ===================================================================== R1-4, R2-M9: timing table
def table_timing(R, R3):
    srcs = [(R, "r8_timing_r8_gpu.csv", "RTX PRO 6000"), (R3, "r8_timing_gh200.csv", "GH200"),
            (R, "r8_timing_r8_cpu8.csv", "x86, 8 threads")]
    ms = ["CQ", "MO", "SR", "MPR", "SMR", "CQ+SR", "MO+SR", "MPR+SR", "SMR+SR", "GA"]
    T = {}
    for d0, f, lab in srcs:
        p = os.path.join(d0, f)
        if os.path.exists(p):
            e = pd.read_csv(p)
            T[lab] = e[e.scenario == "array"].groupby("method").time_med_s.median()
    T = pd.DataFrame(T).reindex(ms)
    with open(os.path.join(OUT, "tables", "timing.tex"), "w") as f:
        for m, r in T.iterrows():
            f.write(m + " & " + " & ".join("--" if pd.isna(v) else f"{v:.2f}" for v in r.values) + " \\\\\n")
    print("  table timing.tex")
    num("RevIdleSR", T.loc["SR", "RTX PRO 6000"], "{:.1f}"); num("RevIdleMPR", T.loc["MPR", "RTX PRO 6000"])
    num("RevIdleMPRSR", T.loc["MPR+SR", "RTX PRO 6000"], "{:.1f}")
    if "GH200" in T:
        num("RevGhMPR", T.loc["MPR", "GH200"]); num("RevGhSR", T.loc["SR", "GH200"], "{:.1f}")
    if "x86, 8 threads" in T:
        num("RevCpuMPR", T.loc["MPR", "x86, 8 threads"], "{:.1f}"); num("RevCpuSR", T.loc["SR", "x86, 8 threads"], "{:.1f}")
    rep("## Table timing.tex (R1-4, R2-M9)", "",
        "Median time (s) per solver, array scenario, N=2025, K=3, one run on an otherwise idle device "
        "(10 instances on the GPUs, 3 on the CPU).", "", T.round(3).to_string(), "")


# ===================================================================== main
def main():
    global OUT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--archive", default=os.path.normpath(os.path.join(ROOT, "..", "results")))
    ap.add_argument("--results", default=os.path.join(ROOT, "results"))
    ap.add_argument("--results_pu3", default=os.path.join(ROOT, "results_pu3"))
    ap.add_argument("--out", default=os.path.join(ROOT, "figures"))
    a = ap.parse_args()
    OUT = a.out
    for s in ("figs", "png", "tables"):
        os.makedirs(os.path.join(OUT, s), exist_ok=True)
    A, R, R3 = a.archive, a.results, a.results_pu3
    rep("# Revised figures, tables and numbers", "",
        "Generated by analysis/make_figures_revision.py. Figure files: figs/*.pdf (previews in png/). "
        "Macros: numbers_revision.tex.", "")
    for f, args in ((fig_scaling, (R, R3)), (fig_anytime, (A, R)), (fig_gapK_tables, (A, R)),
                    (table_exhaustive, (R,)), (table_ga, (A, R)), (fig_measured, (A, R)),
                    (fig_dualband, (R,)), (fig_brisc, (A,)), (table_timing, (R, R3))):
        f(*args)
    with open(os.path.join(OUT, "numbers_revision.tex"), "w") as f:
        f.write("% generated by revision/analysis/make_figures_revision.py -- do not edit by hand\n")
        for k in sorted(NUM):
            f.write(f"\\newcommand{{\\{k}}}{{{NUM[k]}}}\n")
    rep("## All macros", "", *[f"- `\\{k}` = {NUM[k]}" for k in sorted(NUM)], "")
    with open(os.path.join(OUT, "figures_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(REPORT))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
