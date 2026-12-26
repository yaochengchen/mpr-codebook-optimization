"""Analysis of the revision runs and checks of the reviewers' numbers against the
archived results.

Folder layout (revision/):
    analysis/analyze_revision.py   this script
    results/, results_pu3/         revision runs (PU1 / PU3)
    ../results   archived results of the submitted paper
Usage:
    python revision/analysis/analyze_revision.py
    python revision/analysis/analyze_revision.py --archive <...>/mpr-codebook-optimization/results
Output: revision/analysis/analysis_revision.md      Needs numpy and pandas only.

Part A uses the archived results of the submitted paper (verification of the
numbers quoted by the reviewers, tables that only need re-aggregation).
Part B summarises the revision runs (results/, results_pu3/).
Every section is computed independently; a failing section is reported in the
output and the others still run.
"""
import argparse
import glob
import json
import os
import traceback

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))           # revision/analysis
ROOT = os.path.dirname(HERE)                                  # revision
DEFAULT_ARCHIVE = os.path.normpath(os.path.join(ROOT, "..", "results"))
PAPER_METHODS = ["CQ", "CQ+SR", "MO", "MO+SR", "GA", "SR", "MPR", "MPR+SR"]
OUT = []
F4 = lambda v: f"{v:.4g}"            # noqa: E731
F3 = lambda v: f"{v:.3f}"            # noqa: E731

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", None)
pd.set_option("display.max_rows", 2000)


# ------------------------------------------------------------------ helpers
def sec(title):
    OUT.append(f"\n## {title}\n")


def txt(s):
    OUT.append(s + "\n")


def tab(df, fmt=F4, title=None):
    if title:
        OUT.append(f"**{title}**\n")
    if df is None or len(df) == 0:
        OUT.append("_(no data)_\n")
        return
    OUT.append("```\n" + df.to_string(float_format=fmt) + "\n```\n")


def load(dirs, pattern):
    files = []
    for d in dirs:
        files += sorted(glob.glob(os.path.join(d, pattern)))
    if not files:
        return None
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def add_gap(df, keys, col="y"):
    """normalized gap (y - best) / (y_rand - best), best = min over all rows of the instance."""
    df = df.copy()
    b = df.groupby(keys)[col].transform("min")
    df["gap"] = ((df[col] - b) / (df["y_rand"] - b)).clip(lower=0)
    return df


def paired_loss(df, keys, ref="MPR+SR", col="user_mean_dB"):
    """per instance: value(ref) - value(method), dB (positive = method is worse)."""
    P = df.pivot_table(index=keys, columns="method", values=col, aggfunc="first")
    L = P.rsub(P[ref], axis=0)
    return L.drop(columns=[ref])


def stats_by(L, level):
    g = L.groupby(level=level)
    out = pd.concat({"mean": g.mean(), "median": g.median(), "max": g.max(), "n": g.count()}, axis=1)
    return out.swaplevel(0, 1, axis=1).sort_index(axis=1)


def gap_tables(d, by, scale=1e3):
    g = d.groupby(by + ["method"]).gap
    return (g.mean() * scale).unstack("method"), (g.median() * scale).unstack("method")


def section(fn):
    def run(*a):
        try:
            fn(*a)
        except Exception:
            OUT.append(f"\n**section {fn.__name__} failed:**\n```\n{traceback.format_exc()}\n```\n")
    return run


# =================================================================== PART A
@section
def a1_measured_lut(A):
    sec("A1. Measured 3-bit LUT (e6): paired user-power loss vs MPR+SR, dB  [R2-M5, R2-M7]")
    e = load([os.path.join(A, "main")], "e6_measured.csv")
    L = paired_loss(e, ["codebook", "N", "seed"])
    tab(stats_by(L, ["codebook", "N"]), F3)
    if "ideal-design" in L:
        txt("Three largest ideal-design losses per aperture (seed: dB):")
        for (cb, n), s in L["ideal-design"].groupby(level=["codebook", "N"]):
            top = s.sort_values(ascending=False).head(3)
            txt(f"- {cb}, N={n}: " + ", ".join(f"seed {i[2]}: {v:.2f}" for i, v in top.items()))


@section
def a2_measured_table(A):
    sec("A2. Measured 4-bit table (e6 table): paired user-power loss vs MPR+SR, dB  [R2-M5]")
    e = load([os.path.join(A, "measured")], "e6_measured_table.csv")
    L = paired_loss(e, ["codebook", "N", "seed"])
    tab(stats_by(L, ["codebook", "N"]), F3)


@section
def a3_brisc_methods(A):
    sec("A3. BRISC: methods on the fitted model  [R2-M2]")
    e = load([os.path.join(A, "measured")], "e12_brisc.csv")
    sc = e[(e.task == "sc-max") & ~e.method.isin(["exact-opt", "best-measured"])]
    g = sc.groupby("method")
    t = pd.DataFrame({"frac_within_1e-4dB": g.loss_dB.apply(lambda s: (s < 1e-4).mean()),
                      "max_loss_dB": g.loss_dB.max(), "mean_loss_dB": g.loss_dB.mean(),
                      "median_time_s": g.time_s.median(), "n": g.loss_dB.count()})
    tab(t, F4, "single subcarrier (sc-max), all positions / subcarriers / seeds")
    wb = e[(e.task == "wb-max") & (e.seed >= 0)]
    P = wb.groupby(["pos", "method"]).p_dB.median().unstack("method")
    tab(P, F3, "wideband (wb-max): predicted power, dB, median over seeds")
    if {"SR", "MPR+SR"} <= set(P.columns):
        txt(f"SR >= MPR+SR at {(P['SR'] >= P['MPR+SR'] - 1e-6).sum()} of {len(P)} positions; "
            f"max (MPR+SR - SR) = {(P['MPR+SR'] - P['SR']).max():.4f} dB")
    tab(wb.groupby("method").time_s.median().to_frame("median_time_s"), F4, "wb-max median time")


@section
def a4_brisc_fig9b(A):
    sec("A4. BRISC Fig. 9b: prediction vs measurement and prediction vs prediction  [R2-M3]")
    e = load([os.path.join(A, "measured")], "e12_brisc.csv")
    fit = load([os.path.join(A, "measured")], "e12_brisc_fit.csv")
    wb = e[e.task == "wb-max"]
    bm = wb[wb.method == "best-measured"].set_index("pos")
    rows = {}
    for m in ("MPR+SR", "SR", "MPR+SR-dedup"):
        s = wb[(wb.method == m) & (wb.seed >= 0)].groupby("pos").p_dB.median()
        if len(s):
            rows[m] = s
    t = pd.DataFrame({"best_meas_measured_dB": bm.p_meas_dB, "best_meas_predicted_dB": bm.p_dB})
    t["model_err_at_best_dB"] = t.best_meas_predicted_dB - t.best_meas_measured_dB
    for m, s in rows.items():
        t[f"{m}_pred_dB"] = s
        t[f"{m}_minus_meas_dB (plotted)"] = s - t.best_meas_measured_dB
        t[f"{m}_minus_pred_dB (pred-to-pred)"] = s - t.best_meas_predicted_dB
    if fit is not None:
        f = fit.set_index("pos")
        t["heldout_err_median_dB"] = f.perr_med_dB
        t["heldout_err_p90_dB"] = f.perr_p90_dB
        t["heldout_bias_dB"] = f.perr_bias_dB
    tab(t, F3)


@section
def a5_brisc_null(A):
    sec("A5. BRISC null design (wb-min) and serve/suppress pairs  [R2-M4]")
    e = load([os.path.join(A, "measured")], "e12_brisc.csv")
    wm = e[e.task == "wb-min"]
    bm = wm[wm.method == "best-measured"].set_index("pos")
    t = pd.DataFrame({"min_meas_measured_dB": bm.p_meas_dB, "min_meas_predicted_dB": bm.p_dB})
    opt = wm[wm.seed >= 0].groupby(["pos", "method"]).p_dB.median().unstack("method")
    t = t.join(opt)
    t["all_optimized_above_measured_min"] = (opt.min(axis=1) > t.min_meas_measured_dB)
    tab(t, F3, "wb-min: predicted power of optimized configurations vs the measured minimum (dB)")
    pr = e[e.task == "pair"]
    bmp = pr[pr.method == "best-measured"].set_index(["pos", "null_pos"])[["p_dB", "p2_dB", "p_meas_dB"]]
    bmp.columns = ["bestmeas_serve_dB", "bestmeas_null_dB", "bestmeas_contrast_dB"]
    mm = pr[(pr.method == "MPR+SR") & (pr.seed >= 0)].groupby(["pos", "null_pos"])[["p_dB", "p2_dB"]].median()
    mm.columns = ["MPR+SR_serve_pred_dB", "MPR+SR_null_pred_dB"]
    tt = bmp.join(mm)
    tt["MPR+SR_contrast_pred_dB"] = tt["MPR+SR_serve_pred_dB"] - tt["MPR+SR_null_pred_dB"]
    tab(tt, F3, "pair task (serve pos, suppress null_pos)")


@section
def a6_table2(A):
    sec("A6. Array (e2, Table 2): per K, and averages over K>=2  [R2-M6, R1 (relaxation vs SR)]")
    d = add_gap(load([os.path.join(A, "main")], "e2_array.csv"), ["N", "K", "seed"])
    mean, med = gap_tables(d, ["N", "K"])
    tab(mean, F4, "mean gap x1e3")
    tab(med, F4, "median gap x1e3")
    tab(d.groupby(["N", "K", "method"]).gain_dB.mean().unstack("method"), F3, "mean gain, dB")
    tab(d.groupby(["N", "K", "method"]).psl_dB.mean().unstack("method"), F3, "mean PSL, dB")
    d2 = d[d.K >= 2]
    tab(pd.concat({"gap_x1e3": d2.groupby(["N", "method"]).gap.mean().unstack() * 1e3,
                   "gain_dB": d2.groupby(["N", "method"]).gain_dB.mean().unstack(),
                   "psl_dB": d2.groupby(["N", "method"]).psl_dB.mean().unstack()}, axis=1), F4,
        "averages over K = 2..5")
    tm = d.groupby(["N", "K", "method"]).time_s.median().unstack("method")
    tm["SR/MPR"] = tm["SR"] / tm["MPR"]
    tab(tm, F4, "median time (s) and SR/MPR time ratio")


@section
def a7_table3(A):
    sec("A7. RIS (e3, Table 3): per K, and averages over K>=2  [R2-M6, R1]")
    d = add_gap(load([os.path.join(A, "main")], "e3_ris.csv"), ["N", "K", "codebook", "seed"])
    for cb in sorted(d.codebook.unique()):
        D = d[d.codebook == cb]
        mean, med = gap_tables(D, ["N", "K"])
        tab(mean, F4, f"{cb}: mean gap x1e3")
        tab(med, F4, f"{cb}: median gap x1e3")
        tab(D[D.K >= 2].groupby(["N", "method"]).gap.mean().unstack() * 1e3, F4, f"{cb}: mean gap x1e3 over K=2..5")
        tm = D.groupby(["N", "K", "method"]).time_s.median().unstack("method")
        tm["SR/MPR"] = tm["SR"] / tm["MPR"]
        tab(tm, F4, f"{cb}: median time (s) and SR/MPR ratio")


@section
def a8_optimality(A):
    sec("A8. Single-receiver optimum (e11 + measured 4-bit): loss to the global optimum, dB  [R2 minor 8, R1 (VI-C)]")
    e = pd.concat([x for x in (load([os.path.join(A, "main")], "e11_optimality.csv"),
                               load([os.path.join(A, "measured")], "e11_measured4.csv")) if x is not None],
                  ignore_index=True)
    g = e.groupby(["N", "method"]).loss_dB
    tab(pd.concat({"max": g.max().unstack(), "mean": g.mean().unstack(), "median": g.median().unstack()}, axis=1),
        F4, "per aperture")
    g = e.groupby("method").loss_dB
    tab(pd.DataFrame({"max_all_apertures": g.max(), "median": g.median(), "mean": g.mean(),
                      "frac_within_1e-4dB": g.apply(lambda s: (s < 1e-4).mean())}), F4, "all apertures")
    big = e[e.N == e.N.max()]
    tab(big.groupby(["codebook", "K", "method"]).loss_dB.median().unstack("method"), F4,
        f"N={e.N.max()}: median loss per codebook and K")


@section
def a9_anytime(A):
    sec("A9. Anytime (e5, Fig. 3): median gap and time  [R1 (relaxation vs SR)]")
    e = add_gap(load([os.path.join(A, "main")], "e5_anytime.csv"), ["scenario", "seed"])
    t = e.groupby(["scenario", "method", "budget_kind", "budget"]).agg(
        median_time_s=("time_s", "median"), median_gap_x1e3=("gap", lambda s: 1e3 * s.median()),
        mean_gap_x1e3=("gap", lambda s: 1e3 * s.mean()))
    tab(t, F4)


# =================================================================== PART B
@section
def b1_gradients(R, R3):
    sec("B1. Gradient cost and memory (r1)  [R2-M1, R2-M9]")
    for d, pat in ((R, "r1_grad_*.csv"), (R3, "r1_grad_*.csv")):
        for f in sorted(glob.glob(os.path.join(d, pat))):
            e = pd.read_csv(f)
            t = e[["N", "K", "P", "t_cf_ms", "t_adf_ms", "t_adt_ms", "mem_cf_MB", "mem_adf_MB",
                   "t_relax_cf_s", "t_relax_adf_s", "mem_relax_cf_MB", "mem_relax_adf_MB",
                   "t_sr_sweep_s", "rel_err_adf"]].copy()
            t["adf/cf"] = t.t_adf_ms / t.t_cf_ms
            t["adt/cf"] = t.t_adt_ms / t.t_cf_ms
            t["mem adf/cf"] = t.mem_adf_MB / t.mem_cf_MB
            t["relax adf/cf"] = t.t_relax_adf_s / t.t_relax_cf_s
            t["SRsweep/relax"] = t.t_sr_sweep_s / t.t_relax_cf_s
            same_y = (e.y_relax_cf == e.y_relax_adf) | e.y_relax_cf.isna()
            tab(t.set_index(["K", "P", "N"]), F4, f"{os.path.basename(f)}  ({e.hw.iloc[0]}; "
                f"identical relaxation result cf vs adf in {int(same_y.sum())}/{len(e)} rows)")


@section
def b2_timing(R, R3):
    sec("B2. Solver times on an idle device (r8)  [R1 (SR code path), R2-M9]")
    for f in sorted(glob.glob(os.path.join(R, "r8_timing_*.csv")) + glob.glob(os.path.join(R3, "r8_timing_*.csv"))):
        e = pd.read_csv(f)
        t = e.groupby(["scenario", "K", "method"]).agg(time_s=("time_med_s", "median"),
                                                        t_relax_s=("t_relax_s", "median")).unstack(["scenario", "K"])
        tab(t, F4, f"{os.path.basename(f)}  ({e.hw.iloc[0]}, threads {e.threads.iloc[0]})")
        tm = e.groupby(["scenario", "method"]).time_med_s.median().unstack("method")
        r = pd.DataFrame(index=tm.index)
        for m in ("SR", "MPR+SR", "CQ+SR", "SMR", "SMR+SR"):
            if m in tm and "MPR" in tm:
                r[f"{m}/MPR"] = tm[m] / tm["MPR"]
        tab(r, F3, "time ratios relative to the MPR relaxation")


def merged(A, R, arch_name, new_pat, keys, cols):
    """archived paper results + new rows (reruns of archived methods get a '*')."""
    arch = load([os.path.join(A, "main")], arch_name)
    new = load([R], new_pat)
    new = new.copy()
    rerun = new.method.isin(arch.method.unique())
    new.loc[rerun, "method"] = new.loc[rerun, "method"] + "*"
    arch = arch[arch.seed.isin(new.seed.unique())]
    c = [k for k in cols if k in arch.columns and k in new.columns]
    return add_gap(pd.concat([arch[c], new[c]], ignore_index=True), keys), new


@section
def b3_softmax(A, R):
    sec("B3. Softmax relaxation SMR vs MPR (r2)  [R2-M10]")
    p = os.path.join(R, "r2_tune_best.json")
    if os.path.exists(p):
        txt("tuned SMR: " + json.dumps(json.load(open(p))))
    for name, arch, pat, keys, phys in (
            ("array", "e2_array.csv", "r2_array_*.csv", ["N", "K", "seed"], ["gain_dB", "psl_dB"]),
            ("ris", "e3_ris.csv", "r2_ris_*.csv", ["N", "K", "codebook", "seed"], ["user_mean_dB", "leak_mean_dB"])):
        cols = keys + ["method", "y", "y_rand", "time_s"] + phys
        d, new = merged(A, R, arch, pat, keys, cols)
        groups = [("", d)] if name == "array" else [(cb, d[d.codebook == cb]) for cb in sorted(d.codebook.unique())]
        for cb, D in groups:
            lab = f"{name} {cb}".strip()
            mean, med = gap_tables(D, ["N", "K"])
            tab(mean, F4, f"{lab}: mean gap x1e3 (best over archived + new runs; * = rerun)")
            tab(med, F4, f"{lab}: median gap x1e3")
            tab(D[D.K >= 2].groupby(["N", "method"]).gap.mean().unstack() * 1e3, F4, f"{lab}: mean gap x1e3, K=2..5")
            P = D.pivot_table(index=keys, columns="method", values="gap", aggfunc="first")
            if {"SMR+SR", "MPR+SR*"} <= set(P.columns):
                dlt = P["SMR+SR"] - P["MPR+SR*"]
                tab(pd.DataFrame({"SMR+SR better": (dlt < -1e-9).groupby(level="N").mean(),
                                  "equal": (dlt.abs() <= 1e-9).groupby(level="N").mean(),
                                  "SMR+SR worse": (dlt > 1e-9).groupby(level="N").mean()}), F3,
                    f"{lab}: per-instance comparison SMR+SR vs MPR+SR (fractions)")
            tab(D.groupby(["N", "method"])[phys].mean().unstack("method"), F3, f"{lab}: mean {', '.join(phys)}")
        # reproducibility of the archived MPR+SR
        A_ = load([os.path.join(A, "main")], arch).set_index(keys + ["method"]).y
        N_ = new.set_index(keys + ["method"]).y
        common = [i for i in N_.index if i[-1] == "MPR+SR*"]
        a = A_.reindex([i[:-1] + ("MPR+SR",) for i in common]).values
        b = N_.loc[common].values
        rel = np.abs(b - a) / np.maximum(np.abs(a), 1e-30)
        txt(f"{name}: rerun MPR+SR vs archived MPR+SR, relative |dy|: median {np.nanmedian(rel):.2e}, "
            f"max {np.nanmax(rel):.2e}, identical in {(rel == 0).mean():.1%} of {len(rel)} instances")
        tn = new[new.method.isin(["MPR*", "SMR"])]
        tab(tn.groupby(["N", "K", "method"]).time_s.median().unstack("method"), F4, f"{name}: relaxation time (s), median")


@section
def b3b_softmax_measured(R):
    sec("B3b. SMR on measured codebooks (r2 measured, r2 optimal)  [R2-M10]")
    e = load([R], "r2_measured_*.csv")
    if e is not None:
        tab(stats_by(paired_loss(e, ["codebook", "N", "seed"]), ["codebook", "N"]), F3,
            "measured RIS scenario: paired user-power loss vs MPR+SR (rerun), dB")
    o = load([R], "r2_optimal_*.csv")
    if o is not None:
        o = o.copy()
        o["family"] = np.where(o.codebook.str.startswith("measured"), "measured", o.codebook)
        g = o.groupby(["N", "family", "method"]).loss_dB
        tab(pd.concat({"max": g.max().unstack(), "mean": g.mean().unstack(),
                       "frac<1e-4": g.apply(lambda s: (s < 1e-4).mean()).unstack()}, axis=1), F4,
            "single receiver: loss to the exact optimum (dB)")


@section
def b4_dualband(R):
    sec("B4. Dual band: joint sum vs soft-min across bands (r3)  [R2-M8]")
    e = load([R], "r3_dualband_*.csv")
    t = e.groupby(["N", "design", "band"]).user_mean_dB.mean().unstack("band")
    t["worst band"] = e.groupby(["N", "design"]).worst_band_user_mean_dB.mean()
    tab(t, F3, "mean user power (dB) per band, and mean of the worse band")
    P = e.pivot_table(index=["N", "seed", "band"], columns="design", values="user_mean_dB", aggfunc="first")
    rows = []
    for (n, s, band), r in P.iterrows():
        ref = r.get(f"{band}-only")
        for dsg, v in r.items():
            rows.append(dict(N=n, band=band, design=dsg, loss_vs_band_only_dB=ref - v))
    L = pd.DataFrame(rows)
    tab(L.groupby(["N", "design", "band"]).loss_vs_band_only_dB.mean().unstack("band"), F3,
        "mean loss vs the single-band design of that band (dB)")
    tab(e.groupby(["N", "design"]).leak_mean_dB.mean().unstack("design"), F3, "mean leakage (dB)")


@section
def b5_ga(A, R):
    sec("B5. GA with equal wall-clock time and memetic GA (r4)  [R2-M12]")
    for name, arch, pat, keys, phys in (
            ("array", "e2_array.csv", "r4_ga_array_*.csv", ["N", "K", "seed"], ["gain_dB", "psl_dB"]),
            ("ris", "e3_ris.csv", "r4_ga_ris_*.csv", ["N", "K", "codebook", "seed"], ["user_mean_dB"])):
        cols = keys + ["method", "y", "y_rand", "time_s"] + phys
        d, new = merged(A, R, arch, pat, keys, cols)
        d = d[d.N.isin(new.N.unique())]
        show = ["GA", "GA-T", "GA-T+SR", "SR", "MPR+SR", "MPR+SR*"]
        D = d[d.method.isin(show)]
        by = ["N", "K"] if name == "array" else ["codebook", "N", "K"]
        mean, med = gap_tables(D, by)
        tab(mean, F4, f"{name}: mean gap x1e3")
        tab(D.groupby(by + ["method"]).time_s.median().unstack("method"), F4, f"{name}: median time (s)")
        tab(new.groupby(by + ["method"]).gens.median().unstack("method"), F4, f"{name}: GA generations (median)")
        tab(D.groupby(["N", "method"])[phys].mean().unstack("method"), F3, f"{name}: mean {', '.join(phys)}")


@section
def b6_exhaustive(R):
    sec("B6. Exact optimum by enumeration (r5): absolute reference  [R1]")
    e = load([R], "r5_exhaustive_*.csv")
    key = ["scenario", "codebook", "Nx", "Ny", "K", "seed"]
    by = ["scenario", "codebook", "Nx", "Ny", "K", "bits"]
    tab(e.groupby(by + ["method"]).hit.mean().unstack("method"), F3, "fraction of instances at the exact optimum")
    tab(e.groupby(by + ["method"]).gap_true.mean().unstack("method") * 1e3, F4, "mean gap to the exact optimum x1e3")
    tab(e.groupby(by + ["method"]).gap_true.max().unstack("method") * 1e3, F4, "max gap to the exact optimum x1e3")
    pm = e[e.method.isin(PAPER_METHODS)]
    best = pm.groupby(key).agg(y=("y", "min"), y_opt=("y_opt", "first"), y_rand=("y_rand", "first"))
    best["ref_gap"] = ((best.y - best.y_opt) / (best.y_rand - best.y_opt)).clip(lower=0)
    best["ref_is_opt"] = best.y - best.y_opt <= 1e-9 * best.y_opt.abs() + 1e-12
    g = best.groupby(level=["scenario", "codebook", "Nx", "Ny", "K"])
    tab(pd.DataFrame({"ref_is_opt": g.ref_is_opt.mean(), "ref_gap_max_x1e3": g.ref_gap.max() * 1e3,
                      "n": g.ref_gap.count()}), F4,
        "'best found by any method of the paper' (the gap reference) vs the exact optimum")
    tab(e.groupby(["scenario", "bits"]).t_enum_s.median().to_frame("enumeration time (s), median"), F4)


@section
def b7_anytime(R):
    sec("B7. Anytime with engineering metrics (r6)  [R2-M6, R1]")
    for sc, phys in (("array", ["gain_dB", "psl_dB"]), ("ris_practical", ["user_mean_dB", "leak_mean_dB"])):
        e = load([R], f"r6_anytime_{sc}_*.csv")
        if e is None:
            continue
        e = add_gap(e, ["scenario", "seed"])
        agg = dict(median_time_s=("time_s", "median"), median_gap_x1e3=("gap", lambda s: 1e3 * s.median()))
        for c in phys:
            agg[f"median_{c}"] = (c, "median")
        tab(e.groupby(["method", "budget_kind", "budget"]).agg(**agg), F4, sc)


@section
def b8_ideal(R):
    sec("B8. Ideal-design and CQ baselines on measured codebooks (r7)  [R2-M7]")
    e = load([R], "r7_ideal_*.csv")
    tab(stats_by(paired_loss(e, ["codebook", "N", "seed"]), ["codebook", "N"]), F3,
        "paired user-power loss vs MPR+SR, dB")
    tab(e.groupby(["codebook", "method"]).phi0_deg.first().unstack("method"), F3, "grid rotation used (deg)")
    tab(e.groupby("codebook").n_strong.first().to_frame("states >= amp floor"), F4)


# =================================================================== main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--archive", default=DEFAULT_ARCHIVE, help="archived results folder (main/, measured/)")
    ap.add_argument("--results", default=os.path.join(ROOT, "results"))
    ap.add_argument("--results_pu3", default=os.path.join(ROOT, "results_pu3"))
    ap.add_argument("--out", default=os.path.join(HERE, "analysis_revision.md"))
    a = ap.parse_args()
    A, R, R3 = a.archive, a.results, a.results_pu3
    OUT.append("# Revision analysis\n")
    OUT.append(f"archive: `{A}`  \nresults: `{R}`, `{R3}`\n")
    OUT.append("\n# Part A: archived results of the submitted paper\n")
    for f in (a1_measured_lut, a2_measured_table, a3_brisc_methods, a4_brisc_fig9b, a5_brisc_null,
              a6_table2, a7_table3, a8_optimality, a9_anytime):
        f(A)
    OUT.append("\n# Part B: revision runs\n")
    b1_gradients(R, R3)
    b2_timing(R, R3)
    b3_softmax(A, R)
    b3b_softmax_measured(R)
    b4_dualband(R)
    b5_ga(A, R)
    b6_exhaustive(R)
    b7_anytime(R)
    b8_ideal(R)
    with open(a.out, "w", encoding="utf-8") as f:
        f.write("\n".join(OUT))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
