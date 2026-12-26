"""Second-round revision analysis (r9-r15, r5 --only_extended) -> analysis_round2.md

    python analysis/analyze_round2.py                 # run from revision
    python analysis/analyze_round2.py --root <folder containing results/ and results_pu3/>

Sections
  C1  implementation scaling (r9 --part scaling): eager / CUDA graph / fused Triton SR
  C2  anytime at 45x45, K=3 (r9a_K3 on RTX, r9a_gh on GH200): every implementation
  C3  time to reach the median gap of MPR (T=300), all anytime runs (K sweep, large N)
  C4  final quality after refinement (MPR+SR vs SR), all anytime runs
  C5  exact single-receiver reference (r10): check against the paper's sweep, large N losses
  C6  gap reference at 45x45 (r11)
  C7  CPU threads (r12)
  C8  moving channel (r13)
  C9  coupling (r14)
  C10 table errors (r15)
  C11 27-28-bit enumeration (r5 --only_extended)
"""
import argparse
import glob
import os
import re

import numpy as np
import pandas as pd

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 50)
pd.set_option("display.max_rows", 500)


def load(root, pattern):
    files = []
    for sub in ("results", "results_pu3"):
        files += sorted(glob.glob(os.path.join(root, sub, pattern)))
    dfs = []
    for f in files:
        d = pd.read_csv(f)
        d["src"] = os.path.basename(f)
        d["folder"] = os.path.basename(os.path.dirname(f))
        dfs.append(d)
    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()


def block(df, fmt="{:.4g}"):
    if isinstance(df, pd.Series):
        df = df.to_frame()
    return "```\n" + df.to_string(float_format=lambda v: fmt.format(v)) + "\n```\n"


def q25(x):
    return x.quantile(0.25)


def q75(x):
    return x.quantile(0.75)


def device_label(hw):
    hw = str(hw)
    if "GH200" in hw:
        return "GH200"
    if "RTX" in hw:
        return "RTX PRO 6000"
    if "aarch64" in hw or "arm" in hw.lower():
        return "Grace"
    return hw


# ------------------------------------------------------------------ C1
def c1(root, out):
    d = load(root, "r9_scaling_*.csv")
    if d.empty:
        return
    d["dev"] = d["hw"].map(device_label)
    # the rerun with fused MPR (job r9s2_*) replaces the first scaling run of the same device
    new = d[d.src.str.contains("r9s2_")]
    d = pd.concat([new, d[~d.dev.isin(new.dev.unique())]], ignore_index=True)
    out.append("## C1. Implementation scaling (r9 --part scaling)\n")
    out.append("RIS instance of e5 (8 users, 4 leakage points, 16 subcarriers, M=192), practical 3-bit codebook, "
               "P=64, complex64. Times exclude CUDA-graph capture / Triton compilation (t_setup, listed separately). "
               "agree_eager: fraction of states equal to the eager result (one SR sweep from the same start, "
               "or the rounded relaxation).\n\n")
    for dev, g in d.groupby("dev"):
        t = g[g.op.isin(["mpr_T300", "sr_sweep"])].pivot_table(index="N", columns=["op", "impl"], values="time_s")
        out.append(f"**{dev}: time (s)**\n\n" + block(t))
        s = g[g.op.isin(["mpr_T300", "sr_sweep"])].pivot_table(index="N", columns=["op", "impl"], values="t_setup_s")
        out.append(f"**{dev}: setup (s)**\n\n" + block(s))
        a = g[g.op.isin(["mpr_T300", "sr_sweep"])].pivot_table(index="N", columns=["op", "impl"], values="agree_eager")
        out.append(f"**{dev}: agreement with eager**\n\n" + block(a))
        r = pd.DataFrame(index=t.index)
        r["SR sweep eager / fused"] = t[("sr_sweep", "eager")] / t[("sr_sweep", "fused")]
        r["SR sweep eager / graph"] = t[("sr_sweep", "eager")] / t[("sr_sweep", "graph")]
        r["MPR T300 eager / graph"] = t[("mpr_T300", "eager")] / t[("mpr_T300", "graph")]
        if ("mpr_T300", "fused") in t:
            r["MPR T300 eager / fused"] = t[("mpr_T300", "eager")] / t[("mpr_T300", "fused")]
            r["fused SR sweeps per MPR T300 (fused)"] = t[("mpr_T300", "fused")] / t[("sr_sweep", "fused")]
        r["fused SR sweeps per MPR T300 (graph)"] = t[("mpr_T300", "graph")] / t[("sr_sweep", "fused")]
        r["eager SR sweeps per MPR T300 (eager)"] = t[("mpr_T300", "eager")] / t[("sr_sweep", "eager")]
        out.append(f"**{dev}: ratios**\n\n" + block(r))
        k = g[g.op.str.startswith("kernels")].pivot_table(index="N", columns=["op", "impl"], values="kernels")
        if not k.empty:
            out.append(f"**{dev}: GPU operations (profiler)**\n\n" + block(k))


# ------------------------------------------------------------------ anytime helpers
def load_anytime(root):
    d = load(root, "r9_anytime_*.csv")
    if d.empty:
        return d
    d["dev"] = d["hw"].map(device_label)
    d["job"] = d["src"].map(lambda s: re.sub(r"_s\d+\.csv$", "", s).split("_")[-1])
    inst = ["dev", "scenario", "N", "K", "seed"]
    yb = d.groupby(inst)["y"].transform("min")
    d["gap"] = (d["y"] - yb) / (d["y_rand"] - yb)
    d["short_dB"] = np.nan
    if "gain_dB" in d:
        arr = d.scenario == "array"
        d.loc[arr, "short_dB"] = (d.groupby(inst)["gain_dB"].transform("max") - d["gain_dB"])[arr]
    if "user_mean_dB" in d:
        ris = d.scenario != "array"
        d.loc[ris, "short_dB"] = (d.groupby(inst)["user_mean_dB"].transform("max") - d["user_mean_dB"])[ris]
    d["curve"] = d["method"] + " [" + d["impl"] + "]"
    return d


def curve_table(g):
    t = g.groupby(["curve", "budget"]).agg(time_med=("time_s", "median"), gap_med=("gap", "median"),
                                           gap_mean=("gap", "mean"), gap_q75=("gap", q75),
                                           short_med_dB=("short_dB", "median"), n=("gap", "size"))
    return t


# ------------------------------------------------------------------ C2
def c2(d, out):
    out.append("## C2. Anytime at 45x45, K=3: every implementation (r9a)\n")
    out.append("Normalized gap against the best configuration found on the instance by any run in this file "
               "(including the REF runs); medians over instances. short_dB: shortfall in array gain (array) or "
               "mean user power (RIS) to the best value found on the instance. Times exclude setup.\n\n")
    g0 = d[(d.N == 2025) & (d.K == 3)]
    for (dev, sc), g in g0.groupby(["dev", "scenario"]):
        t = curve_table(g)
        keep = []
        for (c, b) in t.index:
            if c.startswith("SR") and b not in (1, 2, 3, 5, 10, 20, 30):
                continue
            if c.startswith("MPR+SR") and b not in (1, 2, 3, 5, 10, 20):
                continue
            keep.append((c, b))
        out.append(f"**{dev}, {sc}** ({g.seed.nunique()} instances)\n\n" + block(t.loc[keep]))


# ------------------------------------------------------------------ C3
def time_to(t, curve, target):
    """median time at the first budget of `curve` whose median gap <= target."""
    if curve not in t.index.get_level_values(0):
        return np.nan, np.nan
    c = t.loc[curve].sort_index()
    ok = c[c.gap_med <= target]
    if ok.empty:
        return np.nan, np.nan
    return ok.time_med.iloc[0], ok.index[0]


def c3(d, out):
    out.append("## C3. Time to reach the median gap of the relaxation (T=300)\n")
    out.append("Target: median gap of MPR [eager] at T=300 (the quantity behind the paper's 16-22x); "
               "gap_MPR_fused_T300 checks that the fused relaxation reaches the same gap. For each "
               "curve: median time at the first budget whose median gap is at or below the target (budget in "
               "brackets: iterations or sweeps). NaN: not reached within the ladder.\n\n")
    rows = []
    for (dev, sc, N, K), g in d.groupby(["dev", "scenario", "N", "K"]):
        t = curve_table(g)
        if ("MPR [eager]", 300) not in t.index:
            continue
        target = t.loc[("MPR [eager]", 300), "gap_med"]
        r = dict(dev=dev, scenario=sc, N=N, K=K, n=g.seed.nunique(), target_gap=target,
                 t_MPR_eager_T300=t.loc[("MPR [eager]", 300), "time_med"],
                 t_MPR_graph_T300=t.loc[("MPR [graph]", 300), "time_med"] if ("MPR [graph]", 300) in t.index else np.nan,
                 t_MPR_fused_T300=t.loc[("MPR [fused]", 300), "time_med"] if ("MPR [fused]", 300) in t.index else np.nan,
                 gap_MPR_fused_T300=t.loc[("MPR [fused]", 300), "gap_med"] if ("MPR [fused]", 300) in t.index else np.nan)
        for impl in ("eager", "graph", "fused"):
            tt, b = time_to(t, f"SR [{impl}]", target)
            r[f"t_SR_{impl}"] = tt
            r[f"sw_SR_{impl}"] = b
        r["ratio_eager (SR/MPR)"] = r["t_SR_eager"] / r["t_MPR_eager_T300"]
        r["ratio_graph (SR/MPR)"] = r["t_SR_graph"] / r["t_MPR_graph_T300"]
        r["ratio_fused (SR/MPR)"] = r["t_SR_fused"] / r["t_MPR_fused_T300"]
        r["ratio_fused/graph (SR/MPR)"] = r["t_SR_fused"] / r["t_MPR_graph_T300"]
        rows.append(r)
    out.append(block(pd.DataFrame(rows).set_index(["dev", "scenario", "N", "K"])))


# ------------------------------------------------------------------ C4
def c4(d, out):
    out.append("## C4. Quality after refinement: MPR+SR vs SR at matched sweeps and at matched time\n")
    out.append("Mean and median gap (x1e-3) after the last sweep of each curve, and the paper's budgets "
               "(MPR+SR: T=100 then 10 sweeps; SR: 10 sweeps). Fused curves run more sweeps (SR 30, MPR+SR 20).\n\n")
    rows = []
    for (dev, sc, N, K), g in d.groupby(["dev", "scenario", "N", "K"]):
        for curve, b in (("SR [eager]", 10), ("SR [graph]", 10), ("SR [fused]", 10), ("SR [fused]", 30),
                         ("MPR+SR [eager]", 5), ("MPR+SR [eager]", 10), ("MPR+SR [graph+fused]", 10),
                         ("MPR+SR [graph+fused]", 20), ("MPR+SR [fused]", 10), ("MPR+SR [fused]", 20),
                         ("REF-SR [fused]", None), ("REF-MPR+SR [graph+fused]", None)):
            h = g[g.curve == curve]
            if b is not None:
                h = h[h.budget == b]
            if h.empty:
                continue
            rows.append(dict(dev=dev, scenario=sc, N=N, K=K, curve=curve, budget=b if b else "long",
                             gap_mean_e3=1e3 * h.gap.mean(), gap_med_e3=1e3 * h.gap.median(),
                             short_med_dB=h.short_dB.median(), time_med=h.time_s.median(), n=len(h)))
    out.append(block(pd.DataFrame(rows).set_index(["dev", "scenario", "N", "K", "curve", "budget"])))
    # per-instance win/loss of MPR+SR (fused, 20 sweeps) vs SR (fused, 30 sweeps)
    rows = []
    for (dev, sc, N, K), g in d.groupby(["dev", "scenario", "N", "K"]):
        a = g[(g.curve == "MPR+SR [fused]") & (g.budget == 20)].set_index("seed")
        b = g[(g.curve == "SR [fused]") & (g.budget == 30)].set_index("seed")
        j = a[["y", "time_s"]].join(b[["y", "time_s"]], lsuffix="_mprsr", rsuffix="_sr", how="inner")
        if j.empty:
            continue
        tol = 1e-7 * j[["y_mprsr", "y_sr"]].abs().max(axis=1)
        rows.append(dict(dev=dev, scenario=sc, N=N, K=K, n=len(j),
                         mprsr_better=(j.y_mprsr < j.y_sr - tol).mean(), tie=((j.y_mprsr - j.y_sr).abs() <= tol).mean(),
                         sr_better=(j.y_sr < j.y_mprsr - tol).mean(),
                         t_mprsr=j.time_s_mprsr.median(), t_sr=j.time_s_sr.median()))
    out.append("**Per instance: MPR+SR [fused, T=100 + 20 sweeps] vs SR [fused, 30 sweeps]**\n\n" +
               (block(pd.DataFrame(rows).set_index(["dev", "scenario", "N", "K"])) if rows
                else "(no MPR+SR [fused] runs in the results)\n\n"))


# ------------------------------------------------------------------ C5
def c5(root, out):
    out.append("## C5. Exact single-receiver reference (r10)\n")
    c = load(root, "r10_check_*.csv")
    if not c.empty:
        c["S"] = 2 ** c.K
        t = c.groupby(["N", "codebook", "K"]).agg(max_abs_rel_diff=("rel_diff", lambda x: x.abs().max()),
                                                  same_state=("same_state", "mean"),
                                                  t_ref=("t_ref_s", "median"), t_fast=("t_fast_s", "median"),
                                                  events=("n_events", "median"))
        t["speedup"] = t.t_ref / t.t_fast
        out.append(f"**Check against the paper's sweep** ({len(c)} instance-codebook pairs; "
                   f"largest |relative difference| {c.rel_diff.abs().max():.2e}; identical optimal state in "
                   f"{100 * c.same_state.mean():.1f}%)\n\n" + block(t))
    L = load(root, "r10_large_*.csv")
    if not L.empty:
        L["dev"] = L["hw"].map(device_label)
        m = L[L.method != "exact"]
        t = m.groupby(["N", "codebook", "K", "method"]).agg(
            loss_med_dB=("loss_dB", "median"), loss_max_dB=("loss_dB", "max"),
            within_1e4=("loss_dB", lambda x: (x <= 1e-4).mean()), time_med=("time_s", "median"),
            sweeps_med=("sweeps", "median"), n=("loss_dB", "size"))
        ex = L[L.method == "exact"].groupby(["N", "codebook", "K"]).agg(t_exact=("t_exact_s", "median"),
                                                                       events=("n_events", "median"),
                                                                       p_lemma_check=("p_lemma", "count"))
        out.append("**Large apertures: loss to the exact optimum (dB)**\n\n" + block(t) +
                   "**Exact sweep: time (s) and events**\n\n" + block(ex))
        lm = L[(L.method == "exact") & L.p_lemma.notna()]
        if not lm.empty:
            out.append(f"Paper's sweep also run at N<=16384, S<=8 ({len(lm)} cases): largest |relative difference| "
                       f"{((lm.p_opt - lm.p_lemma) / lm.p_lemma).abs().max():.2e}\n\n")
        a = m.groupby(["N", "method"]).agg(loss_max_dB=("loss_dB", "max"),
                                           within_1e4=("loss_dB", lambda x: (x <= 1e-4).mean()),
                                           time_med=("time_s", "median"))
        out.append("**Over codebooks**\n\n" + block(a))


# ------------------------------------------------------------------ C6
def c6(root, out):
    d = load(root, "r11_refstab_*.csv")
    if d.empty:
        return
    out.append("## C6. Gap reference at 45x45 (r11)\n")
    out.append("paper_ref: best of SR, MPR, MPR+SR with the paper's budget (P=64). all_ref: best including SR-long "
               "(P=1024, 30 fused sweeps) and two MPR+SR-long runs (P=1024, T=600, 30 fused sweeps). "
               "shift = (paper_ref - all_ref) / (y_rand - all_ref), in units of the normalized gap.\n\n")
    inst = ["scenario", "K", "seed"]
    paper = d[d.method.isin(["SR", "MPR", "MPR+SR"])].groupby(inst).y.min().rename("paper_ref")
    allr = d.groupby(inst).y.min().rename("all_ref")
    yr = d.groupby(inst).y_rand.first()
    j = pd.concat([paper, allr, yr], axis=1)
    j["shift"] = (j.paper_ref - j.all_ref) / (j.y_rand - j.all_ref)
    tol = 1e-9 * j.all_ref.abs()
    j["improved"] = (j.paper_ref - j.all_ref) > tol
    t = j.groupby(["scenario", "K"]).agg(n=("shift", "size"), improved=("improved", "mean"),
                                         shift_med_e3=("shift", lambda x: 1e3 * x.median()),
                                         shift_max_e3=("shift", lambda x: 1e3 * x.max()))
    out.append(block(t))
    d = d.join(j[["paper_ref", "all_ref"]], on=inst)
    d["gap_paper"] = (d.y - d.paper_ref) / (d.y_rand - d.paper_ref)
    d["gap_all"] = (d.y - d.all_ref) / (d.y_rand - d.all_ref)
    t = d.groupby(["scenario", "K", "method"]).agg(gap_paper_mean_e3=("gap_paper", lambda x: 1e3 * x.mean()),
                                                   gap_all_mean_e3=("gap_all", lambda x: 1e3 * x.mean()),
                                                   hit_all=("gap_all", lambda x: (x <= 1e-9).mean()),
                                                   time_med=("time_s", "median"))
    out.append("**Mean gaps against both references (x1e-3), share of instances at the best known value**\n\n" + block(t))


# ------------------------------------------------------------------ C7
def c7(root, out):
    d = load(root, "r12_cpu_*.csv")
    if d.empty:
        return
    d["dev"] = d["hw"].map(device_label)
    out.append("## C7. CPU threads (r12)\n")
    out.append("Median time (s) over instances. SR: time after the given number of sweeps (includes the initial "
               "field).\n\n")
    t = d.groupby(["dev", "scenario", "N", "P", "threads", "method", "budget"]).time_s.median().unstack(["method", "budget"])
    out.append(block(t))


# ------------------------------------------------------------------ C8
def c8(root, out):
    d = load(root, "r13_warmstart_*.csv")
    if d.empty:
        return
    out.append("## C8. Moving channel (r13)\n")
    out.append("Frames 1..29 (frame 0 starts every method from the oracle design). *_next: the configuration "
               "computed on frame t, evaluated on frame t+1 (used during the next frame). Differences are to the "
               "oracle of the same frame, evaluated the same way; medians over frames and instances.\n\n")
    d = d[d.frame >= 1].copy()
    key = ["seed", "speed_kmh", "frame"]
    o = d[d.method == "oracle"].set_index(key)
    d = d.join(o[["user_mean_dB", "user_mean_dB_next", "y", "y_next"]], on=key, rsuffix="_or")
    d["d_user_now"] = d.user_mean_dB - d.user_mean_dB_or
    d["d_user_next"] = d.user_mean_dB_next - d.user_mean_dB_next_or
    t = d.groupby(["speed_kmh", "method"]).agg(rho=("rho", "first"), time_med=("time_s", "median"),
                                               time_q75=("time_s", q75),
                                               d_user_now_med=("d_user_now", "median"),
                                               d_user_next_med=("d_user_next", "median"),
                                               d_user_next_q25=("d_user_next", q25),
                                               user_next_med=("user_mean_dB_next", "median"))
    out.append(block(t))


# ------------------------------------------------------------------ C9
def c9(root, out):
    d = load(root, "r14_coupling_*.csv")
    if d.empty:
        return
    out.append("## C9. Neighbour coupling (r14)\n")
    out.append("y and user power under the coupled model. d_user: mean user power minus the best method on the "
               "instance (dB); gap: normalized to the best method on the instance and the random mean.\n\n")
    inst = ["K", "seed", "c"]
    yb = d.groupby(inst).y.transform("min")
    d["gap"] = (d.y - yb) / (d.y_rand - yb)
    d["d_user"] = d.user_mean_dB - d.groupby(inst).user_mean_dB.transform("max")
    d["model_err_dB"] = d.user_mean_dB_uncoupled_model - d.user_mean_dB
    t = d.groupby(["K", "c", "method"]).agg(gap_mean_e3=("gap", lambda x: 1e3 * x.mean()),
                                           d_user_med=("d_user", "median"), d_user_min=("d_user", "min"),
                                           uncoupled_prediction_err_dB=("model_err_dB", "median"),
                                           time_med=("time_s", "median"), n=("gap", "size"))
    out.append(block(t))


# ------------------------------------------------------------------ C10
def c10(root, out):
    d = load(root, "r15_codebook_error_*.csv")
    if d.empty:
        return
    out.append("## C10. Errors in the measured table (r15)\n")
    out.append("loss: oracle (MPR+SR designed on the true table) minus the design deployed on the true table, "
               "mean user power (dB); pred_err: user power predicted with the measured table minus the true one.\n\n")
    key = ["N", "codebook", "seed", "error", "phase_std_deg", "amp_std"]
    o = d[d.method == "oracle"].set_index(key).user_mean_dB.rename("oracle")
    d = d.join(o, on=key)
    d["loss"] = d.oracle - d.user_mean_dB
    d["pred_err"] = d.user_mean_dB_design_model - d.user_mean_dB
    t = d[d.method != "oracle"].groupby(["codebook", "N", "error", "phase_std_deg", "method"]).agg(
        loss_med=("loss", "median"), loss_max=("loss", "max"), pred_err_med=("pred_err", "median"),
        n=("loss", "size")).unstack("method")
    out.append(block(t))


# ------------------------------------------------------------------ C11
def c11(root, out):
    d = load(root, "r5_exhaustive_*.csv")
    if d.empty:
        return
    d = d[d.bits >= 27]
    if d.empty:
        return
    out.append("## C11. Exact optimum by enumeration, 27-28 bits (r5 --only_extended)\n")
    inst = ["scenario", "codebook", "Nx", "Ny", "K", "seed"]
    best = d.groupby(inst).gap_true.min()
    out.append(f"Best configuration of the compared methods is the exact optimum in {(best <= 1e-12).sum()} of "
               f"{len(best)} cases; largest remaining gap {best.max():.3g}.\n\n")
    t = d.pivot_table(index=["scenario", "codebook", "Nx", "Ny", "K"], columns="method", values="hit",
                      aggfunc="mean") * 100
    out.append("**Share of instances (%) in which each method reaches the optimum**\n\n" + block(t, "{:.0f}"))


def main():
    ap = argparse.ArgumentParser()
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--root", default=os.path.dirname(here))
    ap.add_argument("--out", default=os.path.join(here, "analysis_round2.md"))
    a = ap.parse_args()
    out = ["# Revision analysis, second round\n\n",
           f"Generated by analysis/analyze_round2.py from {{results, results_pu3}}.\n\n"]
    c1(a.root, out)
    d = load_anytime(a.root)
    if not d.empty:
        c2(d, out)
        c3(d, out)
        c4(d, out)
    c5(a.root, out)
    c6(a.root, out)
    c7(a.root, out)
    c8(a.root, out)
    c9(a.root, out)
    c10(a.root, out)
    c11(a.root, out)
    with open(a.out, "w", encoding="utf-8") as f:
        f.write("".join(out))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
