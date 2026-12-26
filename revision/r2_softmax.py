"""R2 -- softmax (categorical) relaxation vs the multilinear relaxation (reply to R2 major 10).

SMR:  X_j = sum_s p_js V_js,  p_j = softmax(theta_j) over the 2^K states of element j.
It does not depend on the bit labelling and covers the convex hull of the states.
It uses the same Adam schedule, iteration count, candidate batch P, rounding
(argmax) and exact refinement as MPR; an annealed entropy penalty plays the role
of MPR's binarization penalty.  Its two hyper-parameters (lr, lam_max) are tuned
on separate instances (--part tune, seeds 1000+) and written to
results/r2_tune_best.json, which every other part reads.

  --part tune      lr x lam_max grid, 32x32, K=3,5, array + practical RIS   -> r2_tune, r2_tune_best.json
  --part array     e2 instances (same seeds -> same instances as the paper) -> r2_array
  --part ris       e3 instances, ideal + practical codebooks                -> r2_ris
  --part measured  e6 RIS scenario, measured LUT (3-bit) + 4-bit table      -> r2_measured
  --part optimal   e11 single receiver, loss to the exact optimum (Lemma 1) -> r2_optimal
MPR and MPR+SR are re-run in the same jobs (same-run reference and a
reproducibility check against the archived results).
"""
from rev_common import *

M_NEW = ["MPR", "MPR+SR", "SMR", "SMR+SR"]


def methods_of(args):
    return args.methods.split(",") if args.methods else M_NEW


def part_tune(args):
    import pandas as pd
    lrs, lams = ([0.1], [0.5]) if args.quick else ([0.03, 0.1, 0.3], [0.125, 0.5, 2.0])
    Nx = 10 if args.quick else 32
    Ks = [3] if args.quick else [3, 5]
    it = 50 if args.quick else 300
    out = CSV("r2_tune", args)
    rows = []
    for seed in seeds(args):
        arr = e2_instance(Nx, Nx, seed, M=150 if args.quick else 500)
        ris = e3_instance(Nx, Nx, seed, n_freq=4 if args.quick else 16)
        for scen, (aa, BB, dd), cbf in (("array", (arr[0], arr[1], None), ideal_phase_codebook),
                                       ("ris_practical", (ris[0], ris[1], ris[2]), practical_ris_codebook)):
            for K in Ks:
                obj = make_obj(aa, BB, cbf(K), d=dd, args=args)
                base = dict(scenario=scen, N=obj.N, K=K, seed=seed, y_rand=y_random(obj))
                r = mpr(obj, P=args.P, iters=it, refine_sweeps=0, seed=seed)
                runs = [("MPR", 0.05, 2.0, r)]
                for lr in lrs:
                    for lam in lams:
                        runs.append(("SMR", lr, lam, smr(obj, P=args.P, iters=it, refine_sweeps=0,
                                                         seed=seed, lr=lr, lam_max=lam)))
                for name, lr, lam, r in runs:
                    row = dict(base, method=name, lr=lr, lam_max=lam, y_round=r["y_round"], t_relax=r["t_relax"])
                    print(row, flush=True)
                    out.write(row)
                    rows.append(row)
    out.close()
    df = pd.DataFrame(rows)
    key = ["scenario", "K", "seed"]
    b = df.groupby(key).y_round.transform("min")
    df["gap"] = ((df.y_round - b) / (df.y_rand - b)).clip(lower=0)
    s = df[df.method == "SMR"].groupby(["lr", "lam_max"]).gap.mean()
    lr, lam = s.idxmin()
    best = dict(lr=float(lr), lam_max=float(lam), smr_mean_gap=float(s.min()),
                mpr_mean_gap=float(df[df.method == "MPR"].gap.mean()),
                grid={f"lr={k[0]:g},lam_max={k[1]:g}": float(v) for k, v in s.items()},
                criterion="mean normalized gap of the rounded relaxation (no refinement), "
                          "best = min over all runs of the instance; tuning seeds "
                          f"{args.seed0}..{args.seed0 + args.seeds - 1}")
    with open(os.path.join(RESULTS, "r2_tune_best.json"), "w") as f:
        json.dump(best, f, indent=1)
    print("SMR tuned:", best, flush=True)


def part_array(args):
    sizes = [(8, 8)] if args.quick else parse_sizes(args.sizes)
    Ks = [2, 3] if args.quick else [1, 2, 3, 4, 5]
    it, sw = (50, 2) if args.quick else (300, 10)
    kw = smr_params()
    out = CSV("r2_array", args)
    for (Nx, Ny) in sizes:
        for seed in seeds(args):
            a, B, info = e2_instance(Nx, Ny, seed, M=150 if args.quick else 500)
            for K in Ks:
                obj = make_obj(a, B, ideal_phase_codebook(K), args=args)
                yr = y_random(obj)
                for r in run_any(obj, args, methods_of(args), iters=it, sweeps=sw, seed=seed, smr_kw=kw):
                    X = obj.X_states(r["s"]).to(torch.complex128)
                    met = array_metrics(X, info, grid=128 if args.quick else 512)
                    row = dict(N=Nx * Ny, K=K, seed=seed, method=r["name"], y=r["y"], y_rand=yr,
                               time_s=r["time"], y_round=r.get("y_round", NAN), t_relax=r.get("t_relax", NAN),
                               smr_lr=kw["lr"], smr_lam=kw["lam_max"], **met)
                    print(row, flush=True)
                    out.write(row)
    out.close()


def part_ris(args):
    sizes = [(8, 8)] if args.quick else parse_sizes(args.sizes)
    Ks = [2, 3] if args.quick else [1, 2, 3, 4, 5]
    it, sw = (50, 2) if args.quick else (300, 10)
    kw = smr_params()
    out = CSV("r2_ris", args)
    for (Nx, Ny) in sizes:
        for seed in seeds(args):
            a, B, d, info = e3_instance(Nx, Ny, seed, n_freq=4 if args.quick else 16)
            for K in Ks:
                for cbname, cb in (("ideal", ideal_phase_codebook(K)), ("practical", practical_ris_codebook(K))):
                    obj = make_obj(a, B, cb, d=d, args=args)
                    yr = y_random(obj)
                    for r in run_any(obj, args, methods_of(args), iters=it, sweeps=sw, seed=seed, smr_kw=kw):
                        z = obj.field(obj.X_states(r["s"])).to(torch.complex128)
                        row = dict(N=Nx * Ny, M=obj.M, K=K, codebook=cbname, seed=seed, method=r["name"],
                                   y=r["y"], y_rand=yr, time_s=r["time"], y_round=r.get("y_round", NAN),
                                   t_relax=r.get("t_relax", NAN), smr_lr=kw["lr"], smr_lam=kw["lam_max"],
                                   **ris_metrics(z, info))
                        print(row, flush=True)
                        out.write(row)
    out.close()


def part_measured(args):
    sizes = [(8, 8)] if args.quick else parse_sizes(args.sizes)
    it, sw = (50, 2) if args.quick else (300, 10)
    kw = smr_params()
    books = measured_codebooks()
    if not books:
        print("no measured codebooks in data/codebooks -> nothing to do")
        return
    out = CSV("r2_measured", args)
    for label, K, cb in books:
        for (Nx, Ny) in sizes:
            for seed in seeds(args):
                a, B, d, info = e6_instance(Nx, Ny, seed, n_freq=4 if args.quick else 16)
                obj = make_obj(a, B, cb, d=d, args=args)
                yr = y_random(obj)
                for r in run_any(obj, args, methods_of(args), iters=it, sweeps=sw, seed=seed, smr_kw=kw):
                    z = obj.field(obj.X_states(r["s"])).to(torch.complex128)
                    row = dict(codebook=label, N=Nx * Ny, K=K, seed=seed, method=r["name"], y=r["y"],
                               y_rand=yr, time_s=r["time"], y_round=r.get("y_round", NAN),
                               t_relax=r.get("t_relax", NAN), **ris_metrics(z, info))
                    print(row, flush=True)
                    out.write(row)
    out.close()


def part_optimal(args):
    sizes = [(6, 6)] if args.quick else parse_sizes(args.sizes)
    Ks = [1, 2] if args.quick else [1, 2, 3, 4, 5]
    it, sw = (50, 2) if args.quick else (300, 10)
    kw = smr_params()
    out = CSV("r2_optimal", args)
    for (Nx, Ny) in sizes:
        for seed in seeds(args):
            a, B, d, info = ris_problem(Nx, Ny, n_users=1, n_leak=0, n_freq=1, seed=seed)
            jobs = [("ideal", K, ideal_phase_codebook(K)) for K in Ks]
            jobs += [("practical", K, practical_ris_codebook(K)) for K in Ks]
            jobs += measured_codebooks()
            for name, K, cb in jobs:
                obj = make_obj(a, B, cb, d=d, args=args)
                p_opt, _ = single_user_optimum(obj.B[0].to(torch.complex128), obj.V.to(torch.complex128),
                                               obj.d[0].to(torch.complex128))
                for r in run_any(obj, args, methods_of(args), iters=it, sweeps=sw, seed=seed, smr_kw=kw):
                    p_m = -r["y"]
                    row = dict(N=Nx * Ny, codebook=name, K=K, seed=seed, method=r["name"], p_opt=p_opt, p=p_m,
                               loss_dB=10 * math.log10(p_opt / max(p_m, 1e-30)), time_s=r["time"],
                               p_round=-r.get("y_round", NAN))
                    print(row, flush=True)
                    out.write(row)
    out.close()


def main():
    p = base_parser(__doc__)
    p.add_argument("--part", required=True, choices=["tune", "array", "ris", "measured", "optimal"])
    p.add_argument("--sizes", default=None, help="default: 16x16,32x32,45x45 (measured: 20x10,32x32,45x45)")
    args = p.parse_args()
    if args.sizes is None:
        args.sizes = "20x10,32x32,45x45" if args.part == "measured" else "16x16,32x32,45x45"
    warmup(args)
    dict(tune=part_tune, array=part_array, ris=part_ris, measured=part_measured,
         optimal=part_optimal)[args.part](args)


if __name__ == "__main__":
    main()
