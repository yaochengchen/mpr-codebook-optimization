"""R9 -- how much of the MPR-versus-SR time ratio is set by the implementation
(reply to R1 on the SR implementation; R2 major 9; the 16-22x of the abstract),
and the same quality-versus-time comparison at large N (title, R2 major 9 geometry).

In PyTorch eager mode both solvers are bound by kernel launches at N = 2025: an
MPR iteration is about 40 small GPU operations, an SR element update about 25,
and an SR sweep N of them.  Three implementations of each are compared, with the
same arithmetic and the same random streams (see rev_fast), so that the two
solvers can be compared at the same level of optimisation:
  MPR:  eager (paper) | graph (one iteration captured in a CUDA graph) | fused (two
        Triton kernels + two cuBLAS products per iteration, captured in CUDA graphs)
  SR:   eager (paper) | graph (one element update captured) | fused (one Triton
        kernel per sweep; one program per candidate walks all N elements)

  --part scaling   per N (square RIS apertures 32^2 ... 256^2, e5 RIS instance):
                   time of a T=300 relaxation and of one SR sweep for every
                   implementation, GPU operations per MPR iteration and per SR
                   element update (profiler), agreement of the states with eager
  --part anytime   Fig. 3 of the paper (e5 instances, same ladders) for every
                   implementation, with gain/PSL or user power/leakage at every
                   point; --Nx 64/128/256 gives the large-N version, --K the K sweep,
                   scenario ris_lut uses the measured 3-bit table.  --only_fused_mpr
                   runs only MPR [fused] and MPR+SR [fused] (added to earlier runs of
                   the same instances).  --ref adds long
                   runs (T=600 + 50 fused sweeps; 50 fused SR sweeps) that only
                   sharpen the reference of the normalized gap.
"""
from rev_fast import *

C128 = torch.complex128


def scen_objects(Nx, K, seed, scenarios, args):
    """e5 instances: array (ideal K-bit) and RIS (practical K-bit or the measured LUT)."""
    if "array" in scenarios:
        (a, B, info), (a2, B2, d2, info2) = e5_instances(Nx, seed, quick=args.quick)
    else:                                   # large N: build only the RIS instance of e5
        a2, B2, d2, info2 = e5_ris(Nx, seed, args.quick)
    out = {}
    for sc in scenarios:
        if sc == "array":
            out[sc] = (make_obj(a, B, ideal_phase_codebook(K), args=args), info, K)
        elif sc == "ris_practical":
            out[sc] = (make_obj(a2, B2, practical_ris_codebook(K), d=d2, args=args), info2, K)
        elif sc == "ris_lut":
            lab, Kl, cb = measured_codebooks()[0]
            assert lab == "measured-LUT-3bit"
            out[sc] = (make_obj(a2, B2, cb, d=d2, args=args), info2, Kl)
        else:
            raise ValueError(sc)
    return out


def metrics(sc, obj, s, info, grid):
    if sc == "array":
        return array_metrics(obj.X_states(s).to(C128), info, grid=grid)
    return ris_metrics(obj.field(obj.X_states(s)).to(C128), info)


# ------------------------------------------------------------------ scaling
def part_scaling(args):
    dev = args.device
    impls = [i for i in impls_available(dev) if i != "stepfn"]
    Nxs = [6, 10] if args.quick else [int(v) for v in args.Nxs.split(",")]
    K = args.K
    T = 20 if args.quick else args.T
    env = env_info(dev)
    out = CSV("r9_scaling", args)
    cuda = torch.device(dev).type == "cuda"
    for Nx in Nxs:
        seed = args.seed0
        a2, B2, d2, info2 = e5_ris(Nx, seed, args.quick)
        obj = make_obj(a2, B2, practical_ris_codebook(K), d=d2, args=args)
        N = obj.N
        big = N >= args.big_N
        reps = 1 if (args.quick or big) else args.reps
        base = dict(N=N, Nx=Nx, M=obj.M, K=K, P=args.P, device=dev, dtype=args.dtype, **env,
                    op="", impl="", time_s=NAN, time_min_s=NAN, t_setup_s=NAN, y=NAN, agree_eager=NAN,
                    units=NAN, kernels=NAN)                     # one column set for every row
        # ---- relaxation T iterations
        ref_s = None
        for impl in [i for i in impls if i in ("eager", "graph", "fused")]:
            ts, r = [], None
            for _ in range(reps):
                r = mpr_relax(obj, P=args.P, iters=T, seed=seed, impl=impl)
                ts.append(r["t_relax"])
            ts.sort()
            if impl == "eager":
                ref_s = r["s"]
            agree = (r["s"] == ref_s).float().mean().item()
            row = dict(base, op=f"mpr_T{T}", impl=impl, time_s=ts[len(ts) // 2], time_min_s=ts[0],
                       t_setup_s=r["t_setup"], y=r["y_round"], agree_eager=agree, units=T)
            print(row, flush=True)
            out.write(row)
        # ---- one SR sweep from the same random start
        s0 = random_start(obj, args.P, seed)
        ref_s = None
        for impl in impls:
            if impl == "eager" and N > args.eager_sr_max_N:
                continue
            ts, run = [], None
            for _ in range(reps):
                run = SRRunner(obj, s0, seed=seed, impl=impl)
                run.run(1)
                ts.append(run.elapsed)
            ts.sort()
            if impl == "eager":
                ref_s = run.s
            agree = (run.s == ref_s).float().mean().item() if ref_s is not None else NAN
            row = dict(base, op="sr_sweep", impl=impl, time_s=ts[len(ts) // 2], time_min_s=ts[0],
                       t_setup_s=run.t_setup, y=obj.value_states(run.s).min().item(), agree_eager=agree,
                       units=N)
            print(row, flush=True)
            out.write(row)
        # ---- GPU operations per MPR iteration / per SR element update (eager), per fused sweep
        if cuda and N <= args.count_max_N:
            k_lo = count_gpu_kernels(lambda: mpr_relax(obj, P=args.P, iters=2, seed=seed))
            k_hi = count_gpu_kernels(lambda: mpr_relax(obj, P=args.P, iters=12, seed=seed))
            k_sr = count_gpu_kernels(lambda: SRRunner(obj, s0, seed=seed).run(1))
            k_sr0 = count_gpu_kernels(lambda: SRRunner(obj, s0, seed=seed))
            rows = [dict(base, op="kernels_per_mpr_iter", impl="eager", kernels=(k_hi - k_lo) / 10),
                    dict(base, op="kernels_per_sr_element", impl="eager", kernels=(k_sr - k_sr0) / N)]
            if "fused" in impls:
                mpr_relax(obj, P=args.P, iters=2, seed=seed, impl="fused-nograph")       # compile
                k_lo = count_gpu_kernels(lambda: mpr_relax(obj, P=args.P, iters=2, seed=seed, impl="fused-nograph"))
                k_hi = count_gpu_kernels(lambda: mpr_relax(obj, P=args.P, iters=12, seed=seed, impl="fused-nograph"))
                rows.append(dict(base, op="kernels_per_mpr_iter", impl="fused", kernels=(k_hi - k_lo) / 10))
                run = SRRunner(obj, s0, seed=seed, impl="fused")
                k_f = count_gpu_kernels(lambda: run.run(1))
                rows.append(dict(base, op="kernels_per_sr_sweep", impl="fused", kernels=k_f))
            for row in rows:
                print(row, flush=True)
                out.write(row)
        free(dev)
    out.close()


# ------------------------------------------------------------------ anytime
def part_anytime(args):
    dev = args.device
    avail = impls_available(dev)
    Nx = 8 if args.quick else args.Nx
    scenarios = args.scenarios.split(",")
    ladder = [3, 6] if args.quick else [int(v) for v in args.T_ladder.split(",")]
    q = args.quick
    sr_max = {"eager": 2 if q else args.sr_eager_max, "graph": 2 if q else args.sr_graph_max,
              "fused": 2 if q else args.sr_fused_max}
    nf = 2 if q else args.mprsr_fused_max
    if args.only_fused_mpr:
        mpr_impls, sr_impls = ("fused",), ()
        mprsr = [("fused", "fused", nf)]
    else:
        mpr_impls, sr_impls = ("eager", "graph", "fused"), ("eager", "graph", "fused")
        mprsr = [("eager", "eager", 2 if q else args.mprsr_eager_max),
                 ("graph", "graph", 2 if q else args.mprsr_eager_max),
                 ("graph", "fused", nf), ("fused", "fused", nf)]
    T_sr = 5 if q else args.mprsr_T
    grid = 128 if q else 512
    env = env_info(dev)
    outs = {}
    for seed in seeds(args):
        objs = scen_objects(Nx, args.K, seed, scenarios, args)
        for sc, (obj, info, K) in objs.items():
            if sc not in outs:
                outs[sc] = CSV(f"r9_anytime_{sc}", args)
            out = outs[sc]
            yr = y_random(obj)
            base = dict(scenario=sc, N=obj.N, Nx=Nx, M=obj.M, K=K, seed=seed, P=args.P, y_rand=yr,
                        device=dev, hw=env["hw"], host=env["host"])

            def write(method, impl, kind, budget, t, s_all, setup=0.0, seq=NAN):
                y, sb = best_of(obj, s_all)
                row = dict(base, method=method, impl=impl, budget_kind=kind, budget=budget, time_s=t,
                           t_setup_s=setup, y=y, seq_steps=seq, **metrics(sc, obj, sb, info, grid))
                print(row, flush=True)
                out.write(row)

            # MPR ladder
            for impl in mpr_impls:
                if impl not in avail:
                    continue
                for T in ladder:
                    r = mpr_relax(obj, P=args.P, iters=T, seed=seed, impl=impl)
                    write("MPR", impl, "iters", T, r["t_relax"], r["s"], r["t_setup"], T)
            # random-start SR, every sweep
            s0 = random_start(obj, args.P, seed)
            for impl in sr_impls:
                if impl not in avail or (impl == "eager" and obj.N > args.eager_sr_max_N):
                    continue
                holder = {}

                def pt(k, s, t, impl=impl, holder=holder):
                    write("SR", impl, "sweeps", k, t, s, holder.get("setup", 0.0), k * obj.N)

                run = SRRunner(obj, s0, seed=seed, impl=impl)
                holder["setup"] = run.t_setup
                last = [0]

                def cb(k, r, pt=pt, last=last):
                    last[0] = k
                    pt(k, r.s, r.elapsed)

                run.run(sr_max[impl], cb)
                for k in range(last[0] + 1, sr_max[impl] + 1):
                    pt(k, run.s, run.elapsed)
            # MPR (T_sr iterations) + SR, every sweep
            for rimpl, simpl, nmax in mprsr:
                if rimpl not in avail or simpl not in avail:
                    continue
                if simpl == "eager" and obj.N > args.eager_sr_max_N:
                    continue
                r = mpr_relax(obj, P=args.P, iters=T_sr, seed=seed, impl=rimpl)
                tag = rimpl if rimpl == simpl else f"{rimpl}+{simpl}"
                run = SRRunner(obj, r["s"], seed=seed, impl=simpl)
                setup = r["t_setup"] + run.t_setup
                last = [0]

                def cb(k, rr, tag=tag, setup=setup, r=r, last=last):
                    last[0] = k
                    write("MPR+SR", tag, "sweeps", k, r["t_relax"] + rr.elapsed, rr.s, setup, T_sr + k * obj.N)

                run.run(nmax, cb)
                for k in range(last[0] + 1, nmax + 1):
                    write("MPR+SR", tag, "sweeps", k, r["t_relax"] + run.elapsed, run.s, setup,
                          T_sr + k * obj.N)
            # long reference runs (only to sharpen the gap reference)
            if args.ref and "fused" in avail and not args.only_fused_mpr:
                nlong = 3 if q else 50
                r = mpr_relax(obj, P=args.P, iters=6 if q else 600, seed=seed, impl="graph")
                run = SRRunner(obj, r["s"], seed=seed, impl="fused")
                run.run(nlong)
                write("REF-MPR+SR", "graph+fused", "sweeps", run.sweeps, r["t_relax"] + run.elapsed, run.s,
                      r["t_setup"] + run.t_setup)
                run = SRRunner(obj, random_start(obj, args.P, seed + 100_000), seed=seed + 100_000, impl="fused")
                run.run(nlong)
                write("REF-SR", "fused", "sweeps", run.sweeps, run.elapsed, run.s, run.t_setup)
            free(dev)
    for o in outs.values():
        o.close()


def main():
    p = base_parser(__doc__)
    p.add_argument("--part", required=True, choices=["scaling", "anytime"])
    p.add_argument("--K", type=int, default=3)
    # scaling
    p.add_argument("--Nxs", default="32,45,64,128,256")
    p.add_argument("--T", type=int, default=300)
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--big_N", type=int, default=16384, help="one repetition from this N on")
    p.add_argument("--count_max_N", type=int, default=2025, help="profile kernels up to this N")
    # anytime
    p.add_argument("--Nx", type=int, default=45)
    p.add_argument("--scenarios", default="array,ris_practical")
    p.add_argument("--T_ladder", default="10,25,50,100,200,300,600")
    p.add_argument("--sr_eager_max", type=int, default=20)
    p.add_argument("--sr_graph_max", type=int, default=20)
    p.add_argument("--sr_fused_max", type=int, default=30)
    p.add_argument("--mprsr_T", type=int, default=100)
    p.add_argument("--mprsr_eager_max", type=int, default=10)
    p.add_argument("--mprsr_fused_max", type=int, default=20)
    p.add_argument("--eager_sr_max_N", type=int, default=1 << 30, help="skip eager SR above this N")
    p.add_argument("--ref", action="store_true")
    p.add_argument("--only_fused_mpr", action="store_true")
    args = p.parse_args()
    warmup(args)
    if args.part == "scaling":
        part_scaling(args)
    else:
        part_anytime(args)


if __name__ == "__main__":
    main()
