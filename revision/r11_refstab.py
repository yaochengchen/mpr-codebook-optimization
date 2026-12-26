"""R11 -- how good is the gap reference at N = 2025? (reply to R1: the gap is taken
against the best configuration found by any method)

On the paper's array (e2, ideal codebook) and model-based RIS (e3, practical
codebook) instances at 45x45, K = 2..5, the paper's runs (P=64; MPR T=300; 10 SR
sweeps) are repeated and compared with much longer searches:
  SR-long         random-start SR, P=1024, up to 30 sweeps (fused sweep)
  MPR+SR-long     MPR with P=1024, T=600, then up to 30 fused SR sweeps, two seeds
All final configurations are re-evaluated in complex128.  If the long searches do not
improve on the best of the paper's methods, that reference is unlikely to be far from
the optimum at this size; if they do, the analysis gives the corrected gaps.
"""
from rev_fast import *

C128 = torch.complex128


def main():
    p = base_parser(__doc__)
    p.add_argument("--part", required=True, choices=["array", "ris"])
    p.add_argument("--Nx", type=int, default=45)
    p.add_argument("--Ks", default="2,3,4,5")
    p.add_argument("--P_long", type=int, default=1024)
    p.add_argument("--T_long", type=int, default=600)
    p.add_argument("--sweeps_long", type=int, default=30)
    args = p.parse_args()
    Nx = 8 if args.quick else args.Nx
    Ks = [2, 3] if args.quick else [int(k) for k in args.Ks.split(",")]
    it, sw = (20, 2) if args.quick else (300, 10)
    PL = 16 if args.quick else args.P_long
    TL = 20 if args.quick else args.T_long
    SL = 2 if args.quick else args.sweeps_long
    dev = args.device
    avail = impls_available(dev)
    simpl = "fused" if "fused" in avail else "eager"
    rimpl = "graph" if "graph" in avail else "eager"
    warmup(args)
    out = CSV(f"r11_refstab_{args.part}", args)
    for seed in seeds(args):
        if args.part == "array":
            a, B, info = e2_instance(Nx, Nx, seed, M=150 if args.quick else 500)
            d, cbf = None, ideal_phase_codebook
        else:
            a, B, d, info = e3_instance(Nx, Nx, seed, n_freq=4 if args.quick else 16)
            cbf = practical_ris_codebook
        for K in Ks:
            obj = make_obj(a, B, cbf(K), d=d, args=args)
            o128 = make_obj128(a, B, cbf(K), d=d, device=dev)
            yr = y_random(o128)
            res = []
            for r in run_methods(obj, args, methods=["SR", "MPR", "MPR+SR"], iters=it, sweeps=sw, seed=seed):
                res.append((r["name"], r["s"], r["time"], args.P))
            run = SRRunner(obj, random_start(obj, PL, seed + 50_000), seed=seed + 50_000, impl=simpl)
            run.run(SL)
            res.append(("SR-long", best_of(obj, run.s)[1], run.elapsed, PL))
            for k, sd in enumerate((seed + 60_000, seed + 70_000)):
                rr = mpr_relax(obj, P=PL, iters=TL, seed=sd, impl=rimpl)
                run = SRRunner(obj, rr["s"], seed=sd, impl=simpl)
                run.run(SL)
                res.append((f"MPR+SR-long{k + 1}", best_of(obj, run.s)[1], rr["t_relax"] + run.elapsed, PL))
            for name, sb, t, P in res:
                y = o128.value_states(sb[None].to(dev))[0].item()
                row = dict(scenario=args.part, N=obj.N, K=K, seed=seed, method=name, y=y, y_rand=yr,
                           time_s=t, P=P, sr_impl=simpl if "long" in name else "eager")
                print(row, flush=True)
                out.write(row)
            free(dev)
    out.close()


if __name__ == "__main__":
    main()
