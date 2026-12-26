"""R8 -- end-to-end solver times on an otherwise idle device (reply to R1 on the SR
implementation and to R2 major 9 on GPU sharing and deployment hardware).

All methods share one Objective implementation: the same field and gain code,
the same dtype (complex64) and the same candidate batch P, all in PyTorch eager
mode on the same device.  After a warm-up, each (instance, method) is run --reps
times and the median is reported, together with the relaxation time of MPR/SMR.
Same instances as e2 (array, ideal codebook) and e3 (RIS, practical codebook).

    python r8_timing.py                                    # GPU (exclusive phase)
    python r8_timing.py --device cpu --threads 8 --methods MPR,SR,MPR+SR,SMR --seeds 3
"""
from rev_common import *

ALL = ["CQ", "CQ+SR", "MO", "MO+SR", "GA", "SR", "MPR", "MPR+SR", "SMR", "SMR+SR"]


def main():
    p = base_parser(__doc__)
    p.add_argument("--Nx", type=int, default=45)
    p.add_argument("--Ks", default="3")
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--scenarios", default="array,ris")
    args = p.parse_args()
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    Nx = 10 if args.quick else args.Nx
    Ks = [int(k) for k in args.Ks.split(",")]
    it, sw, gens = (50, 2, 30) if args.quick else (300, 10, 500)
    methods = args.methods.split(",") if args.methods else ALL
    reps = 1 if args.quick else args.reps
    kw = smr_params()
    env = env_info(args.device)
    warmup(args)
    out = CSV("r8_timing", args)
    for scen in args.scenarios.split(","):
        for seed in seeds(args):
            if scen == "array":
                a, B, info = e2_instance(Nx, Nx, seed, M=150 if args.quick else 500)
                d, cbf = None, ideal_phase_codebook
            else:
                a, B, d, info = e3_instance(Nx, Nx, seed, n_freq=4 if args.quick else 16)
                cbf = practical_ris_codebook
            for K in Ks:
                obj = make_obj(a, B, cbf(K), d=d, args=args)
                for m in methods:
                    ts, r = [], None
                    for _ in range(reps):
                        r = run_any(obj, args, [m], iters=it, sweeps=sw, ga_gens=gens, seed=seed, smr_kw=kw)[0]
                        ts.append(r["time"])
                    ts.sort()
                    row = dict(scenario=scen, N=obj.N, M=obj.M, K=K, seed=seed, method=m, y=r["y"],
                               time_med_s=ts[len(ts) // 2], time_min_s=ts[0],
                               t_relax_s=r.get("t_relax", NAN), P=args.P, device=args.device,
                               dtype=args.dtype, **env)
                    print(row, flush=True)
                    out.write(row)
    out.close()


if __name__ == "__main__":
    main()
