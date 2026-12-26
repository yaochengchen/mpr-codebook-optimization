"""R4 -- genetic algorithm with a reasonable budget (reply to R2 major 12).

Per instance, MPR+SR is run first (same settings as the paper); then
  GA-T      the paper's GA (pop 128, same operators) for the SAME wall-clock time
            as MPR+SR (times --mult)
  GA-T+SR   memetic GA: the GA runs for the time of the MPR relaxation (times
            --mult), then the same exact SR (10 sweeps) is applied to its best P
            individuals -- the GA replaces the relaxation as initializer of SR
Both are compared with MPR+SR at (about) equal total time.  Same instances as
e2 (array) and e3 (RIS, ideal + practical codebook).
"""
from rev_common import *


def rows_for(obj, args, it, sw, seed):
    r_m = mpr(obj, P=args.P, iters=it, refine_sweeps=sw, seed=seed)
    r_m["name"] = "MPR+SR"
    pop = max(args.P, 128)
    r_ga = genetic_timed(obj, args.mult * r_m["time"], pop=pop, seed=seed)
    r_gs = genetic_timed(obj, args.mult * r_m["t_relax"], pop=pop, seed=seed,
                         refine_P=args.P, refine_sweeps=sw)
    return [r_m, r_ga, r_gs]


def main():
    p = base_parser(__doc__)
    p.add_argument("--part", required=True, choices=["array", "ris"])
    p.add_argument("--sizes", default="32x32,45x45")
    p.add_argument("--Ks", default="1,2,3,4,5")
    p.add_argument("--mult", type=float, default=1.0)
    args = p.parse_args()
    sizes = [(8, 8)] if args.quick else parse_sizes(args.sizes)
    Ks = [2, 3] if args.quick else [int(k) for k in args.Ks.split(",")]
    it, sw = (50, 2) if args.quick else (300, 10)
    warmup(args)
    out = CSV(f"r4_ga_{args.part}", args)
    for (Nx, Ny) in sizes:
        for seed in seeds(args):
            if args.part == "array":
                a, B, info = e2_instance(Nx, Ny, seed, M=150 if args.quick else 500)
                cases = [("ideal", ideal_phase_codebook(K), K, None) for K in Ks]
            else:
                a, B, d, info = e3_instance(Nx, Ny, seed, n_freq=4 if args.quick else 16)
                cases = [(nm, f(K), K, d) for K in Ks
                         for nm, f in (("ideal", ideal_phase_codebook), ("practical", practical_ris_codebook))]
            for cbname, cb, K, dd in cases:
                obj = make_obj(a, B, cb, d=dd, args=args)
                yr = y_random(obj)
                for r in rows_for(obj, args, it, sw, seed):
                    if args.part == "array":
                        met = array_metrics(obj.X_states(r["s"]).to(torch.complex128), info,
                                            grid=128 if args.quick else 512)
                    else:
                        met = ris_metrics(obj.field(obj.X_states(r["s"])).to(torch.complex128), info)
                    row = dict(N=Nx * Ny, K=K, codebook=cbname, seed=seed, method=r["name"], y=r["y"],
                               y_rand=yr, time_s=r["time"], gens=r.get("gens", -1),
                               t_relax=r.get("t_relax", NAN), mult=args.mult, **met)
                    print(row, flush=True)
                    out.write(row)
    out.close()


if __name__ == "__main__":
    main()
