"""R12 -- controller-class CPUs (reply to R2 major 9: deployability).

The paper's eager code on 1, 2, 4 and 8 CPU threads (x86 on PU1, Grace/ARM on PU3)
for the array (e2) and RIS (e3) instances at 16x16, 32x32 and 45x45, K = 3, with
P = 8 and 64 candidates: time and objective of the relaxation for T = 50, 100, 300
and of random-start SR after every sweep (up to 10).  Run on an otherwise idle
machine (exclusive phase of run_revision.py).
"""
from rev_fast import *


def main():
    p = base_parser(__doc__)
    p.add_argument("--threads_list", default="1,2,4,8")
    p.add_argument("--sizes", default="16x16,32x32,45x45")
    p.add_argument("--Ps", default="8,64")
    p.add_argument("--T_ladder", default="50,100,300")
    p.add_argument("--sweeps", type=int, default=10)
    p.add_argument("--K", type=int, default=3)
    p.add_argument("--scenarios", default="array,ris")
    args = p.parse_args()
    args.device = "cpu"
    q = args.quick
    threads = [1, 2] if q else [int(v) for v in args.threads_list.split(",")]
    sizes = [(6, 6)] if q else parse_sizes(args.sizes)
    Ps = [4] if q else [int(v) for v in args.Ps.split(",")]
    ladder = [5] if q else [int(v) for v in args.T_ladder.split(",")]
    nsw = 2 if q else args.sweeps
    env = env_info("cpu")
    out = CSV("r12_cpu", args)
    for nt in threads:
        torch.set_num_threads(nt)
        args.P = Ps[-1]
        warmup(args)
        for (Nx, Ny) in sizes:
            for seed in seeds(args):
                for sc in args.scenarios.split(","):
                    if sc == "array":
                        a, B, info = e2_instance(Nx, Ny, seed, M=150 if q else 500)
                        d, cb = None, ideal_phase_codebook(args.K)
                    else:
                        a, B, d, info = e3_instance(Nx, Ny, seed, n_freq=4 if q else 16)
                        cb = practical_ris_codebook(args.K)
                    obj = make_obj(a, B, cb, d=d, args=args)
                    base = dict(scenario=sc, N=obj.N, M=obj.M, K=args.K, seed=seed, threads=nt,
                                hw=env["hw"], host=env["host"], y_rand=y_random(obj))
                    for P in Ps:
                        for T in ladder:
                            r = mpr_relax(obj, P=P, iters=T, seed=seed)
                            row = dict(base, P=P, method="MPR", budget=T, time_s=r["t_relax"], y=r["y_round"])
                            print(row, flush=True)
                            out.write(row)

                        def pt(k, s, t, P=P):
                            row = dict(base, P=P, method="SR", budget=k, time_s=t, y=best_of(obj, s)[0])
                            print(row, flush=True)
                            out.write(row)

                        sr_trace(obj, random_start(obj, P, seed), nsw, seed, "eager", on_point=pt)
    out.close()


if __name__ == "__main__":
    main()
