"""R1 -- gradient cost and memory (reply to R2 major 1, R2 major 9).

Per (K, P, N), on the dense random instance of e1b_scaling.py (a and B i.i.d.
Gaussian; it is NOT an aperture geometry -- say so in Sec. VI-A):

  cf    closed form (paper, Prop. 2)                          obj.value_grad
  adf   reverse-mode AD through the SAME factorized forward     grad_autograd_fact
  adt   term-wise AD reference of the submitted paper         obj.value_grad_autograd

Recorded: median time of one call, extra peak GPU memory of one call, the
relative difference of the cf and adf gradients, one SR sweep, and a full
relaxation (T Adam steps, no refinement) driven by cf and by adf, with its
peak memory.  Run on an otherwise idle machine (run_revision.py does this in
its exclusive phase).

    python r1_grad_bench.py                                 # GPU, all sizes
    python r1_grad_bench.py --device cpu --threads 8        # controller-class proxy
    python r1_grad_bench.py --compile                       # + torch.compile variants
"""
from rev_common import *


def main():
    p = base_parser(__doc__)
    p.add_argument("--M", type=int, default=500)
    p.add_argument("--Ks", default="3,5")
    p.add_argument("--Ps", default="8,64")
    p.add_argument("--Ns", default=None, help="comma list (default depends on the device)")
    p.add_argument("--T", type=int, default=300)
    p.add_argument("--reps", type=int, default=20)
    p.add_argument("--term_max_N", type=int, default=16384, help="largest N for the term-wise AD")
    p.add_argument("--relax_max_N", type=int, default=32768, help="largest N for full relaxations")
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--compile", action="store_true", help="also time torch.compile'd cf and adf")
    args = p.parse_args()
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    dev = args.device
    on_cpu = torch.device(dev).type == "cpu"
    if args.Ns:
        Ns = [int(n) for n in args.Ns.split(",")]
    elif args.quick:
        Ns = [64, 256]
    elif on_cpu:
        Ns = [256, 1024, 2048]
    else:
        Ns = [256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072]
    Ks = [int(k) for k in args.Ks.split(",")]
    Ps = [int(q) for q in args.Ps.split(",")]
    T = 20 if args.quick else args.T
    reps = 3 if args.quick else args.reps
    M = 64 if args.quick else args.M
    cdt, rdt = dtypes(args)
    env = env_info(dev)
    out = CSV("r1_grad", args)
    warmup(args)
    for K in Ks:
        for P in Ps:
            for N in Ns:
                torch.manual_seed(0)
                a, B = random_problem(M=M, N=N, seed=0)
                obj = make_obj(a, B, practical_ris_codebook(K), args=args)
                x = torch.rand(P, N, K, dtype=rdt, device=dev)
                s = torch.randint(0, obj.S, (P, N), device=dev)
                cf = obj.value_grad
                adf = grad_autograd_fact(obj)
                do_term = N <= args.term_max_N
                do_relax = N <= args.relax_max_N
                row = dict(N=N, M=M, K=K, P=P, device=dev, dtype=args.dtype, **env)
                row["t_cf_ms"] = 1e3 * med_time(lambda: cf(x), reps, dev)
                row["t_adf_ms"] = 1e3 * med_time(lambda: adf(x), reps, dev)
                row["t_adt_ms"] = 1e3 * med_time(lambda: obj.value_grad_autograd(x), reps, dev) if do_term else NAN
                row["mem_cf_MB"] = peak_mb(lambda: cf(x), dev)
                row["mem_adf_MB"] = peak_mb(lambda: adf(x), dev)
                row["mem_adt_MB"] = peak_mb(lambda: obj.value_grad_autograd(x), dev) if do_term else NAN
                _, g1 = cf(x)
                _, g2 = adf(x)
                row["rel_err_adf"] = ((g1 - g2).abs().max() / g1.abs().max().clamp_min(1e-30)).item()
                del g1, g2
                if args.compile:
                    for nm, f in (("cf", cf), ("adf", adf)):
                        try:
                            fc = torch.compile(f)
                            row[f"t_{nm}_compiled_ms"] = 1e3 * med_time(lambda: fc(x), reps, dev, warm=5)
                        except Exception as e:          # complex dtypes are not supported everywhere
                            print("torch.compile failed for", nm, repr(e)[:300], flush=True)
                            row[f"t_{nm}_compiled_ms"] = NAN
                if do_relax:
                    row["t_sr_sweep_s"] = med_time(lambda: successive_refinement(obj, s, max_sweeps=1), 3, dev, warm=1)
                    row["t_relax_cf_s"] = med_time(lambda: mpr(obj, P=P, iters=T, refine_sweeps=0, seed=0), 3, dev, warm=1)
                    row["t_relax_adf_s"] = med_time(lambda: mpr(obj, P=P, iters=T, refine_sweeps=0, seed=0,
                                                                grad_fn=adf), 3, dev, warm=1)
                    row["mem_relax_cf_MB"] = peak_mb(lambda: mpr(obj, P=P, iters=5, refine_sweeps=0), dev)
                    row["mem_relax_adf_MB"] = peak_mb(lambda: mpr(obj, P=P, iters=5, refine_sweeps=0,
                                                                  grad_fn=adf), dev)
                    row["y_relax_cf"] = mpr(obj, P=P, iters=T, refine_sweeps=0, seed=0)["y"]
                    row["y_relax_adf"] = mpr(obj, P=P, iters=T, refine_sweeps=0, seed=0, grad_fn=adf)["y"]
                else:
                    for k in ("t_sr_sweep_s", "t_relax_cf_s", "t_relax_adf_s", "mem_relax_cf_MB",
                              "mem_relax_adf_MB", "y_relax_cf", "y_relax_adf"):
                        row[k] = NAN
                print(row, flush=True)
                out.write(row)
                del obj, B, x, s
                free(dev)
    out.close()


if __name__ == "__main__":
    main()
