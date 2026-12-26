"""R10 -- exact single-receiver optimum at large N (reply to R2 major 11, R1 on an
absolute reference; supports "large" in the title).

fast_single_user_optimum (rev_fast) replaces the O(N^2 S^2)-projection sweep of the
paper by one sorted sweep over per-element events (O(N S^3) + O(N S log(N S))).

  --part check   fast sweep vs the paper's single_user_optimum on the e11 instances
                 (16x16, 32x32, 45x45; ideal and practical K=1..5, measured tables):
                 both optima, their relative difference, both run times
  --part large   e11 instances (one receive point, direct link) at 128x128, 256x256,
                 512x512: exact optimum and the loss (dB) of CQ, CQ+SR, SR, MPR,
                 MPR+SR (paper code, eager) and of SR / MPR+SR with the fused SR
                 sweep (sr_impl=fused); method powers re-evaluated in complex128
"""
from rev_fast import *
from mpr.optimize import _sync

C128 = torch.complex128
BOOKS = {"ideal1": ("ideal", 1), "ideal2": ("ideal", 2), "ideal3": ("ideal", 3), "ideal4": ("ideal", 4),
         "ideal5": ("ideal", 5), "practical1": ("practical", 1), "practical2": ("practical", 2),
         "practical3": ("practical", 3), "practical4": ("practical", 4), "practical5": ("practical", 5),
         "lut3": ("measured-LUT-3bit", 3), "m4_3.6": ("measured-4bit-3.6GHz", 4),
         "m4_4": ("measured-4bit-4GHz", 4)}


def codebook(key):
    name, K = BOOKS[key]
    if name == "ideal":
        return name, K, ideal_phase_codebook(K)
    if name == "practical":
        return name, K, practical_ris_codebook(K)
    for lab, k, cb in measured_codebooks():
        if lab == name:
            return lab, k, cb
    raise KeyError(f"{name} not found (data/codebooks)")


def instance(Nx, Ny, seed):
    """the instance of experiments/e11_optimality.py"""
    return ris_problem(Nx, Ny, n_users=1, n_leak=0, n_freq=1, seed=seed)


def exact(o128, fast=True):
    _sync(o128.device)
    t = time.perf_counter()
    d = o128.d[0] if o128.d is not None else None
    if fast:
        p, s, info = fast_single_user_optimum(o128.B[0], o128.V, d)
    else:
        p, s = single_user_optimum(o128.B[0], o128.V, d)
        info = {}
    _sync(o128.device)
    return p, s, time.perf_counter() - t, info


def part_check(args):
    sizes = [(5, 4), (6, 6)] if args.quick else parse_sizes(args.sizes)
    books = ["ideal1", "ideal2", "practical3"] if args.quick else args.books.split(",")
    out = CSV("r10_check", args)
    for (Nx, Ny) in sizes:
        for seed in seeds(args):
            a, B, d, info = instance(Nx, Ny, seed)
            for key in books:
                name, K, cb = codebook(key)
                o128 = make_obj128(a, B, cb, d=d, device=args.device)
                p_ref, s_ref, t_ref, _ = exact(o128, fast=False)
                p_fast, s_fast, t_fast, inf = exact(o128, fast=True)
                row = dict(N=Nx * Ny, codebook=name, K=K, seed=seed, p_ref=p_ref, p_fast=p_fast,
                           rel_diff=(p_fast - p_ref) / p_ref, same_state=int(torch.equal(s_ref, s_fast)),
                           t_ref_s=t_ref, t_fast_s=t_fast, n_events=inf["n_events"],
                           sweep_vs_recomputed=(inf["p_sweep"] - p_fast) / p_fast, device=args.device)
                print(row, flush=True)
                out.write(row)
    out.close()


def part_large(args):
    sizes = [(12, 12)] if args.quick else parse_sizes(args.sizes)
    books = ["ideal3", "practical3"] if args.quick else args.books.split(",")
    methods = args.methods.split(",")
    it, sw = (20, 2) if args.quick else (300, 10)
    avail = impls_available(args.device)
    env = env_info(args.device)
    out = CSV("r10_large", args)
    for (Nx, Ny) in sizes:
        for seed in seeds(args):
            a, B, d, info = instance(Nx, Ny, seed)
            for key in books:
                name, K, cb = codebook(key)
                o128 = make_obj128(a, B, cb, d=d, device=args.device)
                p_opt, s_opt, t_ex, inf = exact(o128, fast=True)
                p_lemma, t_lemma = NAN, NAN
                if Nx * Ny <= args.lemma_max_N and o128.S <= args.lemma_max_S:
                    p_lemma, _, t_lemma, _ = exact(o128, fast=False)
                obj = make_obj(a, B, cb, d=d, args=args)
                base = dict(N=Nx * Ny, Nx=Nx, Ny=Ny, codebook=name, K=K, seed=seed, p_opt=p_opt,
                            t_exact_s=t_ex, n_events=inf["n_events"], p_lemma=p_lemma, t_lemma_s=t_lemma,
                            P=args.P, device=args.device, hw=env["hw"])
                row = dict(base, method="exact", p=p_opt, loss_dB=0.0, time_s=t_ex, sweeps=NAN)
                print(row, flush=True)
                out.write(row)
                res = []
                for m in methods:
                    if m.endswith("[fused]"):
                        if "fused" not in avail:
                            continue
                        if m.startswith("MPR+SR"):
                            r = mpr_relax(obj, P=args.P, iters=it, seed=seed)
                            run = SRRunner(obj, r["s"], seed=seed, impl="fused")
                            run.run(sw)
                            t = r["t_relax"] + run.elapsed
                        else:
                            run = SRRunner(obj, random_start(obj, args.P, seed), seed=seed, impl="fused")
                            run.run(sw)
                            t = run.elapsed
                        y, sb = best_of(obj, run.s)
                        res.append((m, sb, t, run.sweeps))
                    else:
                        r = run_methods(obj, args, methods=[m], iters=it, sweeps=sw, seed=seed)[0]
                        res.append((m, r["s"], r["time"], r.get("sweeps", NAN)))
                for m, sb, t, nsw in res:
                    p = -o128.value_states(sb[None].to(args.device))[0].item()
                    row = dict(base, method=m, p=p, loss_dB=10 * math.log10(p_opt / max(p, 1e-300)),
                               time_s=t, sweeps=nsw)
                    print(row, flush=True)
                    out.write(row)
                free(args.device)
    out.close()


def main():
    p = base_parser(__doc__)
    p.add_argument("--part", required=True, choices=["check", "large"])
    p.add_argument("--sizes", default=None)
    p.add_argument("--books", default=None)
    p.add_argument("--lemma_max_N", type=int, default=16384, help="also run the paper's sweep up to this N")
    p.add_argument("--lemma_max_S", type=int, default=8, help="... and up to this many states")
    args = p.parse_args()
    if args.part == "check":
        args.sizes = args.sizes or "16x16,32x32,45x45"
        args.books = args.books or ",".join(BOOKS)
    else:
        args.sizes = args.sizes or "128x128,256x256"
        args.books = args.books or "ideal3,practical3,practical5,lut3,m4_4"
        # --methods comes from base_parser (default None)
        args.methods = args.methods or "CQ,CQ+SR,SR,MPR,MPR+SR,SR[fused],MPR+SR[fused]"
    warmup(args)
    part_check(args) if args.part == "check" else part_large(args)


if __name__ == "__main__":
    main()
