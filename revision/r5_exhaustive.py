"""R5 -- absolute reference for the multi-point problems (reply to R1).

For small apertures (N K <= 25 bits by default, 27-28 bits with --extended, only the
27-28-bit cases with --only_extended) the
exact optimum of the multi-point objective is found by enumerating all 2^(NK)
configurations on the GPU (complex128).  All methods of the paper plus SMR are
run as in the main experiments (complex64, same P, iterations, sweeps); their
final configurations are re-evaluated in complex128.  This tells how far the
"best found by any method" reference used for the normalized gap is from the
true optimum, and how often each method attains the optimum.

  --part array   array scenario of e2 (ideal K-bit phase codebook)
  --part ris     RIS scenario of e3 (ideal and practical codebooks)
"""
from rev_common import *

CASES = [(6, 4, 1), (4, 3, 2), (4, 2, 3), (3, 2, 4), (5, 1, 5)]       # (Nx, Ny, K): 24-25 bits
EXTENDED = [(7, 4, 1), (7, 2, 2), (3, 3, 3), (7, 1, 4)]               # 27-28 bits
QUICK = [(3, 3, 1), (2, 2, 2)]


def main():
    p = base_parser(__doc__)
    p.add_argument("--part", required=True, choices=["array", "ris"])
    p.add_argument("--extended", action="store_true")
    p.add_argument("--only_extended", action="store_true", help="27-28-bit cases only")
    args = p.parse_args()
    if args.only_extended:
        cases = QUICK if args.quick else EXTENDED
    else:
        cases = QUICK if args.quick else (CASES + (EXTENDED if args.extended else []))
    it, sw, gens = (50, 2, 30) if args.quick else (300, 10, 500)
    methods = args.methods.split(",") if args.methods else METHODS + NEW_METHODS
    dev = args.device
    kw = smr_params()
    warmup(args)
    out = CSV(f"r5_exhaustive_{args.part}", args)
    for (Nx, Ny, K) in cases:
        for seed in seeds(args):
            if args.part == "array":
                # small apertures: cap the sidelobe exclusion radius (see small_null_factor)
                a, B, info = e2_instance(Nx, Ny, seed, M=150 if args.quick else 500,
                                         null_factor=small_null_factor(Nx, Ny))
                books = [("ideal", ideal_phase_codebook(K), None)]
            else:
                a, B, d, info = e3_instance(Nx, Ny, seed, n_freq=4 if args.quick else 16)
                books = [("ideal", ideal_phase_codebook(K), d), ("practical", practical_ris_codebook(K), d)]
            for cbname, cb, dd in books:
                obj = make_obj(a, B, cb, d=dd, args=args)
                o128 = make_obj128(a, B, cb, d=dd, device=dev)
                t0 = time.perf_counter()
                y_opt, _ = exhaustive_min(o128)
                t_enum = time.perf_counter() - t0
                yr = y_random(o128)
                for r in run_any(obj, args, methods, iters=it, sweeps=sw, ga_gens=gens, seed=seed, smr_kw=kw):
                    y = o128.value_states(r["s"][None].to(dev))[0].item()
                    row = dict(scenario=args.part, codebook=cbname, Nx=Nx, Ny=Ny, N=Nx * Ny, K=K,
                               bits=Nx * Ny * K, seed=seed, method=r["name"], y=y, y_opt=y_opt, y_rand=yr,
                               gap_true=max(0.0, (y - y_opt) / (yr - y_opt)),
                               hit=int(y - y_opt <= 1e-9 * abs(y_opt) + 1e-12),
                               time_s=r["time"], t_enum_s=t_enum,
                               null_factor=info.get("null_factor", NAN))
                    print(row, flush=True)
                    out.write(row)
    out.close()


if __name__ == "__main__":
    main()
