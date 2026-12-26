"""R15 -- errors in the measured state table (robustness of designs that use it).

The design uses the measured table (3-bit LUT, digitized 4-bit table at 4 GHz); the
hardware follows a perturbed table:
  shared       one perturbed table for all elements (measurement / calibration error)
  per-element  an independent perturbation per element (fabrication spread)
with phase / relative amplitude errors (2 deg, 0.02), (5 deg, 0.05), (10 deg, 0.1).
Designs on the measured table (MPR+SR, MPR, SR, CQ+SR, CQ) are deployed on the
perturbed hardware and compared with MPR+SR designed on the true (perturbed)
table ("oracle").  RIS instance of e6 (8 users, 4 leakage points, 16 subcarriers),
32x32 and 45x45.
"""
from rev_fast import *

C128 = torch.complex128
LEVELS = [(2.0, 0.02), (5.0, 0.05), (10.0, 0.10)]


def main():
    p = base_parser(__doc__)
    p.add_argument("--sizes", default="32x32,45x45")
    p.add_argument("--books", default="measured-LUT-3bit,measured-4bit-4GHz")
    args = p.parse_args()
    args.methods = args.methods or "CQ,CQ+SR,SR,MPR,MPR+SR"          # --methods comes from base_parser
    q = args.quick
    sizes = [(6, 6)] if q else parse_sizes(args.sizes)
    it, sw = (10, 2) if q else (300, 10)
    levels = LEVELS[:1] if q else LEVELS
    books = {lab: (K, cb) for lab, K, cb in measured_codebooks()}
    methods = args.methods.split(",")
    warmup(args)
    out = CSV("r15_codebook_error", args)
    for (Nx, Ny) in sizes:
        for seed in seeds(args):
            a, B, d, info = e6_instance(Nx, Ny, seed, n_freq=4 if q else 16)
            for lab in args.books.split(","):
                K, cb = books[lab]
                obj = make_obj(a, B, cb, d=d, args=args)
                designs = run_methods(obj, args, methods=methods, iters=it, sweeps=sw, seed=seed)
                for (ph, am) in levels:
                    for kind in ("shared", "per-element"):
                        es = 9_000 + 100 * seed + int(10 * ph)
                        if kind == "shared":
                            cbt = per_element_variation(cb, 1, ph, am, seed=es)[0]
                        else:
                            cbt = per_element_variation(cb, obj.N, ph, am, seed=es)
                        ot = make_obj(a, B, cbt, d=d, args=args)
                        orc = mpr(ot, P=args.P, iters=it, refine_sweeps=sw, seed=seed)
                        rows = [(r["name"], r["s"], r["time"]) for r in designs] + [("oracle", orc["s"], orc["time"])]
                        for name, s, t in rows:
                            met = ris_metrics(ot.field(ot.X_states(s)).to(C128), info)
                            pred = ris_metrics(obj.field(obj.X_states(s)).to(C128), info)
                            row = dict(N=obj.N, codebook=lab, K=K, seed=seed, error=kind, phase_std_deg=ph,
                                       amp_std=am, method=name, y_true=ot.value_states(s[None])[0].item(),
                                       y_design=obj.value_states(s[None])[0].item(), time_s=t, **met,
                                       user_mean_dB_design_model=pred["user_mean_dB"])
                            print(row, flush=True)
                            out.write(row)
                free(args.device)
    out.close()


if __name__ == "__main__":
    main()
