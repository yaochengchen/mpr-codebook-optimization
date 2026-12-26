"""R6 -- quality versus wall-clock budget in engineering units (reply to R2 major 6).

The anytime comparison of e5_anytime.py (Fig. 3), on the same instances and with
the same budget ladders, plus SMR / SMR+SR, recording for every point the
physical metrics as well as the objective:
  array : gain toward the steering direction and peak sidelobe level (dB)
  ris   : mean / minimum user power and leakage (dB)
"""
from rev_common import *

LADDER = {
    "MPR":    [("iters", t) for t in (10, 25, 50, 100, 200, 300, 600)],
    "MPR+SR": [("sweeps", k) for k in (1, 2, 3, 5, 10)],
    "SR":     [("sweeps", k) for k in (1, 2, 3, 5, 10, 20)],
    "CQ":     [("iters", t) for t in (25, 50, 100, 300, 600)],
    "MO":     [("iters", t) for t in (10, 25, 50, 100, 300)],
    "MO+SR":  [("sweeps", k) for k in (1, 3, 10)],
    "GA":     [("gens", g) for g in (50, 100, 200, 500, 1000, 2000)],
    "SMR":    [("iters", t) for t in (10, 25, 50, 100, 200, 300, 600)],
    "SMR+SR": [("sweeps", k) for k in (1, 2, 3, 5, 10)],
}


def run(obj, m, val, P, seed, kw):
    """identical to e5_anytime.run, plus SMR (MPR+SR / SMR+SR use 100 iterations, as in e5)."""
    ph = obj.V.angle().to(obj.rdtype)
    if m == "MPR":
        return mpr(obj, P=P, iters=val, refine_sweeps=0, seed=seed)
    if m == "MPR+SR":
        return mpr(obj, P=P, iters=100, refine_sweeps=val, seed=seed)
    if m == "SMR":
        return smr(obj, P=P, iters=val, refine_sweeps=0, seed=seed, **kw)
    if m == "SMR+SR":
        return smr(obj, P=P, iters=100, refine_sweeps=val, seed=seed, **kw)
    if m == "SR":
        return random_sr(obj, P=P, sweeps=val, seed=seed)
    if m == "CQ":
        return cont_quantize(obj, ph, P=P, iters=val, seed=seed)
    if m == "MO":
        return manifold_cq(obj, ph, P=P, iters=val, seed=seed)
    if m == "MO+SR":
        return manifold_cq(obj, ph, P=P, iters=100, refine_sweeps=val, seed=seed)
    if m == "GA":
        return genetic(obj, pop=max(P, 128), gens=val, seed=seed)
    raise ValueError(m)


def main():
    p = base_parser(__doc__)
    p.add_argument("--Nx", type=int, default=45)
    p.add_argument("--K", type=int, default=3)
    p.add_argument("--scenarios", default="array,ris_practical")
    args = p.parse_args()
    Nx = 10 if args.quick else args.Nx
    kw = smr_params()
    warmup(args)
    outs = {}
    for seed in seeds(args):
        (a, B, info), (a2, B2, d2, info2) = e5_instances(Nx, seed, quick=args.quick)
        scen = {"array": (make_obj(a, B, ideal_phase_codebook(args.K), args=args), info),
                "ris_practical": (make_obj(a2, B2, practical_ris_codebook(args.K), d=d2, args=args), info2)}
        for sc in args.scenarios.split(","):
            obj, inf = scen[sc]
            if sc not in outs:
                outs[sc] = CSV(f"r6_anytime_{sc}", args)
            yr = y_random(obj)
            for m, ladder in LADDER.items():
                if args.methods and m not in args.methods.split(","):
                    continue
                for kind, val in (ladder[:2] if args.quick else ladder):
                    val = 3 if (args.quick and kind == "iters") else val
                    r = run(obj, m, val, args.P, seed, kw)
                    if sc == "array":
                        met = array_metrics(obj.X_states(r["s"]).to(torch.complex128), inf,
                                            grid=128 if args.quick else 512)
                    else:
                        met = ris_metrics(obj.field(obj.X_states(r["s"])).to(torch.complex128), inf)
                    row = dict(scenario=sc, N=obj.N, K=args.K, seed=seed, method=m, budget_kind=kind,
                               budget=val, y=r["y"], y_rand=yr, time_s=r["time"], **met)
                    print(row, flush=True)
                    outs[sc].write(row)
    for o in outs.values():
        o.close()


if __name__ == "__main__":
    main()
