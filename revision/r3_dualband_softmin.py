"""R3 -- dual-band design with a fairness-aware joint objective (reply to R2 major 8).

Same instances as experiments/e6_measured.py (run_dualband).  Both bands are drawn
with the SAME seed, so they share the geometry (BS and user directions), the NLoS
matrix and the direct link d; only the LoS steering phases scale with frequency,
and each band uses its own measured 16-state codebook.  The control bits are shared.

Designs (all MPR+SR with the same P, iterations and sweeps):
  joint-sum            sum of the two per-band objectives (the paper)
  <f>-only             single-band design, evaluated on both bands (the paper)
  joint-softmin-<tau>  soft-min over the two bands of the mean user power (the
                       soft-min of eq. (3), applied across bands) + the same leakage
                       penalty.  tau is relative to the band power level s of the
                       joint-sum design; leak_weight 4 makes the tau -> infinity limit
                       equal to (1/2) x the joint-sum objective.
"""
from rev_common import *


def main():
    p = base_parser(__doc__)
    p.add_argument("--sizes", default="20x10,32x32,45x45")
    p.add_argument("--taus", default="0.3,0.1,0.03")
    p.add_argument("--table", default=TAB)
    args = p.parse_args()
    if not os.path.exists(args.table):
        print("no 16-state table", args.table)
        return
    sizes = [(8, 8)] if args.quick else parse_sizes(args.sizes)
    taus = [float(t) for t in args.taus.split(",")]
    freqs = table_frequencies(args.table)
    if len(freqs) < 2:
        print("table has fewer than two frequencies")
        return
    luts = [load_state_table(args.table, f) for f in freqs]
    labels = [f"{f:g}GHz" for f in freqs]
    K = 4
    f0 = sum(freqs) / len(freqs)
    it, sw = (50, 2) if args.quick else (300, 10)
    cdt, rdt = dtypes(args)
    dev = args.device
    warmup(args)
    out = CSV("r3_dualband", args)
    for (Nx, Ny) in sizes:
        for seed in seeds(args):
            comps, metas = [], []
            for f, lut in zip(freqs, luts):
                a, B, d, info = ris_problem(Nx, Ny, leak_weight=4.0, seed=seed, freq_ratios=[f / f0])
                cb = select_states(lut, K, rule="all").codebook
                comps.append((a.to(dev, rdt), B.to(dev, cdt),
                              codebook_to_coeffs(cb, "gray").to(dev, cdt), d.to(dev, cdt)))
                metas.append(info)
            Bs = [c[1] for c in comps]
            cs = [c[2] for c in comps]
            ds = [c[3] for c in comps]
            joint = FieldObjective(Bs, cs, Quadratic([c[0] for c in comps]), ds)
            per_band = [FieldObjective([c[1]], [c[2]], Quadratic([c[0]]), [c[3]]) for c in comps]
            designs = {"joint-sum": mpr(joint, P=args.P, iters=it, refine_sweeps=sw, seed=seed)}
            for lab, ob in zip(labels, per_band):
                designs[f"{lab}-only"] = mpr(ob, P=args.P, iters=it, refine_sweeps=sw, seed=seed)
            # power level of the joint-sum design (mean user power, averaged over bands)
            zs = joint.fields_states(designs["joint-sum"]["s"][None])
            lev = torch.stack([(z[0].abs() ** 2)[info["user_mask"].to(dev)].mean()
                               for z, info in zip(zs, metas)]).mean().item()
            # user index per row: band c for its user rows, -1 for leakage rows
            uidx = []
            for c, info in enumerate(metas):
                um = info["user_mask"]
                uidx.append(torch.where(um, torch.full(um.shape, c, dtype=torch.long),
                                        torch.full(um.shape, -1, dtype=torch.long)).to(dev))
            for tau in taus:
                F = SoftMinPower(uidx, n_users=len(comps), tau=tau, scale=lev, leak_weight=4.0)
                obj = FieldObjective(Bs, cs, F, ds)
                designs[f"joint-softmin-{tau:g}"] = mpr(obj, P=args.P, iters=it, refine_sweeps=sw, seed=seed)
            for name, r in designs.items():
                s = r["s"][None]
                mets = []
                for lab, ob, info in zip(labels, per_band, metas):
                    z = ob.fields_states(s)[0][0].to(torch.complex128)
                    mets.append((lab, ris_metrics(z, info)))
                worst = min(m["user_mean_dB"] for _, m in mets)
                for lab, met in mets:
                    row = dict(codebook="dualband", design=name, band=lab, N=Nx * Ny, K=K, seed=seed,
                               y_joint=joint.value_states(s)[0].item(), level=lev,
                               worst_band_user_mean_dB=worst, time_s=r["time"], **met)
                    print(row, flush=True)
                    out.write(row)
    out.close()


if __name__ == "__main__":
    main()
