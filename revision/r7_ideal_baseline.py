"""R7 -- the ideal-phase design baseline on the measured codebooks (reply to R2 major 7).

e6 designs with the ideal uniform K-bit codebook (MPR+SR) and applies, per element,
the measured state with the nearest phase.  On the 3-bit LUT three of the eight
uniform phases land on the -20.6 dB resonance state.  Variants:

  ideal-design         unrotated grid, nearest of all measured states (paper, e6)
  ideal-design-excl    unrotated grid, nearest of the states with |Gamma| >= --amp_floor_dB
  ideal-rot            grid rotated by phi0 that minimises the largest distance from a
                       grid phase to its nearest measured phase (all states); the design
                       is re-optimised with the rotated ideal codebook
  ideal-rot-excl       the same, rotation aligned to and mapping restricted to the strong states
  CQ                   continuous phases -> nearest measured phase (paper)
  CQ-excl              the same continuous solution, nearest strong state
  MPR+SR               measured codebook used directly (paper, reference)
Same instances (e6 RIS scenario) and seeds as e6.
"""
import cmath

from rev_common import *


def wrap(p):
    return torch.remainder(p + math.pi, 2 * math.pi) - math.pi


def inv_map(K):
    """state q -> bit pattern s with V[s] = v_q (Gray mapping, as make_obj)."""
    m = bit_to_state_map(K, "gray")
    inv = torch.empty_like(m)
    inv[m] = torch.arange(len(m))
    return inv


def align_rotation(meas_ph, S, allowed, n=3600):
    """phi0 in [0, 2 pi / S) minimising max_q min_allowed |wrap(2 pi q / S + phi0 - phase)|."""
    phis = torch.arange(n, dtype=torch.float64) * (2 * math.pi / S / n)
    grid = 2 * math.pi * torch.arange(S, dtype=torch.float64) / S
    cand = meas_ph[allowed]
    dist = wrap(grid[None, :, None] + phis[:, None, None] - cand[None, None, :]).abs().min(-1).values
    return phis[int(dist.max(-1).values.argmin())].item()


def deploy(q_ideal, phi0, K, meas_ph, allowed, inv):
    """ideal state indices (N,) -> bit patterns of the nearest allowed measured states."""
    ph = wrap(2 * math.pi * q_ideal.double() / (1 << K) + phi0)
    diff = wrap(ph[:, None] - meas_ph[None, :]).abs()
    diff[:, ~allowed] = float("inf")
    return inv[diff.argmin(-1)]


@torch.no_grad()
def cq_theta(obj, P=64, iters=300, lr=0.05, seed=0):
    """the continuous-phase solution of cont_quantize (same seed -> same theta)."""
    torch.manual_seed(seed)
    th = 2 * math.pi * torch.rand(P, obj.N, dtype=obj.rdtype, device=obj.device)
    m = torch.zeros_like(th)
    v = torch.zeros_like(th)
    b1, b2, eps = 0.9, 0.999, 1e-8
    for t in range(1, iters + 1):
        X = torch.polar(torch.ones_like(th), th).to(obj.cdtype)
        g = obj.g_from_field(obj.field(X))
        gr = 2 * (g * 1j * X).real
        m.mul_(b1).add_(gr, alpha=1 - b1)
        v.mul_(b2).addcmul_(gr, gr, value=1 - b2)
        th = th - lr * (m / (1 - b1 ** t)) / ((v / (1 - b2 ** t)).sqrt() + eps)
    return th


def main():
    p = base_parser(__doc__)
    p.add_argument("--sizes", default="20x10,32x32,45x45")
    p.add_argument("--amp_floor_dB", type=float, default=-10.0)
    args = p.parse_args()
    sizes = [(8, 8)] if args.quick else parse_sizes(args.sizes)
    it, sw = (50, 2) if args.quick else (300, 10)
    dev = args.device
    books = measured_codebooks()
    if not books:
        print("no measured codebooks in data/codebooks -> nothing to do")
        return
    warmup(args)
    out = CSV("r7_ideal", args)
    for label, K, cb in books:
        S = 1 << K
        inv = inv_map(K)
        amp_dB = 20 * torch.log10(cb.abs())
        strong = amp_dB >= args.amp_floor_dB
        everything = torch.ones(S, dtype=torch.bool)
        meas_ph = wrap(cb.angle().double())
        phi_rot = align_rotation(meas_ph, S, everything)
        phi_rot_ex = align_rotation(meas_ph, S, strong)
        print(f"{label}: {int(strong.sum())}/{S} states >= {args.amp_floor_dB} dB, "
              f"phi_rot={math.degrees(phi_rot):.1f} deg, phi_rot_excl={math.degrees(phi_rot_ex):.1f} deg", flush=True)
        for (Nx, Ny) in sizes:
            for seed in seeds(args):
                a, B, d, info = e6_instance(Nx, Ny, seed, n_freq=4 if args.quick else 16)
                obj = make_obj(a, B, cb, d=d, args=args)
                yr = y_random(obj)
                res = []                                     # (method, s (N,), time, phi0)
                r = mpr(obj, P=args.P, iters=it, refine_sweeps=sw, seed=seed)
                res.append(("MPR+SR", r["s"], r["time"], NAN))
                designs = {}
                for phi0 in sorted({0.0, phi_rot, phi_rot_ex}):
                    cb_id = ideal_phase_codebook(K) * cmath.exp(1j * phi0)
                    r_id = mpr(make_obj(a, B, cb_id, d=d, args=args), P=args.P, iters=it,
                               refine_sweeps=sw, seed=seed)
                    designs[phi0] = (bit_to_state_map(K, "gray")[r_id["s"].cpu()], r_id["time"])
                for name, phi0, allowed in (("ideal-design", 0.0, everything),
                                            ("ideal-design-excl", 0.0, strong),
                                            ("ideal-rot", phi_rot, everything),
                                            ("ideal-rot-excl", phi_rot_ex, strong)):
                    q_id, t_id = designs[phi0]
                    res.append((name, deploy(q_id, phi0, K, meas_ph, allowed, inv).to(dev), t_id, phi0))
                t0 = time.perf_counter()
                th = cq_theta(obj, P=args.P, iters=it, seed=seed)
                t_cq = time.perf_counter() - t0
                mph = meas_ph.to(dev, th.dtype)
                for name, allowed in (("CQ", everything), ("CQ-excl", strong)):
                    diff = wrap(th[..., None] - mph).abs()
                    diff[..., ~allowed.to(dev)] = float("inf")
                    s_all = inv.to(dev)[diff.argmin(-1)]                     # (P, N)
                    ys = obj.value_states(s_all)
                    res.append((name, s_all[int(torch.argmin(ys))], t_cq, NAN))
                for name, s, t, phi0 in res:
                    y = obj.value_states(s[None])[0].item()
                    z = obj.field(obj.X_states(s[None]))[0].to(torch.complex128)
                    row = dict(codebook=label, N=Nx * Ny, K=K, seed=seed, method=name, y=y, y_rand=yr,
                               time_s=t, phi0_deg=math.degrees(phi0) if phi0 == phi0 else NAN,
                               n_strong=int(strong.sum()), **ris_metrics(z, info))
                    print(row, flush=True)
                    out.write(row)
    out.close()


if __name__ == "__main__":
    main()
