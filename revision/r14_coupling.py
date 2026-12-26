"""R14 -- configuration-dependent coupling between neighbouring elements (reply to R1:
does coupling only change the coefficients or break the element-wise factorization?)

Coupling model (illustrative, not fitted to hardware): the response of element j
depends on its own state and on the states of its 4 grid neighbours,

    X_j = V[s_j] (1 + beta sum_{k in N(j)} |V[s_j] - V[s_k]|^2),  beta = c e^{i psi} / 4,

i.e. the response changes with the response mismatch to the neighbours (edge
effects between unlike cells).  The term is pairwise, so it cannot be absorbed into
B: the factorization becomes local.  What still works:
  * relaxation: X_j(x) is multilinear in the bits of j and its neighbours, written
    with the per-element state weights w_j(s) = prod_k x_jk^{s_k} (1-x_jk)^{1-s_k};
    gradient by reverse-mode AD here (the closed form would add the neighbour terms)
  * exact SR: changing s_j changes X_j and X_k for k in N(j); the exact gain of every
    alternative state of j needs these 1 + |N(j)| field updates.
Methods on the e5 RIS instance (32x32, practical codebook):
  nominal          paper MPR+SR with the uncoupled model, evaluated with coupling
  nominal+cSR      coupled SR started from the nominal design
  cMPR             relaxation of the coupled model (T=300), rounded
  cMPR+cSR         + coupled SR (10 sweeps)
  cSR              random-start coupled SR (10 sweeps)
c = 0 reproduces the uncoupled model (check).
"""
from rev_fast import *
from mpr.optimize import _sync

C128 = torch.complex128


def grid_neighbors(Nx, Ny):
    """(N, 4) indices of the 4 grid neighbours in upa_positions order (index =
    ix * Ny + iy), -1 where missing."""
    idx = torch.arange(Nx * Ny).reshape(Nx, Ny)
    nb = torch.full((Nx * Ny, 4), -1, dtype=torch.long)
    nb[idx[1:, :].reshape(-1), 0] = idx[:-1, :].reshape(-1)
    nb[idx[:-1, :].reshape(-1), 1] = idx[1:, :].reshape(-1)
    nb[idx[:, 1:].reshape(-1), 2] = idx[:, :-1].reshape(-1)
    nb[idx[:, :-1].reshape(-1), 3] = idx[:, 1:].reshape(-1)
    return nb


class CoupledObjective:
    """quadratic objective of `obj` with the coupled element responses above."""

    def __init__(self, obj, Nx, Ny, c, psi):
        assert obj.shared
        self.o = obj
        self.N, self.K, self.S, self.M = obj.N, obj.K, obj.S, obj.M
        self.rdtype, self.cdtype, self.device = obj.rdtype, obj.cdtype, obj.device
        self.V = obj.V                                                   # per bit pattern
        self.Q2 = ((self.V[:, None] - self.V[None, :]).abs() ** 2).to(obj.rdtype)
        self.beta = complex(c * math.cos(psi) / 4, c * math.sin(psi) / 4)
        nb = grid_neighbors(Nx, Ny)
        self.nbl = [[k for k in row if k >= 0] for row in nb.tolist()]
        self.valid = (nb >= 0).to(obj.device)
        self.nb = nb.clamp_min(0).to(obj.device)

    def bits_to_states(self, bits):
        return self.o.bits_to_states(bits)

    def X_states(self, s):
        d2 = (self.Q2[s[..., None], s[..., self.nb]] * self.valid).sum(-1)
        return self.V[s] * (1 + self.beta * d2)

    def value_states(self, s):
        return self.o.value_from_field(self.o.field(self.X_states(s)))

    def _W(self, x):
        W = torch.ones_like(x[..., :1])
        for k in range(self.K):
            xk = x[..., k:k + 1]
            W = torch.cat([W * (1 - xk), W * xk], -1)                   # bitmask order
        return W

    def X_relaxed(self, x):
        W = self._W(x)                                                   # (P, N, S)
        base = W.to(self.cdtype) @ self.V
        Wn = (W[:, self.nb, :] * self.valid[None, :, :, None]).sum(2)    # neighbour weights
        inner = Wn @ self.Q2.T                                           # sum_r Q2[s, r] Wn(r)
        pair = ((W * inner).to(self.cdtype) * self.V).sum(-1)
        return base + self.beta * pair

    def value_grad(self, x):
        with torch.enable_grad():
            xr = x.detach().requires_grad_(True)
            y = self.o.value_from_field(self.o.field(self.X_relaxed(xr)))
            (g,) = torch.autograd.grad(y.sum(), xr)
        return y.detach(), g


@torch.no_grad()
def coupled_sr(cobj, s, max_sweeps=10, seed=0):
    """exact element-wise refinement for the coupled model (same order / threshold
    / stopping rules as successive_refinement)."""
    o = cobj.o
    s = s.clone()
    P = s.shape[0]
    ar = torch.arange(P, device=o.device)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    V, Q2, beta = cobj.V, cobj.Q2, cobj.beta
    X = cobj.X_states(s)
    z = o.field(X)
    sweep = 0
    for sweep in range(max_sweeps):
        perm = torch.randperm(cobj.N, generator=gen)
        thr = (1e-9 if o.rdtype == torch.float64 else 1e-6) * \
            (o.a.abs() * (z.real ** 2 + z.imag ** 2)).sum(-1).mean().item() / cobj.N
        moved = torch.zeros((), device=o.device)
        for j in perm.tolist():
            nbj = cobj.nbl[j]
            sj = s[:, j]
            Dq = Q2[:, s[:, nbj]].sum(-1).T if nbj else torch.zeros(P, cobj.S, dtype=o.rdtype, device=o.device)
            Xj_new = V[None, :] * (1 + beta * Dq)                            # (P, S)
            dz = (Xj_new - X[:, j:j + 1])[..., None] * o.Bt[j][None, None, :]  # (P, S, M)
            Xk_new = []
            for k in nbj:
                sk = s[:, k]
                Dk = Q2[sk[:, None], s[:, cobj.nbl[k]]].sum(-1)              # (P,)
                Dk_new = (Dk - Q2[sk, sj])[:, None] + Q2[sk][:, :]           # (P, S): s_j -> q
                Xn = V[sk][:, None] * (1 + beta * Dk_new)
                Xk_new.append(Xn)
                dz = dz + (Xn - X[:, k:k + 1])[..., None] * o.Bt[k][None, None, :]
            gain = (o.a * (2 * (z.conj()[:, None, :] * dz).real + dz.real ** 2 + dz.imag ** 2)).sum(-1)
            gmin, q = gain.min(-1)
            move = gmin < -thr
            q = torch.where(move, q, sj)
            z = z + torch.where(move[:, None], dz[ar, q], torch.zeros_like(z))
            X[:, j] = torch.where(move, Xj_new[ar, q], X[:, j])
            for k, Xn in zip(nbj, Xk_new):
                X[:, k] = torch.where(move, Xn[ar, q], X[:, k])
            s[:, j] = q
            moved = moved + move.sum()
        X = cobj.X_states(s)                                                 # remove drift
        z = o.field(X)
        if moved.item() == 0:
            break
    return s, sweep + 1


def main():
    p = base_parser(__doc__)
    p.add_argument("--Nx", type=int, default=32)
    p.add_argument("--Ks", default="3")
    p.add_argument("--cs", default="0,0.02,0.05,0.1,0.2")
    p.add_argument("--psi_deg", type=float, default=45.0)
    args = p.parse_args()
    q = args.quick
    Nx = 6 if q else args.Nx
    it, sw = (10, 2) if q else (300, 10)
    cs = [0.0, 0.1] if q else [float(v) for v in args.cs.split(",")]
    psi = math.radians(args.psi_deg)
    dev = args.device
    warmup(args)
    out = CSV("r14_coupling", args)
    for seed in seeds(args):
        a, B, d, info = e5_ris(Nx, seed, q)
        for K in [int(k) for k in args.Ks.split(",")]:
            obj = make_obj(a, B, practical_ris_codebook(K), d=d, args=args)
            t0 = time.perf_counter()
            r_nom = mpr(obj, P=args.P, iters=it, refine_sweeps=sw, seed=seed)
            r_nom_s = r_nom["s"]
            t_nom = r_nom["time"]
            for c in cs:
                cobj = CoupledObjective(obj, Nx, Nx, c, psi)
                yr = y_random(cobj)
                res = [("nominal", r_nom_s, t_nom)]
                _sync(dev)
                t0 = time.perf_counter()
                s1, _ = coupled_sr(cobj, r_nom_s[None], sw, seed)
                _sync(dev)
                res.append(("nominal+cSR", s1[0], t_nom + time.perf_counter() - t0))
                rr = mpr_relax(cobj, P=args.P, iters=it, seed=seed)
                res.append(("cMPR", best_of(cobj, rr["s"])[1], rr["t_relax"]))
                t0 = time.perf_counter()
                s2, _ = coupled_sr(cobj, rr["s"], sw, seed)
                _sync(dev)
                res.append(("cMPR+cSR", best_of(cobj, s2)[1], rr["t_relax"] + time.perf_counter() - t0))
                t0 = time.perf_counter()
                s3, _ = coupled_sr(cobj, random_start(obj, args.P, seed), sw, seed)
                _sync(dev)
                res.append(("cSR", best_of(cobj, s3)[1], time.perf_counter() - t0))
                for name, sb, t in res:
                    Xc = cobj.X_states(sb[None])[0]
                    met = ris_metrics(obj.field(Xc).to(C128), info)
                    met_unc = ris_metrics(obj.field(obj.X_states(sb)).to(C128), info)
                    row = dict(N=obj.N, K=K, seed=seed, c=c, psi_deg=args.psi_deg, method=name,
                               y=cobj.value_states(sb[None])[0].item(), y_rand=yr,
                               y_uncoupled=obj.value_states(sb[None])[0].item(), time_s=t, **met,
                               user_mean_dB_uncoupled_model=met_unc["user_mean_dB"])
                    print(row, flush=True)
                    out.write(row)
            free(dev)
    out.close()


if __name__ == "__main__":
    main()
