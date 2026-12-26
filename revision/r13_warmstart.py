"""R13 -- tracking a moving channel (R2 major 9: only the relaxation fits a coherence
time; what does a warm start add?)

RIS instance of e5 (45x45, practical 3-bit codebook, 8 users, 4 leakage points, 16
subcarriers) made time-varying, frame interval dt:
  * every receive point moves with speed v in a random direction at distance
    --dist_m; its direction cosines drift by v dt / dist per frame,
  * the Rayleigh part of each RIS-point link and each direct link follow an AR(1)
    process with rho = J0(2 pi f_D dt), f_D = v f_c / c,
  * the BS-RIS link is fixed.
Frame 0 is exactly the e5 instance.  Every method keeps its own deployed
configuration; at frame t it starts from its configuration of frame t-1:
  static          the reference design of frame 0, never updated
  cold-MPR-T<n>   relaxation from a random start, T = n (eager, paper)
  warm-MPR-T<n>   relaxation started near the previous configuration
                  (x0 = 0.5 +- 0.35, candidates 2..P jittered)
  warm-SR1        one SR sweep from the previous configuration (eager / fused)
  cold-MPR+SR2    T=100 relaxation + 2 fused SR sweeps
  oracle          MPR (T=300) + 10 fused SR sweeps, from scratch
Recorded per frame: objective and user power / leakage on the frame's channel, the
same configuration on the NEXT frame's channel (computed on frame t, used during
t+1), and the computation time.
"""
from rev_fast import *
from mpr.problems import steering, upa_positions

C128 = torch.complex128


def track_instances(Nx, seed, n_frames, dt, speed_kmh, fc, dist_m, quick=False,
                    n_users=8, n_leak=4, bw_ratio=0.1, kappa=10.0, direct_gain=0.1,
                    leak_weight=4.0, spacing=0.5):
    """frames of the time-varying RIS channel; frame 0 = ris_problem(Nx, Nx,
    n_freq=16, leak_weight=4.0, seed=seed) (same random draws, same order)."""
    n_freq = 4 if quick else 16
    g = torch.Generator().manual_seed(seed)
    rdt = torch.float64
    px, py = upa_positions(Nx, Nx, spacing, rdt)
    N = px.numel()
    n_pts = n_users + n_leak

    def rand_dir(n):
        th = math.radians(60) * torch.sqrt(torch.rand(n, generator=g, dtype=rdt))
        ph = 2 * math.pi * torch.rand(n, generator=g, dtype=rdt)
        return torch.sin(th) * torch.cos(ph), torch.sin(th) * torch.sin(ph)

    def cn(*shape):
        return torch.complex(torch.randn(*shape, generator=g, dtype=rdt),
                             torch.randn(*shape, generator=g, dtype=rdt)) / math.sqrt(2)

    ub, vb = rand_dir(1)
    uu, vu = rand_dir(n_pts)
    freqs = torch.linspace(1 - bw_ratio / 2, 1 + bw_ratio / 2, n_freq, dtype=rdt)
    nlos = cn(n_pts, N)
    # ris_problem draws the direct link of subcarrier f inside its loop after building B_f;
    # B_f uses no random numbers, so drawing the n_freq direct links in sequence matches it
    d0 = [direct_gain * math.sqrt(N) * cn(n_pts) for _ in freqs]
    w = torch.cat([-torch.ones(n_users, dtype=rdt) / n_users,
                   leak_weight * torch.ones(n_leak, dtype=rdt) / max(n_leak, 1)])
    a = w.repeat(len(freqs)) / len(freqs)
    user_mask = torch.cat([torch.ones(n_users, dtype=torch.bool),
                           torch.zeros(n_leak, dtype=torch.bool)]).repeat(len(freqs))
    info = dict(kind="ris", user_mask=user_mask, N=N, n_users=n_users, n_freq=len(freqs))
    # time evolution (separate generator, so frame 0 is untouched)
    gt = torch.Generator().manual_seed(77_000 + seed)
    fD = speed_kmh / 3.6 * fc / 299_792_458.0
    rho = float(torch.special.bessel_j0(torch.tensor(2 * math.pi * fD * dt, dtype=rdt)))
    step = speed_kmh / 3.6 * dt / dist_m
    head = 2 * math.pi * torch.rand(n_pts, generator=gt, dtype=rdt)

    def cnt(*shape):
        return torch.complex(torch.randn(*shape, generator=gt, dtype=rdt),
                             torch.randn(*shape, generator=gt, dtype=rdt)) / math.sqrt(2)

    frames = []
    dl = list(d0)
    for t in range(n_frames):
        if t > 0:
            uu = uu + step * torch.cos(head)
            vu = vu + step * torch.sin(head)
            nlos = rho * nlos + math.sqrt(max(0.0, 1 - rho ** 2)) * cnt(n_pts, N)
            dl = [rho * d + math.sqrt(max(0.0, 1 - rho ** 2)) * direct_gain * math.sqrt(N) * cnt(n_pts)
                  for d in dl]
        Bs = []
        for f in freqs:
            gvec = steering(px, py, ub, vb, f)[0]
            hlos = steering(px, py, uu, vu, f)
            h = math.sqrt(kappa / (kappa + 1)) * hlos + math.sqrt(1 / (kappa + 1)) * nlos
            Bs.append(h * gvec[None, :])
        frames.append((a, torch.cat(Bs), torch.cat(dl)))
    return frames, info, rho, step


def warm_x0(obj, s_prev, P, seed, amp=0.35, jitter=0.15):
    bits = obj.states_to_bits(s_prev).to(obj.rdtype)                      # (N, K)
    x0 = (0.5 + amp * (2 * bits - 1))[None].expand(P, -1, -1).clone()
    if P > 1:
        g = torch.Generator(device="cpu").manual_seed(seed)
        u = torch.rand(P - 1, obj.N, obj.K, generator=g, dtype=torch.float64).to(obj.device, obj.rdtype)
        x0[1:] = (x0[1:] + jitter * (2 * u - 1)).clamp(0, 1)
    return x0


def main():
    p = base_parser(__doc__)
    p.add_argument("--Nx", type=int, default=45)
    p.add_argument("--K", type=int, default=3)
    p.add_argument("--frames", type=int, default=30)
    p.add_argument("--dt_ms", type=float, default=10.0)
    p.add_argument("--speeds", default="3,30", help="km/h")
    p.add_argument("--fc_GHz", type=float, default=3.5)
    p.add_argument("--dist_m", type=float, default=20.0)
    args = p.parse_args()
    q = args.quick
    Nx = 8 if q else args.Nx
    nF = 3 if q else args.frames
    dev = args.device
    avail = impls_available(dev)
    simpl = "fused" if "fused" in avail else "eager"
    rimpl = "graph" if "graph" in avail else "eager"
    T_or, sw_or = (10, 2) if q else (300, 10)
    warmup(args)
    out = CSV("r13_warmstart", args)
    for seed in seeds(args):
        for v in [float(x) for x in args.speeds.split(",")]:
            frames, info, rho, step = track_instances(Nx, seed, nF, args.dt_ms * 1e-3, v, args.fc_GHz * 1e9,
                                                      args.dist_m, quick=q)
            objs = [make_obj(a, B, practical_ris_codebook(args.K), d=d, args=args) for a, B, d in frames]

            def solve(name, obj, prev, fseed):
                """returns (best state (N,), time)"""
                if name == "oracle" or name == "static":
                    r = mpr_relax(obj, P=args.P, iters=T_or, seed=fseed, impl=rimpl)
                    run = SRRunner(obj, r["s"], seed=fseed, impl=simpl)
                    run.run(sw_or)
                    return best_of(obj, run.s)[1], r["t_relax"] + run.elapsed
                if name.startswith("cold-MPR+SR"):
                    r = mpr_relax(obj, P=args.P, iters=10 if q else 100, seed=fseed, impl=rimpl)
                    run = SRRunner(obj, r["s"], seed=fseed, impl=simpl)
                    run.run(2)
                    return best_of(obj, run.s)[1], r["t_relax"] + run.elapsed
                if name.startswith("cold-MPR-T"):
                    T = 5 if q else int(name.split("T")[-1])
                    r = mpr_relax(obj, P=args.P, iters=T, seed=fseed)
                    return best_of(obj, r["s"])[1], r["t_relax"]
                if name.startswith("warm-MPR-T"):
                    T = 5 if q else int(name.split("T")[-1])
                    x0 = warm_x0(obj, prev, args.P, fseed)
                    r = mpr_relax(obj, P=args.P, iters=T, seed=fseed, x0=x0)
                    return best_of(obj, r["s"])[1], r["t_relax"]
                if name.startswith("warm-SR1"):
                    impl = "eager" if name.endswith("[eager]") else simpl
                    run = SRRunner(obj, prev[None], seed=fseed, impl=impl)
                    run.run(1)
                    return run.s[0].clone(), run.elapsed
                raise ValueError(name)

            names = ["static", "cold-MPR-T50", "cold-MPR-T100", "warm-MPR-T25", "warm-MPR-T50",
                     "warm-SR1[eager]", f"warm-SR1[{simpl}]", "cold-MPR+SR2", "oracle"]
            names = list(dict.fromkeys(names))
            s0, t0 = solve("oracle", objs[0], None, seed)
            state = {n: s0.clone() for n in names}
            for t in range(nF):
                obj = objs[t]
                for n in names:
                    if t == 0 or n == "static":
                        s, tt = state[n], (t0 if t == 0 else 0.0)
                    else:
                        s, tt = solve(n, obj, state[n], seed * 1000 + t)
                    state[n] = s
                    met = ris_metrics(obj.field(obj.X_states(s)).to(C128), info)
                    row = dict(N=obj.N, K=args.K, seed=seed, speed_kmh=v, dt_ms=args.dt_ms, rho=rho,
                               drift_per_frame=step, frame=t, method=n, time_s=tt,
                               y=obj.value_states(s[None])[0].item(), **met)
                    if t + 1 < nF:
                        on = objs[t + 1]
                        mn = ris_metrics(on.field(on.X_states(s)).to(C128), info)
                        row.update(y_next=on.value_states(s[None])[0].item(),
                                   **{k + "_next": v2 for k, v2 in mn.items()})
                    print(row, flush=True)
                    out.write(row)
            free(dev)
    out.close()


if __name__ == "__main__":
    main()
