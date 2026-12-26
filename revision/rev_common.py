"""Shared code for the revision runs.

Nothing in mpr/ or experiments/ is modified, so the archived results stay
reproducible.  The new pieces used by the revision experiments live here:

  grad_autograd_fact(obj)  reverse-mode autodiff through the SAME factorized
                           forward pass as the closed form          (R2 major 1)
  smr(...)                 softmax (categorical) relaxation over the 2^K states
                           of every element: label independent, covers the
                           convex hull; same Adam schedule, rounding and exact
                           refinement as MPR                        (R2 major 10)
  genetic_timed(...)       GA with a wall-clock budget; optional exact SR on the
                           final population (memetic GA)            (R2 major 12)
  exhaustive_min(obj)      exact optimum by enumerating all 2^(NK)
                           configurations (absolute reference)      (R1)
  run_any(...)             the paper's methods + the new ones
  e2/e3/e5/e6 instances    the same instance generators as the paper scripts
"""
import json
import math
import os
import platform
import socket
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
EXP = os.path.join(ROOT, "experiments")
os.environ.setdefault("MPR_RESULTS", os.path.join(HERE, "results"))
for _p in (EXP, ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch                                                     # noqa: E402
from common import *                                             # noqa: E402,F401,F403
from common import (RESULTS, CSV, METHODS, base_parser, dtypes,  # noqa: E402
                    make_obj, run_methods, y_random)
from mpr.optimize import _result, _sync                          # noqa: E402

LUT = os.path.join(ROOT, "data", "codebooks", "unit_cell_look_up_table.txt")
TAB = os.path.join(ROOT, "data", "codebooks", "measured_16state.csv")
NAN = float("nan")
NEW_METHODS = ["SMR", "SMR+SR"]
# SMR defaults, used only if the tuning step (r2_softmax.py --part tune) has not run.
# lam_max=0.5 gives the entropy penalty the same maximal weight per bit as MPR's
# lam_max=2 on x(1-x) (max 1/4 per bit).
SMR_DEFAULT = dict(lr=0.1, lam_max=0.5)


# ----------------------------------------------------------------------------- misc
def seeds(args):
    return range(args.seed0, args.seed0 + args.seeds)


def parse_sizes(s):
    return [tuple(int(v) for v in t.split("x")) for t in s.split(",")]


def env_info(dev):
    info = dict(host=socket.gethostname(), torch=torch.__version__, threads=torch.get_num_threads())
    if torch.device(dev).type == "cuda":
        info["hw"] = torch.cuda.get_device_name(0)
    else:
        info["hw"] = platform.processor() or platform.machine()
    return info


def med_time(f, reps, dev, warm=2):
    """median wall time of f() over reps calls (device synchronised)."""
    for _ in range(warm):
        f()
    _sync(dev)
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        f()
        _sync(dev)
        ts.append(time.perf_counter() - t)
    ts.sort()
    return ts[len(ts) // 2]


def peak_mb(f, dev):
    """extra peak GPU memory (MB) allocated during one call of f()."""
    if torch.device(dev).type != "cuda":
        return NAN
    _sync(dev)
    torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    f()
    _sync(dev)
    return (torch.cuda.max_memory_allocated() - base) / 2 ** 20


def free(dev):
    if torch.device(dev).type == "cuda":
        torch.cuda.empty_cache()


def make_obj128(a, B, cb, d=None, device="cpu", mapping="gray"):
    """float64 / complex128 objective (exact references)."""
    return Objective(a.to(device, torch.float64), B.to(device, torch.complex128),
                     codebook_to_coeffs(cb.to(torch.complex128), mapping).to(device),
                     None if d is None else d.to(device, torch.complex128))


# ------------------------------------------------------------------ instances
def e2_instance(Nx, Ny, seed, M=500, side_weight=100.0, null_factor=1.5):
    """the instance of experiments/e2_array.py (random steering direction)."""
    g = torch.Generator().manual_seed(1000 + seed)
    th = math.radians(40) * torch.rand(1, generator=g).item()
    ph = 2 * math.pi * torch.rand(1, generator=g).item()
    u0, v0 = math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph)
    return array_problem(Nx, Ny, M=M, main_dir=(u0, v0), side_weight=side_weight,
                         null_factor=null_factor, seed=seed)


def small_null_factor(Nx, Ny, spacing=0.5, max_excl=0.5):
    """Sidelobe exclusion radius for small apertures.  array_problem excludes a disc of
    radius null_factor / L (L = aperture length in wavelengths) around the main
    direction; for L < 3 wavelengths that disc (1.5 / L > 0.5) covers most or all of
    the visible region and the sidelobe sampling loop of array_problem never ends.
    Cap the radius at max_excl: null_factor = min(1.5, max_excl * L).  Unchanged
    (1.5) for L >= 3 wavelengths, i.e. for every aperture of the main experiments."""
    L = spacing * max(Nx, Ny if Ny > 1 else Nx)
    return min(1.5, max_excl * L)


def e3_instance(Nx, Ny, seed, n_users=8, n_leak=8, n_freq=16, leak_weight=4.0):
    """the instance of experiments/e3_ris.py (its argparse defaults)."""
    return ris_problem(Nx, Ny, n_users=n_users, n_leak=n_leak, n_freq=n_freq,
                       leak_weight=leak_weight, seed=seed)


def e6_instance(Nx, Ny, seed, n_freq=16):
    """the RIS instance of experiments/e6_measured.py (run_single)."""
    return ris_problem(Nx, Ny, n_freq=n_freq, leak_weight=4.0, seed=seed)


def e5_instances(Nx, seed, quick=False):
    """the two instances of experiments/e5_anytime.py."""
    arr = array_problem(Nx, Nx, M=150 if quick else 500, main_dir=(0.3, 0.2),
                        side_weight=100.0, seed=seed)
    ris = ris_problem(Nx, Nx, n_freq=4 if quick else 16, leak_weight=4.0, seed=seed)
    return arr, ris


def measured_codebooks():
    """[(label, K, codebook)] exactly as e6 / e11 build them."""
    out = []
    if os.path.exists(LUT):
        out.append(("measured-LUT-3bit", 3, select_states(load_lut(LUT), 3).codebook))
    if os.path.exists(TAB):
        for f in table_frequencies(TAB):
            out.append((f"measured-4bit-{f:g}GHz", 4,
                        select_states(load_state_table(TAB, f), 4, rule="all").codebook))
    return out


# ------------------------------------------------- autodiff of the factorized pass
def grad_autograd_fact(obj):
    """Reverse-mode AD through the same factorized forward pass as the closed form
    (K doubling steps for the monomials, one product with the coefficients, one
    product with B).  Drop-in grad_fn for mpr(): returns (y, dy/dx)."""
    def f(x):
        with torch.enable_grad():
            xr = x.detach().requires_grad_(True)
            X, _ = obj.X_relaxed(xr)
            y = obj.value_from_field(obj.field(X))
            (gx,) = torch.autograd.grad(y.sum(), xr)
        return y.detach(), gx
    return f


# ------------------------------------------------------- softmax relaxation (SMR)
def _smr_value_grad(obj, th, lam):
    """th: (P, N, S) logits.  Returns y (P,), d[y + lam * sum_j H(p_j)/ln 2]/d th, p.

    X_j = sum_s p_js V_js  ->  dy/dp_js = 2 Re[g_j V_js] = r_js  (same g_j as MPR)
    softmax:  dy/dth_js = p_js (r_js - sum_t p_jt r_jt)
    entropy:  dH/dth_js = -p_js (log p_js + H_j)"""
    logp = torch.log_softmax(th, -1)
    p = logp.exp()
    pc = p.to(obj.cdtype)
    X = pc @ obj.V if obj.shared else (pc * obj.V).sum(-1)
    z = obj.field(X)
    y = obj.value_from_field(z)
    g = obj.g_from_field(z)                                   # (P, N)
    r = 2.0 * (g.unsqueeze(-1) * obj.V).real                  # (P, N, S)
    gth = p * (r - (p * r).sum(-1, keepdim=True))
    if lam != 0.0:
        H = -(p * logp).sum(-1, keepdim=True)
        gth = gth - (lam / math.log(2.0)) * p * (logp + H)
    return y, gth, p


@torch.no_grad()
def smr(obj, P=64, iters=300, lr=0.1, lam_max=0.5, refine_sweeps=5, seed=0, init_std=1.0,
        return_trace=False):
    """Softmax relaxation over the 2^K states of each element (quadratic Objective).
    Adam on the logits, entropy penalty lam(t) = lam_max * scale * (t/T)^2 with the
    same scale |y_0|/(N K) as MPR, rounding by argmax, then the same exact SR."""
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    th = init_std * torch.randn(P, obj.N, obj.S, dtype=obj.rdtype, device=obj.device)
    y0, _, _ = _smr_value_grad(obj, th, 0.0)
    scale = max(y0.abs().mean().item(), 1e-30) / (obj.N * obj.K)
    m = torch.zeros_like(th)
    v = torch.zeros_like(th)
    b1, b2, eps = 0.9, 0.999, 1e-8
    trace = []
    for t in range(1, iters + 1):
        lam = lam_max * scale * (t / iters) ** 2
        y, gr, _ = _smr_value_grad(obj, th, lam)
        m.mul_(b1).add_(gr, alpha=1 - b1)
        v.mul_(b2).addcmul_(gr, gr, value=1 - b2)
        th = th - lr * (m / (1 - b1 ** t)) / ((v / (1 - b2 ** t)).sqrt() + eps)
        if return_trace and (t % 10 == 0 or t == 1):
            trace.append((t, y.min().item()))
    s = th.argmax(-1)                                         # bit pattern index (V is indexed by it)
    y_s = obj.value_states(s)
    y_round = y_s.min().item()
    _sync(obj.device)
    t_relax = time.perf_counter() - t0
    sweeps = 0
    if refine_sweeps > 0:
        s, sweeps = successive_refinement(obj, s, refine_sweeps, seed=seed)
    return _result(obj, s, t0, "SMR", y_round=y_round, t_relax=t_relax, sweeps=sweeps,
                   trace=trace, lr=lr, lam_max=lam_max)


def smr_params():
    """tuned (lr, lam_max) from results/r2_tune_best.json, else the defaults."""
    p = os.path.join(RESULTS, "r2_tune_best.json")
    if os.path.exists(p):
        with open(p) as f:
            d = json.load(f)
        return dict(lr=float(d["lr"]), lam_max=float(d["lam_max"]))
    print("note: r2_tune_best.json not found -> SMR defaults", SMR_DEFAULT, flush=True)
    return dict(SMR_DEFAULT)


# ----------------------------------------------------------------- timed GA
@torch.no_grad()
def genetic_timed(obj, budget_s, pop=128, tour=3, pc=0.9, pm=None, elite=2, seed=0,
                  refine_P=0, refine_sweeps=10, min_gens=1):
    """The paper's GA (tournament, uniform crossover, bit-flip mutation, elitism),
    run until budget_s seconds have passed.  refine_P > 0: afterwards the exact SR
    is applied to the best refine_P individuals (memetic GA)."""
    t0 = time.perf_counter()
    g = torch.Generator(device="cpu").manual_seed(seed)
    dev = obj.device
    L = obj.N * obj.K
    pm = pm if pm is not None else 1.0 / L
    bits = torch.randint(0, 2, (pop, obj.N, obj.K), generator=g).to(dev)
    fit = obj.value_states(obj.bits_to_states(bits))
    gens = 0
    while True:
        _sync(dev)
        if gens >= min_gens and time.perf_counter() - t0 >= budget_s:
            break
        order = torch.argsort(fit)
        elites = bits[order[:elite]]
        idx = torch.randint(0, pop, (2, pop, tour), generator=g).to(dev)
        win = torch.gather(idx, 2, fit[idx].argmin(-1, keepdim=True)).squeeze(-1)
        pa, pb = bits[win[0]], bits[win[1]]
        mask = torch.rand(pop, obj.N, obj.K, generator=g).to(dev) < 0.5
        do_x = (torch.rand(pop, 1, 1, generator=g).to(dev) < pc)
        child = torch.where(mask & do_x, pb, pa)
        flip = torch.rand(pop, obj.N, obj.K, generator=g).to(dev) < pm
        child = child ^ flip.long()
        child[:elite] = elites
        bits = child
        fit = obj.value_states(obj.bits_to_states(bits))
        gens += 1
    s = obj.bits_to_states(bits)
    t_ga = time.perf_counter() - t0
    name = "GA-T"
    if refine_P > 0:
        idx = torch.argsort(fit)[:refine_P]
        s, _ = successive_refinement(obj, s[idx], refine_sweeps, seed=seed)
        name = "GA-T+SR"
    return _result(obj, s, t0, name, gens=gens, t_ga=t_ga)


# ----------------------------------------------------------- exact enumeration
@torch.no_grad()
def exhaustive_min(obj, chunk=None):
    """Global minimum of y over all S^N = 2^(NK) configurations.  Use a complex128
    objective (make_obj128).  Returns (y_opt, s_opt)."""
    N, K, S = obj.N, obj.K, obj.S
    total = 1 << (N * K)
    if chunk is None:
        chunk = int(max(1024, min(1 << 20, 1e8 // max(obj.M, 1))))
    shifts = K * torch.arange(N, device=obj.device, dtype=torch.int64)
    best_y, best_s = math.inf, None
    for c0 in range(0, total, chunk):
        c = torch.arange(c0, min(c0 + chunk, total), device=obj.device, dtype=torch.int64)
        s = (c[:, None] >> shifts[None, :]) & (S - 1)
        y = obj.value_states(s)
        i = int(torch.argmin(y))
        yi = y[i].item()
        if yi < best_y:
            best_y, best_s = yi, s[i].clone()
    return best_y, best_s


# ------------------------------------------------------------- dispatcher
def run_any(obj, args, methods, iters=300, sweeps=10, ga_gens=500, seed=0, smr_kw=None):
    """paper methods (experiments/common.run_methods) + SMR / SMR+SR."""
    smr_kw = smr_params() if smr_kw is None else smr_kw
    out = []
    for m in methods:
        if m == "SMR":
            r = smr(obj, P=args.P, iters=iters, refine_sweeps=0, seed=seed, **smr_kw)
        elif m == "SMR+SR":
            r = smr(obj, P=args.P, iters=iters, refine_sweeps=sweeps, seed=seed, **smr_kw)
        else:
            r = run_methods(obj, args, methods=[m], iters=iters, sweeps=sweeps,
                            ga_gens=ga_gens, seed=seed)[0]
        r["name"] = m
        out.append(r)
    return out


def warmup(args):
    """initialise the CUDA context, cuBLAS handles and kernels before any timing."""
    a, B = random_problem(M=64, N=64, seed=0)
    obj = make_obj(a, B, ideal_phase_codebook(3), args=args)
    ph = obj.V.angle().to(obj.rdtype)
    mpr(obj, P=args.P, iters=5, refine_sweeps=1)
    mpr(obj, P=args.P, iters=5, refine_sweeps=0, grad_fn=grad_autograd_fact(obj))
    smr(obj, P=args.P, iters=5, refine_sweeps=1)
    cont_quantize(obj, ph, P=args.P, iters=5)
    manifold_cq(obj, ph, P=args.P, iters=3)
    genetic(obj, pop=max(args.P, 128), gens=2)
    random_sr(obj, P=args.P, sweeps=1)
    _sync(args.device)
