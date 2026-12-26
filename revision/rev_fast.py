"""Second-round revision helpers (r9-r15), on top of rev_common.

  fast_single_user_optimum(b, V, d)   exact single-receiver optimum by one sorted
                                      angle sweep: per element, the projection maximiser
                                      only changes at its own tie angles, so the field is
                                      a cumulative sum over the sorted events.
                                      O(N S^3) arithmetic for the per-element events,
                                      O(N S log(N S)) for the sweep           (R2 major 11)
  mpr_relax(..., impl)                MPR relaxation + rounding, all P candidates
                                      impl: eager  (= mpr() of the paper, same arithmetic)
                                            stepfn (one iteration as a function on static
                                                    buffers; CPU-testable)
                                            graph  (stepfn captured in CUDA graphs)
                                            fused  (two Triton kernels per iteration: X from
                                                    x without the monomial tensor, and
                                                    dX/dx + penalty + Adam in one pass; the
                                                    two field products stay cuBLAS; the
                                                    iteration is captured in CUDA graphs)
  SRRunner(obj, s, seed, impl)        successive refinement, sweep by sweep
                                      impl: eager  (= successive_refinement of the paper)
                                            stepfn / graph (one element step on static
                                                    buffers, replayed from CUDA graphs)
                                            fused  (one Triton kernel per sweep: one program
                                                    per candidate walks all N elements)
  count_gpu_kernels(fn)               GPU operations launched by fn (torch.profiler)

The eager variants reproduce mpr() / successive_refinement() exactly (same random
streams, same operations).  stepfn and graph perform the same operations on static
buffers.  fused performs the same arithmetic per element, with float32 reductions
in a different order, so near-tie moves can differ.
"""
import math
import time

import torch

from rev_common import *                                         # noqa: F401,F403
from mpr.optimize import _sync

try:
    import triton
    import triton.language as tl
    HAVE_TRITON = True
except Exception:                                                # noqa: BLE001
    HAVE_TRITON = False

C128 = torch.complex128


def impls_available(device):
    cuda = torch.device(device).type == "cuda"
    out = ["eager", "stepfn"]
    if cuda:
        out.append("graph")
    if cuda and HAVE_TRITON:
        out.append("fused")
    return out


def random_start(obj, P, seed):
    """the random start of random_sr()."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randint(0, obj.S, (P, obj.N), generator=g).to(obj.device)


def e5_ris(Nx, seed, quick=False):
    """the RIS instance of experiments/e5_anytime.py (= e5_instances(...)[1]) without
    building the array instance."""
    return ris_problem(Nx, Nx, n_freq=4 if quick else 16, leak_weight=4.0, seed=seed)


def best_of(obj, s):
    y = obj.value_states(s)
    i = int(torch.argmin(y))
    return y[i].item(), s[i].clone()


# =============================================================== exact single receiver
@torch.no_grad()
def fast_single_user_optimum(b, V, d=None, chunk=1024):
    """GLOBAL optimum of max |d + sum_j b_j X_j|^2, X_j in V_j (one receive point).

    b: (N,) complex, V: (S,) shared or (N, S) per element (any order), d: complex
    scalar / 0-dim tensor or None.  Use complex128.

    For a direction phi, X_j(phi) = argmax_q Re(e^{-i phi} b_j v_q); the optimum is
    X(arg w*) (Lemma 1).  Element j changes its maximiser only at its own tie angles
    arg(u_q - u_r) +- pi/2.  Per element: sort its tie angles, evaluate the maximiser
    on each of its intervals, keep the angles where it changes (events, with the
    field change u_new - u_old).  Globally: sort all events by angle and take the
    cumulative sum of the field changes from the configuration at phi = 0; every
    configuration X(phi) appears in this sequence.  Returns
    (p_opt, s_opt (N,), info) with p_opt recomputed from s_opt."""
    dev = b.device
    N = b.shape[0]
    S = V.shape[-1]
    two_pi = 2 * math.pi
    iu, ju = torch.triu_indices(S, S, 1, device=dev)
    q0s, angs, elems, news, dels = [], [], [], [], []
    for c0 in range(0, N, chunk):
        c1 = min(N, c0 + chunk)
        Vc = V[c0:c1] if V.dim() == 2 else V[None, :].expand(c1 - c0, -1)
        U = b[c0:c1, None] * Vc                                        # (n, S)
        dif = U[:, iu] - U[:, ju]
        ang = dif.angle()
        bp = torch.remainder(torch.cat([ang + math.pi / 2, ang - math.pi / 2], -1), two_pi)
        bp = torch.sort(bp, -1).values                                 # (n, L)
        nxt = torch.cat([bp[:, 1:], bp[:, :1] + two_pi], -1)
        mid = 0.5 * (bp + nxt)                                         # inside the interval after bp_k
        proj = (torch.cos(mid)[..., None] * U.real[:, None, :] +
                torch.sin(mid)[..., None] * U.imag[:, None, :])        # (n, L, S)
        q = proj.argmax(-1)                                            # state after bp_k
        del proj
        qprev = torch.roll(q, 1, dims=1)                               # state before bp_k
        q0s.append(q[:, -1])                                           # interval (bp_L, bp_1 + 2 pi) holds phi = 0
        ch = q != qprev
        r, k = ch.nonzero(as_tuple=True)
        angs.append(bp[r, k])
        elems.append(r + c0)
        news.append(q[r, k])
        dels.append(U[r, q[r, k]] - U[r, qprev[r, k]])
    q0 = torch.cat(q0s)
    ang = torch.cat(angs)
    elem = torch.cat(elems)
    new = torch.cat(news)
    dlt = torch.cat(dels)
    order = torch.sort(ang, stable=True).indices                       # same-angle events keep per-element order
    elem, new, dlt = elem[order], new[order], dlt[order]

    def gather_U(states):
        Vn = V if V.dim() == 2 else V[None, :].expand(N, -1)
        return b * torch.gather(Vn, 1, states[:, None]).squeeze(1)

    w0 = gather_U(q0).sum()
    if d is not None:
        w0 = w0 + d
    w = torch.cat([w0.reshape(1), w0 + torch.cumsum(dlt, 0)])
    p = w.real ** 2 + w.imag ** 2
    kbest = int(torch.argmax(p))
    s = q0.clone()
    if kbest > 0:
        pos = torch.full((N,), -1, dtype=torch.long, device=dev)
        pos.scatter_reduce_(0, elem[:kbest], torch.arange(kbest, device=dev), reduce="amax")
        has = pos >= 0
        s[has] = new[pos[has]]
    wb = gather_U(s).sum()
    if d is not None:
        wb = wb + d
    p_opt = (wb.real ** 2 + wb.imag ** 2).item()
    return p_opt, s, dict(n_events=int(elem.numel()), p_sweep=p[kbest].item())


# =============================================================== CUDA graph helper
class _Graphs:
    """Replays step() n times from CUDA graphs: blocks of G captured steps plus one
    graph for the remainder.  reset() restores the state after warm-up."""

    def __init__(self, step, n, G, reset):
        _sync("cuda")
        t0 = time.perf_counter()
        G = max(1, min(G, n))
        self.nb, self.rem = n // G, n % G
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):
                step()
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        reset()
        torch.cuda.synchronize()
        self.g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.g):
            for _ in range(G):
                step()
        self.gr = None
        if self.rem:
            self.gr = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.gr, pool=self.g.pool()):
                for _ in range(self.rem):
                    step()
        torch.cuda.synchronize()
        reset()
        torch.cuda.synchronize()
        self.t_setup = time.perf_counter() - t0

    def replay(self):
        for _ in range(self.nb):
            self.g.replay()
        if self.gr is not None:
            self.gr.replay()


# =============================================================== MPR relaxation
class _St:
    pass


def _mpr_step(obj, st, lr, b1, b2, eps):
    """one Adam iteration of mpr() on static buffers (st.t = 0-based iteration)."""
    t = st.t
    _, gr = obj.value_grad(st.x)
    gr = gr + st.lam.index_select(0, t) * (1 - 2 * st.x)
    st.m.mul_(b1).add_(gr, alpha=1 - b1)
    st.v.mul_(b2).addcmul_(gr, gr, value=1 - b2)
    mh = st.m * st.inv1.index_select(0, t)
    vh = st.v * st.inv2.index_select(0, t)
    st.x.copy_((st.x - lr * mh / (vh.sqrt() + eps)).clamp_(0, 1))
    st.t.add_(1)


if HAVE_TRITON:
    @triton.jit
    def _mpr_X_kernel(x_ptr, vr_ptr, vi_ptr, X_ptr, total, N, v_stride,
                      K: tl.constexpr, S: tl.constexpr, BLOCK: tl.constexpr):
        """X[p, j] = sum_s V_j[s] prod_k (x_k if bit k of s else 1 - x_k), the multilinear
        extension of the table V (bitmask order), for items i = p N + j; writes Re, Im
        interleaved (view_as_complex of a (P, N, 2) buffer)."""
        it = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mi = it < total
        j = it % N
        so = tl.arange(0, S)
        W = tl.full((BLOCK, S), 1.0, tl.float32)
        for k in tl.static_range(K):
            xk = tl.load(x_ptr + it * K + k, mask=mi, other=0.0)
            bit = ((so >> k) & 1)[None, :]
            W = W * tl.where(bit == 1, xk[:, None], 1.0 - xk[:, None])
        vidx = j[:, None] * v_stride + so[None, :]
        vr = tl.load(vr_ptr + vidx, mask=mi[:, None], other=0.0)
        vi = tl.load(vi_ptr + vidx, mask=mi[:, None], other=0.0)
        tl.store(X_ptr + 2 * it, tl.sum(W * vr, axis=1), mask=mi)
        tl.store(X_ptr + 2 * it + 1, tl.sum(W * vi, axis=1), mask=mi)

    @triton.jit
    def _mpr_adam_kernel(x_ptr, xo_ptr, m_ptr, v_ptr, g_ptr, vr_ptr, vi_ptr, lam_ptr, inv1_ptr, inv2_ptr,
                         t_ptr, total, N, v_stride, lr, b1, b2, eps,
                         K: tl.constexpr, S: tl.constexpr, BLOCK: tl.constexpr):
        """per bit: dX/dx_k (same multilinear extension), grad = 2 Re(g dX/dx_k)
        + lam (1 - 2 x_k), Adam step as mpr(); reads x, writes the new x to xo."""
        it = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mi = it < total
        j = it % N
        so = tl.arange(0, S)
        t = tl.load(t_ptr)
        lam = tl.load(lam_ptr + t)
        i1 = tl.load(inv1_ptr + t)
        i2 = tl.load(inv2_ptr + t)
        gr = tl.load(g_ptr + 2 * it, mask=mi, other=0.0)
        gi = tl.load(g_ptr + 2 * it + 1, mask=mi, other=0.0)
        vidx = j[:, None] * v_stride + so[None, :]
        vr = tl.load(vr_ptr + vidx, mask=mi[:, None], other=0.0)
        vi = tl.load(vi_ptr + vidx, mask=mi[:, None], other=0.0)
        for k in tl.static_range(K):
            D = tl.where(((so >> k) & 1)[None, :] == 1, tl.full((BLOCK, S), 1.0, tl.float32),
                         tl.full((BLOCK, S), -1.0, tl.float32))
            for l in tl.static_range(K):
                if l != k:
                    xl = tl.load(x_ptr + it * K + l, mask=mi, other=0.0)
                    D = D * tl.where(((so >> l) & 1)[None, :] == 1, xl[:, None], 1.0 - xl[:, None])
            dXr = tl.sum(D * vr, axis=1)
            dXi = tl.sum(D * vi, axis=1)
            xk = tl.load(x_ptr + it * K + k, mask=mi, other=0.0)
            grad = 2.0 * (gr * dXr - gi * dXi) + lam * (1.0 - 2.0 * xk)
            mk = tl.load(m_ptr + it * K + k, mask=mi, other=0.0)
            vk = tl.load(v_ptr + it * K + k, mask=mi, other=0.0)
            mk = b1 * mk + (1.0 - b1) * grad
            vk = b2 * vk + (1.0 - b2) * grad * grad
            xn = xk - lr * (mk * i1) / (tl.sqrt(vk * i2) + eps)
            xn = tl.minimum(tl.maximum(xn, 0.0), 1.0)
            tl.store(m_ptr + it * K + k, mk, mask=mi)
            tl.store(v_ptr + it * K + k, vk, mask=mi)
            tl.store(xo_ptr + it * K + k, xn, mask=mi)


def _mpr_fused_step(obj, st, lr, b1, b2, eps):
    """one MPR iteration: X kernel, two cuBLAS products, gradient/Adam kernel."""
    total = st.x.shape[0] * obj.N
    grid = (triton.cdiv(total, st.BLOCK),)
    _mpr_X_kernel[grid](st.x, st.vr, st.vi, st.Xbuf, total, obj.N, st.vstride,
                        K=obj.K, S=obj.S, BLOCK=st.BLOCK, num_warps=4)
    z = obj.field(torch.view_as_complex(st.Xbuf))
    g = torch.view_as_real(obj.g_from_field(z))
    _mpr_adam_kernel[grid](st.x, st.xo, st.m, st.v, g, st.vr, st.vi, st.lam, st.inv1, st.inv2, st.t,
                           total, obj.N, st.vstride, lr, b1, b2, eps,
                           K=obj.K, S=obj.S, BLOCK=st.BLOCK, num_warps=4)
    st.x.copy_(st.xo)
    st.t.add_(1)


@torch.no_grad()
def mpr_relax(obj, P=64, iters=300, lr=0.05, lam_max=2.0, seed=0, init_spread=1.0,
              impl="eager", G=10, x0=None):
    """Relaxation and rounding of mpr() for all P candidates.
    Returns dict(s (P,N), y_all, y_round, t_relax (s, excluding graph capture),
    t_setup (graph capture), x).  x0: optional (P,N,K) start (warm start)."""
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    if x0 is None:
        x = 0.5 + init_spread * (torch.rand(P, obj.N, obj.K, dtype=obj.rdtype, device=obj.device) - 0.5)
    else:
        x = x0.to(obj.device, obj.rdtype).clone()
    y0, _ = obj.value_grad(x)
    scale = y0.abs().mean().clamp_min(1e-30) / (obj.N * obj.K)
    b1, b2, eps = 0.9, 0.999, 1e-8
    t_setup = 0.0
    if impl == "eager":
        m = torch.zeros_like(x)
        v = torch.zeros_like(x)
        for t in range(1, iters + 1):
            y, gr = obj.value_grad(x)
            lam = lam_max * scale * (t / iters) ** 2
            gr = gr + lam * (1 - 2 * x)
            m.mul_(b1).add_(gr, alpha=1 - b1)
            v.mul_(b2).addcmul_(gr, gr, value=1 - b2)
            mh = m / (1 - b1 ** t)
            vh = v / (1 - b2 ** t)
            x = (x - lr * mh / (vh.sqrt() + eps)).clamp_(0, 1)
    elif impl in ("stepfn", "graph", "fused", "fused-nograph"):
        dev, rdt = obj.device, obj.rdtype
        ts = range(1, iters + 9)                                    # padding: warm-up steps read past T
        st = _St()
        st.x = x.clone()
        x_init = x.clone()
        st.m = torch.zeros_like(x)
        st.v = torch.zeros_like(x)
        fac = torch.tensor([(t / iters) ** 2 for t in ts], dtype=torch.float64).to(dev, rdt)
        st.lam = (lam_max * scale) * fac
        st.inv1 = 1.0 / torch.tensor([1 - b1 ** t for t in ts], dtype=torch.float64).to(dev, rdt)
        st.inv2 = 1.0 / torch.tensor([1 - b2 ** t for t in ts], dtype=torch.float64).to(dev, rdt)
        st.t = torch.zeros(1, dtype=torch.long, device=dev)
        fused = impl.startswith("fused")
        if fused:
            if not HAVE_TRITON or rdt != torch.float32:
                raise ValueError("fused MPR needs triton and a complex64 objective")
            st.xo = torch.empty_like(x)
            st.Xbuf = torch.empty(P, obj.N, 2, dtype=rdt, device=dev)
            st.vr, st.vi = obj.V.real.contiguous(), obj.V.imag.contiguous()
            st.vstride = 0 if obj.shared else obj.S
            st.BLOCK = 128 if obj.S <= 8 else 64

        def step():
            if fused:
                _mpr_fused_step(obj, st, lr, b1, b2, eps)
            else:
                _mpr_step(obj, st, lr, b1, b2, eps)

        def reset():
            st.x.copy_(x_init)
            st.m.zero_()
            st.v.zero_()
            st.t.zero_()

        if impl in ("graph", "fused"):
            gs = _Graphs(step, iters, G, reset)
            t_setup = gs.t_setup
            gs.replay()
        else:
            for _ in range(iters):
                step()
        x = st.x
    else:
        raise ValueError(impl)
    s = obj.bits_to_states(x > 0.5)
    y_s = obj.value_states(s)
    y_round = y_s.min().item()
    _sync(obj.device)
    t_relax = time.perf_counter() - t0 - t_setup
    return dict(s=s, y_all=y_s, y_round=y_round, t_relax=t_relax, t_setup=t_setup, x=x)


# =============================================================== successive refinement
def _sr_step(r):
    """one element update of successive_refinement() on static buffers."""
    o = r.obj
    j = r.perm.index_select(0, r.ctr)                       # (1,)
    bj = o.Bt.index_select(0, j)[0]                         # (M,)
    gj = ((o.a * r.z.conj()) * bj).sum(-1)                  # (P,)
    sj = r.s.index_select(1, j)[:, 0]                       # (P,)
    Vj = o.V if o.shared else o.V.index_select(0, j)[0]     # (S,)
    cur = Vj[sj]
    dX = Vj[None, :] - cur[:, None]
    hj = o.h.index_select(0, j)
    gain = 2 * (gj[:, None] * dX).real + hj * (dX.real ** 2 + dX.imag ** 2)
    gmin, q = gain.min(-1)
    move = gmin < r.thr                                     # r.thr holds -thr
    q = torch.where(move, q, sj)
    dsel = torch.where(move, dX.gather(1, q[:, None])[:, 0], torch.zeros_like(cur))
    r.z.add_(dsel[:, None] * bj[None, :])
    r.s.index_copy_(1, j, q[:, None])
    r.improved.add_(move.sum())
    r.ctr.add_(1)


if HAVE_TRITON:
    @triton.jit
    def _sr_sweep_kernel(btr, bti, a_ptr, h_ptr, vr_ptr, vi_ptr, perm_ptr, s_ptr,
                         zr_ptr, zi_ptr, cnt_ptr, lim, N, M, v_stride,
                         BLOCK_M: tl.constexpr, S: tl.constexpr):
        """one SR sweep for candidate p = program_id: the element loop runs inside
        the kernel, the field of the candidate stays in registers."""
        p = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_M)
        mm = offs < M
        a = tl.load(a_ptr + offs, mask=mm, other=0.0)
        zr = tl.load(zr_ptr + p * M + offs, mask=mm, other=0.0)
        zi = tl.load(zi_ptr + p * M + offs, mask=mm, other=0.0)
        so = tl.arange(0, S)
        cnt = tl.zeros([1], dtype=tl.int32)
        for t in range(0, N):
            j = tl.load(perm_ptr + t).to(tl.int64)
            br = tl.load(btr + j * M + offs, mask=mm, other=0.0)
            bi = tl.load(bti + j * M + offs, mask=mm, other=0.0)
            gr = tl.sum(a * (zr * br + zi * bi), axis=0)          # Re sum a conj(z) b_j
            gi = tl.sum(a * (zr * bi - zi * br), axis=0)          # Im
            vr = tl.load(vr_ptr + j * v_stride + so)
            vi = tl.load(vi_ptr + j * v_stride + so)
            sidx = p * N + j
            sj = tl.load(s_ptr + sidx).to(tl.int32)
            cr = tl.sum(tl.where(so == sj, vr, 0.0), axis=0)
            ci = tl.sum(tl.where(so == sj, vi, 0.0), axis=0)
            dr = vr - cr
            di = vi - ci
            hj = tl.load(h_ptr + j)
            gain = 2.0 * (gr * dr - gi * di) + hj * (dr * dr + di * di)
            gmin = tl.min(gain, axis=0)
            q = tl.argmin(gain, axis=0).to(tl.int32)
            move = gmin < lim                                     # lim = -thr
            qn = tl.where(move, q, sj)
            dsr = tl.sum(tl.where(so == qn, dr, 0.0), axis=0)       # 0 when qn == sj
            dsi = tl.sum(tl.where(so == qn, di, 0.0), axis=0)
            zr = zr + (dsr * br - dsi * bi)
            zi = zi + (dsr * bi + dsi * br)
            tl.store(s_ptr + sidx, qn.to(tl.int64))
            cnt += move.to(tl.int32)
        tl.store(zr_ptr + p * M + offs, zr, mask=mm)
        tl.store(zi_ptr + p * M + offs, zi, mask=mm)
        tl.atomic_add(cnt_ptr + tl.arange(0, 1), cnt)


def _fused_prep(obj, s, z):
    """device buffers for the fused sweep; runs the kernel once on copies of (s, z)
    so that Triton compiles for these shapes before anything is timed."""
    if not HAVE_TRITON:
        raise RuntimeError("fused SR needs triton")
    if obj.rdtype != torch.float32:
        raise ValueError("fused SR is written for complex64 objectives")
    V = obj.V
    fz = dict(btr=obj.Bt.real.contiguous(), bti=obj.Bt.imag.contiguous(),
              a=obj.a.contiguous(), h=obj.h.contiguous(),
              vr=V.real.contiguous(), vi=V.imag.contiguous(),
              vstride=0 if obj.shared else obj.S,
              BLOCK_M=max(16, triton.next_power_of_2(obj.M)),
              cnt=torch.zeros(1, dtype=torch.int32, device=obj.device),
              perm=torch.zeros(obj.N, dtype=torch.int32, device=obj.device))
    _fused_sweep(obj, fz, s.clone(), z.clone(), torch.arange(obj.N), 0.0)
    return fz


def _fused_sweep(obj, fz, s, z, perm, lim):
    fz["perm"].copy_(perm)
    zr = z.real.contiguous()
    zi = z.imag.contiguous()
    fz["cnt"].zero_()
    BM = fz["BLOCK_M"]
    _sr_sweep_kernel[(s.shape[0],)](fz["btr"], fz["bti"], fz["a"], fz["h"], fz["vr"], fz["vi"],
                                    fz["perm"], s, zr, zi, fz["cnt"], float(lim), obj.N, obj.M,
                                    fz["vstride"], BLOCK_M=BM, S=obj.S,
                                    num_warps=4 if BM >= 256 else (2 if BM >= 64 else 1))
    return int(fz["cnt"].item())


class SRRunner:
    """successive_refinement() of the paper, one sweep at a time, with selectable
    implementation.  Same element orders (CPU generator seeded with `seed`), same
    threshold, same drift removal after each sweep, same stopping rule.
    elapsed: seconds spent in sweeps (+ the initial field), without graph capture."""

    def __init__(self, obj, s, seed=0, impl="eager", G=64, tol=0.0):
        self.obj, self.impl, self.tol = obj, impl, tol
        dev = obj.device
        _sync(dev)
        t0 = time.perf_counter()
        self.s = s.clone().contiguous()
        self.gen = torch.Generator(device="cpu").manual_seed(seed)
        self.z = obj.field(obj.X_states(self.s)).contiguous()
        _sync(dev)
        self.elapsed = time.perf_counter() - t0
        self.t_setup = 0.0
        self.sweeps = 0
        if impl in ("stepfn", "graph"):
            self.perm = torch.zeros(obj.N + 8, dtype=torch.long, device=dev)
            self.perm[:obj.N] = torch.arange(obj.N, device=dev)
            self.ctr = torch.zeros(1, dtype=torch.long, device=dev)
            self.thr = torch.zeros((), dtype=obj.rdtype, device=dev)
            self.improved = torch.zeros((), dtype=torch.long, device=dev)
        if impl == "graph":
            s_init = self.s.clone()

            def reset():
                self.s.copy_(s_init)
                self.z.copy_(obj.field(obj.X_states(self.s)))
                self.ctr.zero_()
                self.improved.zero_()

            self.graphs = _Graphs(lambda: _sr_step(self), obj.N, G, reset)
            self.t_setup = self.graphs.t_setup
        elif impl == "fused":
            t1 = time.perf_counter()
            self.fz = _fused_prep(obj, self.s, self.z)
            _sync(dev)
            self.t_setup = time.perf_counter() - t1
        elif impl not in ("eager", "stepfn"):
            raise ValueError(impl)

    def _threshold(self):
        o = self.obj
        base = 1e-9 if o.rdtype == torch.float64 else 1e-6
        return max(self.tol, base) * (o.a.abs() * (self.z.real ** 2 + self.z.imag ** 2)).sum(-1).mean().item() / o.N

    def _sweep_eager(self, perm, lim):
        o = self.obj
        s, z = self.s, self.z
        ar = torch.arange(s.shape[0], device=o.device)
        Vall = o.V if o.shared else None
        improved = torch.zeros((), device=o.device)
        for j in perm.tolist():
            bj = o.Bt[j]
            gj = ((o.a * z.conj()) * bj).sum(-1)
            Vj = Vall if o.shared else o.V[j]
            cur = Vj[s[:, j]]
            dX = Vj[None, :] - cur[:, None]
            gain = 2 * (gj[:, None] * dX).real + o.h[j] * (dX.real ** 2 + dX.imag ** 2)
            gmin, q = gain.min(-1)
            move = gmin < lim                                # lim = -thr, as successive_refinement
            q = torch.where(move, q, s[:, j])
            dsel = torch.where(move, dX[ar, q], torch.zeros_like(cur))
            z = z + dsel[:, None] * bj[None, :]
            s[:, j] = q
            improved = improved + move.sum()
        self.z = z
        return int(improved.item())

    def sweep(self):
        o = self.obj
        perm = torch.randperm(o.N, generator=self.gen)
        lim = -self._threshold()                                     # a move needs gain < -thr
        if self.impl == "eager":
            n = self._sweep_eager(perm, lim)
        elif self.impl == "fused":
            n = _fused_sweep(o, self.fz, self.s, self.z, perm, lim)
        else:
            self.perm[:o.N].copy_(perm)
            self.thr.fill_(lim)
            self.ctr.zero_()
            self.improved.zero_()
            if self.impl == "graph":
                self.graphs.replay()
            else:
                for _ in range(o.N):
                    _sr_step(self)
            n = int(self.improved.item())
        z_new = o.field(o.X_states(self.s))                         # remove drift
        if self.impl == "eager":
            self.z = z_new
        else:
            self.z.copy_(z_new)
        self.sweeps += 1
        return n

    def run(self, max_sweeps, on_sweep=None):
        """sweeps until no element moves or max_sweeps; on_sweep(k, self) after each
        sweep (not timed).  Returns (s, sweeps done) like successive_refinement."""
        dev = self.obj.device
        done = 0
        for k in range(max_sweeps):
            _sync(dev)
            t = time.perf_counter()
            n = self.sweep()
            _sync(dev)
            self.elapsed += time.perf_counter() - t
            done = k + 1
            if on_sweep is not None:
                on_sweep(done, self)
            if n == 0:
                break
        return self.s, done


def sr_trace(obj, s0, max_sweeps, seed, impl, t_offset=0.0, on_point=None, G=64):
    """runs SR from s0 and calls on_point(k, s, time) after every sweep, with time =
    t_offset + SR time so far.  After an early stop the remaining sweeps repeat the
    final point (the configuration no longer changes).  Returns the runner."""
    run = SRRunner(obj, s0, seed=seed, impl=impl, G=G)
    last = [0]

    def cb(k, r):
        last[0] = k
        if on_point is not None:
            on_point(k, r.s, t_offset + r.elapsed)

    run.run(max_sweeps, cb)
    if on_point is not None:
        for k in range(last[0] + 1, max_sweeps + 1):
            on_point(k, run.s, t_offset + run.elapsed)
    return run


# =============================================================== profiling
def count_gpu_kernels(fn):
    """number of GPU operations (kernels, memcpy, memset) launched by fn(); NaN if
    the profiler does not report device events."""
    try:
        from torch.profiler import ProfilerActivity, profile
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            fn()
            torch.cuda.synchronize()
        n = 0
        for e in prof.events():
            dt = getattr(e, "device_type", None)
            if dt is not None and str(dt).split(".")[-1] == "CUDA":
                n += 1
        return n if n > 0 else NAN
    except Exception as ex:                                      # noqa: BLE001
        print("kernel count failed:", ex, flush=True)
        return NAN
