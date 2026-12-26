"""Correctness tests for the revision code (CPU, complex128, about 1 min).
Run from anywhere:  python revision/test_revision.py
GPU checks of the CUDA-graph and Triton implementations (run once on each server):
                    python revision/test_revision.py --gpu"""
import itertools
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MPR_RESULTS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_test"))
from rev_common import *                                                    # noqa: E402
from rev_common import _smr_value_grad                                      # noqa: E402
from r7_ideal_baseline import align_rotation, deploy, inv_map, wrap         # noqa: E402
from rev_fast import (SRRunner, best_of, e5_ris, fast_single_user_optimum,  # noqa: E402
                      impls_available, mpr_relax, random_start)
from r13_warmstart import track_instances                                  # noqa: E402
from r14_coupling import CoupledObjective, coupled_sr                      # noqa: E402

C = torch.complex128
torch.manual_seed(0)


def _objs(N=7, M=20, K=3):
    a, B = random_problem(M=M, N=N, seed=1)
    d = torch.complex(torch.randn(M, dtype=torch.float64), torch.randn(M, dtype=torch.float64))
    cb = practical_ris_codebook(K)
    cbe = per_element_variation(cb, N, phase_std_deg=10, amp_std=0.1, seed=2)
    return [Objective(a, B, codebook_to_coeffs(cb, "gray"), d),
            Objective(a, B, codebook_to_coeffs(cbe, "gray"), d)]


def test_autograd_fact_equals_closed_form():
    for obj in _objs():
        x = torch.rand(4, obj.N, obj.K, dtype=torch.float64)
        y1, g1 = obj.value_grad(x)
        y2, g2 = grad_autograd_fact(obj)(x)
        assert torch.allclose(y1, y2, rtol=1e-12, atol=1e-10)
        assert torch.allclose(g1, g2, rtol=1e-10, atol=1e-10), (g1 - g2).abs().max()


def test_smr_gradient():
    lam = 0.7
    for obj in _objs():
        th = torch.randn(3, obj.N, obj.S, dtype=torch.float64)
        y, g, p = _smr_value_grad(obj, th, lam)
        thr = th.clone().requires_grad_(True)
        logp = torch.log_softmax(thr, -1)
        pp = logp.exp()
        pc = pp.to(C)
        X = pc @ obj.V if obj.shared else (pc * obj.V).sum(-1)
        yy = obj.value_from_field(obj.field(X))
        H = -(pp * logp).sum(-1).sum(-1)
        (yy + lam / math.log(2.0) * H).sum().backward()
        assert torch.allclose(y, yy.detach(), rtol=1e-12, atol=1e-10)
        assert torch.allclose(g, thr.grad, rtol=1e-8, atol=1e-9), (g - thr.grad).abs().max()


def test_smr_run():
    for obj in _objs(N=12):
        r = smr(obj, P=8, iters=40, refine_sweeps=2, seed=0)
        y = obj.value_states(r["s"][None])[0].item()
        assert abs(y - r["y"]) <= 1e-9 * max(1.0, abs(y))
        assert r["y"] <= r["y_round"] + 1e-9 * max(1.0, abs(r["y_round"]))


def test_exhaustive():
    a, B, d, info = ris_problem(2, 2, n_users=1, n_leak=0, n_freq=1, seed=3)     # N = 4, M = 1
    for cb in (ideal_phase_codebook(2), practical_ris_codebook(3)):
        obj = make_obj128(a, B, cb, d)
        y_ex, s_ex = exhaustive_min(obj, chunk=7)                                 # odd chunk: boundaries
        brute = min(obj.value_states(torch.tensor([list(t)])).item()
                    for t in itertools.product(range(obj.S), repeat=obj.N))
        assert abs(y_ex - brute) <= 1e-12 * abs(brute)
        assert abs(obj.value_states(s_ex[None])[0].item() - y_ex) <= 1e-12 * abs(y_ex)
        p_opt, _ = single_user_optimum(obj.B[0], obj.V, obj.d[0])                 # Lemma 1
        assert abs(-y_ex - p_opt) <= 1e-9 * p_opt, (y_ex, p_opt)
    a, B, d, info = ris_problem(3, 2, n_users=3, n_leak=2, n_freq=2, seed=4)     # multi-point
    obj = make_obj128(a, B, ideal_phase_codebook(2), d)
    y_ex, _ = exhaustive_min(obj, chunk=100)
    brute = min(obj.value_states(torch.tensor([list(t)])).item()
                for t in itertools.product(range(obj.S), repeat=obj.N))
    assert abs(y_ex - brute) <= 1e-12 * abs(brute)


def test_genetic_timed():
    obj = _objs(N=10)[0]
    r = genetic_timed(obj, 0.2, pop=32, seed=0)
    assert r["gens"] >= 1 and r["time"] >= 0.2
    assert abs(obj.value_states(r["s"][None])[0].item() - r["y"]) <= 1e-9 * max(1.0, abs(r["y"]))
    r2 = genetic_timed(obj, 0.1, pop=32, seed=0, refine_P=4, refine_sweeps=2)
    assert r2["name"] == "GA-T+SR"
    assert abs(obj.value_states(r2["s"][None])[0].item() - r2["y"]) <= 1e-9 * max(1.0, abs(r2["y"]))


def test_softmin_dualband_builds():
    comps, uidx = [], []
    for c, fr in enumerate((0.95, 1.05)):
        a, B, d, info = ris_problem(3, 3, leak_weight=4.0, seed=5, freq_ratios=[fr])
        comps.append((a, B, codebook_to_coeffs(practical_ris_codebook(4), "gray"), d))
        um = info["user_mask"]
        uidx.append(torch.where(um, torch.full(um.shape, c, dtype=torch.long),
                                torch.full(um.shape, -1, dtype=torch.long)))
    F = SoftMinPower(uidx, n_users=2, tau=0.1, scale=10.0, leak_weight=4.0)
    obj = FieldObjective([c[1] for c in comps], [c[2] for c in comps], F, [c[3] for c in comps])
    r = mpr(obj, P=4, iters=20, refine_sweeps=1, seed=0)
    assert math.isfinite(r["y"])
    # tau -> large: soft-min objective = (1/2) joint sum + constant (leak weight 4)
    Fb = SoftMinPower(uidx, n_users=2, tau=1e9, scale=1.0, leak_weight=4.0)
    ob = FieldObjective([c[1] for c in comps], [c[2] for c in comps], Fb, [c[3] for c in comps])
    oj = FieldObjective([c[1] for c in comps], [c[2] for c in comps], Quadratic([c[0] for c in comps]),
                        [c[3] for c in comps])
    s = torch.randint(0, 16, (5, 9))
    v_soft, v_sum = ob.value_states(s), oj.value_states(s)
    dv_soft, dv_sum = v_soft - v_soft[0], v_sum - v_sum[0]
    assert torch.allclose(dv_soft, 0.5 * dv_sum, rtol=1e-6, atol=1e-4), (dv_soft, dv_sum)


def test_rotation_and_deploy():
    K, S = 3, 8
    phi = math.radians(10.0)
    cb = ideal_phase_codebook(K) * complex(math.cos(phi), math.sin(phi))
    meas_ph = wrap(cb.angle().double())
    allow = torch.ones(S, dtype=torch.bool)
    p0 = align_rotation(meas_ph, S, allow)
    assert abs(p0 - phi) < 1e-3, math.degrees(p0)
    inv = inv_map(K)
    q = torch.arange(S)
    s = deploy(q, p0, K, meas_ph, allow, inv)
    assert torch.equal(bit_to_state_map(K, "gray")[s], q)


# ------------------------------------------------------------- second round (r9-r15)
def _rand_c(*shape, g):
    return torch.complex(torch.randn(*shape, generator=g, dtype=torch.float64),
                         torch.randn(*shape, generator=g, dtype=torch.float64))


def test_fast_exact_matches_lemma_and_brute_force():
    g = torch.Generator().manual_seed(11)
    for N, K in ((5, 2), (4, 3), (12, 1), (25, 3), (40, 4), (30, 5)):
        b = _rand_c(N, g=g)
        books = [ideal_phase_codebook(K), practical_ris_codebook(K),
                 per_element_variation(practical_ris_codebook(K), N, 15, 0.2, seed=N)]
        for cb in books:
            V = cb[..., bit_to_state_map(K, "gray")]
            for d in (None, 0.3 * math.sqrt(N) * _rand_c(1, g=g)[0]):
                p_ref, _ = single_user_optimum(b, V, d)
                p_fast, s_fast, info = fast_single_user_optimum(b, V, d, chunk=7)
                assert abs(p_fast - p_ref) <= 1e-10 * p_ref, (N, K, p_fast, p_ref)
                Vn = V if V.dim() == 2 else V[None].expand(N, -1)
                w = (b * Vn.gather(1, s_fast[:, None])[:, 0]).sum() + (0 if d is None else d)
                assert abs(abs(w) ** 2 - p_fast) <= 1e-10 * p_fast
                if (1 << K) ** N <= 5000:
                    best = 0.0
                    for t in itertools.product(range(1 << K), repeat=N):
                        w = (b * Vn.gather(1, torch.tensor(t)[:, None])[:, 0]).sum() + (0 if d is None else d)
                        best = max(best, abs(w).item() ** 2)
                    assert abs(best - p_fast) <= 1e-10 * best, (best, p_fast)


def test_sr_runner_equals_paper_sr():
    for obj in _objs(N=30, M=25, K=3):
        s = torch.randint(0, obj.S, (5, obj.N), generator=torch.Generator().manual_seed(4))
        s_ref, n_ref = successive_refinement(obj, s, 6, seed=3)
        for impl in ("eager", "stepfn"):
            s2, n2 = SRRunner(obj, s, seed=3, impl=impl).run(6)
            assert torch.equal(s_ref, s2) and n_ref == n2, (impl, n_ref, n2)


def test_mpr_relax_equals_paper_mpr():
    for obj in _objs(N=20, M=25, K=3):
        r = mpr(obj, P=6, iters=40, refine_sweeps=0, seed=2)
        e = mpr_relax(obj, P=6, iters=40, seed=2, impl="eager")
        assert e["y_round"] == r["y_round"]
        st = mpr_relax(obj, P=6, iters=40, seed=2, impl="stepfn")
        assert (st["s"] == e["s"]).float().mean().item() >= 0.98
        assert torch.allclose(st["x"], e["x"], rtol=0, atol=1e-9)
        r5 = mpr(obj, P=6, iters=40, refine_sweeps=4, seed=2)
        s5, _ = SRRunner(obj, e["s"], seed=2).run(4)
        assert abs(best_of(obj, s5)[0] - r5["y"]) <= 1e-12 * abs(r5["y"])


def test_coupled_model():
    a, B, d, info = ris_problem(3, 4, n_users=2, n_leak=1, n_freq=2, seed=6)
    obj = Objective(a, B, codebook_to_coeffs(practical_ris_codebook(2), "gray"), d)
    s = torch.randint(0, obj.S, (3, obj.N), generator=torch.Generator().manual_seed(1))
    c0 = CoupledObjective(obj, 3, 4, 0.0, 0.7)
    assert torch.allclose(c0.value_states(s), obj.value_states(s), rtol=1e-12, atol=1e-12)
    co = CoupledObjective(obj, 3, 4, 0.4, 0.7)
    x = obj.states_to_bits(s).double()
    assert torch.allclose(co.X_relaxed(x), co.X_states(s), rtol=1e-12, atol=1e-12)
    # AD gradient against a central difference (y is quadratic in one bit)
    xr = torch.rand(2, obj.N, obj.K, dtype=torch.float64)
    y, gr = co.value_grad(xr)
    h = 1e-6
    xp, xm = xr.clone(), xr.clone()
    xp[0, 5, 1] += h
    xm[0, 5, 1] -= h
    num = (co.o.value_from_field(co.o.field(co.X_relaxed(xp))) -
           co.o.value_from_field(co.o.field(co.X_relaxed(xm))))[0] / (2 * h)
    assert abs(num - gr[0, 5, 1]) <= 1e-5 * max(1.0, abs(num)), (num, gr[0, 5, 1])
    # coupled SR ends in a configuration no single-element change improves
    s2, _ = coupled_sr(co, s, 60, seed=0)
    y2 = co.value_states(s2)
    for pidx in range(s2.shape[0]):
        for j in range(obj.N):
            for qq in range(obj.S):
                t = s2[pidx:pidx + 1].clone()
                t[0, j] = qq
                assert co.value_states(t)[0] >= y2[pidx] - 1e-7 * max(1.0, abs(y2[pidx].item()))
    assert (y2 <= co.value_states(s) + 1e-9).all()


def test_tracking_frame0_is_e5_instance():
    frames, info, rho, step = track_instances(4, 3, 3, 0.01, 30.0, 3.5e9, 20.0)
    a, B, d, _ = e5_ris(4, 3)
    assert torch.equal(frames[0][0], a) and torch.equal(frames[0][1], B) and torch.equal(frames[0][2], d)
    assert 0 < rho < 1 and not torch.equal(frames[1][1], B)


def gpu_checks():
    """graph / fused implementations against eager on the GPU (complex64)."""
    dev = "cuda"
    av = impls_available(dev)
    print("implementations:", av)
    a, B, d, info = e5_ris(20, 0)
    for K in (3, 5):
        obj = Objective(a.to(dev, torch.float32), B.to(dev, torch.complex64),
                        codebook_to_coeffs(practical_ris_codebook(K), "gray").to(dev, torch.complex64),
                        d.to(dev, torch.complex64))
        e = mpr_relax(obj, P=16, iters=60, seed=1, impl="eager")
        gph = mpr_relax(obj, P=16, iters=60, seed=1, impl="graph")
        ag = (gph["s"] == e["s"]).float().mean().item()
        print(f"K={K} MPR graph vs eager: states agree {ag:.6f}, max |dx| {(gph['x'] - e['x']).abs().max().item():.2e}")
        assert ag >= 0.999
        if "fused" in av:
            for impl in ("fused-nograph", "fused"):
                fu = mpr_relax(obj, P=16, iters=60, seed=1, impl=impl)
                ag = (fu["s"] == e["s"]).float().mean().item()
                print(f"K={K} MPR {impl} vs eager: states agree {ag:.6f}, "
                      f"max |dx| {(fu['x'] - e['x']).abs().max().item():.2e}, "
                      f"best rounded y {fu['y_round']:.6g} / {e['y_round']:.6g}")
                assert ag >= 0.99
                assert abs(fu["y_round"] - e["y_round"]) <= 1e-3 * abs(e["y_round"])
            # per-element tables (non-shared V)
            cbe = per_element_variation(practical_ris_codebook(K), obj.N, 10, 0.1, seed=3)
            oe = Objective(obj.a, obj.B, codebook_to_coeffs(cbe, "gray").to(dev, torch.complex64), obj.d)
            e2 = mpr_relax(oe, P=16, iters=60, seed=1, impl="eager")
            f2 = mpr_relax(oe, P=16, iters=60, seed=1, impl="fused")
            ag = (f2["s"] == e2["s"]).float().mean().item()
            print(f"K={K} MPR fused vs eager, per-element tables: states agree {ag:.6f}")
            assert ag >= 0.99
        s0 = random_start(obj, 16, 2)
        se, ne = SRRunner(obj, s0, seed=2, impl="eager").run(4)
        sg, ng = SRRunner(obj, s0, seed=2, impl="graph").run(4)
        ag = (sg == se).float().mean().item()
        print(f"K={K} SR graph vs eager: states agree {ag:.6f}, sweeps {ng} / {ne}")
        assert ag >= 0.999
        if "fused" in av:
            sf, nf = SRRunner(obj, s0, seed=2, impl="fused").run(4)
            ye, yf = best_of(obj, se)[0], best_of(obj, sf)[0]
            ag = (sf == se).float().mean().item()
            print(f"K={K} SR fused vs eager: states agree {ag:.4f}, best y {yf:.6g} / {ye:.6g}, sweeps {nf} / {ne}")
            assert abs(yf - ye) <= 1e-3 * abs(ye)
    b = B[0].to(dev)
    V = practical_ris_codebook(4)[bit_to_state_map(4, "gray")].to(dev)
    p_g, _, _ = fast_single_user_optimum(b, V, d[0].to(dev))
    p_c, _ = single_user_optimum(B[0], practical_ris_codebook(4)[bit_to_state_map(4, "gray")], d[0])
    print(f"fast exact on GPU {p_g:.10g}, paper sweep on CPU {p_c:.10g}")
    assert abs(p_g - p_c) <= 1e-9 * p_c
    print("GPU checks passed")


if __name__ == "__main__":
    if "--gpu" in sys.argv:
        gpu_checks()
        sys.exit(0)
    for name, f in list(globals().items()):
        if name.startswith("test_") and callable(f):
            f()
            print("ok", name)
    print("all revision tests passed")
