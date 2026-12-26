"""Revision campaign scheduler.

Four phases, run one after the other:
  1 tune     SMR hyper-parameters (r2 --part tune), one job        -> results/r2_tune_best.json
  2 timing   EXCLUSIVE: one job at a time, nothing else running on the machine
             (gradient bench, solver times, implementation scaling, CPU threads)
  3 excl     timing-sensitive jobs, one per GPU, no other phase running
             (anytime comparisons: K sweep and large N)
  4 main     all other experiments, one shared queue over all GPUs, largest first
Each job writes its own <name>_<job>.csv into the results folder; finished jobs
leave a marker in <results>/_done and are skipped on restart.

Job sets (--set):
  r2    first revision round (r1-r8), already run
  pu1   second round on PU1 (RTX PRO 6000, x86): r9-r15
  pu3   second round on PU3 (GH200, Grace): r9 on GH200, r12 on Grace, r5 --only_extended
        (FP64 enumeration), r10 at 512x512.  Use another results folder on PU3:
        MPR_RESULTS=$PWD/results_pu3
  pu1b  fused MPR on PU1: implementation scaling again, MPR [fused] and MPR+SR [fused]
        on the anytime instances of r9 (45x45 K=1..5, large N)
  pu3b  fused MPR on PU3 (GH200): scaling, MPR [fused] on the 45x45 anytime instances
  all   union (used by --quick)

  python run_revision.py --set pu1 --gpus 0,1,2,3
  python run_revision.py --set pu1 --only r9,r10       # job-name prefixes
  python run_revision.py --set pu1 --skip_timing
  python run_revision.py --quick                       # CPU smoke test of every script (tiny sizes)
Results folder: $MPR_RESULTS (default revision/results).
"""
import argparse
import os
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def chunks(n_total, size, first=0):
    return [(first + s, min(size, n_total - s)) for s in range(0, n_total, size)]


def build(q, jobset="r2"):
    """returns {phase: [(name, est_seconds, argv, kind)]}, kind 'gpu' or 'cpu'."""
    S = (lambda n: 1) if q else (lambda n: n)
    C = (lambda n: 1) if q else (lambda n: n)
    ph = {"tune": [], "timing": [], "excl": [], "main": []}
    if jobset in ("r2", "all"):
        build_r2(ph, S, C)
    if jobset in ("pu1", "all"):
        build_pu1(ph, S, C)
    if jobset in ("pu3", "all"):
        build_pu3(ph, S, C)
    if jobset in ("pu1b", "all"):
        build_pu1b(ph, S, C)
    if jobset in ("pu3b", "all"):
        build_pu3b(ph, S, C)
    for k in ph:
        if k != "timing":
            ph[k].sort(key=lambda j: -j[1])
    return ph


def build_pu1(ph, S, C):
    """second revision round on PU1 (RTX PRO 6000 GPUs, x86 CPU)."""
    A = ["r9_impl.py", "--part", "anytime"]
    ph["timing"] += [("r9s_pu1", 1500, ["r9_impl.py", "--part", "scaling"], "gpu")]
    for s0, k in chunks(S(20), C(10)):
        ph["timing"].append((f"r9a_K3_s{s0:03d}", 90 * k, A + ["--K", "3", "--scenarios",
                             "array,ris_practical,ris_lut", "--ref", "--seeds", str(k), "--seed0", str(s0)], "gpu"))
    ph["timing"] += [("r12_x86", 2400, ["r12_cpu_threads.py", "--seeds", str(S(3))], "cpu")]
    # anytime for K = 1, 2, 4, 5 at 45x45
    for K in (1, 2, 4, 5):
        for s0, k in chunks(S(20), C(5)):
            ph["excl"].append((f"r9k{K}_s{s0:03d}", 60 * k, A + ["--K", str(K), "--scenarios", "array,ris_practical",
                               "--ref", "--seeds", str(k), "--seed0", str(s0)], "gpu"))
    # anytime at large N (RIS, practical 3-bit and measured LUT)
    for Nx, per, cost in ((64, 5, 150), (128, 2, 400), (256, 1, 1200)):
        for s0, k in chunks(S(10), C(per)):
            ph["excl"].append((f"r9L{Nx}_s{s0:03d}", cost * k, A + [
                "--Nx", str(Nx), "--K", "3", "--scenarios", "ris_practical,ris_lut",
                "--T_ladder", "25,50,100,200,300,600", "--sr_eager_max", "10", "--sr_graph_max", "10",
                "--sr_fused_max", "30", "--mprsr_eager_max", "5", "--ref",
                "--seeds", str(k), "--seed0", str(s0)], "gpu"))
    M = ph["main"]
    M.append(("r10c", 900, ["r10_exact_large.py", "--part", "check", "--seeds", str(S(10))], "gpu"))
    for s0, k in chunks(S(10), C(5)):
        M.append((f"r10L128_s{s0:03d}", 400 * k, ["r10_exact_large.py", "--part", "large", "--sizes", "128x128",
                                                  "--seeds", str(k), "--seed0", str(s0)], "gpu"))
    for s0, k in chunks(S(5), C(1)):
        M.append((f"r10L256_s{s0:03d}", 2400 * k, ["r10_exact_large.py", "--part", "large", "--sizes", "256x256",
                                                   "--seeds", str(k), "--seed0", str(s0)], "gpu"))
    for part in ("array", "ris"):
        for s0, k in chunks(S(20), C(5)):
            M.append((f"r11{part[0]}_s{s0:03d}", 200 * k, ["r11_refstab.py", "--part", part, "--seeds", str(k),
                                                         "--seed0", str(s0)], "gpu"))
    for name, script, cost in (("r13", "r13_warmstart.py", 150), ("r14", "r14_coupling.py", 120),
                               ("r15", "r15_codebook_error.py", 200)):
        for s0, k in chunks(S(10), C(5)):
            M.append((f"{name}_s{s0:03d}", cost * k, [script, "--seeds", str(k), "--seed0", str(s0)], "gpu"))


def build_pu3(ph, S, C):
    """second revision round on PU3 (2 x GH200, Grace CPU)."""
    ph["timing"] += [("r9s_gh", 1500, ["r9_impl.py", "--part", "scaling"], "gpu"),
                     ("r12_grace", 2400, ["r12_cpu_threads.py", "--seeds", str(S(3))], "cpu")]
    for s0, k in chunks(S(10), C(5)):
        ph["excl"].append((f"r9a_gh_s{s0:03d}", 90 * k, ["r9_impl.py", "--part", "anytime", "--K", "3",
                           "--scenarios", "array,ris_practical", "--seeds", str(k), "--seed0", str(s0)], "gpu"))
    M = ph["main"]
    for part, cost in (("array", 900), ("ris", 1800)):
        for s0, k in chunks(S(50), C(10)):
            M.append((f"r5x{part[0]}_s{s0:03d}", cost, ["r5_exhaustive.py", "--part", part, "--only_extended",
                                                     "--seeds", str(k), "--seed0", str(s0)], "gpu"))
    for s0, k in chunks(S(5), C(1)):
        M.append((f"r10L512_s{s0:03d}", 1200 * k, ["r10_exact_large.py", "--part", "large", "--sizes", "512x512",
                                                   "--methods", "CQ,MPR,SR[fused],MPR+SR[fused]",
                                                   "--seeds", str(k), "--seed0", str(s0)], "gpu"))


def build_pu1b(ph, S, C):
    """fused MPR on PU1: same instances and settings as the r9 jobs of build_pu1, only
    the MPR [fused] curves (the other curves are in the r9 results already)."""
    A = ["r9_impl.py", "--part", "anytime", "--only_fused_mpr"]
    ph["timing"] += [("r9s2_pu1", 900, ["r9_impl.py", "--part", "scaling"], "gpu")]
    for s0, k in chunks(S(20), C(10)):
        ph["timing"].append((f"r9f_K3_s{s0:03d}", 20 * k, A + ["--K", "3", "--scenarios",
                             "array,ris_practical,ris_lut", "--seeds", str(k), "--seed0", str(s0)], "gpu"))
    for K in (1, 2, 4, 5):
        for s0, k in chunks(S(20), C(10)):
            ph["excl"].append((f"r9fk{K}_s{s0:03d}", 15 * k, A + ["--K", str(K), "--scenarios", "array,ris_practical",
                               "--seeds", str(k), "--seed0", str(s0)], "gpu"))
    for Nx, per, cost in ((64, 5, 20), (128, 5, 40), (256, 2, 120)):
        for s0, k in chunks(S(10), C(per)):
            ph["excl"].append((f"r9fL{Nx}_s{s0:03d}", cost * k, A + [
                "--Nx", str(Nx), "--K", "3", "--scenarios", "ris_practical,ris_lut",
                "--T_ladder", "25,50,100,200,300,600", "--mprsr_fused_max", "20",
                "--seeds", str(k), "--seed0", str(s0)], "gpu"))


def build_pu3b(ph, S, C):
    """fused MPR on PU3 (GH200)."""
    ph["timing"] += [("r9s2_gh", 900, ["r9_impl.py", "--part", "scaling"], "gpu")]
    ph["timing"].append(("r9f_gh_s000", 200, ["r9_impl.py", "--part", "anytime", "--only_fused_mpr", "--K", "3",
                                              "--scenarios", "array,ris_practical", "--seeds", str(S(10)),
                                              "--seed0", "0"], "gpu"))


def build_r2(ph, S, C):
    """first revision round (r1-r8)."""
    ph["tune"].append(("r2_tune", 600, ["r2_softmax.py", "--part", "tune", "--seeds", str(S(5)),
                                        "--seed0", "1000"], "gpu"))
    # ---- exclusive timing jobs
    ph["timing"] += [
        ("r1_gpu", 1800, ["r1_grad_bench.py"], "gpu"),
        ("r8_gpu", 2400, ["r8_timing.py", "--seeds", str(S(10)), "--Ks", "3"], "gpu"),
        ("r1_cpu8", 1800, ["r1_grad_bench.py", "--threads", "8"], "cpu"),
        ("r8_cpu8", 3600, ["r8_timing.py", "--threads", "8", "--seeds", str(S(3)),
                           "--methods", "MPR,SMR,SR,MPR+SR"], "cpu"),
    ]
    M = ph["main"]
    # ---- R2 softmax relaxation: same 100 instances as the paper's Tables 2/3
    for s0, k in chunks(S(100), C(4)):
        M.append((f"r2a_s{s0:03d}", 130 * k, ["r2_softmax.py", "--part", "array", "--seeds", str(k),
                                               "--seed0", str(s0)], "gpu"))
        M.append((f"r2r_s{s0:03d}", 260 * k, ["r2_softmax.py", "--part", "ris", "--seeds", str(k),
                                               "--seed0", str(s0)], "gpu"))
    for s0, k in chunks(S(20), C(5)):
        M.append((f"r2m_s{s0:03d}", 80 * k, ["r2_softmax.py", "--part", "measured", "--seeds", str(k),
                                              "--seed0", str(s0)], "gpu"))
    for size, per, cost in (("45x45", 4, 120), ("32x32", 10, 55), ("16x16", 25, 15)):
        for s0, k in chunks(S(100), C(per)):
            M.append((f"r2o_{size}_s{s0:03d}", cost * k, ["r2_softmax.py", "--part", "optimal", "--sizes", size,
                                                          "--seeds", str(k), "--seed0", str(s0)], "gpu"))
    # ---- R3 dual band soft-min (e6 seeds 0..19)
    for s0, k in chunks(S(20), C(5)):
        M.append((f"r3_s{s0:03d}", 90 * k, ["r3_dualband_softmin.py", "--seeds", str(k), "--seed0", str(s0)], "gpu"))
    # ---- R4 GA with equal time (seeds 0..19)
    for part, cost in (("array", 160), ("ris", 320)):
        for s0, k in chunks(S(20), C(4)):
            M.append((f"r4{part[0]}_s{s0:03d}", cost * k, ["r4_ga_budget.py", "--part", part, "--seeds", str(k),
                                                         "--seed0", str(s0)], "gpu"))
    # ---- R5 exact optimum by enumeration (50 instances per case)
    for part, cost in (("array", 120), ("ris", 240)):
        for s0, k in chunks(S(50), C(10)):
            M.append((f"r5{part[0]}_s{s0:03d}", cost * k, ["r5_exhaustive.py", "--part", part, "--seeds", str(k),
                                                         "--seed0", str(s0)], "gpu"))
    # ---- R6 anytime with gain / PSL (e5 seeds 0..19)
    for s0, k in chunks(S(20), C(4)):
        M.append((f"r6_s{s0:03d}", 220 * k, ["r6_anytime_metrics.py", "--seeds", str(k), "--seed0", str(s0)], "gpu"))
    # ---- R7 ideal-design baselines (e6 seeds 0..19)
    for s0, k in chunks(S(20), C(5)):
        M.append((f"r7_s{s0:03d}", 100 * k, ["r7_ideal_baseline.py", "--seeds", str(k), "--seed0", str(s0)], "gpu"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpus", default=None, help="comma list; default: all GPUs from nvidia-smi")
    ap.add_argument("--P", type=int, default=64)
    ap.add_argument("--only", default=None, help="comma list of job-name prefixes")
    ap.add_argument("--skip_timing", action="store_true")
    ap.add_argument("--quick", action="store_true", help="CPU smoke test (tiny sizes)")
    ap.add_argument("--set", default=None, choices=["r2", "pu1", "pu3", "pu1b", "pu3b", "all"],
                    help="job set (default: r2; all with --quick)")
    a = ap.parse_args()
    jobset = a.set or ("all" if a.quick else "r2")

    res = os.path.abspath(os.environ.get("MPR_RESULTS") or os.path.join(HERE, "results"))
    os.environ["MPR_RESULTS"] = res
    logs, done_dir = os.path.join(res, "logs"), os.path.join(res, "_done")
    os.makedirs(logs, exist_ok=True)
    os.makedirs(done_dir, exist_ok=True)

    if a.quick:
        gpus = ["cpu0", "cpu1"]
    elif a.gpus:
        gpus = a.gpus.split(",")
    else:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
                             capture_output=True, text=True).stdout
        gpus = [g.strip() for g in out.split() if g.strip()]
    if not gpus:
        sys.exit("no GPUs found (use --gpus)")

    phases = build(a.quick, jobset)
    if a.skip_timing:
        phases["timing"] = []
    if a.only:
        pre = tuple(a.only.split(","))
        phases = {k: [j for j in v if j[0].startswith(pre)] for k, v in phases.items()}
    alljobs = [j for v in phases.values() for j in v]
    total = sum(j[1] for j in alljobs) or 1
    is_done = lambda n: os.path.exists(os.path.join(done_dir, n))     # noqa: E731
    done_cost = [sum(j[1] for j in alljobs if is_done(j[0]))]
    start_cost = done_cost[0]
    tsv = os.path.join(res, "jobs.tsv")
    if not os.path.exists(tsv):
        open(tsv, "w").write("job\tworker\tstart\tseconds\treturncode\n")
    status = os.path.join(res, "status.txt")
    lock = threading.Lock()
    running, failed = {}, []
    t0 = time.time()
    print(f"results: {res}\njob set: {jobset}\nworkers: {gpus}\njobs: {len(alljobs)} "
          f"({sum(1 for j in alljobs if not is_done(j[0]))} to run, about "
          f"{(total - done_cost[0]) / max(len(gpus), 1) / 3600:.1f} h)", flush=True)

    def report(phase):
        el = time.time() - t0
        ran = done_cost[0] - start_cost
        eta = el * (total - done_cost[0]) / ran if ran > 0 else float("nan")
        line = (f"{time.strftime('%H:%M:%S')}  phase {phase}  done "
                f"{sum(1 for j in alljobs if is_done(j[0]))}/{len(alljobs)} "
                f"({100 * done_cost[0] / total:.0f}% of work)  running {len(running)}  failed {len(failed)}  "
                f"elapsed {el / 3600:.2f} h  ETA {eta / 3600:.2f} h")
        print(line, flush=True)
        with open(status, "w") as f:
            f.write(line + "\nrunning: " + ", ".join(f"{g}:{n}" for g, n in sorted(running.items())) + "\n")
            if failed:
                f.write("failed: " + ", ".join(failed) + "\n")

    def run_job(worker, job, phase):
        name, cost, argv, kind = job
        env = dict(os.environ)
        if a.quick or kind == "cpu":
            env["CUDA_VISIBLE_DEVICES"] = ""
            dev = "cpu"
        else:
            env["CUDA_VISIBLE_DEVICES"] = worker
            dev = "cuda"
        cmd = [sys.executable, "-u"] + argv + ["--device", dev, "--P", str(a.P), "--tag", name]
        if a.quick:
            cmd.append("--quick")
        with lock:
            running[worker] = name
        ts = time.time()
        with open(os.path.join(logs, name + ".log"), "w") as lf:
            lf.write("# " + " ".join(cmd) + "\n")
            lf.flush()
            rc = subprocess.call(cmd, cwd=HERE, env=env, stdout=lf, stderr=subprocess.STDOUT)
        dt = time.time() - ts
        with lock:
            running.pop(worker, None)
            with open(tsv, "a") as f:
                f.write(f"{name}\t{worker}\t{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(ts))}"
                        f"\t{dt:.0f}\t{rc}\n")
            if rc == 0:
                open(os.path.join(done_dir, name), "w").close()
                done_cost[0] += cost
            else:
                failed.append(name)
            report(phase)
        return rc

    for phase in ("tune", "timing", "excl", "main"):
        queue = [j for j in phases[phase] if not is_done(j[0])]
        if not queue:
            continue
        workers = gpus[:1] if phase in ("tune", "timing") else gpus     # tune is one job; timing is exclusive
        print(f"--- phase {phase}: {len(queue)} jobs on {workers}", flush=True)

        def worker_loop(w):
            while True:
                with lock:
                    if not queue:
                        return
                    job = queue.pop(0)
                run_job(w, job, phase)

        threads = [threading.Thread(target=worker_loop, args=(w,), daemon=True) for w in workers]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        if phase == "tune" and any(n.startswith("r2_tune") for n in failed):
            sys.exit("SMR tuning failed (see logs/r2_tune.log); fix it before the main phase")
    report("end")
    if failed:
        print("FAILED jobs (see logs/):", " ".join(failed), flush=True)
    print("finished; results in", res, flush=True)


if __name__ == "__main__":
    main()
