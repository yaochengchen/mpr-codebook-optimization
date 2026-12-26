# Revision experiments

All new code is in this folder. `mpr/` and `experiments/` are not modified, so the
archived results stay reproducible. Instances use the same generators and seeds as
the paper scripts (e2, e3, e5, e6, e11), so new results can be merged with the
archived ones instance by instance.

| script | reviewer point | what it measures |
|---|---|---|
| `r1_grad_bench.py` | R2-M1, R2-M9 | closed-form gradient vs AD through the **same factorized** forward pass vs the term-wise AD of the paper: time, peak memory, full-relaxation time and memory, N up to 131072; also on 8 CPU threads |
| `r2_softmax.py` | R2-M10 | softmax (categorical) relaxation SMR vs MPR, same budget, tuned on separate seeds; array, RIS, measured tables, single-receiver exact optimum |
| `r3_dualband_softmin.py` | R2-M8 | dual-band joint design with a soft-min across bands (eq. (3)) vs joint sum vs single-band designs |
| `r4_ga_budget.py` | R2-M12 | GA with the same wall-clock time as MPR+SR, and memetic GA (+SR) |
| `r5_exhaustive.py` | R1 (absolute reference) | exact optimum of the multi-point problems by enumeration (24-25 bits; 27-28 with `--extended`) |
| `r6_anytime_metrics.py` | R2-M6 | Fig. 3 (quality vs time) with gain / PSL and user power / leakage |
| `r7_ideal_baseline.py` | R2-M7 | ideal-design baseline with a rotated grid and/or without the resonance state; CQ likewise |
| `r8_timing.py` | R1 (SR code path), R2-M9 | solver times on an idle GPU, same code path / dtype / P for all methods; CPU timing |

Second round (set `pu1` / `pu3`); shared code in `rev_fast.py`:

| script | point | what it measures |
|---|---|---|
| `r9_impl.py --part scaling` | R1 (SR implementation), R2-M9 | T=300 relaxation and one SR sweep for N = 32^2 ... 256^2 with eager (paper), CUDA-graph and fused-Triton (SR) implementations; GPU operations per MPR iteration and per SR element update |
| `r9_impl.py --part anytime` | R1, R2-M6, R2-M9, R2-m7, title | Fig. 3 for every implementation, with gain/PSL or user power/leakage; `--K` (K sweep at 45x45), `--Nx 64/128/256` (large N, RIS practical and measured LUT) |
| `r10_exact_large.py` | R2-M11, R1, title | exact single-receiver optimum by one sorted angle sweep (checked against the paper's sweep), losses of all methods at 128^2, 256^2, 512^2 |
| `r11_refstab.py` | R1 (gap reference) | paper runs vs SR and MPR+SR with P=1024 and 30 sweeps at 45x45, K=2..5 |
| `r12_cpu_threads.py` | R2-M9 (controller hardware) | MPR and SR on 1/2/4/8 CPU threads, x86 and Grace |
| `r13_warmstart.py` | R2-M9 (mobility) | time-varying RIS channel; cold vs warm-started relaxation, one SR sweep, oracle |
| `r14_coupling.py` | R1 (coupling) | neighbour-dependent responses: nominal design vs coupled relaxation and coupled exact SR |
| `r15_codebook_error.py` | robustness | designs on the measured table deployed on perturbed tables (shared / per-element errors) vs oracle |
| `r5_exhaustive.py --only_extended` | R1 | 27-28-bit enumeration (GH200, FP64) |

Fused MPR (sets `pu1b` / `pu3b`): `rev_fast.mpr_relax(impl="fused")` runs one MPR
iteration as two Triton kernels (X from x; dX/dx + penalty + Adam) and two cuBLAS
products, captured in CUDA graphs, so that MPR and SR are compared at the same level
of optimisation.  `r9_impl.py --part scaling` now includes it; `--part anytime
--only_fused_mpr` adds MPR [fused] and MPR+SR [fused] to the earlier r9 runs.

## Reproduce the analysis from archived data

Install the dependencies in the root requirements.txt. Run these commands from the repository root.
The first round also reads the original results in the top-level results/ directory.

```bash
python revision/analysis/analyze_revision.py
python revision/analysis/analyze_round2.py
python revision/analysis/make_figures_revision.py
python revision/analysis/make_figures_round2.py
```

Reports are written to revision/analysis/ and plots, tables and LaTeX macros to revision/figures/.
The archives in results/ and results_pu3/ correspond to RTX PRO 6000 and GH200 runs respectively.

## Run new experiments

CUDA graph and fused runs require a CUDA-enabled PyTorch installation and Triton on Linux.
Use a separate output directory for new runs to keep the archived CSV files intact.
Run each campaign to completion before starting the next.

Run from the project root (the folder that contains `mpr/`, `experiments/`, `data/`):

```bash
bash revision/run_revision.sh quick --set all                  # tests + CPU smoke test of every script
bash revision/run_revision.sh gputest                # GPU checks of the CUDA-graph / Triton code
export MPR_RESULTS="$PWD/revision/runs/pu1"
bash revision/run_revision.sh start --set r2 --gpus 0,1,2,3
bash revision/run_revision.sh status
bash revision/run_revision.sh start --set pu1 --gpus 0,1,2,3
bash revision/run_revision.sh start --set pu1b --gpus 0,1,2,3

# On the GH200 machine
export MPR_RESULTS="$PWD/revision/runs/pu3"
bash revision/run_revision.sh start --set pu3 --gpus 0,1
bash revision/run_revision.sh start --set pu3b --gpus 0,1
```

Phases: `tune` (SMR hyper-parameters, `results/r2_tune_best.json`) -> `timing`
(exclusive: nothing else may run on the machine) -> `excl` (timing-sensitive
jobs, one per GPU) -> `main` (shared GPU queue).
New results and logs are written under `$MPR_RESULTS`.
