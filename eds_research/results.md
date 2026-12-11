# R3: EDS-BGS stage 2 for ECM on the CPU — implementation and benchmark

(Working log, written in gpu_dev/research/r3_eds_cpu/ of the development
branch; relative paths below are relative to that directory, which is
eds_research/ here, so `../../../ecm` is `../ecm`.  References to
`../r2_*` and `../r3_eds_cpu_review/` point to research material that is
not part of this branch.  README.research at the top level is the
self-contained account.)

Implementation of the stage 2 found in round 2 (`../r2_elliptic_chirp/`,
reviewed in `../r2_elliptic_chirp_review/`, reference `edsr.py`) inside
GMP-ECM 7.0.6, selected by `ecm -eds` (or `-edsD d`).  Without the option
GMP-ECM behaves as before (`make check` passes, the default stage-2 code path
is untouched).

Machine: Intel Core i5-12600KF (6 P-cores + 4 E-cores, 16 threads), 62 GB,
Ubuntu 24.04, gcc 13.3.0, GMP 6.3.0, `./configure --with-gmp=/usr/local`
(CFLAGS `-W -Wall -Wundef -O2 -pedantic -fomit-frame-pointer -m64
-mtune=alderlake -march=alderlake`, asm redc), multi-thread numbers from a
second build with `--enable-openmp` (same sources).  The machine is shared
with other agents; the timings below were taken while at most one or two
other single-thread jobs ran (stated where relevant).  Code: commit given in
the final section.

MEASURED = run on this machine; ESTIMATED = derived (stated how).

## 0. Revision after the independent review (read this first)

(Sections 0.1-0.5: first round of review fixes; 0.6-0.10: follow-up items
A-E -- tuned baseline, the 0.945/0.967 discrepancy, torsion and Hessian
curves, Prime95/mprime, optimal-parameter table.)

The review (`../r3_eds_cpu_review/`, merged) found one correctness bug and
several reporting errors.  All are fixed or corrected below; sections 1-9
are the original report with the wrong statements struck and pointed here.

### 0.1 Fixes in the code

1. **Lost second factor (BUG).**  When an inversion failed (e.g. psi at a
   multiple of D for a prime whose order divides it), stage 2 reported that
   gcd and stopped, so a second prime with its order in range was never
   found (`-power 1` reports the product).  Now (`inv_robust` in `eds2.c`):
   the gcd g is recorded, the live modulus becomes R = N / found, every
   later inversion inverts x e + (1 - e) with e = 1 mod R, 0 mod found
   (CRT), and stage 2 continues; the reported factor is
   found * gcd(product, R).  The code comment states the invariant: every
   residue is correct modulo R (ring operations commute with Z/N -> Z/R,
   inverses are correct modulo R by construction, and a non-invertible
   adjusted product always yields a new prime of R, so the retry loop
   terminates).  Hence at the end the product equals, modulo R, what a stage
   2 run modulo R would compute, and every prime of R whose order divides a
   covered unit divides gcd(product, R): it cannot be missed.  If R becomes
   1, N is reported (as GMP-ECM does for gcd = N).  The shared state is
   updated under an OpenMP critical section; the fast path never reads it.
2. **Leak:** `H->T` is freed when `build_home` fails.
3. **Validation before stage 1:** `ecm()` calls `eds_check_params` right
   after the stage-2 parameters are set (bad `-edsD`, B2 >= 2^61 are refused
   before any stage-1 work).  The giant-step range m0, m1 is computed in mpz
   (exact floor/ceil), no doubles.
4. **Determinism:** the mulmod time used by the cost model is now a fixed
   function of the limb count (85 ns at 11 limbs, ~limbs^1.78, fitted to the
   earlier measurements), not a run-time measurement; and among plans (D,
   and the final NTT length) within 3% of the cheapest modelled time the one
   with the least modelled memory is taken.  c300 at 1e13 now always picks
   D = 3079230 (2.8 GB); c200 at 1.27e13 picks D = 2574390 (2.1 GB, was
   3.9 GB in the review's run).  `ECM_EDS_PLAN=1` prints the plan.

### 0.2 Tests after the fix (all MEASURED)

* `test_eds`: 130 checks, 0 failures (new: a progression meeting multiples
  of the orders of two small primes records both and stays correct modulo
  the large cofactor; "factor revealed" cases now check that values and
  inverses remain correct modulo the cofactor).
* `test.eds`: new two-factor case (the review's case 138, Weierstrass point
  given with `-param 5`): exit code 10, factor = p20 * p22, as `-power 1`.
* Replay of the review's own runs with the fixed binary, from exactly the
  Weierstrass points they recorded (`replay_review.py`, analysis by the
  review's `analyse_e2e.py`): e2e_23 (142 cases, 2698 runs, incl. the 24
  two-factor cases): **0 MISS** (was 50), 0 BAD; e2e_pos20 (1140 runs): 0;
  e2e_omp with 4 OpenMP threads (1178 runs): 0.  `review_fix/replay_*`.
* 218 new two-factor curves (`gen_two.gp`: two primes of 16-22 digits,
  each with its stage-1 order a prime <= 5e6 / 1e8 / 1e9, combined by CRT,
  with and without a 40-digit cofactor), run with the review's harness
  (19 stage-2 variants each, 4142 runs): **0 MISS, 0 BAD**; EDS found both
  primes in every run where both orders were covered.  For comparison,
  `-power 1` left 16 of its 872 prime-runs with the order in [B2min, B2]
  unfound; on the common range EDS found 6 primes that `-power 1` did not,
  never the reverse.  `review_fix/two_e2e.*`.
* The author's whole e2e set (section 2b) re-run with the fixed binary
  (OpenMP case now 2 threads): 1736 curves, 0 violations, same counts.
* `make check`: 5/5 pass.

### 0.3 Corrected comparison: equal effective coverage

GMP-ECM rounds B2 up to an effective B2' (1.44x at 1e11, 1.16x at 1e12,
1.27x at 1e13, from bestd.c's formula on its dF/k/d/d2/i0 line); EDS covers
the nominal B2 (+ a few D).  The ratios in section 3 compared unequal work
and are replaced by these (single thread, stage 2 alone, EDS run at B2' or
log-log interpolated between EDS runs at most 3x apart; GMP-ECM c200 runs
from the review, c300 and all EDS runs re-measured with the fixed binary;
full table `review_fix/equal_coverage.md`):

| N | B2' | GMP-ECM default (S=12/30) | GMP-ECM -power 1 | strongest GMP-ECM config near this B2' | EDS | EDS vs default | EDS vs -power 1 | EDS vs strongest |
|---|---|---|---|---|---|---|---|---|
| c200 | 1.44e11 | 8.97 s | 6.47 s | -power 1 | 2.19 s | 4.1x | 3.0x | 3.0x |
| c200 | 3.88e11 | 21.4 s | 11.7 s | -power 1 (-k 2 same) | 3.55 s (interp) | 6.0x | 3.3x | 3.3x |
| c200 | 1.16e12 | 44.2 s | 22.8 s | -power 1 | 6.16 s | 7.2x | 3.7x | 3.7x |
| c200 | 1.59e12 | 45.3 s (-k 2) | 25.5 s (-k 2) | -power 1 -k 2 | 7.21 s (interp) | 6.3x | 3.5x | 3.5x |
| c200 | 3.18e12 | 70.2 s | 38.0 s | -power 1 (-k 1: 41.4 s) | 10.2 s (interp) | 6.9x | 3.7x | 3.7x |
| c200 | 1.27e13 | 146.4 s | 81.0 s | -power 1 | 21.0 s | 7.0x | 3.9x | 3.9x |
| c200 | 3.90e13 | 253.5 s | 146.9 s | -power 1 | 37.4 s (interp) | 6.8x | 3.9x | 3.9x |
| c200 | 1.05e14 | 417.5 s | 251.5 s | -power 1 | 60.3 s (interp) | 6.9x | 4.2x | 4.2x |
| c300 | 1.44e11 | 15.3 s | 11.0 s | -power 1 | 3.80 s | 4.0x | 2.9x | 2.9x |
| c300 | 1.16e12 | 74.4 s | 38.6 s | -power 1 | 10.9 s | 6.8x | 3.5x | 3.5x |
| c300 | 1.59e12 | – | 42.0 s (-k 2) | -power 1 -k 2 | 12.8 s (interp) | – | 3.3x | 3.3x |
| c300 | 3.18e12 | 116.9 s | 63.6 s | -power 1 (-k 1: 69.6 s) | 18.0 s (interp) | 6.5x | 3.5x | 3.5x |
| c300 | 1.27e13 | 242.5 s | 136.6 s | -power 1 | 36.5 s | 6.6x | 3.7x | 3.7x |
| c300 | 3.90e13 | 422.6 s | 247.2 s | -power 1 | 64.1 s (interp) | 6.6x | 3.9x | 3.9x |
| c300 | 1.04e14 | 863.7 s (-maxmem 12000) | 480.7 s (-maxmem 12000) | -power 1 | 101 s (interp) | 8.5x | 4.8x | 4.8x |

So from B2' ~ 1e12: **3.3-4.2x over GMP-ECM's strongest configuration**
(always `-power 1`, with its default k or k = 1-3) and **6.3-7.2x over the
default** (Brent-Suyama degree 30), up to 4.8x / 8.5x at 1e14 where
GMP-ECM has to run memory-limited.  Below 1e12: 2.9-3.3x over -power 1.
(The statement in section 3 that "-k 1..6 never beat the default k" was
true only per run at fixed nominal B2; per unit of coverage `-power 1 -k 1/2`
is among GMP-ECM's best and is included as a candidate everywhere below.)

Memory at equal coverage (MEASURED RSS): EDS is usually below GMP-ECM
(c200 1.27e13: 2090 vs 2819 MB; c300 3.9e13: 5398 vs 7674 MB), but not
always: GMP-ECM with many blocks (e.g. `-k 8`, 713 MB at 1.55e12 vs EDS
~1060 MB) and at small B2 (1e10: EDS 169 MB vs 92 MB) needs less; and before
the memory tie-break (review's run) EDS took 3917 MB at 1.27e13 against
GMP-ECM's 2819 MB.

### 0.4 Corrected expected time per factor (single thread)

GMP-ECM gets its real B2', its real Brent-Suyama degree and every measured
configuration (default, -power 1, -k 1..16, -power 1 -k 1..8, -maxmem) as
candidates; EDS its covered range, S = 1; probabilities from GMP-ECM's
ecmprob (-param 3); stage 1: c200 at 43e6 and 850e6 MEASURED by the review
(39.6 s, 783.7 s), otherwise ESTIMATED as B1 x measured rate.  The grid now
extends past both optima (GMP-ECM to B2' = 3.1e14 for both inputs, EDS to
3e15), so no row is limited by the grid edge.

| N | B1 | digits | best GMP-ECM: config, B2', t2, E[time] | best EDS: B2, t2, E[time] | EDS / GMP | EDS at GMP's best B2' / GMP |
|---|---|---|---|---|---|---|
| c200 | 43e6 | 50 | -power 1, 3.88e11, 11.7 s, 4.68e5 s | 1e13, 17.8 s, 3.13e5 s | **0.669** | 0.841 |
| c200 | 110e6 | 55 | -power 1 -k 3, 2.38e12, 31.1 s, 2.71e6 s | 1e14, 58.8 s, 1.86e6 s | **0.685** | 0.836 |
| c200 | 850e6 | 65 | -power 1, 1.05e14, 251.5 s, 7.12e7 s | 1e15, 218.6 s, 5.02e7 s | **0.705** | 0.815 |
| c300 | 43e6 | 50 | -power 1 -k 2, 1.59e12, 42.0 s, 8.75e5 s | 1e13, 31.2 s, 6.00e5 s | **0.686** | 0.758 |
| c300 | 110e6 | 55 | -power 1, 3.18e12, 63.5 s, 5.06e6 s | 1e14, 99.0 s, 3.42e6 s | **0.676** | 0.829 |
| c300 | 850e6 | 65 | -power 1 -maxmem 12000, 1.04e14, 480.7 s, 1.41e8 s | 1e15, 393.6 s, 9.78e7 s | **0.696** | 0.814 |

(The review reported 0.66 and 0.675 for c200 at 50/65 digits; the
difference at 65 digits is the added GMP-ECM `-power 1` run at 1.05e14,
which is GMP-ECM's best there.  The review's "same coverage" figures
(0.945-0.967) pair the runs differently; here the last column runs EDS at
exactly the B2' of the best GMP-ECM configuration, which always has S = 1,
and gives 0.76-0.84.)  Section 4 below is superseded by this table: the
earlier "0.59-0.75" used nominal B2 and GMP-ECM's default only.

### 0.5 GPU stage 1 feeding CPU EDS stage 2

Question: with stage 1 on an RTX 3070 (-param 4, B1 = 850e6) and stage 2 by
EDS on the 6 P-cores (independent single-thread processes fed from save
files), how many curves/s can the CPUs absorb, and which B2 maximises
factors/hour?

Assumptions (stated, not measured here): the coordinator's measured GPU
per-curve times (stage 1 + GPU default stage 2): 3.55 s (c200), 7.93 s
(c300); stage 2 is 20-35% of that, so GPU stage 1 alone costs f x that,
f = 0.80 / 0.725 / 0.65; the GPU-only pipeline covers GMP-ECM's default B2
for 850e6 (1.589e13) with degree 1.  The GPU runs stage 1 of the next
batch while the CPUs run stage 2, so throughput = min(GPU stage-1 rate,
CPU stage-2 rate).  Probability: ecmprob with the -param 4 smoothness
factor 1.268 (the project's measurement), S = 1.

CPU throughput, 6 processes pinned one per P-core, 2 rounds each (MEASURED,
`throughput.py`, `review_fix/throughput6.jsonl`; per-process cap
6.6 GB, total <= 40 GB):

| N | B2 | per-process wall | single-process wall | slowdown | CPU curves/s | RSS/process |
|---|---|---|---|---|---|---|
| c200 | 1e12 | 5.81 s | 5.35 s | 1.09 | **1.02** | 578 MB |
| c200 | 1e13 | 19.8 s | 17.8 s | 1.11 | **0.301** | 2138 MB |
| c200 | 1e14 | 65.3 s | 58.8 s | 1.11 | **0.091** | 4445 MB |
| c300 | 1e12 | 10.06 s | 9.50 s | 1.06 | **0.594** | 772 MB |
| c300 | 1e13 | 33.4 s | 31.2 s | 1.07 | **0.179** | 2842 MB |
| c300 | 1e14 (-maxmem 5000) | 155.5 s | 99.1 s (no cap) | 1.57 | **0.038** | 3039 MB |

GPU stage-1 rates (ESTIMATED from the assumption): c200 0.35 / 0.39 /
0.43 curves/s, c300 0.16 / 0.17 / 0.19 curves/s for f = 0.80 / 0.725 /
0.65; GPU-only pipeline 0.282 (c200) and 0.126 (c300) curves/s.

Result (`gpu_pipeline.py`, `review_fix/gpu_pipeline.md`; CPU rates between
the measured B2 ESTIMATED from single-thread EDS times x the measured
slowdown):

| N | f | best B2 for the pipeline | curves/s | factors/h vs GPU-only (60/65/70 digits) |
|---|---|---|---|---|
| c200 | 0.80 | 6.3e12-7.9e12 | 0.34-0.35 | 1.08x / 1.08x / 1.07x |
| c200 | 0.725 | 6.3e12 | 0.38 | 1.17x / 1.16x / 1.16x |
| c200 | 0.65 | 5.0e12 | 0.43 | 1.26x / 1.26x / 1.25x |
| c300 | 0.80 | 1e13 | 0.158 | 1.16x / 1.16x / 1.16x |
| c300 | 0.725 | 1e13 | 0.174 | 1.28x / 1.28x / 1.28x |
| c300 | 0.65 | 7.9e12-1e13 | 0.19 | 1.38x / 1.38x / 1.37x |

Answer: the 6 P-cores absorb about 1.0 (c200) / 0.6 (c300) curves/s at
B2 = 1e12 and 0.30 / 0.18 curves/s at 1e13 (MEASURED).  The GPU makes
0.35-0.43 (c200) / 0.16-0.19 (c300) stage-1 residues per second, so the
best B2 is where the two rates meet: about 5e12-8e12 for c200 and 1e13
for c300, i.e. close to (c300) or a little below (c200) GPU-ECM's own
default B2 of 1.6e13.  The gain over letting the GPU do its own stage 2 is
the GPU time freed from stage 2, minus the small probability loss from the
lower B2: +7-26% factors/hour for c200 and +16-38% for c300 (ESTIMATED,
depending on the assumed stage-2 share f).  Larger B2 does not pay in
this configuration: past the balance point the CPUs, not the GPU, limit
the rate, and the rate falls faster than the probability rises.  More
CPU cores (the 4 E-cores, not measured; or a second machine) move the
balance point up and the gain with it.  Not done: a pipeline in which the
GPU keeps its own stage 2 and the CPU adds an EDS stage 2 above the GPU's
B2 (B2min = 1.6e13), and measured GPU timings (all GPU numbers are the
coordinator's).


## 0.6 Tuned GMP-ECM baseline (item A, MEASURED)

`make ecm-params; make` (INSTALL-ecm step 4) ran first time, on a quiet
machine, in 527 s (bench_mulredc + tune, default -max_log2_len 18, 250 MB),
and produced `tuned/ecm-params.h` (copied here; the tracked `ecm-params.h`
of the repository is left as it was, the tuned header is kept beside the
results).  The tuned binary no longer prints "Tuned for x86_64/params.h".
Main changes against x86_64/params.h: MPZMOD_THRESHOLD 54 -> 142,
MUL_NTT_THRESHOLD 16384 -> 512, POLYINVERT/POLYEVALT_NTT_THRESHOLD
512 -> 256, MPZSPV_NORMALISE_STRIDE 512 -> 32, mulredc/sqrredc tables.  Both
inputs stay in MODMULN; the mulmod time is unchanged (c200 79-82 ns, c300
160-164 ns in both builds), so EDS's arithmetic and its deterministic plan
(fixed mulmod model) are unchanged: identical plans in both builds at
1.16e12, 1.27e13 and 1e14 for both inputs (checked with ECM_EDS_PLAN=1).

Timings (`tuned_compare.py`, `tuned/compare.jsonl`, `tuned/tables.md`): per
input and level, GMP-ECM default (3 runs), EDS at its B2' (3 runs),
`-power 1` with default k, -k 1, -k 2 (one run each, each with an EDS run at
its own B2'), the one with the smallest t(GMP)/t(EDS at equal B2') being
"the strongest", repeated to 3 runs with its EDS partner.  Both builds
measured the same way, one process at a time; spreads < 1% except where
shown in tuned/tables.md.

| N | B2' | config | untuned t2 | tuned t2 | tuned/untuned |
|---|---|---|---|---|---|
| c200 | 1.44e11 | default | 8.98 s | 8.70 s | 0.969 |
| c200 | 1.44e11 | -power 1 (strongest) | 6.48 s | 6.22 s | 0.960 |
| c200 | 1.44e11 | EDS | 2.11 s | 2.11 s | 1.000 |
| c200 | 1.16e12 | default | 44.06 s | 43.20 s | 0.980 |
| c200 | 1.59e12 | -power 1 -k 2 (strongest) | 24.75 s | 23.65 s | 0.956 |
| c200 | 1.59e12 | EDS | 6.86 s | 6.86 s | 1.000 |
| c200 | 1.27e13 | default | 142.95 s | 139.49 s | 0.976 |
| c200 | 2.60e13 | -power 1 -k 2 (strongest) | 116.63 s | 111.81 s | 0.959 |
| c200 | 2.60e13 | EDS | 30.65 s | 30.60 s | 0.998 |
| c300 | 1.44e11 | default | 14.97 s | 14.46 s | 0.966 |
| c300 | 1.44e11 | -power 1 (strongest) | 10.83 s | 10.38 s | 0.958 |
| c300 | 1.44e11 | EDS | 3.80 s | 3.81 s | 1.003 |
| c300 | 1.16e12 | default | 73.69 s | 71.83 s | 0.975 |
| c300 | 1.59e12 | -power 1 -k 2 (strongest) | 42.40 s | 39.53 s | 0.932 |
| c300 | 1.59e12 | EDS | 12.63 s | 12.31 s | 0.975 |
| c300 | 1.27e13 | default | 239.83 s | 231.89 s | 0.967 |
| c300 | 2.60e13 | -power 1 -k 2 (strongest) | 202.16 s | 185.61 s | 0.918 |
| c300 | 2.60e13 | EDS | 55.40 s | 53.23 s | 0.961 |

Tuning makes GMP-ECM's stage 2 2-8% faster (most for -power 1 with -k 2 at
c300); EDS is unchanged within noise (the c300 2.6e13 EDS difference, 4%, is
run-to-run spread of the untuned runs, 54.2-55.5 s).

Corrected ratios with the tuned build (single thread, equal coverage):

| N | B2' | EDS vs tuned default | EDS vs tuned strongest | E[t]/factor EDS/default at same B2' | E[t] EDS/strongest at same B2' |
|---|---|---|---|---|---|
| c200 | 1.44e11 (50 digits) | 4.12x | 2.93x | 0.947 | 0.911 |
| c200 | 1.16e12 / 1.59e12 (55) | 7.28x | 3.45x | 0.847 | 0.869 |
| c200 | 1.27e13 / 2.60e13 (65) | 6.90x | 3.65x | 0.975 | 0.909 |
| c300 | 1.44e11 (50) | 3.82x | 2.72x | 0.971 | 0.926 |
| c300 | 1.16e12 / 1.59e12 (55) | 6.77x | 3.21x | 0.879 | 0.887 |
| c300 | 1.27e13 / 2.60e13 (65) | 6.48x | 3.49x | 0.997 | 0.924 |

(Stage 1 for the expected times: c200 39.6 / 783.7 s measured at 43e6 /
850e6, otherwise B1 x the measured rate.)  So against the tuned build: 2.7-
3.65x faster stage 2 than the strongest GMP-ECM configuration at equal
coverage (3.2-3.65x from 1.6e12), 3.8-7.3x than the default; at equal
coverage the expected time per factor gains only 3-15%, and with B1 and B2
optimised for each method (item E, section 0.10) 19-32% (EDS/GMP-ECM best
0.68-0.81).

Plan neighbours (tuned build, one run each, `tuned/neighbours.txt`):
c200 at B2' = 1.16e12: D = 570570 6.50 s, 690690 6.05 s, 746130 (chosen)
5.86 s, 870870 5.73 s; c300 at 1.27e13: D = 2309070 42.0 s, 2574390
(chosen) 35.8 s, 2649570 36.1 s, 3079230 35.5 s.  The chosen plan is within
2% of its fastest neighbour, by design (3% memory tie-break: the faster
neighbours use more memory), so no re-fit of the cost model was needed.

## 0.7 The two "same coverage" numbers (item B)

Reproduced exactly: `expt.py` with the review's inputs
(`../r3_eds_cpu_review/{t1.json,timing,grid,probe,cov}.jsonl`) gives the
same table as `expt_out.md` (diff empty; `review_fix/expt_repro.md`).  The
two numbers are row ratios of that table:

* 0.945 = 4.532e5 / 4.797e5 (c200, B1 = 43e6, 50 digits):
  - GMP-ECM side: configuration `def` (default stage 2, Dickson degree 12,
    dF = 65536, k = 3), nominal B2 = 1e11, effective B2' = 1.443e11, t2 =
    8.97 s (review's median), P = 1.013e-4 (ecmprob with S = -12), t1 =
    39.6 s (measured), E = (39.6 + 8.97) / 1.013e-4 = 4.797e5 s.
  - EDS side: `eds_eq`, covering exactly 1.443e11, t2 = 2.24 s, P = 9.242e-5
    (S = 1), E = (39.6 + 2.24) / 9.242e-5 = 4.532e5 s.
  - Time per curve 41.84 vs 48.57 s (0.861), probability 0.912: 0.945.
* 0.967 = 7.612e7 / 7.871e7 (c200, B1 = 850e6, 65 digits):
  - GMP-ECM: `def`, B2' = 1.271e13, Dickson 30, t2 = 146.38 s, P =
    1.182e-5, t1 = 783.7 s: E = 7.871e7 s.
  - EDS: `eds_eq` at 1.271e13, t2 = 19.96 s, P = 1.056e-5: E = 7.612e7 s.
  - Time per curve 803.7 vs 930.1 s (0.864), probability 0.893: 0.967.

My 0.76-0.84 (section 0.4, last column) answers a different question:
* GMP-ECM side: not the default but the configuration with the lowest
  expected time over the whole measured grid (always `-power 1`, S = 1, at
  a larger B2' -- e.g. c200 50 digits: `-power 1` at B2' = 3.88e11, t2 =
  11.7 s, P = 1.097e-4, E = 4.681e5 s; 65 digits: `-power 1` at 1.05e14,
  t2 = 251.5 s, E = 7.115e7 s).
* EDS side: EDS at that same B2' (interpolated between EDS runs), S = 1:
  E = 3.935e5 s (50 digits) and 5.801e7 s (65 digits).
* Same stage-1 times, same probability on both sides (both S = 1), so the
  ratio is just the ratio of curve times: (39.6 + 3.55)/(39.6 + 11.7) =
  0.841 and (783.7 + 60.3)/(783.7 + 251.5) = 0.815.

The difference is therefore (1) which GMP-ECM configuration is the
baseline (default with Dickson 12/30 vs GMP-ECM's best, -power 1) and (2) at
which coverage (default's B2' at the fixed grid point vs the B2' that is
optimal for GMP-ECM).  Against the default, EDS gives up the Brent-Suyama
probability (-9 to -11%) and wins only on curve time, so the ratio is close
to 1; against `-power 1`, both have S = 1 and the ratio is the time ratio.

Which to quote: neither alone answers "how much faster does ECM find
factors with EDS".  That number is the ratio of the two optima, each
method with its own best B1 and B2 (item E, 0.10: 0.68-0.81 at 200 and 300
digits, tuned build; 0.67-0.71 in 0.4 with B1 fixed).  For "same coverage" statements, the
review's 0.945/0.967 is the right figure for "replace GMP-ECM's DEFAULT
stage 2 by EDS without changing B1 or B2" (what a user of the defaults
would see), and 0.87-0.93 (tuned build, 0.6) or my 0.76-0.84 (best
configuration at its own optimal B2', untuned) for "replace GMP-ECM's
strongest stage 2 at the same coverage".  My earlier sentence "the
review's figures pair the runs differently" was not an explanation; the
above is.

## 0.8 Torsion and Hessian curves (item C, MEASURED)

**(1) What reaches eds_stage2** (code reading, ecm.c 2280-2440, addlaws.c,
torsions.c; HAVE_ADDLAWS and HAVE_TORSION are always defined in
ecm-impl.h, so no special build).  eds_stage2 gets (P.x, P.y, P.A) and
recomputes b from them, so the requirement is that (x, y) be an affine
point of the curve y^2 = x^3 + A x + b that is isomorphic to the stage-1
curve, with this A:
* Montgomery x-only stage 1 (-param 0, 1, 2, 3, 4 -- for -param 4 the
  Montgomery x of the Edwards point --, -A/-x0, -torsion Z2xZ8, Z4xZ4):
  x = X/Z (inversion; failure = factor in step 1), then
  montgomery_to_weierstrass with g = x^3 + A x^2 + x (the point (x, 1) of
  g Y^2 = x^3 + A x^2 + x, a twist with the same x-only arithmetic, hence the
  same order): ((3x+A)/(3g), 1/g) on Y^2 = X^3 + (3-A^2)/(3g^2) X + B.
* Weierstrass stage 1 (-param 5, -torsion Z5, Z7, Z9, Z10): affine law or
  homogeneous law with a final inversion of Z; A = user's A / torsion a4.
* Hessian (-param 6, -torsion Z3xZ3, Z3xZ6) and twisted Hessian (-param 7):
  hessian_to_weierstrass (inversion of D u + v + 1) to
  Y^2 = X^3 - 27 D (D^3+8) X + B, then mult_by_3.  If that multiplication
  fails, GMP-ECM keeps the point unchanged (still a point of the same curve).
* Nothing else reaches it (factor in stage 1 or in a conversion ends the
  curve; GPU stage 2 is separate).
**Two GMP-ECM bugs found and fixed** (commit 1d4e3b8): for the torsion
families Z3xZ3 and Z3xZ6 the Weierstrass conversion used D = 0 instead of
the curve's D (P.A was never set for Hessian torsion curves in ecm(), and
the Z3xZ3 builder never stored D), so stage 2 -- GMP-ECM's own and EDS --
ran on the wrong curve and could not find anything: in the first test run
both found 0 of 150 curves.  After the fix both work (below).  This changes
GMP-ECM's behaviour without -eds for these two families (a bug fix);
`make check` (which has Z3xZ3/Z3xZ6 cases) still passes.  -param 7 needs
-A c^3/d with the curve c^3 x^3 + y^3 + 1 = d x y (my first generator had
the wrong convention; GMP-ECM was right).

**(2) Small orders** (argument now in the header of eds2.c): psi_k(Q) = 0
mod p iff ord(Q mod p) | k; so a value or an inversion can vanish mod p only
when that order divides an index used, and then the gcd reveals p (o = 1
impossible for an affine point; o = 2: 2y = 0, revealed by the inverse of
psi_2; o | jD for some j, in particular o = 3, 4, 6: revealed by the psi_{jD}
inversions; any other o: a covered unit, final gcd).  Rational torsion only
makes the group order divisible by a small B1-smooth number that stage 1
removes.  Constructed test (`small_order.py`, `torsion/small_order.jsonl`):
Weierstrass points of exact order o = 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15,
30, 210, 2310, 4620 modulo a 15-digit prime p, with a 40-digit cofactor
and, in a second set, also a 15-digit prime p2 whose order is a prime in
[1e5, 1e6]; -eds (auto, D = 30, 2310, 510510) and -power 1, B2 ranges
1e3-1e6 and 1e5-3e7: **240 EDS runs, p found in 240, p2 found in all 120
runs where its order is in range, 0 errors, 0 wrong factors.**  (`-power 1`
also always reports p but in the two-prime runs it reports p alone: its
stage 2 stops at the first gcd.)

**(3) End to end per family** (`fam_e2e.py`, `torsion/*.summary`): N =
p1 p2 c (p1 ~ 1e10-1e11, p2 ~ 1e11-1e12, c 40 digits), 150 curves per
family, the same stage 1 (B1 = 1000) followed by -eds and by -power 1
(B2 = 5e6); truth = order, computed by PARI, of the exact Weierstrass point
ecm prints for each prime.  Counts: stage-2 runs / primes whose order
divides a covered unit / found by -eds / found by -power 1 / curves with
both primes in range / MISS / BAD:

| family | stage 2 | in range | -eds | -power 1 | both in range | MISS | BAD |
|---|---|---|---|---|---|---|---|
| -torsion Z5 | 144 | 90 | 90 | 89 | 13 | 0 | 0 |
| -torsion Z7 | 139 | 98 | 98 | 95 | 15 | 0 | 0 |
| -torsion Z9 | 142 | 101 | 101 | 100 | 16 | 0 | 0 |
| -torsion Z10 | 141 | 92 | 92 | 92 | 10 | 0 | 0 |
| -torsion Z2xZ8 | 144 | 109 | 109 | 108 | 23 | 0 | 0 |
| -torsion Z3xZ3 (after fix) | 144 | 89 | 89 | 86 | 14 | 0 | 0 |
| -torsion Z3xZ6 (after fix) | 145 | 108 | 108 | 106 | 17 | 0 | 0 |
| -torsion Z4xZ4 | 144 | 84 | 84 | 83 | 9 | 0 | 0 |
| -param 6 (Hessian) | 144 | 85 | 86 | 82 | 11 | 0 | 0 |
| -param 7 (twisted Hessian) | 147 | 102 | 102 | 97 | 17 | 0 | 0 |
| -param 0 | 142 | 108 | 108 | 106 | 23 | 0 | 0 |
| -param 1 | 145 | 85 | 85 | 84 | 11 | 0 | 0 |
| -param 2 | 143 | 88 | 89 | 85 | 12 | 0 | 0 |
| -param 3 | 145 | 92 | 92 | 91 | 10 | 0 | 0 |
| -param 4 | 144 | 124 | 124 | 123 | 24 | 0 | 0 |

(1,950 curves, 3,900 stage-2 runs; the remaining curves found a factor in
stage 1.  "-eds" > "in range" means a factor revealed by an inversion at an
index that is not a covered unit; "-power 1" < "-eds" is mostly the
two-prime case, where -power 1 reports one gcd.  CMP (found by -power 1 with
order <= B2 but not by -eds) = 0 everywhere.  No crash, no error, no factor
that does not divide N.)

## 0.9 Prime95 / mprime as a second baseline (item D, MEASURED)

Setup: mprime v30.19 build 20 (`mprime -v`), copied to
`r3_eds_cpu/mprime_run/` (binary not committed), run only from there with
`./mprime -d < /dev/null` under `ulimit -v 16000000; timeout 7200`.
prime.txt: `StressTester=0`, `UserID=ANONYMOUS`, `UsePrimenet=0`,
`ExitWhenOutOfWork=1`, `WorkerThreads/CoresPerTest/ThreadsPerTest=1`,
`Memory=12000` (MB) or `Memory=<EDS RSS at that B2>` (it merged our
local.txt into prime.txt itself).  Work lines (one curve each):
`ECM2=1,2,683,-1,1000000,B2,1,"1367"` and
`ECM2=1,2,1013,-1,1000000,B2,1,"6079"` with B2 = 1e11, 1e12, 1e13.
Numbers: N1 = (2^683-1)/1367 (203 digits), N2 = (2^1013-1)/6079 (302
digits), both composite, no other factor below 1e8 (`mprime_run/pick.gp`);
mprime computes modulo 2^n - 1 itself (FFT length 32-64 words); GMP-ECM and
EDS use the cofactor with GMP-ECM's base-2 reduction ("Using special
division for factor of 2^n-1"), -param 0 (batch -param 1/3 cannot use the
base-2 representation), stage 1 to B1 = 1e6 saved and resumed.

mprime's stage 2 (from its log): Edwards curves; "Actual B2 will be ..."
(1.034e11, 1.026e12, 1.006e13); polynomial (FFT/product-tree) stage 2:
"D: 450450, degree-43200 polynomials" at 1e11, "D: 930930, degree-86400" at
1e12, "D: 4594590, degree-414720" at 1e13 (degree = phi(D)/2: all units mod
D, x-coordinates, no prime pairing, no Brent-Suyama, i.e. degree 1 like
-power 1 and EDS); memory 453 / 952 / 5020 MB with Memory=12000.  Times:
stage 2 = "Stage 2 init" + "Stage 2 complete" lines (upper bound; the
second alone in brackets).

| N | B2 | mprime 12 GB | mprime at EDS's memory | EDS (same B2) | GMP-ECM -power 1 (B2') | EDS vs mprime | EDS vs GMP-ECM |
|---|---|---|---|---|---|---|---|
| N1 203d | 1.03e11 | 3.89 s [3.24], 502 MB | 4.37 s, 334 MB (Memory=305: D 330330) | 1.82 s, 306 MB | 6.67 s (1.44e11) | 2.1-2.4x | 3.3x |
| N1 | 1.03e12 | 18.06 s [16.61], 1001 MB | 18.20 s, 616 MB | 5.09 s, 591 MB | 23.33 s (1.16e12) | 3.5-3.6x | 4.0x |
| N1 | 1.01e13 | 50.62 s [42.56], 5218 MB | 53.94 s, 2215 MB | 16.76 s, 2172 MB | 81.49 s (1.27e13) | 3.0-3.2x | 4.2x |
| N2 302d | 1.03e11 | 3.85 s [3.18], 501 MB | 3.90 s, 429 MB | 2.83 s, 405 MB | 10.73 s (1.44e11) | 1.4x | 3.3x |
| N2 | 1.03e12 | 18.34 s [16.87], 1001 MB | 17.12 s, 808 MB | 8.17 s, 776 MB | 37.80 s (1.16e12) | 2.1-2.2x | 4.0x |
| N2 | 1.01e13 | 49.70 s [41.52], 5218 MB | 51.28 s, 2909 MB | 26.47 s, 2842 MB | 131.2 s (1.27e13) | 1.9x | 4.2x |

(GMP-ECM column: EDS at exactly GMP-ECM's B2'; full table with -k 1, -k 2
in `mprime_out/tables.md`.)  mprime's stage 2 barely depends on the size
of N here (its FFT is 32-64 words), EDS and GMP-ECM grow with the limb
count, so the EDS advantage shrinks from 2.1-3.6x at 203 digits to
1.4-2.2x at 302 digits; at EDS's memory mprime is 0-12% slower than with
12 GB.  Stage 1 (MEASURED, B1 = 1e6): mprime 1.41 / 1.57 us per unit of
B1, GMP-ECM -param 0 (base 2) 0.96 / 1.42 us.

Expected time per factor (stage 1 ESTIMATED as each program's rate x B1;
same probability model for all three: ecmprob with the -param 0
smoothness, S = 1 -- an assumption for mprime's Edwards curves, whose
torsion we did not check; each program's best measured run near the B2
level):

| N | B1 / digits | EDS / mprime | EDS / GMP-ECM strongest |
|---|---|---|---|
| N1 | 43e6 / 50 | 0.608 | 0.927 |
| N1 | 110e6 / 55 | 0.607 | 0.857 |
| N1 | 850e6 / 65 | 0.587 | 0.904 |
| N2 | 43e6 / 50 | 0.812 | 0.914 |
| N2 | 110e6 / 55 | 0.820 | 0.850 |
| N2 | 850e6 / 65 | 0.782 | 0.899 |

Imperfections: (1) mprime's stage 1 here is slower than GMP-ECM's (1.41 vs
0.96 us x B1 at 203 digits), which dominates its expected-time ratio; it
was measured only at B1 = 1e6 and may scale differently, and mprime is
normally run at much larger B1; (2) the probability model for mprime's
curves is GMP-ECM's for Suyama curves (unchecked); (3) mprime works modulo
2^n - 1 (the full number), the others modulo the cofactor with GMP-ECM's
base-2 reduction; (4) mprime chooses its own B2 (2-3% above the target),
EDS was run at exactly that B2; GMP-ECM's B2' is larger (compared with EDS
at its B2'); (5) only 3 B2 values and one curve each, single runs (no
repeats); (6) mprime was pinned by itself to one core ("Setting affinity to
run worker on CPU core #1"); other agents' GPU jobs were running on the
machine during these runs.

## 0.10 Optimal B1/B2 table (item E)

`eds_params_table.txt` (also copied to gpu_dev/research/eds_params_table.txt)
is reproduced in the final report.  Method: stage-1 rate MEASURED (tuned
build), stage-2 time MODELLED by log-log interpolation of MEASURED runs
(added runs at 1e7, 1e8, 1e9, 1e10, 1e14, 1e15, 1e16 and GMP-ECM -power 1 at
3e14, 1e15, `tuned/e_measure*.log`; leave-one-out error: EDS 3% mean /
13% max, GMP-ECM 7-9% mean / 12-17% max), no extrapolation (the search
stays in the measured range; no optimum lies within 5% of its end),
ecmprob probabilities, 2-D search over B1 and B2.  Result: with B1 and B2
optimised for each, EDS's expected time per factor is 0.68-0.81 of GMP-ECM's
strongest configuration and 0.61-0.71 of GMP-ECM's standard parameters, at
35-70 digits, for 200 and 300 digits; EDS's optimum uses a B1 between 0.5x
and 1.3x GMP-ECM's and a B2 7-30x larger, and is much flatter in B2 (a
factor 3-5 within 1% of the optimum, against a few per cent for GMP-ECM,
whose optimum sits on one of its discrete -k/-power configurations).

## 0.11 The 55-70 digit rows with a 36 GB budget (item F)

Runs under `ulimit -v 40000000`, one process at a time, tuned build,
`-maxmem 34000` (a margin below the 40 GB cap); data in
`tuned/f_measure.jsonl`, table `eds_params_table.txt` (rows 55-70 twice,
"12G" and "36G").  All stage-2 times MEASURED; E[t] MODELLED as in 0.10.

EDS stage 2, seconds (RSS GB), -maxmem 34000 / 12000:

| B2 | c200 34000 | c200 12000 | c300 34000 | c300 12000 |
|---|---|---|---|---|
| 2e14 | 84.2 (8.6) | 83.4 (8.0) | 140.2 (20.4) | 146.2 (10.7) |
| 5e14 | 132.3 (15.9) | 135.6 (8.8) | 228.5 (21.2) | 244.5 (11.2) |
| 1e15 | 181.8 (16.7) | 211 (9.0, item E) | 319.3 (22.2) | item E |
| 2e15 | 268.8 (31.8) | 367.9 (9.1) | 492.0 (23.5) | 747.6 (11.4) |
| 5e15 | 441.5 (33.1) | 837.9 (9.2) | 972.8 (23.5) | not run (model 1560 s) |
| 1e16 | 725.4 (33.4) | 1612 (9.3, item E) | 1687.8 (24.3) | 3266 (item E, > 40 min) |

GMP-ECM with -maxmem 34000: c200 -power 1 at 3e14 503 s (11.6 GB), at 1e15
933 s (23.7 GB), default at 3e14 846 s (11.6 GB); c300 default at its
default B2 for B1 = 2.9e9 673 s, -power 1 at 1e14 413 s and 3e14 816 s,
default at 3e14 1398 s (all 15.8 GB).  The c300 runs no longer need the
-maxmem 12000 ("mm") blocking of item E.

Gain in optimal E[t] from 12 GB to 36 GB (ratio E36/E12, MODELLED):

| dig | c200 GMP best | c200 EDS | c300 GMP best | c300 EDS | EDS/GMP 12G -> 36G |
|---|---|---|---|---|---|
| 55 | 1.000 | 1.000 | 1.000 | 0.985 | c200 0.682 -> 0.682, c300 0.696 -> 0.686 |
| 60 | 1.000 | 0.979 | 0.965 | 0.976 | 0.710 -> 0.695, 0.701 -> 0.709 |
| 65 | 1.000 | 0.948 | 0.969 | 0.952 | 0.737 -> 0.699, 0.731 -> 0.718 |
| 70 | 0.993 | 0.911 | 0.935 | 0.931 | 0.758 -> 0.695, 0.733 -> 0.730 |

Interior or limited:
* EDS, 12 GB: from 60 digits on every optimum uses 8.9-11.9 GB, i.e. it is
  set by -maxmem 12000 (the planner takes a smaller D and more blocks).
* EDS, 36 GB: c200 at 65 and 70 digits plans 33.2-33.6 GB, so it is still
  limited by the 34000 MB budget; B2 (3.6e15, 5e15) is interior in the
  measured range (to 1e16).  c200 55/60 and all c300 rows are interior:
  the c300 plans stop at 21-24 GB because a larger D does not pay at 16
  limbs.  The 36 GB budget helps EDS by up to 9% (c200, 70 digits).
* GMP-ECM: at 55-65 digits its optimum is the same configuration as before
  (c200) or the default stage 2 without blocking (c300, 3.1-3.5% better
  than "mm").  At 70 digits c200 moves to -power 1 at B2' = 1e15, the end
  of what was measured (marked *): it is limited by the 40-minute rule, the
  next point (about 3e15) would take longer.  c300 70 moves to default at
  2e14 (6.5% better).
* Net: the EDS/GMP ratio at 55-70 digits is 0.68-0.72 with 36 GB against
  0.68-0.76 with 12 GB.

## 1. What was built

* `eds2.c` (new, ~2000 lines incl. comments): the whole stage 2.
  * `psi_single`: psi_k(Q) by double-and-add on blocks of 8 consecutive terms
    (40 mulmods per bit), psi_2 = 2y normalisation as in the review.
  * `prog`: psi along an index progression e + jD by the recurrence (I2),
    either as C lock-step chains sharing one batched inversion per step
    (8 mulmods/term, the inverses 1/psi come for free and are reused by the
    shift's kernel) or projectively (15/term + inversion of the results).
    Chain starts come from 4 coarse progressions (recursively).
  * `shift`: the elliptic Lagrange shift (I3) as diagonal * Toeplitz *
    diagonal; one-sequence form when c = -nD (even n), two sequences
    otherwise; middle product by GMP-ECM's small-prime NTT (`mpzspv`,
    `spv_ntt_gfp_dif/dit`), using cyclic wrap-around at length >= n+M-1
    (not 2(n+M)), blocked so that several output blocks share the transform
    of the source vector when that is cheaper.
  * `build_home`: Montgomery-Kruppa sumset build of Theta_Z on the
    off-centre home window k in [-(n/2)+1, n/2] (the symmetric window would
    give c = 0), with Theta_S[-v] = (-1)^|S| Theta_S[v].
  * `final_shift`: one final shift of Theta_Z onto all giant steps, in blocks
    of one NTT length l (Mb = l - n + 1 giant steps per block): the source
    transform is computed once, the psi_{jD} sequence is generated once and
    slid from block to block, the per-target factors and constants (units mod
    p once their inverses exist) are dropped, outputs are multiplied, gcd.
  * Parameter choice: D over all 2 * (squarefree products of odd primes
    <= 47), and l, minimising a cost model fitted to the measurements (section
    6), under `-maxmem`; t_mul is measured at run time.
  * OpenMP: chains split in per-thread groups (one batched inversion per
    group and step), NTT parallel over the small primes, CRT conversions in
    chunks, all pointwise loops; per-thread modulus copies (`mpmod_init_set`).
  * Non-invertible elements: a proper gcd is reported as a step-2 factor;
    gcd = N is reported as N (as the existing stage 2 does).
* `ecm.c`, `main.c`, `factor.c`, `ecm.h.in`, `ecm-impl.h`: option `-eds`,
  `-edsD d` (field `eds` of `ecm_params`), call of `eds_stage2` on GMP-ECM's
  own Weierstrass point (after `montgomery_to_weierstrass`), Brent-Suyama
  degree reported as 1 for the -v probabilities.
* `test_eds.c` (unit tests) and `test.eds` (end-to-end), both in `make check`.
* `README` section 9b; header comment of `eds2.c` with the identities.
* Experiment knobs (environment): `ECM_EDS_MODE=proj`, `ECM_EDS_CHAIN=c`,
  `ECM_EDS_LOGL=e`, `ECM_EDS_THREADS=t`, `ECM_EDS_PLAN=1` (print plan only).

Run: `ecm -eds B1 B2 < input`, `ecm -v -eds -resume file B1 B2`
(-v prints D, phi(D), the giant-step range, the range of units covered,
the NTT length, the modelled time and memory, and the phase times).

## 2. Correctness

### 2a. Unit tests (`test_eds`, MEASURED, all pass; 126 checks in the full run, 123 quick)

Moduli: a 127-bit prime, 500- and 1000-bit composites, in the MPZ, MODMULN
and REDC representations, and N = (2^389+1)/3 in the base-2 representation.

* psi_k for |k| <= 300 against a textbook recursion in plain mpz arithmetic;
  psi_{k-1}, psi_k, psi_{k+1} for 20 large k (up to 2^40) against
  x(kQ) = x - psi_{k-1} psi_{k+1} / psi_k^2 with x(kQ) from affine scalar
  multiplication (independent code).
* 24 progressions per configuration (both modes, chain lengths 17 and auto,
  with and without inverses, random signs/steps/lengths up to 3050) against
  psi_single; inverses checked.
* 16 random shifts per configuration (random symmetric S with |S| = 2..41,
  odd and even, one- and two-sequence forms, random offsets, targets before
  and after the sources) against Theta_S computed directly.
* Build + final shift for D = 30, 210, 2310, 30030 (MPZ, MODMULN, REDC,
  base 2; chains and projective; 1 to 25 final blocks; m0 from 5 to 3000):
  the home window against direct products over Z (Z checked to be a set of
  representatives of the units); the product of the final outputs against
  prod_m Theta_Z[g_m] times the dropped units recomputed independently
  (full product with a step-1 psi table for D <= 2310, sampled per-step
  values for D = 30030).
* Failure modes, each with a test: c = 0 refused; a target on the source grid
  (psi_0 divisor) refused; a recurrence through index 0 refused (and one next
  to it accepted); a progression through a multiple of ord(Q mod p) reports p
  (chains and projective); a progression whose step is a multiple of ord
  (psi_step not invertible) reports p; psi = 0 modulo N itself reports N;
  coverage: for every candidate D and seven [B2min, B2] ranges (1e4..1e13) the
  giant-step range covers every unit of [B2min, B2] at both ragged ends
  (checked per residue class, without listing the integers).

### 2b. End to end against GMP-ECM (`e2e_eds.py`, MEASURED)

Same stage-1 residue (`-save`/`-resume`, -param 0), PARI selects the sigmas
(order of the stage-1 residue mod p between B1 and 3 B2), then
`ecm -power 1 -resume` and `ecm -eds[D] -resume` on the same file.
Checks: whenever ord(Q) <= B2 (coprime to D) and `-power 1` finds p,
`-eds` finds p; whenever ord(Q) is a unit in the covered range, `-eds` finds
p; every reported factor divides N.  D cycles through the listed values.

| input | p digits | B1 | B2 | D used | curves | -power 1 found | -eds found | ord(Q) prime in [B1,B2] | violations |
|---|---|---|---|---|---|---|---|---|---|
| p * p40 | 15 | 2e3 | 1e6 | auto(2310), 30, 210, 2310, 30030 | 290 | 244 | 230 | 229 | 0 |
| p * p2 * p40 (two small factors) | 18, 18 | 5e3 | 5e6 | auto, 210, 2310, 30030 | 192 | 157 | 157 | 156 | 0 |
| p * p40 | 20 | 1e4 | 2e7 | auto, 210, 2310, 30030, 510510 | 190 | 157 | 157 | 155 | 0 |
| same, OpenMP 8 threads | 20 | 1e4 | 2e7 | auto, 510510, 170170, 30030 | 190 | 157 | 159 | 155 | 0 |
| p * p40 | 25 | 5e4 | 5e7 | auto, 2310, 30030, 39270, 510510 | 75 | 58 | 58 | 58 | 0 |
| p * p40 | 30 | 2.5e5 | 1e9 | auto, 30030, 510510 | 54 | 38 | 38 | 38 | 0 |
| N \| 2^195-1 (base-2 path) | 15 | 2e3 | 1e6 | auto, 210, 2310, 30030 | 364 | 293 | 291 | 286 | 0 |
| N \| 2^172+1 (base-2) | 17 | 4e3 | 3e6 | same | 157 | 124 | 123 | 122 | 0 |
| N \| 2^183+1 (base-2) | 18 | 5e3 | 5e6 | same | 122 | 104 | 104 | 104 | 0 |
| N \| 2^209+1 (base-2) | 22 | 2e4 | 4e7 | same | 102 | 83 | 83 | 80 | 0 |
| **total** | | | | | **1736** | | | **1383** | **0** |

Every curve whose stage-1 order is a prime in [B1, B2] (1383) was found by
-eds.  Where `-power 1` finds more, ord(Q) lies above B2 but inside
GMP-ECM's effective B2' (bestD rounds B2 up); where -eds finds more, ord(Q) is
above B2 but inside the EDS covered range (also printed by -v).  The base-2
runs print "Using special division for factor of 2^n+-1".  Outputs:
`e2e_out/*.out`; one historical artefact (stage 1 itself found a factor, both
stage 2s then ran on the cofactor) was eliminated by skipping such sigmas.

### 2c. `make check`

`test.pp1 test.pm1 test.ecm test.ecmfactor` (existing) and `test.eds` (new):
5/5 PASS.  Without `-eds` no new code runs (`ecm()` calls `stage2` exactly as
before; the only other change is the extra `eds` field and argument).

## 3. Benchmarks (stage 2 alone, identical residues)

c200 = gpu_dev/bench/c200 (662 bits, 11 limbs), c300 = gpu_dev/bench/c300
(997 bits, 16 limbs), one -param 3 curve each (sigma 3:12345, stage 1 to
B1 = 1e6, file `bench_out/c{200,300}.save`), rebased (`rebase_save.py`) to
the standard B1 whose default B2 is nearest: B2 = 1e9: B1 = 1e6 (default B2
1.05e9); 1e10: 3e6 (5.7e9); 1e11: 43e6 (2.4e11); 1e12: 110e6 (7.8e11);
1e13: 850e6 (1.59e13); 1e14 and 1e15: 2.9e9 (1.05e14).  B2min = B1 in every
run, B2 given explicitly.  Variants: (i) GMP-ECM default (its dF, k and
Dickson degree S), (ii) `-power 1`, (iii) GMP-ECM with the best `-k` of a
scan k = 1, 2, 3, 4, 6 (default S; at fixed nominal B2 the scan never beat
the default k by more than 0.3% -- but per unit of coverage it does, see
0.3), (iv) `-eds`.  **The speed ratios in this section compare unequal
coverage (GMP-ECM's B2' is 1.16-1.44x the nominal B2); the corrected,
equal-coverage ratios are in section 0.3.**  `/usr/bin/time -v`, 3 repetitions (median
[min-max]), 1 for the 1e13 multi-thread and the 1e14/1e15 runs.  GMP-ECM's
effective B2' is slightly above B2 (bestD rounds up), EDS covers [B2min, B2]
plus at most ~5 D at each end.

### 3a. Single thread (MEASURED)

Condensed (wall seconds; RSS MB in brackets):

| N | B2 | GMP default | GMP -power 1 | GMP best -k | EDS | EDS vs default | EDS vs -power 1 |
|---|---|---|---|---|---|---|---|
| c200 | 1e9 | 0.59 (26) | 0.46 (26) | 0.59 (26) | 0.24 (26) | 2.5x | 1.9x |
| c200 | 1e10 | 2.47 (92) | 1.68 (92) | 2.48 (92) | 0.64 (169) | 3.9x | 2.6x |
| c200 | 1e11 | 9.30 (373) | 6.70 (373) | 9.31 (373) | 1.95 (299) | 4.8x | 3.4x |
| c200 | 1e12 | 45.6 (713) | 23.3 (713) | 45.6 (713) | 5.37 (578) | 8.5x | 4.3x |
| c200 | 1e13 | 145.8 (2819) | 81.6 (2819) | 146.3 (5347) | 17.5 (2138) | 8.3x | 4.7x |
| c200 | 1e14 | 407 (11645) | 251 (11645) | – | 57.0 (4445) | 7.1x | 4.4x |
| c200 | 1e15 | – | – | – | 215 (9289, -maxmem 12000) | | |
| c300 | 1e9 | 0.96 (35) | 0.75 (35) | 0.96 (35) | 0.44 (34) | 2.2x | 1.7x |
| c300 | 1e10 | 4.10 (123) | 2.80 (123) | 4.09 (123) | 1.15 (231) | 3.6x | 2.4x |
| c300 | 1e11 | 15.5 (504) | 11.2 (504) | 15.4 (504) | 3.48 (403) | 4.4x | 3.2x |
| c300 | 1e12 | 76.0 (957) | 39.0 (957) | 75.9 (1885) | 9.61 (771) | 7.9x | 4.1x |
| c300 | 1e13 | 237 (3785) | 133 (3785) | 237 (3785) | 30.3 (2842) | 7.8x | 4.4x |
| c300 | 1e14 | – | – | – | 99.3 (5886) | | |
| c300 | 1e15 | – | – | – | 396 (11572, -maxmem 12000) | | |

Spreads were below 1% except c200 1e11 default (9.30-9.84) and c300 1e10
-power 1 (2.80-2.99).  CPU time = wall time within 1% for every
single-thread run.  Full tables (params D, phi(D), dF, k, S, spreads):
section 7.

Phases (c300, B2 = 1e13, -v).  GMP-ECM -power 1 (131.0 s): roots of F 1.1 s,
building F 14.9 s, 1/F 5.5 s, 4 x (roots of G 0.7 s + building G 15.3 s),
3 x (G*H 2.8 s + reduction mod F 2.9 s), polyeval 28.0 s.  EDS (29.4 s,
D = 3079230, phi = 604800, 35 NTT primes, l = 2^21): build of Theta_Z
11.5 s (progressions 3.6 s, NTT 2.8 s, CRT 2.4 s, the rest pointwise and
psi singles), final shift 17.9 s (psi_{jD} sequence + kernel + products
6.9 s, CRT in 3.3 s, NTT 4.5 s, CRT out 1.1 s, transform of the source
vector the remainder); 77.7 M mulmods = 128.5 per phi(D).

### 3b. Multi-thread (MEASURED, OpenMP build)

GMP-ECM's ECM stage 2 is single-threaded except for its CRT conversions; it
gains 3-9% with 6 threads (39.0 -> 35.5 s for c300 1e12 -power 1).  EDS, 6 threads (the P-cores) / 12 threads:

| N | B2 | GMP default 6 thr | GMP -power 1 6 thr | EDS 1 thr | EDS 6 thr | EDS 12 thr | EDS 6-thr speed-up vs 1 | EDS 6 thr vs GMP default 6 thr |
|---|---|---|---|---|---|---|---|---|
| c200 | 1e11 | 8.78 | 6.27 | 1.95 | 0.68 | – | 2.9x | 12.9x |
| c200 | 1e12 | 43.0 | 21.6 | 5.17 | 1.50 | 1.70 | 3.4x | 28.7x |
| c200 | 1e13 | 139.9 | 76.4 | 17.25 | 4.69 | 4.95 | 3.7x | 29.8x |
| c300 | 1e11 | 14.4 | 10.3 | 3.48 | 1.22 | – | 2.9x | 11.8x |
| c300 | 1e12 | 71.2 | 35.5 | 9.30 | 2.64 | 2.96 | 3.5x | 27.0x |
| c300 | 1e13 | 229.8 | 126.0 | 30.47 | 9.21 | 10.18 | 3.3x | 25.0x |

(EDS 1-thread column from the OpenMP build with OMP_NUM_THREADS=1.)  The
6-thread c300 1e13 run chose a larger plan (5.1 GB instead of 2.8 GB)
because the plan then depended on a run-time timing; fixed (section 0.1,
item 4): the plan is now deterministic.  12 threads (hyper-threads) do not help.  Scaling
stops at about 3.5x on 6 P-cores: the psi singles, the chain starts and the
coefficient computations are serial, and the NTT is parallel only over the
24-35 small primes.  For throughput, independent curves in separate
processes scale better for both programs (not measured).

## 4. Expected time per factor (SUPERSEDED by section 0.4)

GMP-ECM's own model (`ecmprob` via `gpu_dev/bench/tlevel_prob.c`, -param 3
smoothness correction), Brent-Suyama degree as used (GMP-ECM default: its
Dickson degree, 6 to 30; -power 1 and EDS: 1), target digits 35/40/50/55/65/70
for B1 = 1e6/3e6/43e6/110e6/850e6/2.9e9.  Stage-1 time ESTIMATED as
B1 x the measured -param 3 rate (c200 0.953 us, c300 1.837 us per unit of
B1; measured at B1 = 1e6 and 3e6, linear to 0.1%).  Stage 2 MEASURED (single
thread).

(a) At the same B2 (the grid above), E[time]/factor relative to GMP-ECM
default: EDS 0.84 / 0.74 / 0.97 / 0.84 / 0.99 / 0.99 (c200, B2 = 1e9 ..
1e14) and 0.89 / 0.78 / 0.99 / 0.88 / 1.01 (c300, 1e9 .. 1e13).  At equal
B2 the 8x faster stage 2 is largely spent to pay for the probability lost by
dropping Brent-Suyama (P drops by 8-13%), because stage 1 dominates the time
of a curve at these standard B1.  At c300, B2 = 1e13, B1 = 850e6 EDS is 1.3%
WORSE on this metric (stage 2 is 13% of the curve time there).

(b) What the fast stage 2 is for: each variant with its own best B2 from the
measured grid (B2 >= 10 B1):

| N | B1 | digits | GMP default: best B2, E[time] (s) | GMP -power 1 | EDS: best B2, E[time] (s) | EDS / default |
|---|---|---|---|---|---|---|
| c200 | 1e6 | 35 | 1e9, 1735 | 1e9, 1733 | 1e10, 1254 | 0.72 |
| c200 | 3e6 | 40 | 1e10, 1.33e4 | 1e10, 1.27e4 | 1e11, 8895 | 0.67 |
| c200 | 43e6 | 50 | 1e11, 5.12e5 | 1e12, 5.01e5 | 1e13, 3.19e5 | 0.62 |
| c200 | 110e6 | 55 | 1e12, 3.01e6 | 1e12, 2.95e6 | 1e14, 1.84e6 | 0.61 |
| c200 | 850e6 | 65 | 1e14, 7.57e7 | 1e14, 7.35e7 | 1e15, 5.13e7 | 0.68 |
| c200 | 2.9e9 | 70 | 1e14, 3.78e8 | 1e14, 4.01e8 | 1e15, 2.85e8 | 0.75 |
| c300 | 1e6 | 35 | 1e9, 3144 | 1e9, 3173 | 1e10, 2351 | 0.75 |
| c300 | 3e6 | 40 | 1e10, 2.40e4 | 1e10, 2.32e4 | 1e11, 1.66e4 | 0.69 |
| c300 | 43e6 | 50 | 1e11, 9.62e5 | 1e12, 9.19e5 | 1e13, 5.96e5 | 0.62 |
| c300 | 110e6 | 55 | 1e12, 5.57e6 | 1e13, 5.34e6 | 1e14, 3.42e6 | 0.61 |
| c300 | 850e6 | 65 | 1e13*, 1.55e8 | 1e13*, 1.67e8 | 1e15, 9.80e7 | 0.63 |
| c300 | 2.9e9 | 70 | 1e13*, 9.23e8 | 1e13*, 1.04e9 | 1e15, 5.48e8 | 0.59* |

(* GMP-ECM was not run at 1e14 for c300 (≈ 11 min and ≈ 15 GB per run by
the c200 scaling), so its row is limited by the grid; the c200 rows, where
1e14 was measured, give 0.68-0.75 at these B1.)  EDS wins on expected time
per factor at every B1 tested, by 25-40% (single thread), once it is run
with a B2 about 10-100x GMP-ECM's default.  The grid is coarse (factors of
10), so the true optima of both are somewhat better; the ratio is the
measured one on this grid.  With 6 threads (EDS only scales), its stage 2
cost shrinks a further 3.3-3.7x (not folded into these figures).

## 5. Memory

Peak RSS (MB, MEASURED, single thread), c200 / c300:

| B2 | GMP default | EDS |
|---|---|---|
| 1e9 | 26 / 35 | 26 / 34 |
| 1e10 | 92 / 123 | 169 / 231 |
| 1e11 | 373 / 504 | 299 / 403 |
| 1e12 | 713 / 957 | 578 / 771 |
| 1e13 | 2819 / 3785 | 2138 / 2842 |
| 1e14 | 11645 / – | 4445 / 5886 |
| 1e15 | – | 9289 / 11572 (with -maxmem 12000) |

(At equal coverage EDS does not always use less: see section 0.3.)

Law: EDS needs about 10 phi(D) residues in the build plus two NTT vectors,
and with the model's D (D ~ sqrt(B2), phi(D) ~ 0.18 D) memory grows like
B2^0.37 to B2^0.5 (fitted over 1e11-1e15: exponent 0.37 for c200, 0.37 for
c300 including the -maxmem point; 0.39 for both from 1e11 to 1e14 without a cap).
GMP-ECM's grows like B2^0.53 (1e10 to 1e14, c200) at its default k; with
larger k it trades memory for time linearly.

Limits on a 62 GB machine (ESTIMATED from the cost/memory model, which
matched the measured runs to within 5-25%): EDS with `-maxmem 60000` reaches
B2 = 1e16 in about 10 min (c200, 36 GB) / 19 min (c300, 49 GB) and 1e17 in
about 1 h / 2 h (D ~ 1e8, many final blocks); the limit is the build's
10 phi(D) residues plus its NTT vectors, i.e. phi(D) <= ~2e7 at 62 GB, beyond
which time grows linearly in B2.  GMP-ECM's default at 1e14 already takes
11.6 GB (dF = 2^21); dF = 2^22 would need about 23 GB, so 62 GB allows dF =
2^22 and B2 is then limited by time (linear in k): B2 = 1e15 at roughly
30-60 min for c200 by scaling the 1e14 run (ESTIMATED, not run).

## 6. Performance engineering log (what was tried, with numbers)

All single thread, c200 unless stated; MEASURED.

1. First working version (sqrt(L/4) chains, D from a fixed list, untuned
   model): B2 = 1e10: 0.78 s (GMP -power 1: 1.60 s); 1e12 with D = 690690:
   6.04 s (GMP -power 1: 22.9 s).  The review's estimate on one core was
   0.7-0.9x of GMP-ECM at 1e10; the C version is 2x faster there.
2. Lock-step chains vs projective (`ECM_EDS_MODE=proj`), B2 = 1e11: c200
   1.92 s vs 2.38 s, c300 3.47 s vs 4.43 s: chains 24-28% faster (8 vs 15
   mulmods per term, and the chain inverses are reused by the kernel).
3. Chain count: sqrt(L/4) chains (default then) 5.46 s; fixed chain length
   2048: 5.09 s; fixed number of chains 32/64/128/256: 5.15/5.22/5.08/5.12 s
   (B2 = 1e12).  Kept 128 chains (and >= 16 per thread): fewer start terms
   (each psi_single costs ~40 mulmods per bit).
4. Blocked middle products in the build (several output blocks sharing one
   source transform when the power-of-two padding is poor): D = 690690 build
   1501 -> 1462 ms; no change for D = 3079230 (its sizes fill 86% of the
   power of two already).
5. Final NTT length (blocks vs memory), B2 = 1e13 (`ECM_EDS_LOGL`):
   l = 2^20: 21.2 s, 1.27 GB; 2^21: 18.4 s, 2.19 GB; 2^22: 19.6 s, 3.70 GB;
   2^23: 25.8 s, 5.28 GB.  The model picks 2^21.
6. Choice of D (B2 = 1e12): 510510 (the review's choice for 1e12) 6.69 s;
   690690 5.97 s; 870870 5.51 s (model's choice; 5.37 s in the benchmark);
   2649570 8.87 s; 9699690 21.6 s.
7. Cost model: build 150 t_mul per phi(D); final 13 t_mul per sequence term,
   CRT in 4.0 and out 3.0 t_mul per coefficient, NTT 0.52 ns per prime, point
   and level; t_mul measured at start-up (7 x 20000 mulmods, minimum) --
   since the review a fixed function of the limb count (section 0.1).  Fitted
   on D-sweeps at B2 = 1e11 (c200, c300, 8 values of D) and the 1e13 runs;
   predicted 30.65 s for c300 1e13 (measured 29.4 s), 14.2 s for c200 1e13 at
   an earlier stage (measured 18.2 s, before refitting).
8. OpenMP (6 threads): 3.3-3.7x at 1e12-1e13 (section 3b).
9. Measured mulmod cost: 85 ns (11 limbs) and 165 ns (16 limbs) MODMULN;
   inversion 1.8 us / 3.0 us (21 and 18 mulmods).  The final shift runs at
   ~1.1 us (c200) per giant step for its scalar part, i.e. about 13 mulmod
   times, of which 10 are mulmods; the rest is the NTT and CRT.

Not improved (tried or analysed, no gain): one long final convolution
(item 5: worse); two-level summands (f = 4 instead of two doublings: 10n vs
9n of convolution length, not built).  Ideas not done: reusing the RNS form
of the n-1 kernel coefficients shared by consecutive final blocks (saves
~(nb-1) n CRT conversions, ~2-5% of the final); computing the 4 chain-start
values of a progression by a 2-dimensional elliptic-net ladder instead of 4
single evaluations (psi singles are 5-15% of the build's mulmods).

## 7. Full tables (generated by `analyse.py`)

See `bench_out/tables.md` (single thread, 6 and 12 threads: params, wall
median [min-max], CPU, RSS, speed-up; expected time per factor at equal B2
and at the best B2).  Raw data: `bench_out/*.jsonl` (each run: wall, CPU,
RSS, the -v phase lines), logs `bench_out/*.log`, `Dscan_c200_1e12.txt`,
`logl_c200_1e13.txt`, `stage1_times.txt`.

## 8. Not done / caveats

* Multi-thread GMP-ECM throughput (T independent curves) was not measured;
  the multi-thread comparison is single-process latency.
* GMP-ECM at B2 = 1e14 only for c200; EDS at 1e15 with -maxmem 12000 only
  (memory cap of 16 GB per run).  Limits at 62 GB are model estimates.
* End-to-end tests use -param 0 (PARI's Suyama-curve order computation);
  stage 2 only sees the Weierstrass point, which is produced by the same
  `montgomery_to_weierstrass` for every parametrization; the benchmarks use
  -param 3.  Not tested: Hessian/twisted-Hessian/torsion curves (`-torsion`),
  whose Weierstrass conversion is separate (they would work the same way but
  were not run).
* No Brent-Suyama analogue for EDS-BGS (section 0.4 quantifies the loss).
* GPU numbers in section 0.5 are the coordinator's, not re-measured; the
  pipeline is a model on measured CPU throughput.
* The `-k`, `-treefile`, `-power`/`-dickson` options are ignored by -eds;
  `-maxmem` is honoured by the automatic D (a forced -edsD ignores it).
* B2 up to 2^62.

## 9. Reproduce

```
git merge research; autoreconf -i && ./configure --with-gmp=/usr/local && make -j6
make check                                        # includes test_eds, test.eds
./test_eds 1                                      # full unit tests (~2 min)
cd gpu_dev/research/r3_eds_cpu
python3 e2e_eds.py 20 10000 2e7 6000 1000 0 auto,210,2310,30030,510510   # one e2e row
gp -q -f base2_inputs.gp > e2e_out/base2_inputs.txt; bash run_e2e_base2.sh
python3 bench_s2.py ../../../ecm bench_out out.jsonl c200,c300 1e9,1e10,1e11,1e12,1e13 3
THREADS=6 python3 bench_s2.py <openmp-build>/ecm bench_out mt6.jsonl c200,c300 1e11,1e12 3 def,p1,eds
cc -O2 -o tlevel_prob ../../bench/tlevel_prob.c ../../../.libs/libecm.a -lgmp -lm
python3 analyse.py ./tlevel_prob bench_out/stage1_rate.json bench_out/st_*.jsonl bench_out/mt*.jsonl
```

After the review:
```
python3 replay_review.py ../../../ecm ../r3_eds_cpu_review/e2e_23.jsonl review_fix/replay_23.jsonl
(cd ../r3_eds_cpu_review && python3 analyse_e2e.py ../r3_eds_cpu/review_fix/replay_23.jsonl)
gp -q ../r3_eds_cpu_review/gen.gp gen_two.gp > review_fix/two_cases.txt
python3 ../r3_eds_cpu_review/e2e_review.py ../../../ecm review_fix/two_cases.txt review_fix/two_e2e.jsonl
bash run_e2e_all.sh; bash run_timing2.sh; bash run_timing3.sh
python3 analyse2.py ./tlevel_prob review_fix/combined.jsonl         # 0.3, 0.4
python3 throughput.py ../../../ecm ../r3_eds_cpu_review/saves/c200_850000000.save 850000000 1e13 6 2 6600000 out.jsonl
python3 gpu_pipeline.py ./tlevel_prob review_fix/throughput6.jsonl review_fix/timing2.jsonl   # 0.5
```
(`review_fix/combined.jsonl` = the review's GMP-ECM runs from
`../r3_eds_cpu_review/{timing,grid,probe}.jsonl` + `review_fix/timing2.jsonl`
+ the c200 `-power 1` run at 1e14 from `bench_out/st_gmp_1e14.jsonl`.)

Commits: original measurements from 9910c4d (with phi(D) <= 2^25); the
review fixes and all section-0 measurements from the commit that adds
section 0 (branch worktree-agent-a379cb52344159b51); the earlier note
follows.

Commit: 9910c4d (branch worktree-agent-a379cb52344159b51).  The measured
binaries were built from the same sources except that the automatic D was
then restricted to phi(D) <= 2^25 (now 2^28), which changes no choice at
B2 <= 1e15 (checked with ECM_EDS_PLAN=1); the single-thread runs used the
default build, the multi-thread runs a copy of the tree configured with
--enable-openmp.
