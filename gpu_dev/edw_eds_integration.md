# Integration plan: GPU twisted-Edwards stage 1 (-param 4) + memory-aware GPU stage 2 (EDS-BGS or polynomial)

Goal: fold BigNumberGuy's GPU twisted-Edwards stage 1 (`-param 4`, his
`eds-stage2` branch, github MakerOfDopamine/gmp-ecm) into our tree (branch
`gpu-stage1-dynamic`, commit 29c6976), and make `-gpu` pick the stage 2 that
fits the card: our EDS-BGS (tiny footprint, every GPU) on memory-limited
cards, his polynomial continuation (fast, memory-hungry) where it fits. One
`-param 4` front end feeds whichever stage 2 is selected.

This supersedes the earlier framing ("port his stage 1, keep our EDS stage 2
everywhere"). The H200 comparison below showed our EDS is NOT the faster
stage 2 on a big-memory card -- it is the faster stage 2 only when memory is
scarce. So the right binary carries BOTH stage-2 paths and chooses by free
memory, instead of hard-wiring EDS.

## Status

Phase 1 done, branch `gpu-param4` (uncommitted, 2026-12-09):
- Ported verbatim from his eds-stage2 (7217f7e): gpu_edw.cu/.h/_kernel.cuh,
  gpu_sp.cuh, edwards.c, gpu_mont.cuh, gpu_common.cuh, gpu_kernels.cu/.h,
  gpu_kset.cuh, gpu_kset_14..21, gpu_stage1.*, gpu_stage2.*,
  parametrizations.c (our branch touched none of these; none references his
  polynomial stage 2 or cp.async).  Our gpu_rns.cu, gpu_eds.*, eds2.c and
  the base gpu_roots/gpu_s2poly/gpu_polyalg are unchanged.
- By hand: ecm.h.in, ecm-impl.h, ecm.c, main.c, resume.c, Makefile.am
  (incl. his GPU_KSETS=dev stub mode), cudawrapper.c, test.gpuecm (his
  param-4 tests).  The -gpu default stays -param 3; -param 4 is explicit.
- The handoff moved into phase 1: every stage-2 path (GPU EDS, GPU poly,
  GPU BSGS, CPU) rebuilt A with A_from_sigma, the param-3 formula, so
  -param 4 would have run stage 2 on the wrong curve.  gpu_ecm now builds
  every curve's Montgomery A once (As[]: A_from_sigma for 3,
  edw_t6_curves for 4) and all paths take it.  BSGS and continued param-4
  residues run on the param-2 ladder with a24 (his scheme).
- Build: sm75+80+90 in one binary, built on a CPU node (stub libcuda for
  configure/link), ~1 h at -j46.
- A100: test.gpuecm and test.eds pass, incl. GPU param-4 residues = CPU,
  special-form = generic = CPU, resumed continuation = fresh run.
- Stage 2 (gpu_dev/p4_s2.py, N = (10^15+37)(2^127-1), B1 1000, B2 1e7):
  for param 4 and 3 the curves finding p in stage 2 are exactly the CPU
  -eds reference on all five paths (GPU EDS, poly, BSGS; CPU EDS, CPU std).
- T4: test.gpuecm and test.eds pass (2026-12-10).
- Stage 1 against his build on an H200 (gpu_dev/p4_s1cmp.sh; his mod90 = 7217f7e for sm90 alone,
  ours sm75/80/90; -param 4 -sigma 4:1000, B1 1e6, 400/512/800/1000 bits and
  (2^1019+1)/3, two alternating repetitions): identical residues, same
  arithmetic width and curve count, GPU times within 0.2% (noise).  The
  Edwards sources are byte-identical and GPU_MIN_CC only matters below
  CC 7.0, so the multi-arch build costs nothing.

Phase 2 done (2026-12-10):
- -gpu defaults to -param 4 (gpu_default_param in cudawrapper.c); -param 3,
  with "GPU: using -param 3 (why)", above 24572 bits or where no Edwards
  kernel exists (GMPECM_EDW_KERNEL forcing a missing shape).  main.c resets
  the param for each new number.  Tests in test.gpuecm, README.gpu updated.
- Fixed: the GPU's "Expected time" table (-v) divided total ms by the curve
  count in integer arithmetic, printing 0 for curves under 1 ms.
- A100, EDS stage 2 (default B2), random semiprimes (gpu_dev/p4_ph2.sh,
  gpu_dev/p4_parse.py).  Expected time to find a factor, param 3 /
  param 4 (> 1: param 4 better), and per-curve time ratio:

  bits  B1     35d   40d   45d   50d   time/curve
   400  3e6   1.23  1.25  1.28  1.29  0.98
   400  11e6  1.17  1.20  1.21  1.24  0.97
   512  3e6   1.29  1.32  1.34  1.36  1.03
   512  11e6  1.27  1.30  1.32  1.34  1.05
   800  3e6   1.30  1.33  1.35  1.37  1.04
   800  11e6  1.24  1.27  1.29  1.31  1.03
  1000  3e6   1.30  1.33  1.35  1.37  1.04
  1000  11e6  1.27  1.30  1.32  1.34  1.05

  Per-curve cost is about equal (stage 1 4-6% faster from 512 bits, 5%
  slower at 400 bits, where param 4 also fills the GPU with 41472 curves
  against 55296); the gain is the curves' smoothness (constant 1.268 against
  0.3305).
- That constant checked by counting stage-1 hits on the CPU
  (ecm -param 3/4 -sigma k, B2 0, N = p*(2^127-1), 8 random p per row)
  against GMP-ECM's ecmprob model (gpu_dev/p4_smooth.py, p4_prob.c):

  p        B1     curves/param  param 3 (model)  param 4 (model)  4/3 (model)
  40 bits  2000    64000        1325 (1298)      2118 (1922)      1.60+-0.06 (1.48)
  56 bits  20000  240000        2225 (2175)      3007 (3000)      1.35+-0.04 (1.38)

  The model is right at 56 bits and conservative for param 4 at 40 bits.

Phase 3 done (f5789c6, 2026-12-11; EDS-BGS default B2 scaling 2026-12-12):
- His polynomial stage 2 (gpu_s2poly, gpu_roots, gpu_polyalg, twisted
  gpu_rns) merged, with its own default B2 (gpu_rule_b2) and S; cp.async
  guarded for sm_75; the roots kernels' stack cut from ~15.6 GB to 273 MB
  on the A100 (rt_add_lean_call, noinline), and counted in the memory model.
- Folds in PR #3 (EDS unroll pragma, .gitignore).
- Stage-2 selection measured on the A100 and T4 (section "Stage-2
  selector: measurements"): EDS-BGS stays the default where it fits; its
  default B2 on the GPU is now GMP-ECM's times 1-3 with N.
- Builds sm75+80+90, no kernel stack frame above 4 KB; test.gpuecm,
  test.eds, p4_s2.py (all five paths = CPU reference), rns_test (default,
  twist 1-4), polyalg_test, roots_test (default, noteam, ntt) pass on the
  A100 and T4.  The H200 is unmeasured for phase 3.

## What the H200 comparison established (job 523213, 2026-12-05)

CORRECTION (2026-12-11): "ours" in this comparison never ran EDS-BGS.  The
stage-2 legs were timed from B1 = 1000 residues, below the B1 at which -gpu
picks EDS-BGS, so all 12 "rel" stage-2 runs used our old polynomial stage 2
(574f0ef), which phase 3 replaced with his.  The stage-2 numbers below
compare his polynomial stage 2 with our old one; the stage-1 and
probability findings stand.  The memory conclusion drawn at the end does not
follow from this data.  EDS-BGS against his polynomial stage 2, measured
properly on an A100 and a T4: "Stage-2 selector: measurements" below.  No
such data exists for the H200 yet.

His binary (param 4 + polynomial stage 2) vs ours (param 3 + EDS-BGS), each
at its own default B2, NVIDIA H200 (143771 MiB). Time per factor is the
combined metric: stage1 + stage2 per curve, times each binary's own
expected-curve count, each at its best B1.

- Throughput (time per factor), his lead = ours/his:
  - 512 bits:  p40 2.1x  p50 2.3x  p60 3.3x
  - 1000 bits: p40 1.9x  p50 1.9x  p60 2.5x
  - 2200 bits: p40 1.5x  p50 1.6x  p60 1.9x
  - 4096 bits: p40 1.6x  p50 1.6x  p60 2.2x
- Three independent sources, all real:
  1. Stage 1: param 4 ~1.3x faster/curve at 512/1000 bits (0.76 vs 0.98 ms;
     2.77 vs 3.58 ms), ~tied at 2200/4096.
  2. Probability: param 4 needs ~15-30% fewer curves/factor (smoother orders;
     his measured smoothness constant 1.268).
  3. Stage 2/curve: his polynomial continuation 1.5-3x faster ON THE H200,
     because it runs a large-dF FFT using the card's memory.
- Memory, the whole caveat:
  - our EDS stage 2 peak: 2.2-15.6 GiB across 512-4096 bits.
  - his poly stage 2 peak: 47-140 GiB (100-140 GiB at 512-2200 bits; nearly
    the whole 143 GiB card).
  - His branch does NOT build for the T4 (`cp.async` needs sm80+), so the
    comparison can't even run there.
  - On an A100 (40/80 GiB) his large-dF plan would not fit; a forced smaller
    dF erodes the stage-2 advantage.
  - Our own T4 release numbers show the OPPOSITE ranking: EDS 2.2-5.4x faster
    than polynomial there, because on 16 GiB poly can't fit a big dF. Same
    algorithms, flipped by memory budget.

Conclusion for the design: stage-1 param 4 is a win on every GPU (gains 1 and
2 above are memory-independent). Stage 2 is a crossover: EDS wins when the
card is small, poly wins when it is large. So select stage 2 by free memory,
and keep EDS as the universal fallback (it is the only one that builds and
runs on the T4).

## Why the handoff is still cheap

Both stage-1 params already hand off the same way. His Edwards stage 1
writes, per curve, `factors[i] = the Montgomery x of [S]P` (cudawrapper.c
`gpu_edw_run_stage1`, `edw_to_montgomery`), the same residue the save files
and both stage-2 paths consume. Our EDS handoff reads exactly that
(cudawrapper.c:819-853). The polynomial stage 2 reads the Montgomery x
directly too. So the stage-1 -> stage-2 interface is param-agnostic; only the
curve constant differs.

The curve constant: our EDS path reconstructs the Montgomery A from a param-3
sigma, `A_from_sigma (CURVE_SIGMA (i))` (cudawrapper.c:823). For param 4 the
Montgomery A is the birational image of the Edwards curve, which his
`get_curve_from_param4 (f, A, x0, sigma, ...)` (edwards.c:643) computes. So
for param 4, get A from `get_curve_from_param4`; both stage-2 paths then take
the same (x, A). For the EDS path, `montgomery_to_weierstrass` is unchanged
(EDS is curve-agnostic: it wants only a Weierstrass point (x, y) and a on
y^2 = x^3 + a x + b, eds2.c:2274).

## The part that is genuinely harder than the old plan

Both stage-2 paths in one binary means BOTH GPU kernel sets coexist. Our EDS
uses our rewrite of gpu_rns.cu (EDS middle products); his poly stage 2 uses
HIS rewrite of gpu_rns.cu plus gpu_roots_sb.cuh / gpu_s2poly* / gpu_polyalg*.
Both branches rewrote gpu_rns.cu from the same 15188ce base, differently, so
the two versions clash on filename and on symbol names.

Resolve by keeping them as separate translation units:
- Our EDS kernels stay in gpu_rns.cu / gpu_rns.h as today.
- His polynomial-stage-2 kernels come in under distinct names, e.g.
  gpu_s2poly.cu plus his gpu_roots*/gpu_polyalg* headers, NOT overwriting our
  gpu_rns.cu. Where his poly path calls into "gpu_rns" helpers, pull those
  into his own file/namespace (prefix the symbols) so the linker sees two
  non-colliding sets. This is the main new porting cost vs the old plan.
- `cp.async` guard: his poly path uses cp.async without a
  `__CUDA_ARCH__ >= 800` guard (he guards it in gpu_rns.cu but not in
  gpu_roots_sb.cuh). Add the guard (or a scalar-copy fallback) so the
  COMBINED binary still compiles for sm75. On the T4 the poly path simply
  isn't selected; EDS runs. This is the fix that lets one binary cover
  T4+A100+H200.

If carrying both proves too invasive at first, fall back to phase 1 only (see
Sequencing): param-4 stage 1 + EDS stage 2, which still lifts every GPU via
the stage-1 gains, and defer the poly path.

## What to port vs keep vs integrate by hand

Both branches fork from 15188ce. Do NOT merge the branch (gpu_rns.cu and
eds2.c conflict). Port the layers below.

Port verbatim -- Edwards stage 1 (our branch did not touch these; near-zero
conflict):
- gpu_edw.cu, gpu_edw.h, gpu_edw_kernel.cuh   (new; Edwards stage 1)
- gpu_mont.cuh (+385 lines), gpu_common.cuh (+20)  (Edwards arithmetic)
- gpu_stage1.cu/.h/_kernel.cuh changes        (param plumbing in the ladder)
- edwards.c (+996: get_curve_from_param4, edw_to_montgomery, GMP reference)
- parametrizations.c (+5), torsions.c (+3; reconcile with our 10-line change)

Port under NEW names -- his polynomial stage 2 (NEW vs the old plan; needed
for the big-memory path):
- his gpu_rns.cu rewrite -> gpu_s2rns.cu (renamed; symbols prefixed) so it
  does not collide with OUR gpu_rns.cu
- gpu_roots_sb.cuh (add the cp.async arch guard), gpu_s2poly*, gpu_polyalg*
- its stage-2 entry point, wired as an alternative to gpu_eds_stage2

Keep OURS, do not take his:
- gpu_rns.cu / gpu_rns.h           (ours is the EDS middle product)
- eds2.c, ecm-impl.h EDS parts     (ours is the GPU EDS planner/model)
- gpu_eds.*, test.eds, the EDS half of test.gpuecm

Integrate by hand (both branches changed these; small, localized):
- Makefile.am: add gpu_edw.cu and gpu_s2rns.cu to libecm_la_SOURCES, the new
  headers to the dist list.
- main.c: his `-param 4` / `-sigma 4:k` parsing (+60 lines); make `-param 4`
  the `-gpu` default where it can run.
- cudawrapper.c: stage-1 dispatch (param 4 -> gpu_edw_run_stage1, param 3 ->
  gpu_ecm_stage1), the param-4 default-curve-count and special-form
  (2^n+/-1) paths, the one handoff line (A from get_curve_from_param4), and
  the NEW stage-2 selector (below).
- ecm.c: the CPU `-param 4 -sigma 4:k` path, so GPU residues can be checked
  against the CPU and resumed curves fall back correctly.

## Stage-2 selection (the new core)

SUPERSEDED (2026-12-11): this design assumed the H200 comparison had
measured EDS-BGS (it had not, see above).  Measured on an A100 and a T4,
EDS-BGS ties or beats the polynomial stage 2 once its B2 grows with N, so
the selector stays "EDS-BGS where it fits"; see "Stage-2 selector:
measurements".  The original design, for the record:

In cudawrapper.c, after stage 1, choose the stage-2 path per run:

    want_poly = (gpu_s2poly_fits (free_mem, n, B2, nb_curves)   /* dF fits */
                 && arch >= sm80                                /* cp.async */
                 && gpu_s2poly_cost (...) < GPU_S2_EDS_GAIN * eds_plan_gpu_cost (...));
    if (want_poly) gpu_s2poly_stage2 (factors, A, ..., B2, ...);
    else           gpu_eds_stage2   (xs, ys, as, ..., pl->D, pl->m0, pl->m1, pl->l, ...);

- `gpu_s2poly_fits`: his poly path needs a dF whose tables fit in free GPU
  memory; if the largest affordable dF is too small to beat EDS, fall through
  to EDS. This is what makes the A100 case correct automatically.
- arch gate: poly only on sm80+. T4 always takes EDS.
- Cost compare: price both at the chosen B2 (we have `eds_plan_gpu_cost`
  already; add `gpu_s2poly_cost`). Require a margin (GPU_S2_EDS_GAIN, start
  ~0.9) before paying poly's memory, so a near-tie stays on the lighter EDS.
- Env overrides for testing: GMPECM_GPU_S2=eds|poly|auto to force a path.
- The stage-1 param choice (4 vs 3 vs 2) is INDEPENDENT of the stage-2 path
  choice; keep them as two separate decisions.

Note B2 interacts with the choice: the two stage-2 cost models pick different
optimal B2 (in the run, poly chose up to ~3x our B2 at equal B1). Decide B2
from the SELECTED path's model, not a shared one, or you mis-cost the other.

## Stage-2 selector: measurements (phase 3, 2026-12-11)

Build f5789c6 (+ the EDS B2 scaling below), -param 4, CUDA 12.9.  For each
(GPU, bits, B1) both stage-2 paths at their own default B2: EDS-BGS at
GMP-ECM's default (then 2x and 3x it), the polynomial stage 2 at its rule
(gpu_rule_b2).  Stage 2 timed over 1-2 whole memory batches from B1 1000
residues with stage 2 on [B1, B2] (so dF matches the real run); stage 1
timed at full occupancy at a small B1 and scaled linearly in B1 (checked:
A100 1000 bits 12.99 ms/curve at 3e6, 47.59 at 11e6).  Metric: expected time
per factor, curves(d) x (S1 + S2), each path's own table of expected curves
(EDS-BGS has no Brent-Suyama, so its table is its own), at B1's usual
factor size (1e6 p35, 3e6 p40, 11e6 p45, 43e6 p50, 110e6 p55, 260e6 p60).
Numbers: ratio EDS/poly, below 1 = EDS-BGS faster.  Script
gpu_dev/bench/s2_selector_grid.py, raw output
gpu_dev/bench/s2_selector_grid.txt.

EDS-BGS at GMP-ECM's default B2:

    GPU   bits   1e6   3e6   11e6  43e6  110e6 260e6
    A100   512   0.95  1.01  1.00  0.97  0.99  1.01
    A100  1000   0.97  0.97  0.96  1.00  1.03  1.03
    A100  2200   0.98  1.00  1.05  1.07  1.07  1.09
    A100  4096   1.01  1.04  1.10  1.12  1.11  1.16
    T4     512   0.86  0.92  0.90  0.93  0.95  0.93
    T4    1000   0.93  0.91  0.91  0.90  0.92  0.96
    T4    2200   0.92  0.96  0.98  0.99  1.02  1.06
    T4    4096   0.97  1.01  1.02  1.06  1.08   -   (poly: no plan in 5 min)

Where the polynomial stage 2 won, it won on B2, not speed: its default B2
was 2-3x EDS-BGS's, and at 2200-4096 bits stage 1 costs 5-10x EDS-BGS's
stage 2 per curve, so the larger B2 buys probability cheaply.  EDS-BGS's
stage 2 per curve stayed 2-3x faster than the polynomial one at equal or
smaller B2, and its time grows more slowly than B2 at large N (2200 bits,
B1 43e6, A100: 143, 181, 228 ms/curve at 1x, 2x, 3x the B2).

EDS-BGS at 2x / 3x GMP-ECM's default B2 (B1 3e6 up):

    GPU   bits   mult  3e6   11e6  43e6  110e6 260e6
    A100  1000   2x     -     -    0.95  1.00  1.05
    A100  1000   3x     -     -    0.95  1.00  1.05
    A100  2200   2x    0.95  0.98  0.98  1.00  1.03
    A100  2200   3x    0.92  0.95  0.94  0.98  1.00
    A100  4096   2x    0.99  1.03  1.02  1.04  1.09
    A100  4096   3x    0.97  1.00  0.98  1.02  1.06
    T4    2200   2x    0.91  0.93  0.91  0.96  0.99
    T4    2200   3x    0.87  0.90  0.88  0.94  0.95
    T4    4096   2x    0.94  0.96  0.98  1.01   -
    T4    4096   3x    0.93  0.93  0.94  0.99   -

The ratios were still falling at 3x for 2200-4096 bits.  At 1000 bits the
best multiple depended on B1 (2-3x at 43e6, 1x at 260e6).

Decision (user, 2026-12-11): scale EDS-BGS's default B2 on the GPU with N,
capped at 3x: gpu_eds_b2_mult in cudawrapper.c, 1x up to 600 bits, linear
in log(bits) to 3x at 2000 bits (1.85x at 1000), capped at 2^61 - 1
(EDS-BGS's limit).  Applies to -gpu's default EDS-BGS and to -gpu -eds,
and only where the GPU holds EDS-BGS with that B2 (checked once the GPU is
set up): forced -eds that the GPU cannot hold runs on the CPU at GMP-ECM's
default; the default path tries the larger B2, then GMP-ECM's, before
falling back to the polynomial stage 2.  Not to -cpustage2, -k, -maxmem,
-treefile, an explicit B2 or GMPECM_GPU_B2=cpu.  The selector stays: EDS-BGS wherever it
fits the GPU (B1 >= 1e6, or 1e5 up to 1000 bits), else the polynomial
stage 2.  Not done: a poly rule for the A100's large-B1 corner (4096 bits,
B1 >= 1.1e8, poly 2-6% faster even at 3x) -- one card's data, and the H200
(3.5x the memory, more favourable to poly) is unmeasured.  No
GMPECM_GPU_S2 variable: -eds and -noeds already force either path.

Validation of the final rule (build p9 = f5789c6 + gpu_eds_b2_mult, jobs
525081-525083 A100, 525085 T4, 2026-12-12; the polynomial stage 2's
numbers reused from the 1x grid: its B2 and code did not change).
EDS-BGS at its new default B2 against the polynomial stage 2, ratio as
above:

    GPU   bits   mult  1e6   3e6   11e6  43e6  110e6 260e6
    A100  1000   1.85  0.98  0.94  0.94  0.95  0.99  1.05
    A100  2200   3     0.93   (3e6-260e6: the 3x row above)
    A100  4096   3     0.95   (3e6-260e6: the 3x row above)
    T4    1000   1.85  0.91  0.89  0.87  0.86  0.91  0.92
    T4    2200   3     0.90   (3e6-260e6: the 3x row above)
    T4    4096   3     0.91   (3e6-110e6: the 3x row above)

On the T4 the rule improves on 1x everywhere (1000 bits at 1x: 0.93 0.91
0.91 0.90 0.92 0.96).  On the A100 at 1000 bits it improves on 1x (0.97
0.97 0.96 1.00 1.03 1.03) everywhere but B1 260e6, where 1.85x costs 2%
against 1x (1.05 vs 1.03) and the polynomial stage 2 is 5% faster.  With
the 4096-bit corner (B1 >= 1.1e8, 2-6%) these are the A100 cases where the
polynomial stage 2 wins; both are left to -noeds for now.  Overall, with
the rule: T4 EDS-BGS 1-14% faster from 512 to 4096 bits; A100 8% faster to
1% slower for B1 up to 4.3e7, 2% faster to 6% slower from 1.1e8.  Raw
output appended to gpu_dev/bench/s2_selector_grid.txt.

## The handoff, concretely (cudawrapper.c)

Stage 1 (replace the single ladder call):
    if (param == 4)   youpi = gpu_edw_run_stage1 (factors, array_found, skip,
                                 n, s, xE, yE, d, nb_curves, firstsigma, ...);
    else              youpi = gpu_ecm_stage1 (factors, array_found, n, ...);
After it, `factors[i]` is the Montgomery x for both. Then per curve:
    if (param == 4) get_curve_from_param4 (cf, A_i, x0, sigma_i, N);  /* A */
    else            A_from_sigma (A_i, CURVE_SIGMA (i), N);
    /* EDS path: */  mpres_set_z (P.x, factors[i]); mpres_set_ui (P.y, 1);
                     mpres_set_z (P.A, A_i);
                     montgomery_to_weierstrass (cf, P.x, P.y, P.A, modulus);
    /* poly path: */ feed factors[i] and A_i directly (Montgomery form).
(montgomery_to_weierstrass needs only x and A; P.y is a placeholder, as
today. EDS uses psi_2 = 2y, so the y-sign the conversion picks is immaterial.)

## Things to get right

- Default stage-1 selection. With `-gpu` and no `-param`, pick param 4 where
  it runs (his gpu_edw_max_bits ~24572; warp_max_bits for the arithmetic),
  else param 3, else param 2.
- Fit/memory for EDS. gpu_eds_check / ed_fit size the EDS batch from free
  memory and must run on the param-4 residues too. Re-check curves-per-batch
  at 512, 2200, 4096 bits with param 4.
- Fit/memory for poly. His poly stage 2 nearly fills a 143 GiB H200; its dF
  fit test must subtract the stage-1 kernels' and the curve batch's memory
  already resident, or it will OOM at the largest sizes. This is the main new
  failure mode; test at 512 bits big B2 (his peak was 135 GiB there).
- Incomplete Edwards addition. His formulas are not complete: an exceptional
  case (~1/p per step) silently loses that p for that curve. Pre-existing in
  his stage 1; note it, don't let it mask an EDS bug in the equality tests.
- Probability/reporting. Param 4's factors/hour uses his measured smoothness
  constant 1.268 (gpu_dev/curves/REPORT.md), not a derived one. The EDS
  planner and D choice do not depend on it.
- Save/resume. Param-4 save lines carry PARAM=4 and the Montgomery x; a
  resumed stage 1 from B1done < B1 runs on the param-2 ladder (his note).
  Both stage-2 paths read the Montgomery x the same way.

## Testing (reuse the EDS harness, add a poly-path leg)

1. Build for sm75+sm80+sm90 (one binary). Confirm it STILL builds for the T4
   (the cp.async guard works; poly path compiled out or gated at sm75).
2. test.gpuecm and test.eds pass on T4, A100, H200.
3. Stage-1 equality: GPU param-4 residues == CPU `-param 4 -sigma 4:k` (his
   check), a few N and sigmas.
4. EDS equality unchanged: GPU EDS product == CPU EDS product at
   GMPECM_EDS_MP_LG, now with param-4 curves as the stage-1 input.
5. Stage-2 selector: GMPECM_GPU_S2=eds and =poly both find a planted factor
   on the same N; =auto picks EDS on the T4 and poly on the H200.
6. End-to-end factor: plant a factor, `-gpu` (param 4 + auto stage 2) finds
   it; same factor as `-gpu -noeds` and as the CPU.
7. Speed: the e6/an harness at 512-4096 bits, p40/p50/p60, per GPU. Expect
   param4+auto to match the better of the two stage-2 paths on each card:
   ~his numbers on the H200, ~our EDS numbers on the T4, the crossover on the
   A100 (measure where it lands).

## Sequencing

1. Port the Edwards stage-1 layer + Makefile.am; build param 4 with our
   EXISTING tree (EDS stage 2 only), pass stage-1 equality (3). Isolates the
   port from both the handoff and the poly path.
2. Wire the param-4 -> EDS handoff (get_curve_from_param4) and default
   stage-1 selection; pass (4), (6) with GMPECM_GPU_S2=eds. This alone lifts
   every GPU via the stage-1 gains and is a shippable milestone.
3. Port his polynomial stage 2 under new names (gpu_s2rns.cu etc.), with the
   cp.async arch guard; wire the stage-2 selector and the poly fit/cost
   tests. Pass (5).
4. Multi-GPU build and tests (1), (2); benchmark (7); write the crossover
   numbers (which GPU/size picks which path) into eds_plan.md.

Risk/size: ~3900 lines for the stage-1 layer (mostly verbatim) + ~150 lines
of hand-integrated stage-1 dispatch/handoff, as before; PLUS the polynomial
stage 2 (his gpu_rns rewrite + gpu_roots*/gpu_s2poly*/gpu_polyalg*, renamed
and arch-guarded) and the stage-2 selector -- the genuinely new work. The
hard parts are (a) making two gpu_rns kernel sets coexist without symbol
clashes and (b) the cp.async guard for the T4 build. No change to the EDS
planner, cost model, or our gpu_rns.cu. Phase 2 is a valid stopping point if
the poly port is deferred.
