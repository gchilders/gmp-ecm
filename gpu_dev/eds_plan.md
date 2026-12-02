# EDS-BGS stage 2: test, merge, GPU port

Plan for bringing the EDS-BGS stage 2 of MakerOfDopamine/gmp-ecm (branch
eds-stage2, option `-eds`) into gpu-stage1-dynamic, then porting it to the GPU
behind `-gpu -eds`, and making it the default only if it wins.

## What their branch contains

eds-stage2 is our 15188ce plus 89 commits (BigNumberGuy, 2026-11-29 to 12-02),
+107k lines in 470 files, of which ~81k lines are benchmark and result dumps
(gpu_dev/bench/results, eds_research/*_out, ...). Two separable parts:

1. **EDS-BGS, CPU only** (b78e80c, plus docs ba84a16, 05c94d4, 41d5a94,
   2b6b71d and scripts a6c9171): eds2.c (2277 lines), test_eds.c, test.eds,
   ~60 lines of plumbing in ecm.c, main.c, factor.c, ecm-impl.h, ecm.h.in
   (new `eds` field in `ecm_params`, new argument to `ecm()`). It does not
   depend on anything else in their branch.
2. **A GPU performance campaign** (the other ~80 commits): `-param 4`
   (twisted Edwards, Z/6 torsion, edwards.c + gpu_edw*) made the `-gpu`
   default; `-param 1/2` GPU kernels; a new default B2 rule for the GPU;
   special-form stage 1 for 2^n +/- 1; RNS rewrites (fused convolutions,
   four-step columns, twisted transforms lifting the dF limit); solo/team roots
   kernels; solo stage 1 to L = 32. Their claims: stage 2 3.82 -> 4.32
   curves/s on their bench, `-param 4` x1.145 factors/hour over `-param 2`.

Trial merges (scratch clone, not the repo):
- whole branch: one conflict, ecm.c, the Hessian comment (our 47a84ea and
  their 32ac138 are the same fix);
- EDS commit alone (cherry-pick b78e80c): one conflict, Makefile.am (their
  hunk also adds edwards.c; take only `eds2.c`).

**Scope.** This plan covers part 1 and the GPU port. Part 2 changes
`-gpu` defaults (curve family, B2, sigma format `4:k`) that the turing
production chains (hcngpu, aliqgpu, nrrecm, factory) run on, so it should be
evaluated as its own track, by A/B on one GPU, before any of it is merged.

Known gaps in their EDS work: no human review; the eds2.c header cites
`gpu_dev/research/r2_elliptic_chirp/` and an independent review there as the
"sources of truth", which are not in their repository; measured on one
machine; uses `__int128` (needs a configure guard for 32-bit / MSVC).

## Phase 1: test their EDS on the CPU (before merging)

Build a scratch tree = our tip + cherry-picked EDS commits.

1. **Builds.** Linux (gcc, OpenMP on/off), macOS (clang; needs the resume.c
   endian fallback for `__APPLE__`, a separate small commit), `--enable-gpu`
   build on NRP. `make check` must still pass unchanged (test.ecm, test.pm1,
   test.pp1, test.gpuecm).
2. **Their tests.** `test.eds`, `./test_eds 1` (full, not `quick`).
3. **Algebra.** The identities I1, I2, I3 and psi vs x(kQ) passed 2,872
   independent checks in a Python model during the evaluation (eds_check.py,
   to be added to gpu_dev/). Run the same checks against eds2.c's own
   `psi_single`, `prog` and `shift` through test_eds hooks.
4. **Differential sweep (the main test).** Small N = p10..p12 * p40, random
   curves of `-param 0..3` and the torsion families, B1 = 1e3..1e4,
   B2 = 1e6..1e8, ~10^4 curves. With S = 1 (`-power 1`) the standard stage 2
   and `-eds` cover the same primes, and `-eds` covers every unit in range as
   well, so: every curve where the standard stage 2 finds p must find p with
   `-eds`; each extra `-eds` find must have ord(Q mod p) a unit in
   [B2min, B2] (check with PARI `ellorder`). Any miss is a bug.
5. **Failure paths.** Factor revealed by an inversion mid-build (their review
   case 138), gcd = N, `-edsD` with bad D, B2min > 1, B2 below one giant step,
   `-resume` of a save file with `-eds`, `-maxmem` limits, threads 1/8/64.
6. **Performance, our hardware.** turing CPU node: `-eds` vs default stage 2
   at their table's points (c120, c200, c300; B1 1e6, 1e7, 1e8; default B2 and
   5-35x B2), time and memory. Target: reproduce their 5-15% (equal B2) within
   noise. Also the hybrid they propose: GPU stage 1 `-save`, CPU
   `-resume -eds`, in factors/hour against `-gpu` with GPU stage 2.

Exit: all of the above pass, or the misses are understood and fixed upstream
with them.

### Phase 1 results (2026-12-02)

Scratch tree: 15188ce + 47a84ea + their 5 EDS commits (Makefile.am resolved
to eds2.c only).

- **Builds and tests.** macOS clang (with the endian workaround), Linux
  gcc 11 with and without OpenMP, `--enable-gpu=89` (CUDA 12.8; compiled,
  not run). `test.eds` (1 and 16 threads), `test_eds 1` (130 tests, 0
  failures) and `make check` (5/5) pass on macOS and Linux.
- **Differential sweep, 6,000 curves.** W: Weierstrass, B1 = 1, primes
  1e6-3e8, B2 ranges with B2min up to 2e7. M: Montgomery `-A -x0`,
  B1 = 1000/3000, primes 1e9-3e11, B2 1e6-2e8. 30% with forced `-edsD`
  (D = 30 ... 510510). The oracle: o = ord(Q mod p) of the stage-1 point
  (Python, BSGS). `-eds` must find p if some unit (mod D) in the range it
  prints is a multiple of o. **5,877 predicted finds, 5,877 found, 0
  misses.** Extra `-eds` finds: o not a unit mod D, caught by a psi_{jD}
  (672, mostly W at B1 = 1), or o just above the printed range (3). Finds by
  `-power 1` and not by `-eds`: o not a unit (75, W only), or o in
  1.004-1.29 x the nominal B2 (50), i.e. GMP-ECM's effective B2' > B2.
- **Curve families** (60 curves each, B1 1000, B2 5e6, `-power 1` vs
  `-eds`): `-param 0-3`, `-torsion` Z5, Z7, Z9, Z10, Z2xZ8, Z3xZ3, Z3xZ6,
  Z4xZ4 all equal, except one curve in each of Z10 and Z3xZ3 that only
  `-power 1` finds. Both are chance hits that `-power 1` also loses at
  B2 = 5.1e6.
- **Resume.** `-resume` with `-eds` gives the same result as `-power 1`
  on every line (60-line save file).
- **Option handling.** Bad `-edsD` values are refused, with rc 1, but with
  the misleading "report internal errors" line. `-eds` silently ignores
  `-power`, `-dickson`, `-k`, `-treefile`, `-no-ntt`, and also `-pm1` and
  `-pp1`, which still run their own stage 2: these should warn. A forced
  small D is accepted, and slow (`-edsD 6` at B2 1e6: 5.4 s vs 20 ms).
- **Timing, stage 2 alone** (NRP CPU pod, gcc 11, untuned, one thread,
  N = p*q, `-param 3`; `-eds` run at the `-power 1` run's B2'):

  | N | B2' | default | -power 1 | -eds | vs -power 1 | vs default | RSS -power 1 / -eds |
  |---|---|---|---|---|---|---|---|
  | c200 | 1.44e11 | 21.5 s | 15.3 s | 5.2 s | 2.9x | 4.1x | 372 / 311 MB |
  | c200 | 1.16e12 | 106.8 s | 53.5 s | 15.2 s | 3.5x | 7.0x | 711 / 564 MB |
  | c200 | 1.27e13 | 370.3 s | 204.9 s | 55.3 s | 3.7x | 6.7x | 2823 / 2089 MB |
  | c300 | 1.44e11 | 35.6 s | 25.7 s | 9.4 s | 2.7x | 3.8x | 503 / 408 MB |
  | c300 | 1.16e12 | 179.5 s | 93.4 s | 26.2 s | 3.6x | 6.9x | 955 / 756 MB |
  | c300 | 1.27e13 | 658.5 s | 407.8 s | 101.2 s | 4.0x | 6.5x | 3783 / 2778 MB |

  This matches their equal-coverage table (2.9-4.2x over `-power 1`). With 16
  OpenMP threads (c300, 1.16e12), `-eds` takes 5.8 s wall (57.9 s CPU), and
  `-power 1` 119 s wall: GMP-ECM's stage 2 barely uses the threads.
- **Not done yet:** GPU runtime (test.gpuecm with the EDS plumbing), and the
  hybrid (GPU stage 1 to CPU `-eds`) in factors/hour. Both are in Phase 2.
  The hybrid needs only `cudawrapper.c:705` (the per-curve CPU stage 2 in
  `gpu_ecm`) to call `eds_stage2` when `-eds` is given.

## Phase 2: merge

1. Cherry-pick (authorship kept) b78e80c, ba84a16, 05c94d4, 41d5a94, 2b6b71d.
   Resolve Makefile.am to add only eds2.c. Leave out 32ac138 (we have it).
   Decide on a6c9171 (eds_research scripts and 1.2 MB of results): take the
   scripts that test.eds and README.research refer to, leave the dumps.
2. Fix references: README.research and eds2.c point at
   `gpu_dev/research/...` paths that do not exist; point them at what is in
   the tree or ask the authors for the missing review.
3. `-gpu -eds` today would silently run the GPU polynomial stage 2. Until
   Phase 3 lands, make it an error (or run CPU EDS per curve after GPU
   stage 1, which is the hybrid of Phase 1.6; pick by its numbers).
4. configure: guard `__int128`; macOS endian fallback (separate commit).
5. Commit as a short series; push only when asked.

### Phase 2 results (2026-12-02)

Done: their EDS commits cherry-picked (authorship kept, a6c9171 included,
since README.research cites it); paths in eds2.c, README and test.eds point
at eds_research/; `__int128` removed (the window sum c is range-checked in
double precision, then summed exactly in 64 bits); `-gpu -eds` runs GPU
stage 1 and CPU EDS-BGS per curve (cudawrapper.c); `-eds` with `-pm1`/`-pp1`
is an error, ignored stage-2 options warn, a bad `-edsD` is a user error;
resume.c builds on macOS (OSByteOrder.h).

Turing T4 (job 522457, sm_75, 16 cores): `test.eds`, `test_eds 1` (130/130),
`test.gpuecm` pass. Plumbing: 32 curves (c120 with a planted p15, B1 5e4,
sigma 3:1010-1041): `-gpu -eds` finds stage 2 factors on exactly the 10
curves CPU `-eds` finds with the same sigmas, and `-gpu -power 1` and `-gpu`
on the same 10. (In a batch where any curve finds a factor in stage 1,
GPU ECM skips stage 2 for the whole batch, with or without `-eds`.)

Hybrid throughput, c200 (N = p100 q100), B1 = 1e6, T4: GPU stage 1 7.59 ms
per curve (10,240 curves); GPU polynomial stage 2 11.6 / 21.5 / 54.4 ms per
curve at the default / 3x / 10x B2; CPU EDS (one Cascade Lake core) 0.43 /
0.65 / 1.14 s per curve. Expected time per p50 factor, from GMP-ECM's
expected curves (-v):

| setup | p50 time | vs `-gpu` |
|---|---|---|
| `-gpu`, default B2 (best GPU-only) | 31,600 s | 1 |
| `-gpu`, 3x / 10x B2 | 36,200 / 58,100 s | 0.87 / 0.54 |
| `-gpu -eds`, default B2, 8 / 16 / 32 cores | 98,000 / 49,000 / 24,500 s | 0.32 / 0.64 / 1.29 |
| `-gpu -eds`, default B2, 56 cores (GPU-bound) | 13,900 s | 2.28 |
| `-gpu -eds`, 3x B2, 85 cores (GPU-bound) | 10,700 s | 2.95 |
| `-gpu -eds`, 10x B2, 150 cores (GPU-bound) | 8,200 s | 3.85 |

So the hybrid breaks even at ~25 cores per T4 (more for faster GPUs). A
Turing T4 node has 8 per GPU, so there it is 3x slower than `-gpu`. It pays
only where CPU cores are plentiful.

Target for Phase 3: on this T4 at c200 / B1 1e6, a GPU EDS stage 2 at the
default B2 beats our polynomial stage 2 if it takes under 9.7 ms per curve
(vs 11.6 ms; S = 1 costs 10% in success probability). At the CPU's 3.5x
speedup over `-power 1` it would take ~3.3 ms, i.e. 1.57x the factors per
hour of `-gpu`. Raising B2 does not pay on the GPU, because stage 1 is
already cheap there.

## Phase 3: GPU EDS-BGS (behind `-gpu -eds`)

### Why it can pay on the GPU

Our polynomial stage 2 spends 42-62% of large-N time in the roots and most of
the rest in product trees, PrerevertDivision and the transposed evaluation.
EDS-BGS has no product tree, no division and no multipoint evaluation:
progressions of psi values (I2, 8-15 mulmods per term), a sumset build of
Theta_Z on a home window (I4: one shift per +-t pair of each summand), then
the final shift, which is middle products of length n + M - 1 (I3), and a
product of the outputs. Both main pieces are things we already have on the
GPU: Z/N progressions (gpu_roots solo/team kernels) and RNS/NTT convolutions
with a transposed (middle) product (gpu_rns, gpu_poly_tpeval). It loses the
Brent-Suyama extension, which their B2 table makes up with larger B2.

### Mapping

| EDS step | eds2.c | GPU building block |
|---|---|---|
| Stage-1 hand-off: Montgomery x -> Weierstrass (x, y, a) | montgomery_to_weierstrass | one batched inversion per batch (Montgomery trick across curves), new small kernel |
| psi_1..psi_5, psi_D, psi_2D, psi_3D, IF table | eds_curve_setup, psi_single, make_IF | per-curve Z/N kernel; IF needs a prefix product + one inversion |
| Progressions s(j) = psi_{e+jD} (I2) | prog_proj, prog_chains | projective form first (15 mul/term, one inversion per sequence, no per-step inversions); one progression per thread or per team, same shapes as the roots kernels |
| Shift (I3): diag . Toeplitz . diag | shift, middle_product | gpu_rns: to RNS, NTT, pointwise, inverse, to Z/N, middle coefficients only (the tpeval path) |
| Build Theta_Z (I4) | build_home | sequence of shifts per summand; batch over curves |
| Final shift in NTT-length blocks | final_shift | the bulk of the work: kernel sequence + middle product per block, accumulate the product of outputs on the GPU |
| Product, gcd | eds_stage2 | existing product kernel; gcd on the CPU |
| Parameters D, l, K | eds_best_D, eds_choose_l, eds_mem | port the cost model with GPU constants; sub-batch by free memory as gpu_s2poly does |

### Failure handling

eds2.c continues modulo the cofactor when an inversion reveals a factor
(`eds_dead_t`). On the GPU, flag the curve (non-invertible element seen),
finish the batch, and rerun just that curve with CPU `-eds`. These are rare,
and the CPU result is the reference anyway.

### Memory

Estimated per curve (from eds2.c's memory model during the evaluation;
build / final shift): c200: 0.12 / 0.39 GB at B2 1e12, 0.51 / 1.56 GB at 1e13; c300:
0.18 / 0.58 GB at 1e12, 0.77 / 2.33 GB at 1e13. That is several times our
polynomial stage 2 at the same B2 (its model: (l + 19) dF NL words + 11 P 2 dF
RNS words), so batches are smaller and the final-shift block length l is the
knob: a shorter l trades memory for more blocks. Step 1 of the port is a GPU
memory model checked against cudaMemGetInfo.

### Milestones

| | Work | Done when |
|---|---|---|
| E0 | Reference hooks: eds2.c prints its final product at -v (like "Product of G(f_i)") and exposes D, window, l; a fixed-parameter mode so CPU and GPU can be compared bit for bit | products reproducible on the CPU across thread counts |
| E1 | Hand-off and setup on the GPU (Weierstrass conversion, psi table, IF) | per-curve values equal to eds2.c for a batch of 32+ curves at 300-4000 bits |
| E2 | Progressions on the GPU (projective), shapes timed like the roots kernels | sequences equal to prog() for all curves; time per term vs the roots' Edwards additions |
| E3 | Shift as an RNS middle product | shift() outputs equal; covers lengths past one NTT prime limit (twisted transforms if we take them) |
| E4 | Build + final shift end to end, `-gpu -eds` in cudawrapper.c, memory fitting | final products equal to CPU `-eds` for all curves at 300, 600, 1000, 2200, 4096, 16K bits; same factors; test.gpuecm cases (planted p in stage 2) |
| E5 | Performance: batching, streams, block length l, D choice | measured below |
| E6 | Default decision | criteria below |

### Measurements and default criteria

Measure factors per hour (curves/s x per-curve success probability at the
chosen B1, B2; their tlevel.py method, checked against our own count) for
`-gpu` (polynomial stage 2, our defaults) vs `-gpu -eds` (its own B2 rule),
on a 4090 and an A10 (and the GTX 1080 for the pre-7.0 path), at 500, 1000,
2000, 4096, 8K, 16K, 32K bits, B1 1e5 to 1e8.

Make `-eds` the `-gpu` default for a size range only if, there:
- factors/hour is at least ~5% better at every tested point of the range, and
  never worse beyond noise;
- it fits the same GPUs at the default B1 table (no size loses GPU stage 2
  for memory);
- E4's equality and test.gpuecm pass on all GPU families we build for.

Elsewhere the polynomial stage 2 stays the default (and BSGS above 98,300
bits). `-noeds` (or `-gpupoly`) keeps the old path selectable.

## Order of work

Phase 1 (CPU tests, can run on turing CPU nodes and the Mac) -> Phase 2 merge
-> E0-E4 (correctness first, on NRP) -> E5-E6. In parallel and separate: the
A/B of their GPU campaign (part 2) against our tip, item by item, to decide
what else to take.
