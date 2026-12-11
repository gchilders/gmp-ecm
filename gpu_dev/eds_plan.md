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

### Design (2026-12-02)

**Shape.** One batch of curves on one N, as in our GPU stage 1. Every step
of eds2.c is either
- elementwise over (curve, element), e.g. ker = A[i+n] IA[i], u = T R^-1, the
  shift's out *= P;
- sequential per curve: the progression recurrence, prefix products and the
  psi_single ladder. These run in parallel over curves and independent
  instances, as stage 1 does;
- a batched inversion; or
- a middle product.

The host drives a fixed kernel sequence that mirrors eds_stage2. Its control
flow (D, summands, windows, lengths, start indices) is the same for all curves.

**Files.**
- gpu_eds.cu and gpu_eds.h, with a kernel set on the gpu_mont.cuh groups
  (shape tables as in gpu_roots: L limbs x TPI lanes).
- Vectors are curve-major: number i of curve c at (c S + i) NW words, below
  2N, in Montgomery form for R_g = 2^(32 NW). That is the layout gpu_rns_conv
  takes (pair j at A + j SA).
- Entry point: `gpu_eds_stage2 (N, curves (x, y, a), B2min, B2, plan,
  out: per-curve product or flag)`, called from cudawrapper.c in place of
  the per-curve CPU loop.

**Values are exact; only scaling is free.** prog() returns exact psi_k
(projective or chains, any start scheme), the build's shift is exact (it
multiplies in 1/psi_{-c} and the raw one), and the final shift's outputs are
the exact middle products of u_k = T_k / R_k with ker. So the GPU can generate
sequences however it likes, for example continuing a block's sequence from
the previous block instead of restarting with 4 psi_singles. It must then
reproduce, per curve:

  P = prod_{home m} Theta_Z((2m+1)h) * prod_{final m} y_m,

where y_m is the true value of the final-shift output (eds2.c's raw convolution
carries one extra R_cpu per output). E0 prints this P. It does not depend on
l, threads, mode or representation, so CPU and GPU compare bit for bit for
the same D, m0 and m1.

**Inversions.** A single host mpz_invert per batched inversion, through a
product tree over all curves x elements, as in rt_vec_kernel / rt_finish.
- Projective progressions invert numerators and denominators in one tree:
  out = n/d and IA = d/n. That is one tree per block, not two.
- get_coef (1/psi_s), 1/psi_{-c} and 1/(2y) go in one tree per call across
  curves.
- On failure (gcd > 1 at the root), the host scans per curve, as rt_finish
  does. Curves whose element is non-invertible are flagged, the rest go on,
  and flagged curves are rerun with CPU `-eds`. A non-invertible psi_k means
  kQ = O mod p, so this is usually a find; the CPU rerun reports it the same
  way eds2.c does (inv_robust).

**psi_single.** The 8-term double-and-add ladder, about 48 mulmods per bit,
uniform in k. One kernel takes a list of indices k_j for all curves (grid
curve x j, curve fastest, so a warp shares k_j). get_coef's psi_s, psi_2s and
psi_3s and progression starts are batched into one call where the order
allows. 445k of the 777k build mulmods at c200 are psi_singles (728 calls),
so cache the coefficients across shifts as eds2.c does (cstep table).

**Progressions.** Projective (15 mul/term), one lane group per (curve,
sequence); parallelism comes from the curves (thousands per batch). The final
shift needs one sequence of K + 2n terms per curve, made block by block and
continued across blocks. Chains (8 mul/term) need an inversion per step,
i.e. a host round trip per term, so they are out.

**Middle products.**
- gpu_rns_conv with output window [n-1, n-1+Mb) and cyclic length l. That is
  eds2.c's wrap layout: the lower n-1 outputs absorb the wrap.
- The final shift prepares u's transform once per curve (gpu_rns_prep, one
  per pair) and reuses it for every block.
- Inputs are Montgomery xR_g and yR_g, so outputs carry R_g^2. One
  Montgomery multiply by 1 brings them back to R_g (or the extra R_g is
  folded into the next product and counted).
- Build shifts are short (lengths <= build_max_len(D)). They are batched
  over curves the same way.

**Hand-off.** Done on the host with mpz, one inversion per curve (about 1 us at
c200, negligible): Montgomery (x, A) -> Weierstrass (x, y, a), as
montgomery_to_weierstrass does. The GPU computes b, psi_2..psi_5 and 1/(2y)
(batched), then the IF table: projective prog of length phi, prefix
product.

**Memory and plan.**
- Per curve in the final shift:
  - A and IA windows: 2 (Mb + 2n - 1) NW words;
  - ker: Mb + n - 1;
  - y: Mb;
  - u's transform: P l words;
  - the conv scratch.
- At c200, D = 30030 (n = 5760), l = 2^14: about 10 MB per curve, so about
  1500 curves per T4. Sub-batch the curves to fit cudaMemGetInfo.
- E4 uses the CPU plan (exported by E0) so products compare.
- E5 fits a GPU cost model. Smaller D (2310, n = 480) cuts memory about 12x
  and makes psi_singles a smaller share, at the cost of more giant steps.
  Compare at equal B2 coverage.

### Milestones

| | Work | Done when |
|---|---|---|
| E0 | Reference hooks: eds2.c prints its final product at -v (like "Product of G(f_i)") and exposes D, window, l; a fixed-parameter mode so CPU and GPU can be compared bit for bit | products reproducible on the CPU across thread counts |
| E1 | Hand-off and setup on the GPU (Weierstrass conversion, psi table, IF) | per-curve values equal to eds2.c for a batch of 32+ curves at 300-4000 bits |
| E2 | Progressions on the GPU (projective), shapes timed like the roots kernels | sequences equal to prog() for all curves; time per term vs the roots' Edwards additions |
| E3 | Shift as an RNS middle product | shift() outputs equal; covers lengths past one NTT prime limit (twisted transforms if we take them) |
| E4 | Build + final shift end to end, `-gpu -eds` in cudawrapper.c, memory fitting | final products equal to CPU `-eds` for all curves at 300, 600, 1000, 2200, 4096, 16K bits; same factors; test.gpuecm cases (planted p in stage 2) |
| E5 | Performance: batching, streams, block length l, D choice | measured below |
| E6 | Default decision | criteria below; done 2026-12-03 (default for B1 >= 1e6, or 1e5 up to 1000 bits) |

### E0 (2026-12-02)

- `eds_plan()` (exported; eds_plan_t in ecm-impl.h) is now eds_stage2's
  planning: D, phi, zmax, m0, m1, kn, l, lb, the model's t_mul, cost and
  memory. ECM_EDS_LOGL and the l >= phi + 2 rule are applied inside it.
- At -v -v -v (OUTPUT_RESVERBOSE), eds_stage2 prints `EDS product (D=...,
  m=m0..m1): P`, the representation-free product above. It prints only when no
  inversion revealed a factor.
- Checked on c200, sigma 3:12345, B1 1e5, B2 1e10, D = 71610: P is the same
  for 1 and 4 threads, chains and projective, ECM_EDS_CHAIN=7, and l = 2^15
  vs 2^16. With sigma 0:12345, P is the same under -mpzmod, -modmuln and
  -redc. test.eds passes and test_eds passes 130/130.

### E1 (2026-12-02, T4, job 522550)

- gpu_eds.cu and gpu_eds.h cover:
  - curve setup (b, psi_2..psi_5, 1/(2y));
  - psi_single for a list of indices (warp-shared k);
  - projective progressions: one inversion tree for the denominators and,
    when inverses are wanted, the numerators;
  - get_coef, cached per step;
  - the R_k table: prog plus a prefix product;
  - the batched inversion with dead-curve marking.
- Narrow groups only for now: L in {1, 2, 3, 4, 5, 6, 8}, TPI <= 32, i.e. N up
  to about 8188 bits.
- gpu_dev/eds_test.cu against eds2.c (through gpu_dev/eds_ref.c):
  - 120 to 8000 bits;
  - 37 curves, with shape overrides at c200;
  - a y = 0 curve marked dead while the others stay right;
  - progressions compared with chains and projective modes;
  - 1,960,514 values equal, 0 failures.
- First speed at c200 (8 x 3 limbs, 1024 curves):
  - psi_single runs at about 6e8 mulmod/s;
  - the progression takes 31 ns per term per curve, about 3.5e8 mulmod/s.
  - Stage 1 manages about 1.7e9 mulmod/s on the same GPU. The gap is because
    one sequence per curve leaves the GPU under-occupied, and psi_single's
    24 L-limb arrays create register pressure. Both are E2/E5 work.
- The bench at 4096 curves x 20000 terms ran out of memory. That is the test's
  size choice, not a bug.

### E2 (2026-12-02, T4, jobs 522559-522574)

- **Chains.** A progression is split into Ch chains per curve, enough
  instances for two full loads of the GPU, each at least 64 terms. The 4
  start terms of every chain come from 4 coarse progressions of step
  Lc step (recursively), as eds2.c's chains mode does. Values stay exact.
- **Interleaved storage.** Term t of chain h is stored at t Ch + h, so a
  warp's instances load and store neighbouring numbers.
  - Before this, the recurrence ran at about 19 ns/term whatever the thread
    layout: it was memory-bound, with scattered accesses.
  - Inversion and elementwise products work in that order. The last
    product reads it back into natural order (ed_opd lc/ch).
  - Unused places hold 1/1.
- **Recurrence registers.** 10 numbers live instead of 15: s_{i-4}, A and B
  are read from memory. 11 products per term.
- **Kernels.**
  - Solo kernels (one thread per curve, even L 4..24) and narrow L 7, 10, 11
    were added.
  - Each family has its own threads per curve over the same n-limb numbers:
    vector ops 2, psi_single 1, recurrences 2 where those kernels exist.
    GMPECM_EDS_SHAPE_{VEC,PSI,REC} override for development.
  - At c200 the solo psi kernel spills heavily but is still the fastest.
- **Other changes.**
  - psi_single squares only psi_{k-2} .. psi_{k+3}: 6 squarings per bit,
    not 8.
  - GMPECM_EDS_PROF prints time per kind of work.
- **Correctness.** eds_test: 22,403,233 values equal to eds2.c, 0 failures.
  This covers chained progressions up to 20000 terms, a last chain shorter
  than 4, forced chain counts, and solo and narrow shapes.
- **Speed (T4, whole progressions with inversion, per term per curve):**

  | bits | shape (vec / psi / rec) | ns/term | recurrence alone | psi_single rate |
  |---|---|---|---|---|
  | 300 | 2x5 / 1x10 / 2x5 | 6.4 | 3.2 ns | 7.5e9 mulmod/s |
  | 665 | 2x11 / 1x22 / 2x11 | 28.1 (was 38-46) | 12.2 ns (was 19-20) | 8.4e8 |
  | 1000 | 4x8 | 56.6 | 23 ns | 5.5e8 |
  | 2000 | 8x8 | 209 | 90 ns | 1.3e8 |

  - The bench's progressions are short (about 2800 terms at c200), so psi
    starts and coefficients are about a third of the c200 figure. The final
    shift's long, block-continued sequences will amortise them better.
  - Stage 1 reaches about 1.7e9 mulmod/s at c200, so the recurrence at about
    9e8 still has room.
  - Above 24 limbs only the narrow L <= 12 shapes exist. Their rate falls
    steeply (1000 and 2000 bits), which E5 should look at, e.g. solo or
    2-thread kernels at L 16-32.

### E3 (2026-12-02, T4, jobs 522795 and 522797)

- **ed_mp**, the middle product: y[i] = sum_j u[j] ker[i + j], i < M.
  - It uses gpu_rns, created on first use with below_2n set. Numbers are
    repacked from n words to gpu_rns's NL words and back.
  - u is transformed once per curve batch (gpu_rns_prep). The kernel is
    convolved in blocks of Mb = lb - n1 + 1 outputs (gpu_rns_conv_prep,
    window from n1 - 1, cyclic length lb >= n1 + Mb - 1), so the wrap falls
    in the discarded low outputs. That is eds2.c's layout.
  - lb is the smallest power of two >= n1 + M - 1, capped by gpu_rns's limit
    (2^18 here). Curves go in batches sized by GMPECM_EDS_CONV_MB (1 GB by
    default).
  - Development overrides: GMPECM_EDS_MP_LG forces short blocks.
- **ed_shift** is eds2.c's shift() step by step, including both of its
  forms:
  - one sequence when c is a non-positive multiple of D, offset -c/D;
  - otherwise two sequences.
  - It returns -1 where eds2.c fails: c = 0, or a target on the grid.
- **Montgomery factors.** The convolution of two Montgomery inputs carries
  R^2. The extra R goes into 1/psi_{-c} through one multiply by the raw 1, so
  no separate pass is needed.
- **Correctness.** gpu_eds_shift is compared with eds2.c's shift() (through
  eds_ref_shift; the schoolbook middle product, since mpzspm is NULL) for:
  - the home window (n1 = 480, M = 1000);
  - a build-like shift (M = 1100, off the step-D grid);
  - two sequences (n1 = 100, M = 300);
  - D = 2310 with M < n1;
  - 300, 665, 1000 and 2000 bits, 16 curves;
  - forced short blocks (MP_LG 11 and 10) and curve batches (CONV_MB 1,
    21 curves).

  The test passes with 22,650,683 values equal and 0 failures.
- **Speed (c200, T4; one complete shift: sequences with inverses, kernel,
  middle product, final products):**

  | curves | D | n1 -> M | per curve | per output per curve |
  |---|---|---|---|---|
  | 256 | 30030 | 5760 -> 10625 | 1.57 ms | 148 ns |
  | 1024 | 2310 | 480 -> 15905 | 1.20 ms | 75 ns |

  - The middle products are 16-29% of the profile. Most of the time goes to
    the length n1 + M - 1 progressions (a, b and their inverses).
  - The final shift (E4) continues these sequences across blocks instead of
    rebuilding them, so it should cost less per output.
- **Memory.** A single shift holds all curves' full-length vectors at once.
  At c200 that is about 14 MB per curve for n1 + M = 16K, so 1024 curves at
  D = 30030 and 2048 at D = 2310 ran out of memory on the T4 (16 GB). E4's
  block-continued final shift and curve sub-batching against cudaMemGetInfo
  will fix this.

### E4 (2026-12-02, T4, jobs 522830 and 522840)

- **`-gpu -eds`** now runs stage 2 on the GPU. `-gpu -eds -cpustage2` keeps
  eds2.c on the CPU, one curve at a time.
  - cudawrapper.c converts every curve to Weierstrass form on the host,
    takes eds_plan's D and giant steps m0..m1, and calls
    `gpu_eds_stage2` (gpu_eds.h, a C interface). It then takes
    gcd(P, N) per curve.
  - Curves where the conversion finds a factor, curves the GPU marks dead,
    and everything when the GPU cannot run (N too large, no memory) go to
    the CPU loop.
  - At -v -v -v -v it prints the same "EDS product" lines as the CPU path.
- **gpu_eds.cu additions:**
  - ed_build_home and ed_get_home: build_home and get_home, with the
    mirror Theta_S[-x] = (-1)^n Theta_S[x] as a reversed operand.
  - ed_final: final_shift. u's transforms are made once (the new
    ed_mp_prep) and shared by all blocks; each block's sequence window
    keeps the last 2n - 1 terms of the previous one, as eds2.c does. The
    outputs' product goes into ACC through a prefix product.
  - ed_stage2: R_k table, build, home giant steps, final shift.
  - gpu_eds_stage2: curve batches sized from cudaMemGetInfo.
- **Transform length.** The GPU uses the plan's l, capped at 2^18
  (GMPECM_EDS_L overrides it). It halves l while the batch would not hold
  every curve, down to 2 phi. The product does not depend on l.
- **Memory model, numbers per curve:**
  - max(18 phi, 8 l + 12 phi), plus u's transforms (P l words);
  - plus twice GMPECM_EDS_CONV_MB, because gpu_rns keeps its scratch
    between calls.
  - Verbose runs print estimate vs measured peak: 12.3 GB vs 11.8 GB at
    c200, 12.2 vs 11.7 at D = 225330, 12.3 vs 11.9 at 2200 bits (T4,
    14.8 GB free).
  - The first version left out gpu_rns's transform scratch in the final
    shift's middle products and ran out of memory.
- **Correctness.** GPU products are equal to CPU `-eds` (-cpustage2) for
  32 curves at:
  - 300 bits, also with batches of 7 and forced short build blocks;
  - 600 bits;
  - c200 (D = 30030), also with l = 2^12, l = 2^18 with batches of 5, and
    1-thread recurrence and vector kernels;
  - 1000, 2200 and 4096 bits.

  The step 2 factors are also the same. (2^40-87)(2^521-1) with sigma
  3:1224, B1 4000, B2 2e5 finds 2^40-87 with curves 9, 27 and 28, as the
  BSGS and polynomial stage 2s do. test.gpuecm has both checks (the planted
  factor and the N300 products) and passes.
- **First speed (T4, full batches):**

  | N | B1, B2 | D, l | curves per batch | GPU per curve | CPU eds2.c per curve (CPU time) |
  |---|---|---|---|---|---|
  | c200 | 1e4, 1e9 | 30030, 2^14 | 517 | 6.2 ms | 1.73 s |
  | c200 | 1e4, 1e11 | 225330, 2^17 | 63 | 86.8 ms | - |
  | 2200 bits | 1e3, 1e9 | 30030, 2^14 | 159 | 35.6 ms | - |

  - c200 profile: psi_single 24%, middle products 24%, recurrences 15%,
    elementwise 13%, inversions 14%, alloc 5%.
  - Most psi_singles are progression starts: every block's ed_prog starts
    from scratch. Continuing the recurrence across blocks (the Design
    section) would remove them.
  - With the CPU's large D (225330), only 63 curves fit and the GPU is
    under-filled. E5 should choose D for the GPU (smaller D, more giant
    steps) and compare with the polynomial stage 2 at equal B2.
- **Not done:** sizes above the narrow kernels' 8188 bits fall back to the
  CPU. Development also needs to touch synced sources on turing before
  make (clock skew made one build keep a stale object).

### E5 (2026-12-03, T4, jobs 522851, 522853 and 522854)

- **Correctness.** GPU products and step 2 factors are still equal to CPU
  `-eds` at 300 bits, c200, 1000, 2200 and 4096 bits and for the planted
  factor. This holds with every E5 switch: other chain counts, the old
  starts, the pool on and off, and short batches (which share one gpu_rns).
- **Progression starts.** ed_prog used to start every chain from psi_singles
  (about 47 per progression). Now it starts 4 coarse chains with step
  Lc·step, whose terms are the fine chains' 4 starting terms, from 16
  psi_singles and one short recurrence. The coarse terms land in st's
  layout directly. At c200, psi_single calls drop from 87 to 45 per batch
  and the wall time from 65.2 s to 59.5 s (-9%).
  GMPECM_EDS_OLDSTARTS restores the old starts.
  - Continuing each block's chains into the next (the Design idea) would
    save the remaining psi_singles (now 10% of the time). It is not done:
    the gain is at most about 10%, and the final shift's windows would
    have to carry recurrence state.
- **Allocations and syncs.** 19 stream syncs before frees are gone.
  - A stream-ordered pool (cudaMallocFromPoolAsync from a pool of the
    gpu_eds's own, trimmed at phase boundaries)
    cut the profiled alloc/free time from 185 to 55 ms per batch. Yet the
    wall time went up: 59.3 and 60.9 s with the pool vs 53.0 and 53.5 s
    with cudaMalloc (c200, 10240 curves). So it is opt-in
    (GMPECM_EDS_POOL).
  - The profile now also reports "other": the time of a batch outside the
    timed kinds of work (setup, uploads, gpu_rns_create, and ed_trim). In
    the first batch it was 328 ms with the pool and 70 ms without, so the
    pool's trims (cudaMemPoolTrimTo after every summand and before the
    final shift, which give memory back to the driver) are the likely
    reason the pool loses.
  - gpu_rns_create used to run once per batch. One gpu_rns is now shared
    by all the batches of a run, which takes the c200 run from 53.0 and
    53.5 s to 51.3 and 52.2 s (about 3%; pool on: 59.9 s). "Other" is then
    68 ms in the first batch (which still creates the gpu_rns) and 18 ms
    in the next (job 522869).
- **D and l.** The CPU plan's D is the fastest of every D tried, on the GPU
  too, despite fewer curves per batch. Smaller D drowns in psi_singles and
  short middle products, larger D in memory (T4, wall time with the
  pool on, with the profiler on except where marked †; * = the CPU plan's
  D):

  | N, B1, B2, curves | D (curves per batch): Step 2 time |
  |---|---|
  | c200, 1e4, 1e9, 10240 | 2310 (7542): 536 s; 4290 (3772): 237 s; 10010 (1035): 94 s; **30030* (517): 59 s**; 72930 (235): 102 s† |
  | c200, 1e4, 1e11, 2048 | 30030 (517): 502 s; 72930 (235): 256 s; **225330* (63): 152 s**; 510510 (32): 172 s (also †) |
  | 2200 bits, 1e3, 1e9, 2560 | 2310 (2322): 916 s; 10010 (318): 141 s; **30030* (159): 87 s**; 72930 (72): 139 s† |

  The E4 guess (smaller D for occupancy) is wrong. The GPU keeps the
  CPU plan's D. For l (without the profiler, pool on), the plan's 2^14 at c200
  (59.3 and 60.9 s) beats 2^13 (73.0 s, with 801 curves per batch); 2^15 does not fit with full batches and is halved
  back to 2^14.
- **Against the polynomial GPU stage 2** (same B1 and B2 request; the
  polynomial stage 2 rounds B2 up; T4, per curve):

  | N | B1, B2 | EDS (D) | polynomial (its B2) | ratio |
  |---|---|---|---|---|
  | c200 | 1e4, 1e9 | 5.0 ms (30030) | 11.8 ms (1.04e9) | 2.3x |
  | c200 | 1e4, 1e11 | 67.2 ms (225330) | 211 ms (1.44e11) | 3.1x |
  | 2200 bits | 1e3, 1e9 | 30.1 ms (30030) | 68.4 ms (1.04e9) | 2.3x |

  Against E4, EDS per curve went from 6.2 to 5.0 ms, 86.8 to 67.2 ms and
  35.6 to 30.1 ms (-15 to -23%). At these points EDS-BGS stage 2 is 2-3x
  faster than the polynomial one, before counting the polynomial stage 2's
  larger B2. E6 has to weigh
  that at each size's default B1 and B2, in factors per hour.
- **Memory** (job 522866, peak nvidia-smi use sampled every 50 ms, T4 with
  14.8 GB free). The polynomial stage 2 works on a fixed small batch of
  curves, so its peak does not depend on the curve count. EDS sizes its
  batch to fill the card, so its per-curve cost is what matters:

  | N, B1, B2 | EDS per curve | EDS peak, 64 curves | EDS peak, full run | polynomial peak (any count) |
  |---|---|---|---|---|
  | c200, 1e4, 1e9 | about 23 MB | 1.8 GB | 12.2 GB (517 per batch) | 2.0 GB |
  | c200, 1e4, 1e11 | about 160 MB | 11.8 GB (63 per batch) | 12.1 GB | 2.5 GB |
  | 2200 bits, 1e3, 1e9 | about 75 MB | 5.2 GB | 12.3 GB (159 per batch) | 6.3 GB |

  EDS memory per curve grows with D (phi) and with N. At B2 1e11 one T4
  holds only 63 curves, and on a card with less memory EDS's batches get
  smaller and less efficient, while the polynomial stage 2 still fits. At
  64 curves (c200, 1e9) EDS still wins, 614 ms vs 740 ms. E6 must check
  speed at the batch size each target GPU allows, not only on a full T4.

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

### E6 (2026-12-03, T4, jobs 522894-522897)

Method:
- **Hardware.** Turing T4s only (1590 MHz). The 4090, A10 and 1080 were
  not tested.
- **Expected time.** Expected time to a p-digit factor =
  E(curves) × (t1 + t2).
- **Expected curves.** E(curves) comes from ecm's own table, via
  `gpu_dev/e6prob.c`:
  - param 3;
  - polynomial: dF, k and S as gpu_ecm picks them;
  - EDS: S = 1, B2 as given.
- **Stage 1 time t1.** Measured once per size at full curve count and
  scaled linearly in B1.
- **Stage 2 time t2.** Wall time per curve at B1 = 1000 (stage 2 does not
  depend on B1), minus a run without stage 2 at the same curve count.
- **Grid.**
  - N = 512, 661, 1000, 2200, 4096 and 8000 bits.
  - B1 = 1e5 to 1e8 (1e7 at most for 2200 and 4096 bits, 1e6 at most for
    8000 bits).
  - B2 = 0.3, 1, 3 and 10 × the default (1e8: 0.3, 1 and 3).
- **Results.** Every run finished. EDS cannot run at B1 1e8 with 3 × the
  default B2: phi is 264960, over the 262142 limit.

Ratio of EDS time to polynomial time per factor (below 1, EDS is faster).
Each cell shows two ratios:
- first, at the default B2 for both;
- then, each method at its best B2 from the grid.

Digit targets per B1: p40 (1e5), p40 (1e6), p45 (1e7), p55 (1e8). The
other targets in the same row give ratios within 0.02.

| N (bits) | B1 1e5 | B1 1e6 | B1 1e7 | B1 1e8 |
|---|---|---|---|---|
| 512 | 0.84 / 0.97 | 0.79 / 0.90 | 0.66 / 0.78 | 0.57 / 0.82 |
| 661 | 0.82 / 0.92 | 0.77 / 0.87 | 0.65 / 0.77 | 0.58 / 0.83 |
| 1000 | 0.92 / 0.92 | 0.86 / 0.82 | 0.75 / 0.79 | 0.71 / 0.84 |
| 2200 | 1.01 / 0.98 | 0.91 / 0.87 | 0.81 / 0.77 | - |
| 4096 | 1.01 / 1.04 | 0.94 / 0.89 | 0.83 / 0.75 | - |
| 8000 | 1.01 / 1.02 | 0.81 / 0.75 | - | - |

Observations:
- **Stage 2 per curve.** EDS stage 2 per curve against the polynomial one
  (wall, at the default B2, measured with an explicit B2 = default):
  - 1.0-1.3× at B1 1e5;
  - 1.6-3× at 1e6;
  - 3-5.6× at 1e8.
- **Success per curve.** EDS has no Brent-Suyama extension, so at the same
  B2 it needs 4-16% more curves. The polynomial stage 2 makes up some of
  this because it rounds B2 up.
- **Best B2.**
  - Polynomial: 0.3× the default at small N, 1-3× at large N.
  - EDS: 1× the default at small N, 3-10× at 1000 bits and up.
- **Crossover.** EDS gains 8-25% at B1 ≥ 1e6 for every size. At B1 1e5 it
  gains 8-16% only up to 1000 bits. From 2200 bits up, the two are tied
  within ±4%; at 4096 bits with best B2, EDS is 4% slower.

Caveats:
- **Curve counts.** Stage 2 ran at 32-2048 curves, sized to about a minute
  per run. A default run uses 640-10240 curves (5120 at 1000 bits), so
  t2 per curve at full occupancy may differ for both methods.
- **"Default B2" for the polynomial.** Its column passes B2 explicitly.
  With an explicit B2, set_stage_2_params picks a different dF/k than with
  no B2. For example, at B1 1e6 it uses dF 8192, k 2, B2 1.43e9 instead of
  dF 4096, k 6, B2 1.05e9. The best-B2 column is the cleaner comparison.

Against the criteria:
1. **Speed.** Met, with EDS ≥ 5% better at every tested point, for:
   - B1 ≥ 1e6 at all sizes up to 8000 bits;
   - B1 1e5 up to 1000 bits.

   Not met at B1 1e5 from 2200 bits up.
2. **Fit.** Not met as the code stands:
   - At the default B2, phi passes 262142 a little above B1 1e8. Above
     that the CPU runs the whole of stage 2 ("cannot run on the GPU"),
     where it should fall back to the polynomial GPU stage 2.
   - The EDS kernels go to N ≈ 12280 bits (TPI 32 × L 12 words); E6 measured up to 8000.
   - Memory on cards smaller than the T4 was not measured; E5 measured
     about 160 MB per curve at B2 1e11 for c200.
3. **Families.** Not met: sm75 only.

Decision (2026-12-03, on the user's go-ahead after these numbers): EDS-BGS
is the `-gpu` default where the speed criterion holds. Criterion 3 (GPU
families) is still open, and is the thing to check before a release.

The rule (gpu_ecm, cudawrapper.c):
- **When.** EDS-BGS when `-eds`/`-noeds` is not given, the polynomial
  stage 2 would otherwise run (`-gpu`, not `-gpubsgs` or `-cpustage2`), no
  polynomial-only option is given (`-k`, `-power`, `-dickson`, `-treefile`,
  a Fermat base; not `-no-ntt`, which main() also sets for large N and
  which the GPU polynomial stage 2 ignores), and B1 ≥ 1e6, or B1 ≥ 1e5
  with N ≤ 1000 bits. (Until the 9K-12K measurements below, also N ≤ 8192
  bits; now the kernels' limit, about 12280 bits, is part of the fit
  check.)
  E6 measured nothing below B1 1e5, so small B1 keeps the polynomial
  stage 2.
- **Fit check.** Once the GPU is set up and before stage 1,
  `gpu_eds_check` (gpu_eds.cu) takes eds_plan's D and l for the B2 and
  checks:
  - D and the size of N (the narrow kernels);
  - phi against the longest transform that gpu_rns has primes for
    (`gpu_rns_lg_for`, the same choice as gpu_rns_create);
  - memory for batches of at least min(curves, 32).

  If any check fails, the polynomial stage 2 runs (at -v: "GPU: polynomial
  stage 2 (EDS-BGS does not fit this GPU here)"). gpu_eds_stage2 uses the
  same sizing (`ed_fit`).
- **Runtime failure.** If EDS still fails after the check (an allocation,
  or an inversion that fails for no single curve), the curves go to the
  CPU EDS-BGS stage 2, as with `-eds`.
- **Options.**
  - `-noeds` and `-gpupoly` set `ecm_params.eds = -1`: never EDS.
    `factor.c` passes only eds > 0 to the CPU `ecm()`.
  - `-eds` keeps its meaning: EDS at any B1, with the CPU fallback.

Still to do (done since: see "GPU families", "Size: 9K-12K bits" and
"D cap" below):
- Check the default at more full curve counts against E6's reduced counts
  (done for c155 at B1 1e6: 94.3 s vs 135.6 s with -noeds, stage 2 40.7 vs
  81.8 s, job 522914; and on an A10 and a 1080 Ti, below).

### Memory (2026-12-03, T4, job 522933)

Speed and peak use against the middle-product reserve, GMPECM_EDS_CONV_MB
(default 1024). ed_fit keeps 2 × that, plus 256 MB, out of the batch budget.

| c200, B1 1e4 | conv MB | curves per batch | peak used | stage 2 time |
|---|---|---|---|---|
| B2 1e9, 10240 curves | 1024 | 517 | 12062 MB | 51.5 s |
| | 512 | 569 | 12938 MB | 51.2 s |
| | 256 | 594 | 13354 MB | 51.6 s |
| | 128 | 607 | 13570 MB | 51.3 s |
| B2 1e11, 1024 curves | 1024 | 63 | 11990 MB | 67.2 s |
| | 256 | 73 | 13224 MB | 66.1 s |

The reserve can shrink to 256 MB with no loss of speed, and gives +15%
curves per batch on a 16 GB card. On an 8 GB card the batch budget would
grow from 0.85 × 7.5 − 2.25 ≈ 4.1 GB to about 5.9 GB (+40%).

A fit of the four 1e9 runs:
- **Per curve:** about 20.8 MB, while ed_fit's model gives 19.4 MB (7% low).
- **Middle products:** they use about 0.4 × conv, not 2 ×.
- **Fixed cost:** about 0.9 GB (gpu_rns tables and the like).

With a smaller reserve the model must be corrected first. The peak reached
13.6 GB of 14.8 GB free.

Implemented (jobs 522936, 522941/522942 and 522943):
1. **ed_prog with inverses.** It inverts the P products q = num·den and
   sets s = (num/q)·num and 1/s = (den/q)·den. This drops the copy T (2P)
   and halves the inversion tree; the multiplication count is the same.
2. **ed_final.** `tmp` lives only for the keep-copy. `ker` and `y` are
   allocated per block, after the progression.
3. **ed_inv's reused tree** was too small by up to log2 M numbers for an M
   within that much of its capacity, so the tree kernel wrote past the end.
   This bug was already there; the new P-sized inversions hit it with
   `-edsD 210` (compute-sanitizer). The check is now M + 64 against the
   capacity.
4. **ed_fit.** The per-curve model is now nb·max(18 phi, 6(l + phi) + 2 phi)
   + 4 Pe l, fitted to measured slopes: six configs, 300-8000 bits, phi 480
   to 48384, l 2^11 to 2^17, all within 3%. The middle-product reserve
   defaults to 256 MB (ED_CONV_MB) and is at least one curve's middle
   product, since ed_mp takes at least one curve.

Per-curve peak (MB), measured as the slope between forced batches of 16 and
64:

| config | before | after |
|---|---|---|
| c200, B2 1e9 (phi 5760, l 2^14) | about 20.8 | 15.2 |
| c200, B2 1e11 (phi 48384, l 2^17) | about 160 | 121 |

Full runs on a T4, -eds, before (job 522933, 1 GB reserve) and after (job
522943):

| run | curves per batch | peak used | stage 2 |
|---|---|---|---|
| c200, 1e9, 10240 curves | 517 → 778 | 12062 → 11958 MB | 51.5 → 47.9 s |
| c200, 1e11, 1024 curves | 63 → 96 | 11990 → 11898 MB | 67.2 → 61.6 s |
| 2200 bits, 1e9, 2560 curves | 159 → 240 | → 12092 MB | 32.1 → 28.5 ms per curve (E6: 608 curves) |
| 8000 bits, 1e9, 640 curves | → 67 | → 12312 MB | 348 → 310 ms per curve (E6: 64 curves) |

Every peak stayed within 1% of the estimate and at most 83% of the free
memory. Larger batches make stage 2 7-11% faster. test.gpuecm and test.eds
pass. The GPU products equal the CPU's at 300, 661, 2200 and 8000 bits,
with the pool on and off.

### Size: 9K-12K bits (2026-12-03, T4, jobs 522948-522951)

E6's method and grid (B1 1e5 and 1e6; B2 0.3, 1, 3 and 10 × the default).
Ratio of EDS to polynomial time per factor, at the default B2 / each at its
best B2 (the range over the digit targets):

| N (bits) | B1 1e5 | B1 1e6 |
|---|---|---|
| 9000 | 0.97 / 0.99-1.00 | 0.85-0.87 / 0.77-0.78 |
| 10000 | 0.84-0.85 / 0.85-0.86 | 0.82-0.84 / 0.75-0.78 |
| 11000 | 0.95 / 0.84-0.87 | 0.77-0.78 / 0.69-0.73 |
| 12000 | 0.95 / 0.89 | 0.89-0.91 / 0.80-0.82 |

The rule holds to 12000 bits: EDS is 9-23% faster at B1 1e6, and at B1 1e5
(polynomial above 1000 bits) the two are close. The explicit 8192-bit cap
is gone; above the kernels' limit gpu_eds_check fails and the polynomial
stage 2 runs (job 522964: EDS for 2^12001-1, polynomial for 2^12601-1, at
B1 1e6). EDS's best B2 is again 3-10 × the default.

### D cap (2026-12-03, T4, jobs 522953-522956)

At the default B2, eds_plan's D passes the GPU's longest transform (phi + 2
> 2^18, the RNS primes' limit) a little above B1 1e8, and the fit check then
sent the whole stage 2 to the polynomial one. A longer transform would
double the memory per curve. Instead eds_plan takes LMAX
(gpu_eds_lmax: 2^gpu_rns_lg_for, less for large N) and, for the GPU, only
considers D with phi + 2 ≤ LMAX and l ≤ LMAX (the CPU passes 0: no cap).
Curves rerun on the CPU take the CPU's own plan, which covers the same
[B2min, B2]. GMPECM_EDS_LMAX lowers the cap for tests.

Checks (job 522953): test.gpuecm and test.eds pass; the GPU products equal
the CPU's at -edsD of the capped plan for c200 (lmax 2^12 at B2 1e9, 2^14
at 1e10) and 2200 bits (2^11 at 1e8).

Plans at the default B2 (3.18e12 at B1 2.6e8, 1.59e13 at 8.5e8; GMP-ECM's
p60 and p65 B1), all l = 2^18:

| N (bits) | B1 2.6e8 | B1 8.5e8 |
|---|---|---|
| 512, 661 | D 690690, phi 126720 | D 746130, phi 138240 |
| 1000, 2200 | D 746130, phi 138240 | D 870870, phi 161280 |

E6's method, B2 0.3, 1 and 3 × the default. Ratio of EDS to polynomial
time per factor (p55-p65 at 2.6e8, p60-p70 at 8.5e8), default B2 / best B2:

| N (bits) | B1 2.6e8 | B1 8.5e8 |
|---|---|---|
| 512 | 0.65-0.66 / 0.77 | 0.89-0.90 / 0.90-0.91 |
| 661 | 0.64 / 0.74-0.75 | 0.86-0.87 / 0.89-0.90 |
| 1000 | 0.78-0.79 / 0.82 | 0.94-0.96 / 0.94-0.96 |
| 2200 | 0.84-0.85 / 0.82 | 0.88-0.89 / 0.90 |

Capped, EDS stays the faster stage 2 at both B1, so the rule needs no upper
B1. The gain narrows at 8.5e8 (EDS stage 2 per curve 1.9-3.1 × faster than
the polynomial one, against 3-5.6 × at 1e8), and EDS's best B2 drops to
0.3-1 × the default: the cap costs there. eds_plan's (CPU) cost model puts
the capped stage 2 at 1.08 × the uncapped one at B2 7.8e11, 1.45-1.59 × at
3.18e12 and 2.6-3.1 × at 1.59e13, where the uncapped plan wants D 2649570
to 3504270 and l 2^21. Getting that back without longer transforms (a
final shift blocked into 2^18 pieces) is the open option if B1 ≥ 5e8
matters (done next: "Blocked final shift", "GPU cost model").

### Blocked final shift (2026-12-04, T4, jobs 522973-523030)

The final shift of a plan whose phi(D) + 2 passes the longest transform
LMAX (2^18 here) runs blocked (gpu_eds.cu, ed_bmp): the home window's phi
terms (from -phi/2 + 1) are cut into NBK = ceil(phi / H) blocks of H = LMAX/2,
transformed once (ed_bmp_prep), and each H giant-step outputs take one
transform of the kernel's window of 2H, NBK pointwise products summed in
the transform domain, and one inverse. gpu_rns's EXTRA primes cover the
sum (NBK H ≤ 2^(K + EXTRA): ed_blk_extra). The same blocking is used when
an unblocked block would have fewer than LMAX/4 giant steps (phi just under
LMAX: ed_blocked), and for the build's middle products whose n1 is just
under their transform (ed_mp_blk; without it D 2649570's build took 871
ms per curve at 512 bits instead of 222). Checks: test.gpuecm and test.eds
pass; the GPU's "EDS product" equals the CPU's at 2^12 (GMPECM_EDS_MP_LG),
for c200 at D 39270, and for c155 at D 1291290 (6e11, 1.2e12) and 2649570
(7.4e11). One bug found on the way: ed_mp took the blocked path only for n1
≥ lb, which missed D 1291290 (phi < LMAX, blocked by the LMAX/4 rule).

Stage 2 per curve, c155 (512 bits), D fixed:

| D | phi | B2 7.4e11 | B2 3.18e12 | B2 1.59e13 |
|---|---|---|---|---|
| 746130 (capped auto) | 138240 | | 366 ms (690690) | 1657 ms |
| 1411410 | 264960 | 159 ms | 330 ms | 1177 ms |
| 2649570 | 518400 | 222 ms | 306 ms | 785 ms |
| 3504270 | 691200 | 279 ms | 409 ms | 853 ms |

### GPU cost model (2026-12-04, T4, jobs 523031-523106)

eds_plan's CPU model does not know the blocked shift, so eds2.c has a
second model for the GPU (eds_gpu_step, eds_gpu_build), per curve:
GF + GB phi^(1+GBL) for the build and home window, and per giant step GA +
GT l log2(l)/18 / (l - phi + 1) unblocked, or GA + GK GT l log2(l)/18 /
(l/2) blocked with GK = GK0 + GK1 NBK, NBK = ceil(phi / (l/2)); GA, GB,
GF, GK, GT ~ (bits/512)^e; K = m1 + 1 - max(m0, phi/2 + 1) giant steps.
Fitted (log least squares) to 7 D × 2 B2 from 512 to 4096 bits (cal_job)
and the 130 E6 EDS runs again, four times over with different plans
(512-12000 bits, B2 1.2e7-4.8e13), batches of at least 4 curves: 576 runs,
7% rms (unblocked and blocked alike; 3% for the 15 blocked runs above 4096
bits). The first fit counted NBK from phi/2 + 1 terms, not the phi the GPU
blocks; with the right count GK1 halves (0.35 to 0.18) and the rms is the
same. Batches of 1-2 curves cost up to 2× the model, hence
GPU_EDS_BLK_CBMIN = 4 for blocked plans. eds_plan_gpu_cost prices a plan
from the CPU model the same way, and gpu_eds_final_lmax gives the length a
blocked plan runs with (shorter if gpu_rns's EXTRA primes leave less).

Choosing D by the GPU model alone (all D, l ≤ LMAX) was 39% faster than
E6 at B2 ≥ 3e12 up to 4096 bits, but no better below (geometric mean 0.96,
max 1.27, where the same D as E6 already gives about 0.95: this build is
faster), and 4% slower from 8000 to 12000 bits (max 1.35): its unblocked
choices of l and small D are worse than the CPU model's. So gpu_eds_plan
(cudawrapper.c) keeps the CPU model's plan with phi + 2 ≤ LMAX and l ≤ LMAX
(GMPECM_EDS_LMAX lowers LMAX for tests), and takes the GPU model's plan
only when that one is blocked at LMAX and the GPU model rates it cheaper
than the capped D by at least 3% (GPU_EDS_BLK_GAIN; the model's rms is
7%). It searches the blocked plans on their own (eds_plan's PHIMIN: phi >
3 LMAX/4 + 1); before that, the GPU model's overall best could be an
unblocked plan, which sent the planner back to the capped plan whatever
the blocked ones cost. Without the margin, 512 bits at B2 9.5e11 took
blocked D 1067430 (modelled 0.5% cheaper, measured 14% slower than capped
D 690690); with it, 2200 bits at 3.18e12 keeps capped D 746130 (blocked D
1138830 was modelled 2.5% and measured 7% cheaper). If the GPU cannot hold
4 of its curves, the next with smaller phi(D). An explicit -edsD takes the
GPU model's l.

The 130 E6 runs (stage 2 time against E6's, same N, B2 and curves):

| | B2 < 3e12 (≤ 4096 bits, 70 runs) | B2 ≥ 3e12 (≤ 2200 bits, 20) | 8000-12000 bits (40) |
|---|---|---|---|
| GPU model alone | 0.96 (max 1.27) | 0.61 (max 0.90) | 1.04 (max 1.35) |
| capped CPU model + blocked GPU plans, first fit | 0.945 (max 1.02) | 0.61 (max 0.90) | 0.99 (max 1.02) |
| the same, refit, PHIMIN, 3% margin (jobs 523126-523128) | 0.943 (max 1.01) | 0.60 (max 0.98) | 0.99 (max 1.01) |

(geometric means; E6's own D in this build: about 0.95.) The default B2
for B1 2.6e8 and 8.5e8 (3.18e12, 1.59e13), automatic plans and stage 2
time against E6's:

| N (bits) | B2 3.18e12 | B2 1.59e13 |
|---|---|---|
| 512 | D 1799490: 0.77 | D 3245970: 0.50 |
| 661 | D 1291290: 0.86 | D 3079230: 0.52 |
| 1000 | D 1231230: 0.81 | D 2574390: 0.46 |
| 2200 | D 746130 (capped): 0.98 | D 1887270: 0.56 |

(last rerun; blocked at 2^18 except the capped one); at 4.77e13 0.35-0.49. E6's plans at these B2 had
phi + 2 ≤ 2^18, so this is also the gain over capping D (at 512 bits,
capped D 690690 and 746130 took 366 and 1657 ms per curve). At 4096 bits
a T4 holds too few curves of the blocked plans (2 of D 1291290, 1 of
1411410), so the capped plan should stay there (not rerun).

### GPU families (2026-12-03, NRP)

Built on a CPU pod for sm61, sm86 and sm89 (CUDA 12.8); per card:
gpu_arith_test, test.gpuecm, test.eds, the GPU-against-CPU products (300,
661, 2200 and 8000 bits, the pool, two capped plans), a speed check at the
card's own curve count (c155, B1 1e6, default against -noeds) and c200 at
B2 1e11.

- **GTX 1080 Ti (sm61).** The first build failed every case with a
  transform of 2^14: k_ntt_rad asked for 64 KB of shared memory, and below
  sm70 a block has 48 KB (cudaFuncSetAttribute: invalid argument). A plain
  -gpu run at B1 1e6 then aborted at stage 2. gpu_rns_create now caps the
  in-block length 2^base by the device's opt-in limit (2^13 there,
  unchanged at 2^14 on the T4 and newer), and to_z's thread-per-coefficient
  path uses the same limit instead of 99 KB. With that, everything passes.
  Speed per curve: stage 1 25.0 ms, stage 2 11.1 ms (EDS) against 24.7 ms
  (polynomial): 36.2 against 49.5 ms (-27%). c200 at 1e11: 69 curves per
  batch, 8644 MB used of 8996 estimated, 217 s for 1024 curves (T4 62 s;
  Pascal has no 32-bit integer multiply instruction).
- **A10 (sm86).** Everything passes. c155: 87.0 s against 123.5 s with
  -noeds (18432 curves; stage 2 38.1 against 73.8 s). c200 at 1e11: 148
  curves per batch, 18280 MB used of 18709 estimated, 32.6 s for 1024 curves.
- **RTX 4090 (sm89).** Everything passes. c155: 56.3 s against 62.2 s with
  -noeds (32768 curves; stage 2 31.0 against 37.0 s). c200 at 1e11: 158
  curves per batch, 19578 MB used of 19938 estimated, 14.9 s for 1024
  curves.

## Order of work

Phase 1 (CPU tests, can run on turing CPU nodes and the Mac) -> Phase 2 merge
-> E0-E4 (correctness first, on NRP) -> E5-E6. In parallel and separate: the
A/B of their GPU campaign (part 2) against our tip, item by item, to decide
what else to take.
