# GPU-ECM performance log

Machine: RTX 3070 8 GB (sm_86, 46 SMs, ~1.95 GHz under load), 16 CPU threads,
CUDA 12.8, GMP 6.3.0.  Goal: less time per curve for 60-300 digit inputs at
the B1 levels used for 40-70 digit factors (150-300 digits weighted most).

## Build

    autoreconf -i
    ./configure --enable-gpu=86 --with-gmp=/usr/local --with-cuda=/usr/local/cuda
    make -j16

(`--with-cuda` is needed here: without it configure finds a CUDA 12.0
`cuda.h` that does not match the 12.8 runtime.  Phase 0 fixed acinclude.m4:
with `--with-gmp`, `$GMPLIB` (a path to libgmp.a) was put into NVCCFLAGS and
every `nvcc --compile` failed with "A single input file is required".)

Times (make -j16, sm_86 only):

| what | wall |
|---|---|
| full build | 5 min 50 s (51 min CPU) |
| touch gpu_s2poly.cu | 1.8 s |
| touch gpu_stage2.cu | 2.9 s |
| touch gpu_stage1_kernel.cuh (20 kernel sets) | 199 s |
| same, `make -j16 GPU_KSETS=dev` | 104 s |
| back to a plain `make` after GPU_KSETS=dev (rebuilds the 8 stubbed sets) | 116 s |

Per file (contended, 16 jobs): gpu_roots.cu 349 s (the long pole of a full
build; rebuilt by any change to gpu_mont.cuh / gpu_nmul.cuh), gpu_ntt.cu
240 s, gpu_kset_NN.cu 55-218 s each (54 s for kset_02 alone, uncontended),
all other .cu files < 7 s.

Developer mechanism (Makefile.am, never active by default):
`make GPU_KSETS=dev` compiles only kernel sets 00-05 and 14-19 (solo L 1..28,
distributed/wide L 1..16: everything the planner can pick for 200-1000 bit
inputs; autotuning choices for those inputs are unchanged) and the other
eight as empty stubs; `make GPU_KSETS="00 05"` keeps an explicit list.  Each
set records its mode in gpu_kset_NN.kmode, so a later plain `make` rebuilds
exactly the stubbed sets.  Never benchmark >1000-bit inputs or commit
results from a GPU_KSETS build.

## Benchmark definition

    gpu_dev/bench_suite.sh LABEL           # full, ~10.5 min
    QUICK=1 gpu_dev/bench_suite.sh LABEL   # 155/200/300 digits, ~2 min
    gpu_dev/bench/compare.py gpu_dev/bench/results/A.tsv gpu_dev/bench/results/B.tsv
    gpu_dev/check_suite.sh                 # correctness gate, ~80 s

Inputs (gpu_dev/bench/): c60 c100 c200 c250 c300 are products of two primes
of half the size from `gen_inputs.py` (seed 20261129; factors in
cNNN.factors); c155 and c270 are copies of the repository's ./c155, ./c270
(515 and 894 bits).  Sigma 3:1000 everywhere (param 3), default batch size
(autotuned curve count), default B2.

Cells: sizes {60,100,155,200,250,270,300} x B1 {3e6, 11e6, 43e6, 110e6,
260e6}, with default B2 = 5706890290, 35133391030, 240490660426,
776278396540, 3178559884516 (polynomial GPU stage 2, dF 2^14..2^18, k =
2,3,5,4,4, Dickson(6), (12), (12), (30), (30)).  No level falls back to
BSGS or the CPU; peak VRAM is 4.2 GB (c300, 260e6), so all fit in 8 GB.

Per cell (gpu_dev/bench/bench.py has the exact code):

* stage 1: one run per size at a small B1s (1e5 up to 155 digits, else 5e4),
  `-gpu -v -sigma 3:1000 B1s 0`, median of 3.  Stage-1 GPU time is linear in
  bits(s(B1)) (check below), so
  s1(B1) = [gpu_ms_per_bit x bits(B1) + (wall - gpu)(B1s) + prep(B1)] / curves,
  where (wall - gpu) is process start, CUDA context, autotuning, transfers
  (~0.35-0.45 s per batch), and bits(B1), prep(B1) (time to compute s(B1):
  31 ms, 128 ms, 655 ms, 2.05 s, 5.5 s) come from one run per level killed
  after its "Computing batch product" line.
* stage 2: a stage-1 save file at B1 = 1e4 whose B1 field (and CHECKSUM) is
  rewritten to the cell's B1 (`rebase_save.py`), run as
  `-gpu -v -resume FILE B1`: stage 1 is skipped and stage 2 has exactly the
  default B2/dF/k/S of a real run.  Stage 2 runs in sub-batches of
  min(2^18/dF, memory fit) curves, so it is timed for C and 2C curves, C = two
  sub-batches (32, 16, 8, 4, 2 curves for the five levels), median of 3 each;
  s2 = (T(2C) - T(C))/C + fixed/curves, fixed = 2T(C) - T(2C), T = the
  printed "ms of GPU time" of Step 2 (elapsed time of the whole stage-2 loop).
* per cell: s1 + s2 ms per curve, curves/s, stage shares.  Headline =
  weighted geometric mean of curves/s with weights size {60:.03, 100:.07,
  155:.15, 200:.20, 250:.20, 270:.15, 300:.20} x B1 {3e6:.1, 11e6:.25,
  43e6:.3, 110e6:.25, 260e6:.1}.  QUICK renormalises over its cells and is
  not comparable with full runs (compare.py recomputes over common cells).
* outputs: gpu_dev/bench/results/LABEL.tsv (cells; headline and noise in the
  first line), LABEL.json (raw runs), LABEL.txt (human table).

Validation of the method:

* stage-1 linearity (c200, GPU ms per bit of s, 11776 curves): B1 = 2.5e4
  36.18 us, 5e4 35.49, 1e5 35.42, 2e5 35.53, 4e5 35.72; the real B1 = 11e6
  run's ETA gives 35.0 (555 s for 15.87 Mbit).  Linear within 1-3%.
* stage 2 alone vs a real run: c200, B1 = 3e6, 64 curves: a real run
  (stage 1 + 2) took 873 ms for Step 2, the rebased resume 868 and 870 ms.
  Full batch: c200 11e6, 11776 curves resumed: 49.63 ms/curve (584 s);
  the C/2C estimate gives 49.38.
* noise: (max-min)/median over the 3 runs of each measurement: median 0.38 %,
  max 1.24 % (stage-2 cells of c60); stage 1 spreads <= 0.4 %.  Treat
  headline changes below ~1 % as noise.

Caution for later changes: the metric is curves/s at the default B2 and
Brent-Suyama degree.  A change that alters B2, dF/k or S (e.g. choose_S,
ecm.c:1532) changes the success probability per curve and must be judged by
expected time to find a factor (-v prints it), not by this headline.

## Baseline

Label `baseline` (git 15188ce + the build fix and kset mechanism; 621 s).
Headline: **2.9036 curves/s**.  ms per curve:

| digits | shape (curves) | B1 | s1 ms | s2 ms | total ms | curves/s | s2 share |
|---|---|---|---|---|---|---|---|
| 60 | 1x7 (41216) | 3e6 | 1.53 | 3.69 | 5.22 | 191.57 | 71% |
| | | 11e6 | 5.58 | 12.75 | 18.34 | 54.54 | 70% |
| | | 43e6 | 21.80 | 37.50 | 59.30 | 16.86 | 63% |
| | | 110e6 | 55.76 | 126.00 | 181.77 | 5.50 | 69% |
| | | 260e6 | 131.79 | 270.00 | 401.80 | 2.49 | 67% |
| 100 | 1x11 (17664) | 3e6 | 3.92 | 5.60 | 9.52 | 105.05 | 59% |
| | | 11e6 | 14.32 | 19.56 | 33.89 | 29.51 | 58% |
| | | 43e6 | 55.92 | 57.13 | 113.05 | 8.85 | 51% |
| | | 110e6 | 143.06 | 201.51 | 344.56 | 2.90 | 58% |
| | | 260e6 | 338.12 | 408.51 | 746.63 | 1.34 | 55% |
| 155 | 1x18 (11776) | 3e6 | 8.75 | 9.44 | 18.19 | 54.98 | 52% |
| | | 11e6 | 32.00 | 33.82 | 65.82 | 15.19 | 51% |
| | | 43e6 | 125.01 | 99.38 | 224.39 | 4.46 | 44% |
| | | 110e6 | 319.80 | 343.76 | 663.56 | 1.51 | 52% |
| | | 260e6 | 755.87 | 714.02 | 1469.89 | 0.68 | 49% |
| 200 | 1x22 (11776) | 3e6 | 13.16 | 13.19 | 26.35 | 37.95 | 50% |
| | | 11e6 | 48.17 | 49.38 | 97.54 | 10.25 | 51% |
| | | 43e6 | 188.19 | 141.38 | 329.57 | 3.03 | 43% |
| | | 110e6 | 481.43 | 534.76 | 1016.19 | 0.98 | 53% |
| | | 260e6 | 1137.88 | 1116.52 | 2254.40 | 0.44 | 50% |
| 250 | 1x28 (11776) | 3e6 | 21.00 | 17.72 | 38.72 | 25.83 | 46% |
| | | 11e6 | 76.89 | 64.88 | 141.77 | 7.05 | 46% |
| | | 43e6 | 300.47 | 193.26 | 493.72 | 2.03 | 39% |
| | | 110e6 | 768.67 | 707.26 | 1475.93 | 0.68 | 48% |
| | | 260e6 | 1816.77 | 1478.02 | 3294.79 | 0.30 | 45% |
| 270 | 2x15 (5888) | 3e6 | 30.69 | 18.69 | 49.38 | 20.25 | 38% |
| | | 11e6 | 112.36 | 68.13 | 180.49 | 5.54 | 38% |
| | | 43e6 | 439.05 | 200.01 | 639.06 | 1.56 | 31% |
| | | 110e6 | 1123.20 | 720.02 | 1843.22 | 0.54 | 39% |
| | | 260e6 | 2654.72 | 1496.04 | 4150.76 | 0.24 | 36% |
| 300 | 2x16 (5888) | 3e6 | 34.12 | 20.01 | 54.12 | 18.48 | 37% |
| | | 11e6 | 124.95 | 71.82 | 196.77 | 5.08 | 37% |
| | | 43e6 | 488.28 | 211.39 | 699.67 | 1.43 | 30% |
| | | 110e6 | 1249.16 | 744.52 | 1993.68 | 0.50 | 37% |
| | | 260e6 | 2952.43 | 1561.54 | 4513.97 | 0.22 | 35% |

Weighted over the cells, stage 1 is 56 % of the time and stage 2 44 %.

Correctness gate at baseline: `gpu_dev/check_suite.sh` PASS in 80 s
(22 residue comparisons incl. forced shapes 1x7..1x28, 2x15/16, 4x, 8x, 16x,
32x2, 64x2, NTT; 12 planted-factor runs: stage 1, polynomial stage 2 and
BSGS stage 2; test.gpuecm 24 s).

## Profile

Tools: the program's -v output, GMPECM_S2POLY_PROF / GMPECM_ROOTS_PROF /
GMPECM_RNS_PROF (synchronising per-phase timers already in the code),
nsys 2024.6, nvidia-smi sampling at 100-250 ms.  ncu is not usable
(ERR_NVGPUCTRPERM: no access to the performance counters for this user),
so there are no SM/DRAM throughput counters; register use is from
cuobjdump -res-usage.

### Stage 1 (kernel-bound, near the IMAD roofline for solo shapes)

* Wall time per batch = kernel time + ~0.35-0.45 s fixed (CUDA context,
  autotuning: 5 candidate shapes x ~28 ms of kernel time at c200, 0.5 MB
  transfers) + prep(B1) (compute_s on one CPU core: 0.13 s at 11e6, 2.05 s
  at 110e6).  At 11e6 / 110e6 that is 0.1 % / 0.4 % of a batch (562 s /
  5640 s at c200): host overhead is negligible.
* Launch loop: ~95 ms launches back to back (gpu_stage1.cu:660-676), GPU
  utilisation 100 %, SM clock 1965 MHz, VRAM 203 MB at c200.  One CPU thread
  spins at 100 % in cudaEventSynchronize (gpu_stage1.cu:671); 4 threads
  exist in total.
* Per bit: 4 mul + 4 sqr + 1 mul_ui (gpu_stage1_kernel.cuh:30-60).  Modmul
  throughput (8 per bit per curve) and an IMAD model (4 n^2 IMAD per modmul,
  peak 46 SM x 64 x 1.965 GHz = 5.79e12 IMAD/s):

| digits | shape | curves | us/bit/batch | modmul/s | IMAD-model efficiency |
|---|---|---|---|---|---|
| 60 | 1x7 | 41216 | 14.47 | 2.28e10 | 77 % |
| 100 | 1x11 | 17664 | 15.91 | 8.88e9 | 74 % |
| 155 | 1x18 | 11776 | 23.71 | 3.97e9 | 89 % |
| 200 | 1x22 | 11776 | 35.71 | 2.64e9 | 88 % |
| 250 | 1x28 | 11776 | 57.02 | 1.65e9 | 90 % |
| 270 | 2x15 | 5888 | 41.66 | 1.13e9 | 70 % |
| 300 | 2x16 | 5888 | 46.33 | 1.02e9 | 72 % |

  Solo kernels run at ~90 % of the IMAD peak; the TPI = 2 shapes that 270 and
  300 digits get (solo stops at L = 28, 892 bits; c270 is 894 bits) at ~70 %.
  Squarings use the full even/odd product for even solo L
  (gpu_mont.cuh:1257), so 4 of the 8 products per bit do no squaring saving.
* CPU (1 thread, plain ecm -param 3 -ntt, same B2) at c200: stage 1 10.0 s
  at 11e6 (so ~100 s at 110e6), stage 2 4.08 s at 11e6 and 32.0 s at 110e6.
  GPU per curve: stage 1 48.2 / 481 ms, stage 2 49.4 / 535 ms.  GPU/1-core
  ratio: stage 1 ~208x, stage 2 83x (11e6) and 60x (110e6).  The CPU spends
  0.41 / 0.32 of its stage-1 time on stage 2, the GPU 1.03 / 1.11.

### Stage 2 (polynomial continuation, roots-bound)

Phases, ms per curve (GMPECM_S2POLY_PROF, which synchronises after each
phase so the roots/poly overlap is lost: totals are 5-15 % above the
unprofiled time):

| | roots setup | roots F | F, tree | 1/F | roots G | G | G H mod F | eval | gcd | total (real) |
|---|---|---|---|---|---|---|---|---|---|---|
| 155, 11e6 | 5.6 | 3.9 | 2.7 | 1.6 | 6.4 | 8.1 | 2.9 | 5.1 | 0.3 | 36.7 (33.8) |
| 155, 110e6 | 77.2 | 67.6 | 13.8 | 7.4 | 109.9 | 54.4 | 19.7 | 42.2 | 1.3 | 393 (344) |
| 200, 11e6 | 10.2 | 5.9 | 3.7 | 2.0 | 8.8 | 10.9 | 3.8 | 6.4 | 0.4 | 51.9 (49.4) |
| 200, 110e6 | 146.2 | 107.5 | 17.8 | 9.0 | 179.8 | 71.1 | 25.0 | 47.7 | 1.5 | 606 (535) |
| 300, 11e6 | 10.2 | 7.1 | 5.6 | 2.9 | 16.4 | 16.7 | 5.9 | 9.2 | 0.6 | 74.5 (71.8) |
| 300, 110e6 | 201.3 | 104.9 | 27.3 | 13.1 | 207.7 | 109.0 | 38.5 | 62.4 | 2.3 | 767 (745) |

* The roots of F and G (fixed-base scalar multiplications for the finite
  difference tables, then S point additions per root, S = Brent-Suyama
  degree 12 or 30) are 48 % of stage 2 at 11e6 and 70 % at 110e6.
  GMPECM_ROOTS_PROF at c200/110e6 (4 curves): scalar 508 ms, step 1133 ms,
  chain 74 ms, batched inversion ~11 ms; RNS/NTT polynomial arithmetic
  585 ms (ntt 261, from_z 97, to_z 74, mul 75, Z/N 78).  The step kernel does
  (k+1) dF S Edwards additions (11 products each), ~216 M products per curve
  at 110e6, at ~0.76e9 products/s: ~30 % of stage 1's 2.64e9 at the same
  size.  It runs on a distributed shape (TPI >= 2 only, L <= 12 budget:
  gpu_roots.cu:1284, 1361) and rt_step_kernel<12> uses 255 registers
  (cuobjdump; 16 bytes of stack).
* nsys, c200 11e6, 16 curves: rt_step 221 ms, rt_setup 149 ms, k_ntt_rad
  132 ms (428 launches), k_from_z/k_to_z 109 ms, rt_tree 46 ms, k_mul 41 ms;
  kernels cover ~94 % of the stage-2 elapsed time.  RNS NTTs at lengths
  2^6..2^13 cost ~10 ms each regardless of length (launch/occupancy-bound
  low tree levels).  GMPECM_S2POLY_LOWMAX/MPMAX = 32 or 64 are slower than
  the default 16.
* GPU utilisation 99 % during stage 2, SM clock ~1945 MHz, ~200 W; CPU use
  ~4 % of one core; VRAM peak 2.8 GB (c200, 110e6) and 4.2 GB (c300, 260e6).
  The "Peak memory usage" ecm prints (7.6-8.5 GB) is not VRAM.
* Sub-batch size (gpu_s2poly.cu:169, 2^18/dF curves at a time) is too
  small for this GPU: GMPECM_S2POLY_BATCH at twice the default gives
  3e6 -6 %, 11e6 -11..-12 %, 110e6 -19 %, 260e6 -18 % (c200) and -15 %
  (c300, 260e6), within memory.  Four times the default no longer fits
  (it is cut to 29 or 58 curves, padded batches, slower).

### Ranked opportunities (estimated headline effect from the baseline cells)

1. Roots of F/G 2x faster (rt_step_kernel / rt_setup_kernel,
   gpu_roots.cu:400, 520; shape choice gpu_roots.cu:1284-1385): a solo
   (TPI = 1) roots kernel like stage 1's, fewer global-memory round trips of
   the S+1 finite-difference points per step, cheaper additions: +14 %
   headline if roots time halves (larger at 110e6/260e6, where they are
   70 % of stage 2).
2. Stage-2 sub-batch of 2 x 2^18/dF (gpu_s2poly.cu:169, memory-checked):
   +7 % headline, one-line change; measured with GMPECM_S2POLY_BATCH.
3. Solo stage 1 to L = 30/32 for 270-300 digits (gpu_common.cuh:29; register
   budget: N and N2 are 2L registers per thread, gpu_stage1_kernel.cuh:112,
   and could come from constant memory since every curve has the same N):
   s1 -20 % at 270/300 digits if solo efficiency holds: +5 % headline.
4. A real squaring for even solo L (gpu_mont.cuh:1250-1265 uses the full
   even/odd product; L^2 -> L^2/2 + L partial products in the multiply
   half): up to -12 % stage 1, ~+6 % headline if half of it is realised.
5. RNS/NTT polynomial arithmetic, small transform lengths (k_ntt_rad,
   from_z/to_z in gpu_rns.cu): fixed ~10 ms per level for lengths 2^6-2^13;
   batching levels or curves: a few % of stage 2 (~+2-3 % headline).
6. Overlap: stage 1 of the next batch could run while the CPU's 15 idle
   threads do something useful (stage 2 on CPU is 83x slower per core than
   GPU stage 2, so 16 threads would add only ~15 % stage-2 capacity) - low
   priority, and the spinning sync thread (gpu_stage1.cu:671) would have to
   block instead.
7. Small sizes (60/100 digits, 74-77 % IMAD efficiency, stage 2 = 60-70 % of
   their time): low weight (0.10 together).

Host-side items (context creation, autotuning, scalar prep, transfers) are
< 0.5 % of a real batch at every cell: not worth work.

## Change log

(Each entry: what changed, why, per-cell before/after (compare.py output),
headline delta, check_suite result.)

### A. Stage-2 sub-batch sized by device memory (gpu_s2poly.cu s2p_batch)

What: the polynomial stage 2 took 2^18/dF curves per sub-batch (16, 8, 4,
2, 1 at 3e6 .. 260e6), capped by a rough memory estimate (s2p_mem, x1.25).
Now s2p_bytes counts the allocations that grow with the batch, per curve:
the 7 + l coefficient arrays of gpu_ecm_stage2_poly, polyalg's 6 scratch
arrays of 2 dF, its 1/F and F transforms (3 P 2^(l+1)) and Tprep (P dF),
the RNS scratch reserved for the tree cache (4 P dF), the roots'
numerators/denominators/inversion tree (3 dF numbers) and fixed-base table
(w = 4 bound); plus a fixed part bounded from above (progression tables
for 256 instances per SM, roots NTT scratch, 64 MB).  The batch is the
largest that fits in cudaMemGetInfo's free memory minus the tree cache's
own margin (total/20 + 256 MB), then evened out (ceil(curves/nb) curves in
each of nb batches, so no batch is padded with repeats).
GMPECM_S2POLY_BATCH still sets a maximum (memory-checked).  What memory is
left goes to F's tree-transform cache as before (which therefore keeps
fewer levels: e.g. 4 of 17 instead of 12 of 17 at c200 110e6; larger
batches win anyway, see below).  -v prints the model ("MB per curve, MB
fixed, at most B curves, nb batches of B"), the bytes actually allocated
before the cache, and the levels kept with the device memory in use.
gpu_ecm_stage2_poly_fit (dF choice) is unchanged, so dF, k, B2, S are
unchanged.

Why: profile item 2; larger batches fill the GPU (more curves per
launch, fewer roots progressions per curve so less setup, fewer
launch-bound small transform levels per curve).

Resulting sub-batches (curves): c60 211/103/51/24/12, c100 143/69/34/16/8,
c155 97/47/23/10/5, c200 79/38/19/8/4, c250 63/30/15/6/3, c270
58/28/14/6/3, c300 53/25/12/5/2 (3e6 .. 260e6).

Sweep before choosing "as large as fits" (16 or 64 curves, GPU ms of
Step 2):

| cell | batch | tree levels kept | Step 2 ms |
|---|---|---|---|
| c200 110e6, 16 curves | 2 (old) | 12/17 | 8517 |
| | 4 | 12/17 | 6938 |
| | 8 (new) | 4/17 | 5953 |
| c200 11e6, 64 curves | 8 (old) | 10/15 | 3160 |
| | 16 | 10/15 | 2794 |
| | 32 (new: 2 x 32) | 4/15 | 2653 |
| c300 110e6, 16 curves | 2 (old) | 12/17 | 11863 |
| | 4 (new) | 10/17 | 10012 |

So fewer cached tree levels cost less than the batch gains; the memory
goes to the batch first.  Model check: c200 110e6 B = 8: 5474 MB
allocated before the cache, model 6345 MB (fixed part overestimated);
c200 11e6 B = 32: 5230 vs 5859; c300 110e6 B = 4: 4146 vs 4994.

Benchmark method change (gpu_dev/bench/bench.py): stage 2 is timed for
C and 2C curves with C = two full sub-batches.  The binary now prints the
largest sub-batch ("at most B curves"), so bench.py sets C = 2B when 2B
exceeds its default C (32/16/8/4/2); without that, C curves would be one
batch of C and the slope would miss the per-batch fixed cost.  Old
binaries print no such line and are measured exactly as before.  The full
bench takes 26 min instead of 10.

Result (bench itemA vs baseline; stage-1 columns are unchanged code, so
their 0.6-1.5 % is this run's clock/thermal state):

```
old: # label=baseline git=15188ce+dirty quick=0 reps=3 s2reps=3 headline_curves_per_s=2.903588 elapsed_s=621 noise_med=0.0038 noise_max=0.0124
new: # label=itemA git=741976a+dirty quick=0 reps=3 s2reps=3 headline_curves_per_s=3.135392 elapsed_s=1583 noise_med=0.0021 noise_max=0.0080
 size      B1 |    s1 old    s1 new      x |    s2 old    s2 new      x |   c/s old   c/s new      x
   60   3e+06 |      1.53      1.51  1.015 |      3.69      3.31  1.114 |   191.568   207.431  1.083
   60 1.1e+07 |      5.58      5.50  1.015 |     12.75     10.37  1.230 |    54.538    63.001  1.155
   60 4.3e+07 |     21.80     21.48  1.015 |     37.50     32.17  1.166 |    16.863    18.641  1.105
   60 1.1e+08 |     55.76     54.94  1.015 |    126.00     77.15  1.633 |     5.502     7.571  1.376
   60 2.6e+08 |    131.79    129.84  1.015 |    270.00    162.76  1.659 |     2.489     3.418  1.373
  100   3e+06 |      3.92      3.90  1.007 |      5.60      5.39  1.037 |   105.049   107.647  1.025
  100 1.1e+07 |     14.32     14.22  1.007 |     19.56     16.50  1.186 |    29.509    32.559  1.103
  100 4.3e+07 |     55.92     55.51  1.007 |     57.13     50.50  1.131 |     8.845     9.433  1.066
  100 1.1e+08 |    143.06    142.00  1.007 |    201.51    128.94  1.563 |     2.902     3.691  1.272
  100 2.6e+08 |    338.12    335.62  1.007 |    408.51    271.26  1.506 |     1.339     1.648  1.230
  155   3e+06 |      8.75      8.68  1.008 |      9.44      9.00  1.049 |    54.975    56.556  1.029
  155 1.1e+07 |     32.00     31.75  1.008 |     33.82     28.24  1.197 |    15.194    16.670  1.097
  155 4.3e+07 |    125.01    124.03  1.008 |     99.38     88.31  1.125 |     4.456     4.710  1.057
  155 1.1e+08 |    319.80    317.29  1.008 |    343.76    242.11  1.420 |     1.507     1.788  1.186
  155 2.6e+08 |    755.87    749.92  1.008 |    714.02    507.42  1.407 |     0.680     0.795  1.169
  200   3e+06 |     13.16     13.06  1.008 |     13.19     12.42  1.062 |    37.948    39.247  1.034
  200 1.1e+07 |     48.17     47.79  1.008 |     49.38     41.24  1.197 |    10.252    11.232  1.096
  200 4.3e+07 |    188.19    186.73  1.008 |    141.38    125.53  1.126 |     3.034     3.202  1.055
  200 1.1e+08 |    481.43    477.69  1.008 |    534.76    375.07  1.426 |     0.984     1.173  1.192
  200 2.6e+08 |   1137.88   1129.05  1.008 |   1116.52    795.76  1.403 |     0.444     0.520  1.171
  250   3e+06 |     21.00     20.83  1.008 |     17.72     18.16  0.976 |    25.829    25.643  0.993
  250 1.1e+07 |     76.89     76.29  1.008 |     64.88     58.19  1.115 |     7.054     7.436  1.054
  250 4.3e+07 |    300.47    298.13  1.008 |    193.25    180.03  1.073 |     2.025     2.091  1.033
  250 1.1e+08 |    768.67    762.69  1.008 |    707.26    565.68  1.250 |     0.678     0.753  1.111
  250 2.6e+08 |   1816.77   1802.64  1.008 |   1478.02   1161.01  1.273 |     0.304     0.337  1.112
  270   3e+06 |     30.69     30.48  1.007 |     18.69     18.25  1.024 |    20.252    20.521  1.013
  270 1.1e+07 |    112.36    111.61  1.007 |     68.13     61.90  1.101 |     5.541     5.763  1.040
  270 4.3e+07 |    439.05    436.13  1.007 |    200.01    187.69  1.066 |     1.565     1.603  1.024
  270 1.1e+08 |   1123.20   1115.73  1.007 |    720.02    588.76  1.223 |     0.543     0.587  1.081
  270 2.6e+08 |   2654.72   2637.07  1.007 |   1496.04   1193.69  1.253 |     0.241     0.261  1.084
  300   3e+06 |     34.12     33.91  1.006 |     20.01     19.84  1.008 |    18.476    18.605  1.007
  300 1.1e+07 |    124.95    124.17  1.006 |     71.82     66.45  1.081 |     5.082     5.246  1.032
  300 4.3e+07 |    488.28    485.22  1.006 |    211.39    198.76  1.064 |     1.429     1.462  1.023
  300 1.1e+08 |   1249.16   1241.32  1.006 |    744.52    605.02  1.231 |     0.502     0.542  1.080
  300 2.6e+08 |   2952.43   2933.90  1.006 |   1561.54   1323.54  1.180 |     0.222     0.235  1.060
HEADLINE over 35 common cells: 2.9036 -> 3.1354 curves/s, speedup 1.0798x (+7.98%)
```

Headline 2.9036 -> 3.1354 curves/s (+7.98 %); stage 2 alone 1.176x
(weighted geometric mean over the cells), 1.06-1.23x at 3e6-43e6 and
1.18-1.66x at 110e6-260e6.  Only c250 3e6 is slower (s2 -2.4 %).

Correctness: check_suite PASS (residues, planted stage-1/poly/BSGS
factors, test.gpuecm); the change only regroups curves, every curve's
stage 2 is the same computation.
