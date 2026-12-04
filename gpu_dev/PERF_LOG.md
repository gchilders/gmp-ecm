# GPU-ECM performance log

Machine: RTX 3070 8 GB (sm_86, 46 SMs, ~1.95 GHz under load), 16 CPU threads,
CUDA 12.8, GMP 6.3.0.  Goal: less time per curve for 60-300 digit inputs at
the B1 levels used for 40-70 digit factors (150-300 digits weighted most).

## Summary

End result on this machine (60-300 digit inputs, B1 = 3e6 .. 260e6; the
benchmark and both metrics are defined in "Benchmark definition" below):

* **Same results, faster** (`final_identical`, the merged tip abf0d8f;
  -param 3 and the CPU's choice of S, exactly the baseline's computation):
  **2.9036 -> 4.3199 curves/s (x1.488)**; stage 1 x1.36 and stage 2 x1.65
  weighted.  Residues, planted factors and every stage-2 "Product of
  G(f_i)" checked equal to GMP-ECM's CPU code (section V).
* **-gpu defaults, -param 2 era** (`final_defaults`: -param 2 and the GPU's
  own Brent-Suyama degree, entry E): **1.0050 -> 1.7817 factors per hour
  (x1.773)** against the baseline, x1.192 against `final_identical`
  (1.4952); every cell gains.
* **-gpu defaults now** (`final_defaults_p4`: -param 4, twisted Edwards
  curves with Z/6 torsion and an Edwards stage 1 on the GPU, entries F-H /
  F-K / F-V, made the default in entry G): **1.0050 -> 2.0606 factors per
  hour (x2.050)** against the baseline, x1.157 against `final_defaults`
  (an earlier session) and x1.180 against -param 2 measured in the same
  session (1.7459; on a loaded machine, F-V's quiet x1.145 is the
conservative figure); every one of the
  35 cells gains.  Curves/s of the defaults (5.0586) is not comparable
  with the baseline's, since they change the probability per curve.
* **Default B2 and B1 guidance** (entry I): the GPU's own default B2 rule
  gives x1.013 factors per hour at the standard B1 for 155-300 digits
  (x1.036 at 60/100 digits; no changed cell loses beyond noise), and the
  recommended B1 of README.gpu (7.8e6, 2.4e7, 6e7, 1.7e8, 4.4e8 for 40-60
  digits) with it x1.036 over the standard B1 with GMP-ECM's default B2
  (measured in the same session; f/h figures not comparable with the
  final_defaults_p4 run, a different session and B1 set).
* Caveats.  Factors per hour rests on GMP-ECM's probability model (rho.c,
  with ecm.c's smoothness corrections per parametrization and its
  Brent-Suyama model: the "expected number of curves" of ecm -v), which
  nothing here re-derives; for -param 4 the smoothness constant is our own
  measurement (1.268, gpu_dev/curves/REPORT.md), not one of GMP-ECM's
  derived ones, and no long planted-factor statistics at 40+ digits were
  run.  The Edwards addition formulas are not complete: an exceptional
  addition mod p (probability ~1/p per step) silently loses p for that
  curve.  The Edwards kernels add ~39 % to the kernel build time
  (-DGPU_NO_EDW is the opt-out; the default then is -param 2).  A resumed
  unfinished -param 4 stage 1 (B1done < B1) continues on the -param 2
  ladder (its speed, its 24572-bit limit).  -param 2 and -param 3 (or
  -sigma 2:s / 3:s) still give exactly the earlier defaults' curves.

### Accepted changes, in order

(Headline = curves/s of the primary bench, before -> after, against the
bench the track started from; f/h = factors per hour.  "s1" / "s2":
stage-1 / stage-2 time per curve, x = speedup.)

| # | track | what (commits) | why | headline | s1 / s2 | correctness evidence |
|---|---|---|---|---|---|---|
| 1 | stage 2 | S2-A: sub-batch sized by device memory (e135e76) | 2^18/dF curves per sub-batch left the GPU idle | 2.9036 -> 3.1354 (+8.0 %) | - / x1.18 weighted (0.98-1.66) | same computation regrouped; check_suite PASS |
| 2 | stage 1 | A: solo kernels to L = 32, N and 2N from kernel parameters (12e4bad) | 270/300 digits ran TPI 2 at ~70 % of the IMAD peak | 2.9036 -> 3.0410 (+4.7 %) | x1.20 / x1.26 at c270 / c300 / - | check_suite PASS (incl. 1x30, 1x32 residues) |
| 3 | stage 1 | B: even/odd squaring for solo even L (a9396be) | squarings used the full product | 3.0410 -> 3.2846 (+8.0 %) | x1.13-1.23 / - | same quotient digits as the product; gpu_arith_test, check_suite PASS |
| 4 | stage 1 | C1: even/odd product and squaring for odd solo L (1cd5eb8) | odd limb counts ran as L + 1 | 3.2846 -> 3.4129 (+3.9 %) | x1.07-1.22 / - | gpu_arith_test, check_suite PASS |
| 5 | stage 1 | C2: register cap and constant-N table for solo L <= 16 (60a4585) | 4-9 % stage 1 at 380-510 bits (no bench size) | 3.4129 -> 3.4046 (noise) | x1.04-1.09 at L 12-16 / - | check_suite PASS |
| 6 | stage 2 | S2-B: solo roots kernels, timed shapes, window 8, solo Z/N tree (03fdc0c) | the roots step ran on distributed shapes | 3.1354 -> 3.2097 (+2.4 %); merged with 2-5: 3.4046 -> 3.8219 (S2_final) | - / x1.06 (x1.25 merged) | check_products 17 cells PASS, check_suite PASS |
| 7 | D | factors-per-hour metric (49c3cd2); -param 2 and 1 opt-in (b12808f, 7db6237) | a -param 2 curve is ~1.2x as likely to find a factor | p3 unchanged (3.3890 vs 3.4046, noise); f/h at -param 2 +12.7 % (1.1730 -> 1.3222) | -param 2 s1 x0.88-0.90 / - | -param 3 SASS identical; -param 1/2 residues = CPU's, planted factors, check_suite PASS |
| 8 | S3 RNS | k_from_z_p, k_conv_fused, long transforms, 16/32-point columns, negmap, k_to_z_mm RN 3 (473536e .. cd16129) | conversions and small transforms were launch / DRAM bound | 3.8219 -> 4.0318 (+5.5 %) | - / x1.07-1.30 | rns_test, polyalg_test, check_products (default, -dickson 3), check_suite PASS |
| 9 | S3 Z/N | S3-1 lazy Z/N levels, crossover 64/32 (b0bbd6b); S3-2 Q F at length n (89e32e6); S3-3 no rev(I) transforms, Z/N products of the values (676ba79) | one REDC per term; half-length products | 3.8219 -> 3.9084 (+2.3 %); merged with 8: 4.1416 (verify_s3) | - / x1.01-1.15 | zn_lazy_bench, polyalg_test, check_products (default, -dickson 3), check_suite PASS |
| 10 | S4 | S4-1 to_z from the inverse transforms' t_i, RN 4 (06a670a); S4-3 evaluation additions in to_z (b21be89); S4-6 RN 1/2 for 60-100 digits (94fd3c4) | to_z was instruction bound at c300; zn_lin passes | 4.1416 -> 4.1660 (+0.6 %, before S4-6) | - / x1.01-1.04 (default S); -1.4..-4.8 % s2 at -dickson 3 | rns_test, polyalg_test, check_products (default, -dickson 3), check_suite PASS |
| 11 | S5 | S5-1 team step (28a21ea; S = 1 roots fix 7e1a9c0); S5-2 fixed-base tables in rounds (5025175) | the roots step was bound by its table traffic | 4.1416 -> 4.2829 (+3.4 %) | - / x1.20-1.44 at 110e6 / 260e6; -8 % s2 at -dickson 3 (c200) | roots_test ALL OK; check_products default and 6 S variants; check_suite PASS |
| - | V | merged tip verified (f7f84dd) | | 2.9036 -> 4.3199 (+48.8 %) | x1.36 / x1.65 weighted | all gates PASS, no fix needed |
| 12 | E | -param 2 is the -gpu default, -param 3 fallback above 24572 bits (3b90024) | +11 % f/h (Sc_cpu: 1.4952 -> 1.6599) | primary bench unchanged (pins 3:1000) | x0.88 (s1 time x1.14) / - | check.py default residues, test.gpuecm (default, fallback, save/resume), check_suite PASS |
| 13 | E | the GPU's own default S: Dickson(3), Dickson(6) above B2 - B2min = 5e11 (da3e1ed) | the roots are a larger share of stage 2 on the GPU | primary bench unchanged (SMODE=cpu); f/h 1.6599 -> 1.7817 (final_defaults) | - / x1.55 against final_identical | check_products new + old modes, -power 1 / 2; test.gpuecm GPU vs CPU values both ways; check_suite PASS |
| 14 | F-H | -param 4 (opt-in): twisted Edwards curves with Z/6 torsion (Starfish Thm 5.4), Edwards stage 1 on the GPU (kernel track d34537d, 0d8a56d), CPU reference in Montgomery form, stage 2 / save / resume via the Montgomery form (4051679 .. 2ada80a) | smoother curves (x1.04 per curve) and a cheaper stage 1 | -gpu default unchanged; -param 4 vs -param 2 same session: f/h 1.7409 -> 2.0266 (x1.164), curves/s x1.122 | x0.83-0.88 (s1 time) / same | residues = CPU at 60-300 digits and 8 forced shapes, planted p4, factor during construction, check_products edw, test.gpuecm; -param 1/2/3 byte-identical; check_suite PASS |
| 15 | G | -param 4 is the -gpu default; -param 2, then -param 3, where it cannot run (a0d5b77); tlevel.py --measure follows it (4a4e763) | x1.145-1.18 f/h over -param 2 (F-V, G) | primary bench unchanged (pins 3:1000); f/h 1.7817 (final_defaults) -> 2.0606 (final_defaults_p4) | s1 x0.81-0.85 of -param 2 / same | check_suite (default residues = CPU -param 4, forced-shape fallbacks), check_products 17 cells x 3 modes, edw_test 112 OK, test.gpuecm |
| 16 | H | special-form inputs (N \| 2^n ± 1): the -param 4 stage 1 modulo 2^n ± 1 (gpu_sp.cuh: full product + closed-form quotient, no reduction multiplies; both signs, L 2..32, n at run time), used when it times faster (bb41526; progress lines 2a99de8) | Cunningham-style cofactors had no special arithmetic on the GPU | primary bench unchanged (-0.35 %, noise; generic SASS identical) | special inputs: s1 x2.05-2.22 at full size, x1.73-1.80 at 0.9, x1.37-1.54 at 0.8, break-even 0.62-0.68 of the bits; end to end x1.39-1.68 (3e6 / 43e6) / same | sp_test 8.1 M checks; check.py special (special = generic = CPU, L_F 5..32, both folds, resume, planted in stage 1 and both stage 2s); check_suite, check_products 51 ok, edw_test 112 OK |
| 17 | I | the GPU's own default B2: 2-3 blocks of the dF level nearest to 3.0e10 (B1/1e7)^1.5 (bits/665)^0.5, dF capped by free memory (20d7ee4, 83b83fc; GMPECM_GPU_B2=cpu = GMP-ECM's); recommended B1 per factor size in README.gpu (ac2e44e, docs) | bestD's default lands on 4-6 blocks; the t4 study (B1 x1.5-2.6) | primary bench unchanged (B2MODE=cpu); f/h at the standard B1 x1.013 (155-300 digits), x1.036 (60/100); recommended B1 + rule vs standard B1 + old B2 x1.036 | - / more p per curve | check_suite, check_products 17 cells x 3 modes, test.gpuecm (GPU vs CPU with the GPU's B2 and -k) |
| 18 | J | stage 2: twisted transforms past the NTT-prime limit, long columns in two passes (k_ntt_c6), dF fit by the batch memory model, truthful "dF lowered" (2ba617c) | dF stopped at 2^20 (155-200 digits) / 2^19 (250-300) on any card | QUICK bench s2 x0.990-1.012 (same kernels); new dF on 8 GB: c250 / c270 dF 2^20 k 3, c100 dF 2^21 k 2; limit now 2^23 at 820-1020 bits (memory: 96 GB) | - / long products 1.75x faster per coefficient; forced twisted +0-3 % per curve | rns_test, polyalg_test (forced twists), check_products default + TWIST=3 + BIG (dF 2^20 / 2^21 = CPU), planted with TWIST=2, check_suite |
| - | K | integration of H, I and J on one branch: the B2 rule's CAP from J's memory model with the given S (else -6); check scripts keep both sides (BIG / TWIST cells, the CPU given the GPU's B2 and -k); bench.py parses the twisted-transform line | J lets dF 2^20 fit at 155-270 digits, the rule's CAP | primary QUICK bench 4.1206 (J_base_quick, before H/I/J) -> 4.1852 (every cell 0.96-0.99 of the time; same B2/dF/k) | - / same | check_suite 135 ok, check_products 51 + TWIST=3 51 + TWIST=0 17 + -dickson 3 51 + -power 2 8 + -k 3 2 + BIG 6, edw_test 112, rns/polyalg/sp_test ALL OK |
| - | L | stage 2 observable: -v progress lines of the polynomial stage 2 ("GPU stage 2: curves d/n (p%), ETA a + b = c seconds (~m ms/curves)", per group of curves and, inside one, per block; from 5 s on, then once per 5% of progress (first version: at most every 10 s); unit = one block of one curve, k + 2 per curve; wall-time ETA at the existing host waits), ETA on the BSGS giant-step lines, a stage-2 factor printed when its group finds it (gpu_s2_found_hook) and not again at the end | hours of silence with large dF; factors only after the whole stage 2 | stage 2 at c200 / c300 110e6 (160 / 40 curves, base vs new, -v on and off, 4 runs each): medians 29241 / 29259 vs 29205 / 29256 ms and 14035 / 14046 vs 14027 / 14034 ms; primary QUICK 4.1852 -> 4.1538 (stage 1, untouched, x1.003-1.008: session drift; s2 x1.000-1.007 but c155 43e6, whose K value was 0.923 of J_base_quick) | - / same | check_suite 136 ok (new: a planted stage-2 factor printed before a later group's "Product of G(f_i)" and once) |

### Tried and rejected (one line each; details in the sections)

* Stage 1: one-row gm_mul_ui in the even/odd layout for odd L (noise);
  removing the ladder's conditional subtractions (issue slots are not the
  limit at ~92 % of the IMAD.WIDE peak); a separate -param 1 kernel (not
  timed, +25 % kernel-set compile time).
* Stage-2 roots: L1/L2 prefetch of the next table point (slower);
  __launch_bounds__ (128, 3) on the solo step (1.9 KB spills); streaming
  stores (no change); top-down tables for the distributed step (2 %
  slower); 1024 progressions per SM (setup grows, stage 2 no faster);
  lowest inversion level fused with the final products (S5-3, < 1 %);
  streamed second operand to make 1 x 28..32 teams spill-free (more
  registers, not fewer); dedicated 10-product Edwards addition (can give a
  wrong invertible root, silently losing p); starting tables by finite
  differences across progressions (0.1 % at the target).
* RNS engine: 1D-grid / TM 128 / 3-4 blocks / mad.lo.cc variants of
  k_from_z (slower); fused 2^13 rows passes of the four-step transforms
  (no faster; opt-in GMPECM_RNS_SEG); Shoup or table-twiddle butterflies
  (twiddle loads cost what they save, < 1 %); k_to_z_mm TM 128, persistent
  k_to_z_p, a register prefetch, 4-5 blocks for RN 3 (no gain or spills);
  k_mul_corr folded into the inverse (S4-2, at most 0.6 %, not done);
  radix-16 passes for 2^14 rows (S4-4, -0.4 %, reverted), radix 16
  everywhere (+8..+50 %), __launch_bounds__ (1024) (+10 %); G - F and the
  reduction's sign inside the CRT (break its bound).
* Z/N and polynomial layer: one-kernel low + high - QF (uncoalesced, 12 ms
  per call; replaced by two tiled passes); warps mapped to one k across 32
  pairs (L1-bound); lazy sums below d = 4 (bandwidth bound); a batch /
  tree-cache policy change (S3-4: the optimum moves both ways by 0.5-3 %);
  restructuring the driver's host round trips (< 1 %).
* Defaults (E): x^1, x^2, Dickson(2) as the GPU's default S (0.5-2 % below
  Dickson(3)/(6)); Dickson(6) at B1 <= 43e6 (ties or loses); B2 0.5 x / 2 x
  / 4 x the default as the default (-4.5 / -1.1 / -5.5 % weighted).

### End to end

| | curves/s headline | factors per hour (weighted) | results |
|---|---|---|---|
| baseline (15188ce + build fix) | 2.9036 | 1.0050 | - |
| final_identical (abf0d8f, old defaults) | **4.3199 (x1.488)** | 1.4952 (x1.488) | identical (same curves, B2, dF, k, S; checked) |
| final_defaults (da3e1ed, -param 2 + GPU S) | 4.5374 (other p per curve) | **1.7817 (x1.773)** | different curves and S by design |
| -param 4, opt-in (entry F-H, FH_p4) | 4.9750 (other p per curve) | 2.0266 (x1.164 over -param 2 measured the same session, 1.7409) | Edwards curves, by design |
| **final_defaults_p4** (4a4e763, -param 4 the default + GPU S; entry G) | 5.0586 (other p per curve) | **2.0606 (x2.050)**; x1.157 over final_defaults, x1.180 over -param 2 the same session (1.7459) | Edwards curves, by design |

Per size, baseline -> final_identical (stage 1 has the same ratio at every
level; stage 2 and curves/s as a geometric mean over the five levels and
their range): c60 s1 x1.20, s2 x2.23, c/s x1.74; c100 x1.33, x2.00,
x1.64; c155 x1.30, x1.74, x1.49; c200 x1.28, x1.88, x1.51; c250 x1.26,
x1.72, x1.42; c270 x1.59, x1.54, x1.57; c300 x1.46, x1.37, x1.43 (table
in section V).  Factors per hour baseline -> final_defaults per size:
c60 x2.05, c100 x1.89, c155 x1.77, c200 x1.78, c250 x1.70, c270 x1.87,
c300 x1.70; per level 3e6 x1.64, 11e6 x1.75, 43e6 x1.64, 110e6 x1.99,
260e6 x1.90 (per-cell table in entry E).  Caveat as above: the f/h
figures for -param 2 and for the S change come from GMP-ECM's model, the
curves/s figures from measurement only.

### Remaining ideas, ranked (estimated effect on factors per hour at the new defaults)

1. (Done for Z/6, a = -1: -param 4, entry F-H, x1.164.  Z/12 or
   Z/2 x Z/8 with a = 1 would add about 0.8 points of smoothness for a
   1-2 % slower a = 1 addition: REPORT.md, EDW_PROTOTYPE.md.)  Edwards
   curves with Z/12 or Z/2 x Z/8 torsion (GMP-ECM's -torsion
   families, twisted Edwards a = -1), stage 1 in extended coordinates with
   a signed window (~8-8.5 products per bit against the -param 2 ladder's
   10): +10-20 % if those families' smoothness gain over Z/6 holds on the
   GPU's sigma range; large work (new stage-1 kernels, curve construction,
   a stage-2 entry point; the roots are Edwards already), and GMP-ECM's
   probability model has no correction for these families, so the gain
   needs its own validation first.  (In progress: the Z/6 family, a = -1,
   gpu_dev/EDW_PROTOTYPE.md; its production stage-1 kernels are entry F-K:
   0.835x the -param 2 ladder's stage-1 time, size-weighted, 0.83-0.85 at
   250-300 digits.)
2. CPU threads assisting stage 2 (15 idle cores; a core does stage 2 ~80x
   slower than the GPU, so ~15-18 % more stage-2 capacity, which is now
   25-30 % of the time): +3-5 %, medium work (curve hand-off, sync thread
   must block instead of spin).
3. B2 / dF / k retune: B2 = 2 x default gains 1-3 % at B1 >= 110e6 for 200+
   digits, 0.5 x up to 5 % at 60-100 digits (measured, entry E); k and dF at
   fixed B2 not measured: +1-3 % weighted if made size and level dependent.
4. Tensor-core (mma.sync int8) products for the base conversions (to_z /
   from_z, 16-23 % of the stage-2 kernels, at the IMAD.WIDE roofline):
   -5..-8 % stage 2, +1.5-2.5 %; large work.
5. Small roots items (fd[S] from shared memory, a spill-free 1 x 32 team,
   a chunked Montgomery trick for the inversion): about -1 % stage 2 each
   at the affected sizes, +0.5-1 % together.
6. RNS / polynomial small items (Z/N storage of cached tree levels reused
   for the cache, a 2^14 fused convolution, the reduction's two zn_lin
   passes as one kernel): ~1 % stage 2 each, +0.5-1 % together.
7. Team step for S = 12 (teams across warps or two points per lane): up
   to -10 % stage 2 at S = 12, i.e. only for an explicit -dickson 12 or
   the old defaults; 0 at the new defaults (S = 3 / 6).
8. Lazy Z/N kernels for the distributed shapes above 32 limbs (1000-1500
   bits): 2-3x on those levels, ~-5 % stage 2 there; 0 in the bench.
9. Karatsuba in the Z/N tree levels: < 0.5 % (the lazy sums leave 3
   product units of fixed cost per output; levels below d = 4 are
   bandwidth bound).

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

Since entry E the -gpu defaults are -param 2 and the GPU's own
Brent-Suyama degree; the primary bench still measures the old
computation: stage 1 pins -sigma 3:1000, stage 2 resumes -param 3 save
files, and bench.py (SMODE=cpu, its default) passes the CPU's choice of S
explicitly (-dickson 6/12/12/30/30 at the five levels), which gives
bit-identical results to the old default.  The new defaults are measured
by `tlevel.py --measure LABEL --param 2 --smode gpu` (factors per hour;
`final_defaults` in the summary).

Caution for later changes: the metric is curves/s at the default B2 and
the old Brent-Suyama degree.  A change that alters B2, dF/k or S (e.g. choose_S,
ecm.c:1532) changes the success probability per curve and must be judged by
expected time to find a factor (-v prints it), not by this headline.

### Secondary metric: factors per hour (gpu_dev/bench/tlevel.py)

    gpu_dev/bench/tlevel.py gpu_dev/bench/results/A.tsv [B.tsv ...]
    gpu_dev/bench/tlevel.py --measure LABEL --param 2 [--extra "-k 4"] [--b2 "100*b1"] [--smode gpu]
    gpu_dev/bench/tlevel.py --validate      # model vs ecm -v, CPU only, ~10 s

For alternatives that change the success probability per curve (another
-param, B2, dF/k, S): each cell (size, B1) gets the target factor size of
its B1 level, 40/45/50/55/60 digits for B1 = 3e6/11e6/43e6/110e6/260e6, and
the probability p that one curve finds such a factor from GMP-ECM's own
model, exactly the "Expected number of curves" (= 1/p) that ecm -v prints:
ecmprob (B1, B2, 10^(digits-0.5)/c, dF^2 k, S) (rho.c, through
gpu_dev/bench/tlevel_prob.c linked with .libs/libecm.a), c = 0.3305 for
param 3, 0.4164 for param 1, 1 for param 2 (print_expcurves, ecm.c), with
the param, B2, dF, k and S of the GPU run itself (bench.py records param,
B2, dF, k and the flags per cell, and the GPU run's own printed expected
curves at the cell's level, which tlevel.py checks its model against; S is
derived as ecm does: -power/-dickson if given, else choose_S (B2 - B1);
1 for BSGS).
With t = measured seconds per curve (s1 + s2 of the cell):

    expected time per factor = t / p,   factors per hour = 3600 p / t

Secondary headline = weighted geometric mean of factors per hour, same
weights as the primary.  It is the metric for "-param 2 vs 3" or "-k 4"
kinds of changes; for a change that keeps p (any pure speedup) it moves
exactly with the primary curves/s.  bench.py takes PARAM (1/2/3, sigma
PARAM:1000, stage 2 from a -param PARAM save file), EXTRA (ecm flags for
every run) and B2 (Python expression of b1) for such alternatives; with none
of them set it measures exactly as before (primary headline unchanged).
GPU_LOCK=FILE (bench.py, check.py, check_suite.sh) holds flock on FILE for
each ecm run, for a GPU shared with other jobs.

Validation (`--validate`): for c155 3e6, c200 11e6, c300 43e6 (param 3),
c200 110e6 and c100 260e6 (param 2), c250 43e6 (param 1), the model gives
the CPU ecm -v table at 35..80 digits to within its rounding (worst
0.96 of the rounding step), with the dF, k, B2 and S that run printed (the
CPU's defaults equal the GPU's here: same B2, dF 2^14..2^18, k 2,3,5,4,4).
At the default (param 3) cells p is 1/2872, 1/5429, 1/9009, 1/21207,
1/49588 for the five levels (the same for every size: the model does not
depend on N); `tlevel.py results/C2_final.tsv` (an older file without
the new columns: param 3, S from choose_S) gives **1.1784 factors per
hour** weighted
(c200: 53.1, 7.58, 1.37, 0.186, 0.036 per hour at 3e6 .. 260e6).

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
headline delta, check_suite result.)  The campaign ran as parallel tracks on
branches merged into perf-loop; the sections below are in the order the
tracks were merged (stage 1 and stage 2 on 11-29, then S3 RNS and S3 Z/N,
D, then S4 and S5 on 11-30), each track's items in the order they were
made.  Track headings are level 3, items level 4.

### Stage-1 track (A, B, C1, C2; bench C2_final)

#### A. Solo stage-1 kernels up to L = 32, N and 2N from constant memory

What: the solo stage-1 kernel takes N and 2N by value in a new kernel
parameter (`gpu_s1_const`, gpu_common.cuh); kernel parameters live in
constant bank 0, which IMAD/IADD3 read directly as operands, so the
modulus costs no registers (all curves share N).  That freed the 2L
registers needed to compile solo L = 30 and 32 (GPU_SOLO_MAX_L 28 -> 32;
new kernel sets gpu_kset_20.cu = solo 29..30, gpu_kset_21.cu = solo
31..32, both in GPU_KSETS=dev; Makefile.am, gpu_kernels.cu).  Solo now
covers inputs up to 1020 bits (~307 digits); the planner's timing picks
it (it beats TPI = 2 at 270 and 300 digits, see below).  Stage-2 BSGS
solo kernels are compiled for L = 30/32 too; they spill (s2_main L = 32:
2280 B stack) but still time slightly better than the 2x16 shape they
replace (c300, -gpubsgs B1 2e4 B2 2e6: 0.224 vs 0.240 ms/curve).

Registers (cuobjdump/-Xptxas -v): L = 28 255 -> 254 regs (8 B spill);
L = 30 255 regs, 164 B spill; L = 32 255 regs, 184 B spill.  The spills
cost little: L = 32 runs at 94 % of the IMAD model, L = 30 at 87 %.

The constant-memory N is not better for every L.  Back-to-back
gpu_dev/s1_bench.cu (new: stage-1 kernel throughput + GMP check at one
shape), ns per curve-bit, const vs global:

| L | 3 | 5 | 7 | 9 | 11 | 13 | 15 | 4 | 6 | 8 | 10 | 12 | 14 | 16 | 18 | 20 | 24 | 26 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| const | .081 | .197 | .343 | .553 | .817 | 1.167 | 1.627 | .108 | .233 | .400 | .640 | .903 | 1.316 | 1.720 | 2.031 | 2.490 | 3.418 | 4.031 |
| global | .084 | .182 | .343 | .577 | .885 | 1.237 | 1.683 | .109 | .233 | .401 | .657 | .995 | 1.234 | 1.745 | 1.982 | 2.446 | 3.772 | 4.213 |

so L = 5, 14, 18, 20 keep N in registers (gpu_s1_kc in
gpu_stage1_kernel.cuh); 28-32 need the constants.

Bench `A_solo32` (full, measured with the constants for every L, i.e.
before the per-L table; c155 = L 18 then lost 3 % in stage 1, which the
table gives back: c155 B1 1e5 stage 1 3423 ms baseline, 3532 const,
3371 ms with the table):

    size      B1 |    s1 old    s1 new      x |   c/s old   c/s new      x
      60   3e+06 |      1.53      1.55  0.986 |   191.568   191.893  1.002
      60 1.1e+07 |      5.58      5.67  0.985 |    54.538    54.664  1.002
      60 4.3e+07 |     21.80     22.12  0.985 |    16.863    16.807  0.997
      60 1.1e+08 |     55.76     56.59  0.985 |     5.502     5.345  0.972
      60 2.6e+08 |    131.79    133.75  0.985 |     2.489     2.477  0.995
     100   3e+06 |      3.92      3.69  1.063 |   105.049   106.967  1.018
     100 1.1e+07 |     14.32     13.49  1.061 |    29.509    30.250  1.025
     100 4.3e+07 |     55.92     52.71  1.061 |     8.845     9.094  1.028
     100 1.1e+08 |    143.06    134.83  1.061 |     2.902     2.987  1.029
     100 2.6e+08 |    338.12    318.68  1.061 |     1.339     1.377  1.028
     155   3e+06 |      8.75      9.03  0.969 |    54.975    53.869  0.980
     155 1.1e+07 |     32.00     33.02  0.969 |    15.194    14.934  0.983
     155 4.3e+07 |    125.01    128.99  0.969 |     4.456     4.376  0.982
     155 1.1e+08 |    319.80    329.98  0.969 |     1.507     1.477  0.980
     155 2.6e+08 |    755.87    779.92  0.969 |     0.680     0.670  0.985
     200   3e+06 |     13.16     13.04  1.010 |    37.948    37.994  1.001
     200 1.1e+07 |     48.17     47.70  1.010 |    10.252    10.294  1.004
     200 4.3e+07 |    188.19    186.37  1.010 |     3.034     3.045  1.004
     200 1.1e+08 |    481.43    476.76  1.010 |     0.984     0.990  1.006
     200 2.6e+08 |   1137.88   1126.84  1.010 |     0.444     0.449  1.013
     250   3e+06 |     21.00     20.88  1.006 |    25.829    25.888  1.002
     250 1.1e+07 |     76.89     76.44  1.006 |     7.054     7.045  0.999
     250 4.3e+07 |    300.47    298.72  1.006 |     2.025     2.034  1.004
     250 1.1e+08 |    768.67    764.19  1.006 |     0.678     0.681  1.005
     250 2.6e+08 |   1816.77   1806.17  1.006 |     0.304     0.305  1.005
     270   3e+06 |     30.69     25.60  1.199 |    20.252    22.577  1.115
     270 1.1e+07 |    112.36     93.78  1.198 |     5.541     6.179  1.115
     270 4.3e+07 |    439.05    366.50  1.198 |     1.565     1.766  1.129
     270 1.1e+08 |   1123.20    937.62  1.198 |     0.543     0.605  1.114
     270 2.6e+08 |   2654.72   2216.07  1.198 |     0.241     0.269  1.116
     300   3e+06 |     34.12     27.04  1.262 |    18.476    21.287  1.152
     300 1.1e+07 |    124.95     99.04  1.262 |     5.082     5.842  1.150
     300 4.3e+07 |    488.28    387.03  1.262 |     1.429     1.668  1.167
     300 1.1e+08 |   1249.16    990.13  1.262 |     0.502     0.576  1.149
     300 2.6e+08 |   2952.43   2340.19  1.262 |     0.222     0.256  1.158
    HEADLINE over 35 common cells: 2.9036 -> 3.0410 curves/s (+4.73 %)

Stage 1 x1.20 at 270 digits (2x15 -> 1x30), x1.26 at 300 (2x16 -> 1x32).
Note: run-to-run drift of the whole GPU between sessions is up to ~2-3 %
(c155 stage 1 3423 / 3435 / 3532 ms in different runs of the same kind of
binary), so single-cell changes below ~3 % in different runs are not
significant; per-L decisions were made from back-to-back A/B runs.

Correctness: check_suite PASS (full build: residues incl. default shapes
1x30 at c270 and 1x32 at c300, planted incl. c300 BSGS on solo L = 32,
test.gpuecm incl. 2^1018-1 / 2^1019-1 on 1x32).

#### B. Dedicated Montgomery squaring for solo even L

What: gm_sqr_eo (gpu_mont.cuh, additive; gm_sqr dispatches to it for solo
even L, -DGM_SOLO_EO_MUL_SQR restores the full product).  It keeps the
even/odd accumulator layout of gm_mul_eo (all IMAD.WIDE pairs aligned) and
the interleaved row-by-row reduction, but row r of the square multiplies
a_r only by the limbs i >= r, the ones above r doubled:
a^2 = sum_r a_r W^r (a_r W^r + 2 sum_(i>r) a_i W^i).  The doubling comes
from D = 2a (fits L limbs since a < R/4), with u_(r+1) = D_(r+1) - c_r
and a_r recomputed from D (one SHF / LOP per row), so no extra registers
beyond D.  Because the leading products of a row are absent, the two-limb
shift of the odd accumulator is done by the reduction's chain instead (no
carry ripple).  The partial sums agree with those of a*a mod W^(r+1), so
the quotient digits and the result are bit-identical to gm_mul_eo (a, a)
and every bound of the ladder table is unchanged.  IMAD.WIDE per ladder
step at L = 22: 8561 -> 7637 (-10.8 %; the 4 squarings save L(L-1)/2
products each).

gpu_arith_test.cu gained -DSOLO_ONLY (solo L 2..32 only, quick build):
ALL OK at 8 iterations.  The constant-N table was re-measured with the
squaring (s1_bench, ns per curve-bit, old sqr = full product with the A
table; c / g = N from constants / registers):

| L | 4 | 6 | 8 | 10 | 12 | 14 | 16 | 18 | 20 | 22 | 24 | 26 | 28 | 30 | 32 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| old sqr | .116 | .250 | .402 | .635 | .896 | 1.224 | 1.706 | 1.967 | 2.412 | 2.904 | 3.376 | 4.014 | 4.673 | 5.753 | 6.011 |
| sqr, c | .111 | .216 | .369 | .577 | .819 | 1.162 | 1.518 | 1.698 | 2.084 | 2.609 | 3.044 | 3.586 | 4.194 | 4.735 | 5.325 |
| sqr, g | .111 | .216 | .369 | .588 | .895 | 1.091 | 1.478 | 1.846 | 2.120 | 2.667 | 3.181 | 3.696 | 4.575 | 5.224 | 5.609 |

-> registers for L = 5, 14, 16 only.  Stage-1 kernel speedup (best new
vs old): 4-14 % for L 4..32 (L 22: 10 %, L 30: 18 %, L 32: 11 %).  Odd L
(<= 15) keep gm_sqr_solo (unchanged); the planner still prefers 1x7 and
1x11 over 1x8 / 1x12 at 60 / 100 digits.  (s1_bench repeats of one
binary vary by up to ~5 % at 3000 bits; the table rows were run back to
back.)

Bench `B_sqr` vs `A_solo32`:

     size      B1 |    s1 old    s1 new      x |   c/s old   c/s new      x
       60   3e+06 |      1.55      1.51  1.027 |   191.893   192.256  1.002
       60 1.1e+07 |      5.67      5.51  1.029 |    54.664    54.581  0.998
       60 4.3e+07 |     22.12     21.49  1.029 |    16.807    17.023  1.013
       60 1.1e+08 |     56.59     54.97  1.030 |     5.345     5.465  1.023
       60 2.6e+08 |    133.75    129.91  1.030 |     2.477     2.504  1.011
      100   3e+06 |      3.69      3.60  1.025 |   106.967   109.463  1.023
      100 1.1e+07 |     13.49     13.17  1.025 |    30.250    30.728  1.016
      100 4.3e+07 |     52.71     51.43  1.025 |     9.094     9.212  1.013
      100 1.1e+08 |    134.83    131.55  1.025 |     2.987     3.028  1.014
      100 2.6e+08 |    318.68    310.92  1.025 |     1.377     1.394  1.012
      155   3e+06 |      9.03      7.51  1.203 |    53.869    59.224  1.099
      155 1.1e+07 |     33.02     27.43  1.204 |    14.934    16.394  1.098
      155 4.3e+07 |    128.99    107.13  1.204 |     4.376     4.854  1.109
      155 1.1e+08 |    329.98    274.06  1.204 |     1.477     1.614  1.093
      155 2.6e+08 |    779.92    647.75  1.204 |     0.670     0.736  1.098
      200   3e+06 |     13.04     11.51  1.132 |    37.994    40.585  1.068
      200 1.1e+07 |     47.70     42.11  1.133 |    10.294    10.930  1.062
      200 4.3e+07 |    186.37    164.53  1.133 |     3.045     3.270  1.074
      200 1.1e+08 |    476.76    420.89  1.133 |     0.990     1.047  1.057
      200 2.6e+08 |   1126.84    994.77  1.133 |     0.449     0.474  1.055
      250   3e+06 |     20.88     18.38  1.136 |    25.888    27.749  1.072
      250 1.1e+07 |     76.44     67.29  1.136 |     7.045     7.545  1.071
      250 4.3e+07 |    298.72    262.92  1.136 |     2.034     2.192  1.078
      250 1.1e+08 |    764.19    672.62  1.136 |     0.681     0.725  1.065
      250 2.6e+08 |   1806.17   1589.74  1.136 |     0.305     0.325  1.067
      270   3e+06 |     25.60     20.74  1.234 |    22.577    25.361  1.123
      270 1.1e+07 |     93.78     75.94  1.235 |     6.179     6.947  1.124
      270 4.3e+07 |    366.50    296.75  1.235 |     1.766     2.013  1.140
      270 1.1e+08 |    937.62    759.15  1.235 |     0.605     0.677  1.119
      270 2.6e+08 |   2216.07   1794.25  1.235 |     0.269     0.304  1.129
      300   3e+06 |     27.04     23.37  1.157 |    21.287    23.091  1.085
      300 1.1e+07 |     99.04     85.57  1.157 |     5.842     6.344  1.086
      300 4.3e+07 |    387.03    334.37  1.157 |     1.668     1.829  1.096
      300 1.1e+08 |    990.13    855.39  1.158 |     0.576     0.626  1.086
      300 2.6e+08 |   2340.19   2021.73  1.158 |     0.256     0.279  1.089
    HEADLINE over 35 common cells: 3.0410 -> 3.2846 curves/s, speedup 1.0801x (+8.01%)

Stage 1 x1.13-1.14 at 200/250 digits, x1.20 at 155 (L 18: squaring plus
the constant N, which now wins there), x1.23 at 270 (L 30, also fewer
spills), x1.16 at 300; 60/100 digits (odd L, unchanged kernels) +2.5 %,
i.e. drift.  Headline 3.0410 -> 3.2846 (+8.0 %); vs baseline 2.9036 ->
3.2846 (+13.1 %).  Stage 2 unchanged (within noise).

Correctness: check_suite PASS (full build: 22 residue comparisons, 12
planted, test.gpuecm).

#### C1. Even/odd product and squaring for odd solo L (all L 3..31 solo)

What (an item-C ladder-level saving: fewer limbs per number): odd L had
only the rotating-accumulator product (gm_rows, misaligned pairs) and
gm_sqr_solo, and above L = 16 no solo kernel at all, so an odd limb count
ran as L + 1.  New gm_mul_eox / gm_sqr_eox (gpu_mont.cuh, additive; same
algorithms as gm_mul_eo / gm_sqr_eo): accumulators of L + 1 entries, the
missing multiplicand limb L counts as zero and its products are left out
(a carry chain over it becomes two additions), L rows so R = W^L and the
results equal the L-limb CIOS product (same quotient digits).  gm_mul /
gm_sqr dispatch to them for solo odd L >= GM_EOX_MIN_L (3; 99 disables).
GPU_SOLO_ODD_MAX_L 16 -> 32, so kernel sets 14-21 now also hold the odd
L 17..31 (full build 5:50 -> 7:07).  The planner times L and L + 1 for an
odd limb count as before and now picks the odd L everywhere: c60 1x7,
c100 1x11, c155 1x17 (was 1x18), c200 1x21 (was 1x22), c250 1x27 (was
1x28), c270 1x29 (was 1x30).  gm_mul_ui keeps the old one-row form.

gpu_arith_test -DSOLO_ONLY with L 3, 5, 7, 11, 15, 17, 21, 27, 29, 31
added: ALL OK.  s1_bench (20000 bits, ns per curve-bit), old odd forms
vs new, and the even neighbour from item B:

| L | 3 | 5 | 7 | 9 | 11 | 13 | 15 | 17 | 21 | 27 | 29 | 31 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| old odd | .0763 | .193 | .346 | .557 | .830 | 1.171 | 1.664 | - | - | - | - | - |
| new odd | .0690 | .168 | .294 | .464 | .675 | 1.023 | 1.355 | 1.534 | 2.362 | 3.861 | 4.423 | 5.052 |
| L+1 (B) | .111 | .216 | .369 | .577 | .819 | 1.162 | 1.518 | 1.698 | 2.609 | 4.194 | 4.735 | 5.325 |

Registers: odd L up to 25 fit without spills (L 21: 234), L 27/29/31 spill
24/124/176 B (255 registers).

Bench `C1_oddeo` vs `B_sqr`:

     size      B1 |    s1 old    s1 new      x |   c/s old   c/s new      x
       60   3e+06 |      1.51      1.29  1.171 |   192.256   199.514  1.038
       60 1.1e+07 |      5.51      4.70  1.172 |    54.581    57.511  1.054
       60 4.3e+07 |     21.49     18.33  1.173 |    17.023    18.073  1.062
       60 1.1e+08 |     54.97     46.88  1.172 |     5.465     5.776  1.057
       60 2.6e+08 |    129.91    110.81  1.172 |     2.504     2.636  1.053
      100   3e+06 |      3.60      2.95  1.223 |   109.463   116.227  1.062
      100 1.1e+07 |     13.17     10.75  1.225 |    30.728    33.057  1.076
      100 4.3e+07 |     51.43     41.96  1.225 |     9.212    10.092  1.095
      100 1.1e+08 |    131.55    107.34  1.226 |     3.028     3.264  1.078
      100 2.6e+08 |    310.92    253.70  1.226 |     1.394     1.523  1.092
      155   3e+06 |      7.51      6.72  1.117 |    59.224    62.123  1.049
      155 1.1e+07 |     27.43     24.53  1.118 |    16.394    17.194  1.049
      155 4.3e+07 |    107.13     95.79  1.118 |     4.854     5.130  1.057
      155 1.1e+08 |    274.06    245.03  1.118 |     1.614     1.686  1.045
      155 2.6e+08 |    647.75    579.12  1.119 |     0.736     0.771  1.047
      200   3e+06 |     11.51     10.38  1.109 |    40.585    42.307  1.042
      200 1.1e+07 |     42.11     37.97  1.109 |    10.930    11.457  1.048
      200 4.3e+07 |    164.53    148.31  1.109 |     3.270     3.455  1.056
      200 1.1e+08 |    420.89    379.40  1.109 |     1.047     1.094  1.045
      200 2.6e+08 |    994.77    896.72  1.109 |     0.474     0.500  1.055
      250   3e+06 |     18.38     16.84  1.091 |    27.749    28.933  1.043
      250 1.1e+07 |     67.29     61.63  1.092 |     7.545     7.881  1.045
      250 4.3e+07 |    262.92    240.80  1.092 |     2.192     2.308  1.053
      250 1.1e+08 |    672.62    616.00  1.092 |     0.725     0.756  1.042
      250 2.6e+08 |   1589.74   1455.91  1.092 |     0.325     0.341  1.049
      270   3e+06 |     20.74     19.38  1.070 |    25.361    26.268  1.036
      270 1.1e+07 |     75.94     70.94  1.071 |     6.947     7.197  1.036
      270 4.3e+07 |    296.75    277.17  1.071 |     2.013     2.095  1.040
      270 1.1e+08 |    759.15    709.07  1.071 |     0.677     0.700  1.035
      270 2.6e+08 |   1794.25   1675.88  1.071 |     0.304     0.315  1.036
      300   3e+06 |     23.37     23.47  0.996 |    23.091    23.053  0.998
      300 1.1e+07 |     85.57     85.95  0.995 |     6.344     6.328  0.998
      300 4.3e+07 |    334.37    335.90  0.995 |     1.829     1.826  0.999
      300 1.1e+08 |    855.39    859.31  0.995 |     0.626     0.623  0.996
      300 2.6e+08 |   2021.73   2031.00  0.995 |     0.279     0.279  0.998
    HEADLINE over 35 common cells: 3.2846 -> 3.4129 curves/s, speedup 1.0391x (+3.91%)

Stage 1 x1.17 (c60), x1.22 (c100), x1.12 (c155), x1.11 (c200), x1.09
(c250), x1.07 (c270); c300 (L 32, unchanged) 0.995 = noise.  Headline
3.2846 -> 3.4129 (+3.9 %); vs baseline +17.5 %.

Correctness: check_suite PASS (full build; the default shapes are now
1x7, 1x11, 1x17, 1x21, 1x27, 1x29, 1x32; c155 BSGS planted runs on the
solo L 17 stage-2 kernels).

#### C2. Register cap (min blocks per SM) and constant-N table, solo L <= 16

What: gpu_s1_minb (gpu_stage1_kernel.cuh) gives the stage-1 kernel
`__launch_bounds__ (128, k)`: k = 4 for solo L 12..15, 6 for L 7/8, else
1 (ptxas's own choice).  The constant-N table (item A) re-measured with
the odd even/odd forms: N from registers only for L 14 and 16 now.
s1_bench, 20000 bits, ns per curve-bit (c/g = N from constants /
registers, mK = min K blocks with the table's N):

| L | 3 | 5 | 7 | 8 | 9 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 21 | 27 | 29 | 31 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| c | .0718 | .166 | .304 | - | .477 | .696 | - | 1.052 | - | 1.393 | - | 1.573 | 2.418 | 3.928 | 4.501 | 5.162 |
| g | .0729 | .174 | .315 | - | .498 | .783 | - | .984 | - | 1.297 | - | 1.672 | 2.504 | 4.220 | 5.006 | 5.524 |
| m1 | | | | .390 | | | .900 | | 1.143 | | 1.456 | | | | | |
| m4 | .0713 | .174 | .305 | .389 | .482 | .697 | .815 | .973 | 1.097 | 1.281 | 1.462 | | | | | |
| m6 | .0713 | .174 | .300 | .382 | .486 | .719 | .853 | 1.030 | 1.230 | 1.436 | 2.120 | | | | | |

(m4 at L 12..16 with c / g: 12 .813/.848, 13 .978/1.037, 14 1.103/1.097,
15 1.287/1.288, 16 1.469/1.469.)  Gains: L 12 -9 %, L 13 -7 %, L 14 -4 %,
L 15 -8 %, L 8 -2 %, L 7 -1 %, L 5 -4 % (constant N).  In the real
program 2^401-1 (L 13) times 0.949 ns per curve-bit (was 1.05).

None of the bench sizes uses L 12..16 (c60 is L 7: ~1 %), so the headline
effect is below 1 % (not re-benchmarked; c60 is 3 % of the weight).
Kept as a separate commit because it is a 4-9 % stage-1 gain for
380-510 bit inputs (115-150 digits), outside the bench; drop the commit if
only the headline counts.

Correctness: check_suite PASS (full build).

Bench `C2_final` (git 60a4585, all of A, B, C1, C2) vs `C1_oddeo`: 3.4129
-> 3.4046 (-0.24 %, noise: every size's stage 1 moved 0.1-1.3 % the same
way, including L that C2 did not touch; c60 +0.4 %).  vs `baseline`:
**2.9036 -> 3.4046 curves/s (+17.3 %)**.  Stage 1 per size vs baseline
(same ratio at every B1): c60 x1.19, c100 x1.31, c155 x1.29, c200 x1.26,
c250 x1.24, c270 x1.58, c300 x1.45.  Stage 2 unchanged.

Tried, not kept:

* odd-L one-row gm_mul_ui in the even/odd layout (gm_mul_ui_eox) instead of
  gm_row + gm_fold: L 7 / 11 / 17 / 21 / 27 / 29 at 20000 bits
  0.293 / 0.682 / 1.546 / 2.389 / 3.876 / 4.457 ns (old) vs
  0.295 / 0.682 / 1.546 / 2.368 / 3.874 / 4.522 ns: noise, reverted.
* spills of solo L 27-32 (24-184 B): no measurable cost (each L within
  ~1 % of the L^2 scaling of its spill-free neighbours), so no ladder
  reordering or explicit stores were tried.
* the stage-1 kernel at L 21 issues 6953 IMAD.WIDE and ~2700 other
  instructions per ladder step and runs at ~92 % of the IMAD.WIDE peak
  (32 per SM per clock): issue slots are not the limit, so removing the
  conditional subtractions / adds of the ladder would not help.  Host-side
  items (per-launch sync, pacing) stay < 0.5 % (profile above).

### Stage-2 track (S2-A, S2-B; bench S2_final)

#### S2-A. Stage-2 sub-batch sized by device memory (gpu_s2poly.cu s2p_batch)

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
new: # label=itemA git=989304f+dirty quick=0 reps=3 s2reps=3 headline_curves_per_s=3.135392 elapsed_s=1583 noise_med=0.0021 noise_max=0.0080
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

#### S2-B. Roots of F and G: solo kernels, timed shapes, window 8, solo Z/N tree

Starting point (after A; nsys, c200 43e6, 38 curves, stream overlap off
so that kernel times add up): kernels 5.12 s, of which roots step 1.53 s,
Z/N tree levels (rt_tree_kernel, part of the roots module) 0.31 s, roots
scalar setup 0.25 s, and the RNS polynomial work 2.4 s (k_ntt_rad 0.99,
k_from_z 0.42, k_to_z 0.40, k_mul 0.35, k_ntt_small 0.24).  With A's
batches the roots no longer dominate: at 11e6-43e6 they are 35-40 % of
stage 2, at 110e6 about 55 %.  (GMPECM_S2POLY_PROF/ROOTS_PROF time with
a sync after every phase; the overlap of the roots stream with the
polynomial work is real but small: 4.80 s vs 4.88 s without it.)

Why the step kernel ran at ~30 % of stage 1's product rate in the
baseline: mostly fill (2 curves per sub-batch at 110e6: 2 x 2944
instances, a quarter of the GPU; item A fixed most of that, step time per
curve halved) and the distributed shape (TPI >= 2, chosen by the A10 rule
"L <= 12").  Measured on the 3070 with the new timing harness, ns per
Edwards addition GPU-wide at full fill (gpu_dev/roots_solo_bench.cu and
rt_time_step):

| limbs | solo | 2 x | 4 x | 8 x | chosen |
|---|---|---|---|---|---|
| 7 (c60) | 1x8 0.78-0.93 | 2x4 1.60 | 4x2 2.76 | 8x1 5.34 | solo |
| 11 (c100) | 1x12 1.66 | 2x6 2.37 | 4x3 3.35 | 8x2 8.62 | solo |
| 17 (c155) | 1x18 5.05 | 2x9 4.03 | 4x5 5.85 | 8x3 11.5 | 2x9 |
| 21 (c200) | 1x22 8.26 | 2x12 6.58-7.12 | 4x6 8.15 | 8x3 11.5 | 2x12 |
| 27 (c250) | 1x28 15.5 | 2x16 18.0 | 4x8 12.6 | 8x4 17.1 | 4x8 |
| 29-32 (c270, c300) | 1x30/32 18.5/20.5 | 2x16 18.0 | 4x8 12.7 | 8x4 17.2 | 4x8 |

The same additions with the second point in L1/L2 run at 3.9-4.1 ns at
L = 22 (stage 1's rate: 4.2 ns for 11 products), from DRAM 6.3 ns, from
DRAM plus the stores of the results 7.8 ns, the real step 8.2-8.7 ns:
the solo step is bound by the DRAM traffic of the finite-difference
tables (one point loaded and one stored per addition, 2 warps per SM
sub-partition at 255 registers), not by arithmetic.  Instruction counts
per addition are the same as the register-only loop (cuobjdump).

What changed (gpu_roots_sb.cuh: the schoolbook kernels moved out of
gpu_roots.cu; gpu_roots_solo.cu + gpu_roots_solo1..4.cu: solo kernels for
even L = 4..32, compiled in parallel with gpu_roots.cu):

* Solo (one thread per curve instance) kernels for setup, step, vec, and
  the Z/N tree and transposed-evaluation levels: gpu_mont.cuh's SOLO
  products, N and 2N from __constant__ memory (no registers; IMADs take
  them as c[][] operands), the Edwards addition rewritten (rt_add_lean)
  with the second point read as needed so that only P plus two numbers
  are live; the progression tables in a 32-column blocked layout (limbs
  at constant offsets: without it the step kernel spilled 736 bytes); the
  solo step updates the table top-down (fd[t] += new fd[t+1]; host
  coefficients Delta^t f(-t), rt_coeffs DESC), so the running sum stays in
  registers, and stages the next point to add into shared memory with
  cp.async while the current addition runs.
* Shapes chosen by timing (rt_pick_shape: the step kernel of each TPI =
  1..32 with the fewest limbs, at its fill, on zeros; rt_pick_zshape: the
  Z/N tree kernel, solo vs rt_shape's choice), once per limb count;
  GMPECM_ROOTS_PROF prints them.  Solo wins the roots at <= 12 limbs and
  the Z/N tree at all sizes measured (c200: 3.5 vs 5.1 ns per coefficient;
  solo also skips the products with a zero factor, half of them).
* Fixed-base window up to 8 (was 4): w minimises (E + 2^w) K additions
  (E coefficients per curve, K digits) within RT_WCAP (2 dF numbers per
  curve) and a quarter of free memory; the progressions' balance target
  uses K at w = 8.  Scalar setup time halves (c200 110e6: 1088 -> 546 ms
  per 16 curves).
* s2p_bytes budgets the wider table (A's memory model).

Correctness: the roots are the same affine values (projective factors
differ: other addition chains, zero digits skipped in solo, top-down
tables), so every "Product of G(f_i)" is identical.  New
gpu_dev/check_products.sh compares them with GMP-ECM's CPU stage 2
(-cpustage2) on resume files of every bench size: 17 cells (3e6, 11e6 all
sizes; 110e6 at 155/200/300 digits) PASS; check_suite PASS.

Result (itemB vs itemA):

```
old: # label=itemA git=989304f+dirty quick=0 reps=3 s2reps=3 headline_curves_per_s=3.135392 elapsed_s=1583 noise_med=0.0021 noise_max=0.0080
new: # label=itemB git=e135e76+dirty quick=0 reps=3 s2reps=3 headline_curves_per_s=3.209741 elapsed_s=1431 noise_med=0.0020 noise_max=0.0088
 size      B1 |    s1 old    s1 new      x |    s2 old    s2 new      x |   c/s old   c/s new      x
   60   3e+06 |      1.51      1.52  0.994 |      3.31      2.97  1.116 |   207.431   222.832  1.074
   60 1.1e+07 |      5.50      5.54  0.994 |     10.37      8.86  1.170 |    63.001    69.440  1.102
   60 4.3e+07 |     21.48     21.61  0.994 |     32.17     27.95  1.151 |    18.641    20.178  1.082
   60 1.1e+08 |     54.94     55.29  0.994 |     77.15     62.15  1.241 |     7.571     8.516  1.125
   60 2.6e+08 |    129.84    130.68  0.994 |    162.76    130.31  1.249 |     3.418     3.832  1.121
  100   3e+06 |      3.90      3.91  0.997 |      5.39      4.81  1.121 |   107.647   114.711  1.066
  100 1.1e+07 |     14.22     14.26  0.997 |     16.50     14.48  1.139 |    32.559    34.801  1.069
  100 4.3e+07 |     55.51     55.66  0.997 |     50.50     45.75  1.104 |     9.433     9.861  1.045
  100 1.1e+08 |    142.00    142.38  0.997 |    128.94    104.58  1.233 |     3.691     4.049  1.097
  100 2.6e+08 |    335.62    336.54  0.997 |    271.26    221.58  1.224 |     1.648     1.792  1.087
  155   3e+06 |      8.68      8.69  0.999 |      9.00      8.79  1.024 |    56.556    57.220  1.012
  155 1.1e+07 |     31.75     31.77  0.999 |     28.24     27.67  1.020 |    16.670    16.823  1.009
  155 4.3e+07 |    124.03    124.10  0.999 |     88.31     86.41  1.022 |     4.710     4.750  1.009
  155 1.1e+08 |    317.29    317.48  0.999 |    242.11    221.16  1.095 |     1.788     1.857  1.039
  155 2.6e+08 |    749.92    750.42  0.999 |    507.42    476.42  1.065 |     0.795     0.815  1.025
  200   3e+06 |     13.06     13.07  0.999 |     12.42     11.95  1.040 |    39.247    39.975  1.019
  200 1.1e+07 |     47.79     47.81  1.000 |     41.24     39.27  1.050 |    11.232    11.484  1.022
  200 4.3e+07 |    186.73    186.81  1.000 |    125.53    121.47  1.033 |     3.202     3.244  1.013
  200 1.1e+08 |    477.69    477.90  1.000 |    375.07    336.32  1.115 |     1.173     1.228  1.047
  200 2.6e+08 |   1129.05   1129.55  1.000 |    795.76    704.64  1.129 |     0.520     0.545  1.049
  250   3e+06 |     20.83     20.98  0.993 |     18.16     16.13  1.126 |    25.643    26.943  1.051
  250 1.1e+07 |     76.29     76.84  0.993 |     58.19     55.74  1.044 |     7.436     7.543  1.014
  250 4.3e+07 |    298.13    300.25  0.993 |    180.03    173.97  1.035 |     2.091     2.109  1.008
  250 1.1e+08 |    762.69    768.13  0.993 |    565.68    533.67  1.060 |     0.753     0.768  1.020
  250 2.6e+08 |   1802.64   1815.51  0.993 |   1161.01   1059.18  1.096 |     0.337     0.348  1.031
  270   3e+06 |     30.48     30.72  0.992 |     18.25     17.64  1.034 |    20.521    20.679  1.008
  270 1.1e+07 |    111.61    112.47  0.992 |     61.90     60.31  1.026 |     5.763     5.788  1.004
  270 4.3e+07 |    436.13    439.49  0.992 |    187.69    181.24  1.036 |     1.603     1.611  1.005
  270 1.1e+08 |   1115.73   1124.35  0.992 |    588.76    544.19  1.082 |     0.587     0.599  1.022
  270 2.6e+08 |   2637.07   2657.50  0.992 |   1193.69   1094.52  1.091 |     0.261     0.267  1.021
  300   3e+06 |     33.91     33.92  1.000 |     19.84     19.65  1.010 |    18.605    18.667  1.003
  300 1.1e+07 |    124.17    124.21  1.000 |     66.45     65.07  1.021 |     5.246     5.283  1.007
  300 4.3e+07 |    485.22    485.37  1.000 |    198.76    198.13  1.003 |     1.462     1.463  1.001
  300 1.1e+08 |   1241.32   1241.72  1.000 |    605.02    565.41  1.070 |     0.542     0.553  1.022
  300 2.6e+08 |   2933.90   2934.90  1.000 |   1323.54   1191.29  1.111 |     0.235     0.242  1.032
HEADLINE over 35 common cells: 3.1354 -> 3.2097 curves/s, speedup 1.0237x (+2.37%)
```

Headline 3.1354 -> 3.2097 curves/s (+2.37 %; vs baseline +10.54 %);
stage 2 1.062x weighted (1.10-1.25x at 60/100 digits where solo wins,
1.0-1.13x elsewhere, most at 110e6-260e6 from the window).  Well short of
the 2x-on-roots target: on this GPU the step for 155-300 digits is
limited by the table traffic and the 255-register occupancy, which a solo
kernel does not remove.

Tried, did not help (kept out):
* L1 or L2 software prefetch of the next table point (prefetch.global):
  solo step 8.74 -> 9.0-9.4 ns (worse).
* __launch_bounds__ (128, 3) on the solo step (168 registers, 3 blocks
  per SM): spills 1.9 KB, 13.0 ns.  Streaming stores (__stcs): no change.
* Shared-memory staging (cp.async) of the next point: 8.55 -> 8.25 ns
  (kept, small).
* Top-down tables for the distributed step: 2 % slower than bottom-up
  (1563 vs 1529 ms, c200 43e6); the distributed kernels stay bottom-up.
* More progressions (fill = resident threads per SM by occupancy, up to
  1024, GMPECM_ROOTS_FILL): the step kernel gets 10-34 % faster
  (c300 11e6 1851 -> 1407 ms, c60 110e6 1086 -> 716 ms at 1024) but the
  setup grows linearly (100 -> 343, 118 -> 421 ms) and the unprofiled
  stage 2 is no faster (c60 110e6 3057 -> 3221 ms, c300 110e6 5524 ->
  5686 ms, c300 11e6 4260 -> 4210 ms).  Kept at 256 per SM.
* Item C (small NTT lengths): with A's batches the k_ntt_rad launches of
  2^6 .. 2^9 point rows take 0.85-0.9 ms each for 37440 x 16 rows
  (~350 GB/s, near the 448 GB/s DRAM peak), so the "10 ms fixed cost per
  level" of the baseline profile is gone; what remains is bandwidth that
  only fusing conversions, transforms and products per level would save.

#### S2 final: stage-2 track (S2-A + S2-B) merged with the stage-1 track

perf-loop (stage-1 track, C2_final, headline 3.4046) merged into the
stage-2 branch; bench S2_final against C2_final (stage 1 is the same
code, so its columns are noise; stage 2 against C2_final is A + B):

```
old: # label=C2_final git=60a4585 quick=0 reps=3 s2reps=3 headline_curves_per_s=3.404631 elapsed_s=634 noise_med=0.0034 noise_max=0.1587
new: # label=S2_final git=2f5deae quick=0 reps=3 s2reps=3 headline_curves_per_s=3.821920 elapsed_s=1438 noise_med=0.0017 noise_max=0.0088
 size      B1 |    s1 old    s1 new      x |    s2 old    s2 new      x |   c/s old   c/s new      x
   60   3e+06 |      1.29      1.28  1.008 |      3.69      2.96  1.246 |   200.903   235.896  1.174
   60 1.1e+07 |      4.68      4.65  1.007 |     12.44      8.87  1.402 |    58.405    73.962  1.266
   60 4.3e+07 |     18.26     18.15  1.006 |     36.13     27.87  1.296 |    18.386    21.732  1.182
   60 1.1e+08 |     46.71     46.42  1.006 |    127.25     62.22  2.045 |     5.748     9.205  1.601
   60 2.6e+08 |    110.39    109.71  1.006 |    258.01    129.81  1.988 |     2.714     4.175  1.538
  100   3e+06 |      2.99      2.98  1.003 |      5.60      4.80  1.165 |   116.515   128.538  1.103
  100 1.1e+07 |     10.89     10.85  1.003 |     20.00     14.48  1.382 |    32.372    39.476  1.219
  100 4.3e+07 |     42.50     42.37  1.003 |     57.38     45.81  1.253 |    10.012    11.341  1.133
  100 1.1e+08 |    108.71    108.38  1.003 |    198.25    104.33  1.900 |     3.258     4.701  1.443
  100 2.6e+08 |    256.95    256.15  1.003 |    405.01    221.51  1.828 |     1.511     2.094  1.386
  155   3e+06 |      6.78      6.75  1.005 |      9.88      8.79  1.124 |    60.031    64.373  1.072
  155 1.1e+07 |     24.74     24.63  1.005 |     33.57     27.64  1.214 |    17.150    19.133  1.116
  155 4.3e+07 |     96.61     96.16  1.005 |     99.76     86.46  1.154 |     5.093     5.476  1.075
  155 1.1e+08 |    247.12    245.97  1.005 |    343.76    221.31  1.553 |     1.692     2.140  1.265
  155 2.6e+08 |    584.07    581.37  1.005 |    710.52    476.62  1.491 |     0.772     0.945  1.224
  200   3e+06 |     10.44     10.37  1.007 |     13.16     11.97  1.099 |    42.376    44.765  1.056
  200 1.1e+07 |     38.15     37.91  1.006 |     49.38     39.28  1.257 |    11.425    12.954  1.134
  200 4.3e+07 |    148.99    148.10  1.006 |    141.63    121.00  1.170 |     3.441     3.716  1.080
  200 1.1e+08 |    381.12    378.85  1.006 |    532.01    335.51  1.586 |     1.095     1.400  1.278
  200 2.6e+08 |    900.79    895.44  1.006 |   1112.02    703.51  1.581 |     0.497     0.625  1.259
  250   3e+06 |     16.96     16.87  1.005 |     17.72     16.17  1.096 |    28.836    30.267  1.050
  250 1.1e+07 |     62.02     61.75  1.004 |     65.25     55.90  1.167 |     7.857     8.500  1.082
  250 4.3e+07 |    242.28    241.24  1.004 |    193.13    172.61  1.119 |     2.297     2.416  1.052
  250 1.1e+08 |    619.78    617.13  1.004 |    708.01    531.85  1.331 |     0.753     0.870  1.156
  250 2.6e+08 |   1464.85   1458.61  1.004 |   1478.52   1056.85  1.399 |     0.340     0.398  1.170
  270   3e+06 |     19.42     19.39  1.002 |     18.75     17.53  1.070 |    26.198    27.088  1.034
  270 1.1e+07 |     71.07     70.96  1.002 |     68.32     59.77  1.143 |     7.174     7.649  1.066
  270 4.3e+07 |    277.70    277.25  1.002 |    199.13    180.35  1.104 |     2.097     2.185  1.042
  270 1.1e+08 |    710.41    709.26  1.002 |    718.01    540.35  1.329 |     0.700     0.800  1.143
  270 2.6e+08 |   1679.06   1676.36  1.002 |   1496.52   1083.51  1.381 |     0.315     0.362  1.151
  300   3e+06 |     23.49     23.48  1.000 |     20.00     19.62  1.019 |    22.993    23.201  1.009
  300 1.1e+07 |     86.01     85.98  1.000 |     71.63     64.82  1.105 |     6.343     6.632  1.045
  300 4.3e+07 |    336.13    335.98  1.000 |    212.25    197.42  1.075 |     1.824     1.875  1.028
  300 1.1e+08 |    859.91    859.51  1.000 |    746.01    564.11  1.322 |     0.623     0.702  1.128
  300 2.6e+08 |   2032.42   2031.49  1.000 |   1559.52   1195.27  1.305 |     0.278     0.310  1.113
HEADLINE over 35 common cells: 3.4046 -> 3.8219 curves/s, speedup 1.1226x (+12.26%)
```

Headline 3.4046 -> 3.8219 curves/s (+12.3 % over stage-1 final; +31.6 %
over the baseline 2.9036).  Stage 2 1.25x weighted (1.02-1.40x at
3e6-43e6, 1.30-2.05x at 110e6-260e6).  check_suite PASS and
check_products.sh PASS (7 cells) on the merged build.

Not done / remaining ideas (estimated headline effect):
* Step kernel of the roots for 155-300 digits (2 x 9, 2 x 12, 4 x 8; ~30 %
  of stage 2 at c200 43e6): table traffic and 255-register occupancy
  bound.  A solo step with the second operand streamed per product row
  from shared memory (gm_eo_row takes b[i] as a scalar) and 7 L live
  registers could reach 3 blocks per SM at L <= 20; or keep several table
  points of a 4 x 6 / 8 x 3 instance in registers (process the table in
  chunks of points over several steps, one boundary point per chunk in
  memory).  +3-5 %.
* Cheaper setup so that more progressions (better step occupancy, -10 to
  -34 % step time measured) pay off: generate the progressions' starting
  tables by finite differences across progressions (their first arguments
  are arithmetic in the q index of F's s = u + 6 m q and G's o = o' + d2 q)
  instead of S scalar multiplications each.  +2-4 %.
* Fuse the RNS conversions, transforms and pointwise products of a tree
  level (now DRAM-bandwidth bound: ~48 % of stage 2 at c200 43e6).
  +5-8 %, large work.
* Dedicated 10-product Edwards addition (add-2008-hwcd, no d) in the step:
  -9 % step time, but it differs from the unified addition in exceptional
  cases mod a prime of N, so "identical results" would need an argument
  or a fallback.  +1-2 %.

### S3 (RNS track). RNS/NTT engine of the polynomial stage 2 (gpu_rns.cu; bench S3_rns)

Track: the conversions, transforms and pointwise products of gpu_rns.cu,
judged mainly at `-dickson 3` (the coming GPU default), secondarily at the
default S.  Measure per item: marginal stage-2 ms per curve, (T(2C) -
T(C)) / C with C = two full sub-batches, one run each (gpu_dev/bench/work/
s2m.py, cells.sh; not committed, work/ is ignored).  Runs of the same
binary in different sessions drift by up to ~2 %, so the column for each
item comes from the same session as its predecessor where possible (base,
1, 2a; 2b, 3; 4, 5, 2^13; 8).

Marginal stage-2 ms per curve:

| cell | base (7922202) | 1 from_z | 2 fused | 3 long | 4 cols | 5 negmap | 2^13 NV16 | 8 to_z |
|---|---|---|---|---|---|---|---|---|
| c200 11e6 d3 | 29.82 | 27.86 | 26.32 (2b: 25.30) | 24.05 | 24.08 | 24.00 | 23.78 | 23.64 |
| c200 110e6 d3 | 170.06 | 161.39 | 153.11 (148.00) | 140.94 | 132.12 | 132.06 | 132.25 | 129.44 |
| c300 11e6 d3 | 47.72 | 47.04 | 44.84 (43.08) | 41.14 | 41.24 | 39.24 | 40.92 | 41.30 |
| c300 110e6 d3 | 271.08 | 270.00 | 258.58 (250.17) | 240.00 | 223.92 | 226.67 | 227.50 | 227.67 |
| c200 11e6 S | 38.68 | 36.81 | 35.64 (34.74) | 33.62 | 33.38 | 33.36 | 33.26 | 32.94 |
| c200 110e6 S | 332.31 | 323.81 | 314.25 (309.50) | 303.56 | 294.44 | 296.25 | 295.75 | 293.19 |
| c300 11e6 S | 64.35 | 63.92 | 63.06 (60.73) | 58.90 | 58.67 | 59.04 | 58.75 | 58.77 |
| c300 110e6 S | 556.10 | 555.80 | 545.20 (539.00) | 529.70 | 517.40 | 517.40 | 515.70 | 521.00 |

(d3 = -dickson 3, S = default Dickson(12)/(30); 2a = item 2 at 1024
threads for 2^13, 2b = 2a in the next session.)  Base -> item 8:
-dickson 3 -20.7 / -23.9 % (c200 11e6 / 110e6), -13.5 / -16.0 % (c300);
default S -14.8 / -11.8 % (c200), -8.7 / -6.3 % (c300).

Profile (GMPECM_RNS_PROF, synchronising; c200 110e6 -dickson 3, 16 curves,
ms for the run): from_z 413 -> 199, to_z 293 -> 296 (item 8 below is
after this), ntt 1063 -> 968, mul 301 -> 26, Z/N 234 (unchanged; other
track); stage 2 2823 -> 2149 ms.

Items (one commit each):

1. k_from_z_p (473536e): Z/N -> RNS with all primes in one tile (P <= 72,
   RN = ceil (P / 8)), the constants 2^(32 j + 64) mod p loaded into
   shared memory once per persistent block, coefficient tiles copied by
   cp.async into a second buffer (one contiguous run of NV NL words when
   the tile is one polynomial's) while the previous tile's products run.
   NL <= 32 (up to ~990 bits); else k_from_z_mm as before
   (GMPECM_RNS_OLDFROMZMM forces it).  rns_conv_bench-like timing
   (gpu_dev/bench/work/cvb.cu, 2^14 x 64 / 2^14 x 32 / 2^13 x 64):
   664 bits 1.59 -> 0.90 ms, 997 bits 0.95 -> 0.87 ms, 400 bits 0.51 ->
   0.26 ms.  The old kernel at c200 split the 45 primes into two tiles of
   24 that each re-read the coefficients from DRAM (grid y outermost);
   at c300 (one tile of 72) it was already at 1.2e12 MAC/s.
   Stage 2: d3 -6.6 / -5.1 % at c200, -1.4 / -0.4 % at c300.
   Not kept (all slower or equal): a 1D grid with prime tiles adjacent
   (k_from_z_m2: QM 2/4 x RN 3..9; RN 6 one tile 1.15 ms, others 1.25-2.25),
   TM = 128 coefficients per tile, launch bounds 3-4 blocks per SM
   (0.91 ms all), and two 32-bit multiply-adds with carry (mad.lo.cc /
   madc.hi) instead of the IMAD.WIDE accumulate (ptxas turns them back
   into IMAD.WIDE; 10-40 % slower from the extra registers).
   Note on the audit's "21-23 % of the integer-multiply peak": a plain
   IMAD.WIDE accumulate loop runs at 1.8-2.4e12/s on this GPU (not 2.9e12),
   so k_from_z_p is at ~50-60 % of it.

2. k_conv_fused (755ec5f, 32adc36): for transform lengths 2^6..2^13 one
   kernel per convolution: each thread group loads its row's first
   operand (entries past NX zero, a 1 at NX for the monic product),
   transforms it in shared memory, keeps its entries in registers,
   transforms the second operand in the same shared memory, multiplies,
   inverts and scales; the kept transforms of F's tree (KX, KY) are
   written on the way.  Modes: CF_TWO (conv_monic, conv), CF_PRE (product
   with a prepared transform: conv_prep, conv with bprep or a shared B),
   CF_CORR (corr_kept: the product with the kept child at -f from negmap),
   CF_PREP (gpu_rns_prep).  from_z no longer writes the zero halves
   (k_from_z_pad only for the old paths).  The conv_monic scratch is now
   one transform length per row instead of two.  m / 8 threads per row,
   except 2^13: m / 16 (NV = 16, two blocks of 512 per SM; with 1024
   threads one block per SM: 2^13 level 70.4 -> 59.0 ms in the profile).
   Stage 2: d3 -5.5 / -5.1 % (c200), -4.7 / -4.2 % (c300).
   Tried: the same fusion for the 2^13 rows passes of the four-step
   transforms (forward columns apart, rows + product + inverse rows fused,
   inverse columns apart): saves two of seven row-pass accesses but the
   fused kernel holds fewer threads per SM than k_ntt_rad and is no
   faster (c200 110e6 d3: 2164 vs 2158 ms); kept as GMPECM_RNS_SEG
   (opt-in).

3. Long transforms (3924723): the first pass of a forward transform
   (k_ntt_rad, k_ntt_cols, k_ntt_small) takes the entries past the operand
   as zero without reading them (and the monic 1), so from_z writes no
   padding; the first pass of the inverse multiplies by the other
   operand's (or the prepared) transform as it loads, and may read from
   another buffer (conv_monic with kept transforms), so k_mul is gone
   from conv, conv_prep, conv_monic.  Length 1 (prodvals) keeps the old
   path (no pass to fold into).  GMPECM_RNS_NOFIRST: the old way.
   Stage 2: d3 -4.9 / -4.8 % (c200), -4.5 / -4.1 % (c300); S -1.7 .. -3.2 %.

4. Column passes of 16 and 32 points (7489c99, cd16129): k_ntt_cols
   for C = 4, 5 (16 / 32 entries per thread in registers; 63 / 128
   registers, no spills), so 2^17 and 2^18 no longer use k_ntt_small for
   their columns: rns_ntt_bench 664 bits 2^17 1.52 -> 1.17 ms, 2^18 3.09 ->
   2.28 ms per transform.  Their column twiddle w^(n2 2^(K-lg)) comes from
   the four-step tables tlo / thi (two Shoup products) instead of two more
   2^13-word tables per prime (which shrank the c200 110e6 sub-batch from
   9 to 8 curves in the first version).  rns_test 18: ALL OK.
   Stage 2 at 110e6: d3 -6.3 % (c200), -6.7 % (c300); S -3.0 / -2.3 %;
   11e6 unchanged (dF 2^15).

5. negmap (579d8d4): the position of -f now comes from the order the
   transforms are built to leave (bit-reversed in a block; four-step:
   frequency k1 + R1 k2 at row bitrev (k1), column bitrev (k2)), checked
   entry by entry against the transform of x with one table of powers of
   w (fallback: the old search, by powers of a generator); maps cached
   across contexts (key: p0, K, base, split, ncol, lg).  2^18: 105 -> 10 ms,
   2^19: 224 -> 23 ms (gpu_dev/bench/work/negmap_test.cu compares every
   map with the old method, lg 1..19: ALL OK).  Marginal time unchanged;
   the fixed part of a stage-2 call drops (c200 110e6: 110 -> 30 ms d3,
   125 -> 8 ms S).

6. Cheaper butterflies (Shoup / signed Montgomery): not done.  Test of
   the premise: loading the derived twiddles of a radix-8 group from the
   table instead of computing them (4 of 16 Montgomery products per group)
   made in-block transforms 1-4 % slower (2^13: 2.79 -> 2.91 ms), so the
   in-block passes are limited by memory / twiddle fetches, not by the
   products; Shoup needs twiddle pairs (twice the table traffic).  Long
   transforms run at ~330 GB/s for two passes (near DRAM).  Expected gain
   < 1 %; dropped.

8. k_to_z_mm, RN = 3 (NL4 <= 24, up to ~730 bits) at five blocks per SM
   (febc888; 48 registers, a few spills): its phases (residue loads,
   products, the one-thread-per-coefficient digit pass) overlap better
   across blocks: 664 bits 1.69 -> 1.35 ms, 400 bits 0.51 -> 0.44 ms; RN 5
   (c300) at four blocks spills and is slower, unchanged.  Stage 2: c200
   d3 -0.6 / -2.1 %, S -1.0 / -0.9 %; c300 (RN 5, unchanged kernel) within
   noise.  Component
   costs at 664 bits (hooks, not kept): products 0.56 ms, digit pass 0.26,
   t_i 0.07, the rest (loads, stores) 0.89.  Not kept: TM = 128 (QM 4),
   a persistent cp.async version with all of A in shared memory
   (k_to_z_p: 1.63 vs 1.65 ms at 664 bits, 1.77 vs 1.49 at 997 bits).

Correctness: rns_test (lg 16 and 18) and polyalg_test ALL OK after each
item; check_products.sh PASS (17 cells, default S, and with the new
EXTRA="-dickson 3") and check_suite PASS except test.gpuecm's 24571-bit
case in the dev build (no kernel, known); test.gpuecm on a full build:
all ok.  Every "Product of G(f_i)" identical to GMP-ECM's CPU stage 2.
Memory: no allocation grows (conv_monic's scratch shrinks; k_ntt_cols
tables unchanged); s2p_bytes unchanged.

Full bench `S3_rns` (binary of febc888, items 1-5, 2^13, 8; cd16129 only
moves the long-column twiddles to the existing tables, same speed) vs
`S2_final` (default B2 and S, as every bench so far):

```
old: # label=S2_final git=2f5deae quick=0 reps=3 s2reps=3 headline_curves_per_s=3.821920 elapsed_s=1438 noise_med=0.0017 noise_max=0.0088
new: # label=S3_rns git=cd16129 quick=0 reps=3 s2reps=3 headline_curves_per_s=4.031842 elapsed_s=1281 noise_med=0.0019 noise_max=0.0115
 size      B1 |    s1 old    s1 new      x |    s2 old    s2 new      x |   c/s old   c/s new      x
   60   3e+06 |      1.28      1.31  0.979 |      2.96      2.30  1.287 |   235.896   277.286  1.175
   60 1.1e+07 |      4.65      4.75  0.979 |      8.87      7.03  1.261 |    73.962    84.860  1.147
   60 4.3e+07 |     18.15     18.54  0.979 |     27.87     21.52  1.295 |    21.732    24.964  1.149
   60 1.1e+08 |     46.42     47.41  0.979 |     62.22     50.81  1.225 |     9.205    10.181  1.106
   60 2.6e+08 |    109.71    112.05  0.979 |    129.81    109.05  1.190 |     4.175     4.523  1.083
  100   3e+06 |      2.98      3.01  0.988 |      4.80      3.80  1.263 |   128.538   146.701  1.141
  100 1.1e+07 |     10.85     11.00  0.987 |     14.48     11.79  1.228 |    39.476    43.885  1.112
  100 4.3e+07 |     42.37     42.95  0.987 |     45.81     36.16  1.267 |    11.341    12.641  1.115
  100 1.1e+08 |    108.38    109.86  0.986 |    104.33     87.68  1.190 |     4.701     5.062  1.077
  100 2.6e+08 |    256.15    259.66  0.986 |    221.51    188.93  1.172 |     2.094     2.229  1.065
  155   3e+06 |      6.75      6.84  0.986 |      8.79      7.23  1.216 |    64.373    71.066  1.104
  155 1.1e+07 |     24.63     24.99  0.985 |     27.64     23.75  1.164 |    19.133    20.517  1.072
  155 4.3e+07 |     96.16     97.58  0.985 |     86.46     72.48  1.193 |     5.476     5.881  1.074
  155 1.1e+08 |    245.97    249.60  0.985 |    221.31    195.90  1.130 |     2.140     2.245  1.049
  155 2.6e+08 |    581.37    589.93  0.985 |    476.62    436.25  1.093 |     0.945     0.974  1.031
  200   3e+06 |     10.37     10.45  0.992 |     11.97      9.83  1.218 |    44.765    49.316  1.102
  200 1.1e+07 |     37.91     38.21  0.992 |     39.28     33.18  1.184 |    12.954    14.007  1.081
  200 4.3e+07 |    148.10    149.26  0.992 |    121.00    100.24  1.207 |     3.716     4.008  1.079
  200 1.1e+08 |    378.85    381.83  0.992 |    335.51    294.63  1.139 |     1.400     1.478  1.056
  200 2.6e+08 |    895.44    902.46  0.992 |    703.51    625.38  1.125 |     0.625     0.655  1.047
  250   3e+06 |     16.87     16.96  0.995 |     16.17     14.20  1.139 |    30.267    32.096  1.060
  250 1.1e+07 |     61.75     62.06  0.995 |     55.90     50.54  1.106 |     8.500     8.881  1.045
  250 4.3e+07 |    241.24    242.48  0.995 |    172.61    154.72  1.116 |     2.416     2.518  1.042
  250 1.1e+08 |    617.13    620.30  0.995 |    531.85    494.17  1.076 |     0.870     0.897  1.031
  250 2.6e+08 |   1458.61   1466.07  0.995 |   1056.85    988.00  1.070 |     0.398     0.407  1.025
  270   3e+06 |     19.39     19.55  0.991 |     17.53     15.35  1.142 |    27.088    28.653  1.058
  270 1.1e+07 |     70.96     71.57  0.991 |     59.77     54.12  1.104 |     7.649     7.956  1.040
  270 4.3e+07 |    277.25    279.66  0.991 |    180.35    160.66  1.123 |     2.185     2.271  1.039
  270 1.1e+08 |    709.26    715.42  0.991 |    540.35    507.17  1.065 |     0.800     0.818  1.022
  270 2.6e+08 |   1676.36   1690.90  0.991 |   1083.51   1016.67  1.066 |     0.362     0.369  1.019
  300   3e+06 |     23.48     23.66  0.992 |     19.62     17.52  1.120 |    23.201    24.282  1.047
  300 1.1e+07 |     85.98     86.65  0.992 |     64.82     59.27  1.094 |     6.632     6.853  1.033
  300 4.3e+07 |    335.98    338.60  0.992 |    197.42    176.21  1.120 |     1.875     1.942  1.036
  300 1.1e+08 |    859.51    866.23  0.992 |    564.11    521.90  1.081 |     0.702     0.720  1.026
  300 2.6e+08 |   2031.49   2047.34  0.992 |   1195.27   1115.25  1.072 |     0.310     0.316  1.020
HEADLINE over 35 common cells: 3.8219 -> 4.0318 curves/s, speedup 1.0549x (+5.49%)
```

Headline 3.8219 -> 4.0318 curves/s (+5.5 %); stage 2 1.07-1.30x (most at
small sizes and 3e6-43e6, where the polynomial work is the larger part);
stage-1 columns are unchanged code (0.98-0.99: this session's clocks).
At -dickson 3 (not in the bench) the stage-2 gains are about 1.5x those
at the default S (table above).

Remaining ideas (estimates at -dickson 3):
* k_to_z_mm at c300 (RN 5, 3 blocks; to_z is now the largest conversion,
  ~14 % of stage 2 in the profile): a parallel digit pass (4 threads per
  coefficient, carries by shuffles) and fewer registers for 4 blocks:
  -3..-5 %.
* 2^14 is one in-block transform of 64 KB per row (one block per SM,
  178 GB/s vs 270 at 2^13): with the column pass folded into the load
  (two blocks per row) it is no cheaper by the traffic model; a 2^14
  fused kernel would need 16 entries per thread at 1024 threads.  ~1-2 %.
* corr_kept at >= 2^14: fold k_mul_corr into the inverse's first pass
  (as item 3 does for k_mul): ~1 %.

### S3 (Z/N track). Z/N levels and the polynomial algorithm layer (S3-1 .. S3-4; bench S3_final)

#### S3-1. Z/N tree and evaluation levels: lazy sums, one REDC per output; crossover 64/32

Starting point (nsys, c200 11e6 -dickson 3, 74 curves): the solo Z/N tree
kernel (rt_tree_skernel<22>) 139.5 ms, the Z/N evaluation levels
(rt_mp_skernel<22>) 34.5 ms, of 2140 ms of stage-2 kernels (6.5 + 1.6 %;
the audit's 9.2 + 1.9 % was measured with the distributed 2 x 12 Z/N
kernels).  Per tree (d = 1, 2, 4, 8, 16): 0.66, 0.97, 1.64, 2.79, 5.18 ms.
rt_tree_body ran one Montgomery product per term and, for solo, the
products with a zero factor were skipped per lane, but the warp still ran
d trips (lanes of one pair have trip counts 1..d).

What (gpu_roots_solo.cuh, solo L only; the distributed / wide / NTT Z/N
kernels are unchanged):
* rt_zacc: T += a b exactly, T of 2L words, the even/odd layout of
  gm_mul_eo without its reduction: after row r the low word of the
  window is final and is retired into T[r] (its carry taken into the next
  row's first addition), so a product costs L^2 IMAD.WIDE pairs + 3L adds;
  b is read from memory row by row (registers: T, the window, a).
* rt_zfold: X = REDC (T) = T_hi + REDC (T_lo) (reduction-only rows, L^2),
  then T mod N = X R^2 / R (one gm_mul_eo); a lazy sum of up to 64 terms
  < (2N)^2 stays below R^2 (16 N < R), X < 17 N + 1 (a carry word, then
  conditional subtractions of 2N).  Per output: terms + 3 product units
  instead of 2 (terms + 1).
* rt_tree_lkernel: one thread for the outputs k and k + d of a pair
  (exactly d products: k + 1 for C_k, d - 1 - k for C_(k+d)).  All
  threads run the same d products a_t b_((k - t) mod d); C_k is the sum
  S when t reaches k (a snapshot of T), C_(k+d) = T - S, so there is no
  divergence and lanes keep rt_tree_body's access pattern (one a_t per
  pair, consecutive b's).  A first version mapped warps to one k across
  32 pairs (also divergence-free) and was slower than the old kernel:
  every load touched 32 cache lines (L1-bound, 3.96 vs 3.51 ns per
  coefficient at d = 8).
* rt_mp_lkernel: the same lazy sum for the evaluation levels (half
  products per output).
* Used for d (half) from 4 (RT_LTREE_MIN, RT_LMP_MIN) to 64 (RT_ZCHUNK),
  through rt_launch_tree / rt_launch_mp (gpu_roots_sb.cuh; new rt_kset
  entries ltree, lmp, NULL except for solo).  Below 4 the old kernels
  stay: in stage 2 the d = 1, 2 levels are near the DRAM bound (1.2 M
  coefficients of 84 bytes read and written: 0.66 / 0.97 ms), and the fold
  costs more than one or two products (lazy d = 2: 1.10 ms).  Having the
  old path inside the new kernel cost occupancy (d = 1: 1.06 ms instead of
  0.66): separate kernels.

gpu_dev/zn_lazy_bench.cu (new): GMP check of both kernels (L 4..32, nl = L
and L - 1, R/N down to 16, inputs 2N - 1, d up to 64, partial warps) and
ns per coefficient, old vs new, 2^18 outputs:

| d | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|---|
| tree L 22 old / new | 0.92 / 1.31 | 1.38 / 1.34 | 2.26 / 1.52 | 3.71 / 1.91 | 6.85 / 2.87 | 12.97 / 4.83 | 19.56 / 8.99 |
| mp L 22 old / new | 0.91 / 0.99 | 1.31 / 1.22 | 2.20 / 1.67 | 3.67 / 2.50 | 6.84 / 4.18 | 13.21 / 7.68 | 25.23 / 13.51 |
| tree L 32 old / new | 3.17 / 2.31 | 4.10 / 3.52 | 5.69 / 3.91 | 8.92 / 4.90 | 15.89 / 7.08 | 28.39 / 10.81 | 54.35 / 19.20 |
| mp L 32 old / new | 2.26 / 3.37 | 2.78 / 3.72 | 4.72 / 4.56 | 8.07 / 6.24 | 14.54 / 10.00 | 26.33 / 17.52 | 51.45 / 32.24 |

Registers: lkernel 168 (L 22), 248 (L 28), 255 + 20 B spill (L 32).  In
stage 2 (c200 11e6 d3) a tree's levels now take 0.66, 0.96, 1.15, 1.40,
2.09 ms (was 11.2 ms in all, now 6.3), the evaluation levels 3.27 / 1.92 /
1.27 ms at half 16 / 8 / 4 (were 5.26 / 2.80 / 1.66).

Crossover (c): the Z/N levels now win to higher degree.  gpu_roots_zn_max
(new, gpu_roots.cu) gives the default LOWMAX = MPMAX: 64 for solo L <= 22,
32 for L 24..32, 16 otherwise (distributed or NTT Z/N kernels, unchanged);
the environment still overrides.  Stage 2 ms/curve (marginal, -dickson 3,
11e6) at LOWMAX = MPMAX = 16 / 32 / 64: c100 12.38 / 11.84 / 11.60, c155
21.57 / 20.81 / 20.71, c200 28.86 / 28.18 / 27.78, c250 37.41 / 36.78 /
37.38, c300 45.64 / 45.52 / 46.48; c200 110e6 166.3 / 162.5 / 163.2;
split values (32/16, 16/32) were in between.  Karatsuba was not tried: at
these degrees the lazy sums leave 3 product units of fixed cost per
output, and the levels below d = 4 are bandwidth-bound.

Stage 2, ms per curve (scratch harness: T(2C) / 2C with C = two
sub-batches, and the marginal (T(2C) - T(C)) / C; medians of 2):

| cell | before (2C / marg.) | after (2C / marg.) | x (2C) |
|---|---|---|---|
| c200 11e6 d3 | 30.12 / 29.84 | 28.35 / 28.07 | 1.062 |
| c200 110e6 d3 | 173.78 / 171.08 | 163.17 / 158.36 | 1.065 |
| c300 11e6 d3 | 47.65 / 47.23 | 45.83 / 45.46 | 1.040 |
| c300 110e6 d3 | 275.42 / 271.92 | 265.02 / 261.29 | 1.039 |
| c200 11e6 default S | 39.39 / 39.16 | 37.84 / 37.58 | 1.041 |
| c200 110e6 default S | 336.73 / 333.75 | 323.88 / 319.38 | 1.040 |
| c300 11e6 default S | 64.65 / 64.76 | 62.26 / 61.88 | 1.038 |
| c300 110e6 default S | 558.83 / 548.95 | 545.48 / 539.85 | 1.024 |

Bench (QUICK, Q_item1 against S2_final, default S): stage 2 x1.03-1.07,
headline over the 15 QUICK cells 3.7145 -> 3.8018 (+2.35 %).

Correctness: zn_lazy_bench ALL OK; check_suite: residues and planted all
ok, test.gpuecm fails only at its 24571-bit case (dev kset build, known);
check_products PASS (17 cells, default S) and PASS at -dickson 3 (7
cells: c100/c200/c300 11e6, c155/c250 3e6, c200/c300 110e6).

#### S3-2. Q F in the reduction mod F at length n (wrap-around)

What (gpu_polyalg.cu): gpu_poly_reduce computed low (Q F) as a cyclic
product of length 2n.  With A = Q (x^n + F) + Rm and deg Q <= n - 2, the
cyclic product of length n of Q and x^n + F (x^n = 1 there) is low (Q F)
+ Q + high (Q F), and high (Q F) = high (A) - Q, so Rm = low (A) + high (A)
- that product, as GMP-ECM's ntt_PrerevertDivision does.  gpu_poly_prepare
now transforms x^n + F (F with 1 added to its constant term, kept below
2N) at length n: Fprep is half as large (s2p_bytes updated: the batch
model frees P n words per curve; c200 11e6 d3 37 -> 38 curves per
sub-batch, c300 25 -> 26).  The product saves only its transforms and
pointwise product at half length; the conversions (n coefficients in, n
out) stay.  Of the two transforms of length 2n in gpu_poly_reduce, the
other (rev (Q) = rev (high A) I mod x^(n-1)) cannot wrap: its high
coefficients are unknown.

First attempt: Rm = low + high - product in one kernel with a thread per
number (as k_zn_lin): 12 ms per call at c200 11e6 (uncoalesced, 49.8 ms
in all, more than the transforms saved).  Now two passes of the tiled
zn_lin (SUB, then ADD of the n - 1 high coefficients): 0.4 ms each.

Stage 2, ms per curve at 2C (S3-1 -> S3-2): -dickson 3: c200 11e6 28.35 ->
28.04 (-1.1 %), c200 110e6 163.17 -> 163.14 (0.0 %; S3-1's run there was
noisy: marginal 158.4 vs 160.6 now), c300 11e6 45.83 -> 45.21 (-1.4 %),
c300 110e6 265.02 -> 260.83 (-1.6 %); default S: c200 11e6 37.84 -> 37.66,
c200 110e6 323.88 -> 326.33, c300 11e6 62.26 -> 63.02, c300 110e6 545.48
-> 543.85 (noise level; the larger sub-batch leaves less for the tree
cache).  Bench QUICK (Q_item2 against Q_item1, default S): stage 2 x0.995
.. x1.028, headline +0.98 % (stage 1 drifted +0.6 % in the same run).
Kept: about 1 % at -dickson 3, the primary criterion, and less memory.

Correctness: polyalg_test ALL OK (reduce against GMP long division,
chains, n = 1 .. 1024); check_suite residues/planted ok; test.gpuecm
without its 24571-bit case (scratch copy) all ok; check_products PASS
(17 cells default S, 7 cells -dickson 3).

#### S3-3. No transforms of rev(I); products of the values in Z/N

What (gpu_polyalg.cu):
* (a) The transposed evaluation's first product took T = rev of the
  coefficients n-1 .. 2n-2 of rev(I) H, with rev(I)'s own transforms
  (invFprep: a conversion and a transform of length 2n per sub-batch,
  P 2n words per curve).  Those coefficients reversed are the coefficients
  0 .. n-1 of I rev(H) (T_m = sum_(j <= m) I_(m-j) H_(n-1-j)), so T is now
  one product with I's transforms (Iprep, which gpu_poly_reduce has:
  built from all n coefficients of I now; the reduction's outputs below
  x^(n-1) do not see I[n-1]) after reversing H instead of the result.
  invFprep is gone (s2p_bytes: 3 P n words per curve for I and x^n + F
  instead of 5 P n).  This replaces the planned negmap permutation plus
  twist of Iprep, which would have needed a new function inside
  gpu_rns.cu (being rewritten on another track).
* (c) gpu_poly_prodvals: the products of the n values per curve were
  length-1 cyclic convolutions in RNS form, level by level (a conversion
  of every value to P residues and back per level).  Now n - 1 Montgomery
  products in Z/N (k_zp_prod: runtime-NL CIOS for NL <= 40, a block per
  chunk of 1024 values, a stride per thread then a tree in shared memory,
  a second launch over the chunks, the last product also by R^n mod N
  from the host, so the result is the plain product mod N, below 2N);
  larger NL keep the RNS path.  polyalg_test checks it against GMP (NL 4
  .. 40 and 44, n 1 .. 16384, values up to 2N - 1).
* (b) not done: G - F (mulmod) and the evaluation's two additions per RNS
  level would have to move into the conversions of gpu_rns.cu (from_z /
  to_z variants); left to the RNS track to avoid conflicts.  Each is one
  tiled zn_lin pass (k_zn_lin_t was 1.4 % of the stage-2 kernels at c200
  11e6 d3, both uses together).

Stage 2, ms per curve at 2C (S3-2 -> S3-3; the freed memory makes the
sub-batches larger: c200 11e6 d3 38 -> 40, c300 26 -> 27, c300 110e6
default 5 -> 6): -dickson 3: c200 11e6 28.04 -> 27.41 (-2.2 %), c200 110e6
163.14 -> 159.82 (-2.0 %), c300 11e6 45.21 -> 44.67 (-1.2 %), c300 110e6
260.83 -> 258.73 (-0.8 %); default S: c200 11e6 37.66 -> 36.55 (-2.9 %),
c200 110e6 326.33 -> 316.94 (-2.9 %), c300 11e6 63.02 -> 62.47 (-0.9 %),
c300 110e6 543.85 -> 558.44 (+2.7 %).  The last is the batch policy: at
B = 6 the tree cache keeps 3 of 17 levels (551 ms/curve), at B = 5 6
levels (536 ms/curve, with this code): one more curve is not worth the
levels it takes (see S3-4).  Bench QUICK (Q_item3 against Q_item2):
stage 2 x0.96 (c155 and c300 at 110e6, the same effect) .. x1.035,
headline +0.18 %.

Correctness: polyalg_test ALL OK (incl. the new prodvals test);
check_suite residues/planted PASS; test.gpuecm without the 24571-bit
case ok; check_products PASS (17 cells default S, 7 cells -dickson 3).

#### S3-4. Driver overheads and the batch / tree-cache split (investigated, no change)

Overheads (nsys, c200 11e6 d3, 74 curves = 2 sub-batches, after S3-1):
GPU idle time inside the stage-2 window 76 ms of 2212 ms, of which about
55 ms once per process (roots shape and Z/N shape timing, the RNS negmap
tables built on the host at the first evaluation: 10.5 + 5.4 + 2.5 + 1.3
+ 0.7 ms for the lengths 2^15 .. 2^11, sort and powmod per entry, in
gpu_rns.cu) and about 10 ms per sub-batch (host round trips: root
inversions, values copy and gcd).  The harness's fixed cost per call is
30-100 ms; per sub-batch the idle time is under 1 % of its 1.05-1.5 s.
Not worth restructuring (overlapping the host gcd with the next batch
would win < 1 %); the negmap build could move to the GPU or be done
once per length for all N on the RNS track.

Batch against tree cache (GMPECM_S2POLY_BATCH = B, 2B curves, S3-3 code;
ms per curve, tree levels kept):

| cell | B: ms (kept) |
|---|---|
| c300 110e6 default S | 6: 551 (3), 5: 536 (6), 4: 570 (11), 3: 598 (11) |
| c200 110e6 default S | 9: 320 (3), 8: 326 (5), 7: 335 (8), 6: 339 (10) |
| c300 110e6 d3 | 6: 264 (3), 5: 260 (7), 4: 263 (11) |
| c200 110e6 d3 | 9: 164 (3), 8: 163 (6), 7: 164 (8) |
| c200 11e6 d3 | 40: 27.96 (2), 36: 27.85 (4), 32: 27.78 (6), 28: 27.82 (8) |
| c300 11e6 d3 | 27: 45.26 (2), 24: 44.81 (4), 21: 44.76 (6) |

The optimum moves both ways (c300 110e6 wants one curve less, c200 110e6
at default S the largest batch); the differences are 0.5-3 %, and a
1/B fill model plus a constant per uncached level does not fit these
points.  No policy change.  An idea that would reduce the trade-off: a
cached level's Z/N tree level (tree[t]) is dead after the build (the
evaluation reads kx/ky instead), so its memory (NL n words per curve,
about a fifth of the level's 2 P n words of transforms) could go to the
cache if the build used scratch for those levels: about 1 % at 110e6.

#### S3 final: Z/N levels and polynomial algorithm layer (S3-1 .. S3-3)

Bench S3_final (git 676ba79, full) against S2_final (stage 1 is the same
code, its 0.7-1.6 % are this run's clock state):

```
old: # label=S2_final git=2f5deae quick=0 reps=3 s2reps=3 headline_curves_per_s=3.821920 elapsed_s=1438 noise_med=0.0017 noise_max=0.0088
new: # label=S3_final git=676ba79 quick=0 reps=3 s2reps=3 headline_curves_per_s=3.908421 elapsed_s=1473 noise_med=0.0016 noise_max=0.0145
 size      B1 |    s1 old    s1 new      x |    s2 old    s2 new      x |   c/s old   c/s new      x
   60   3e+06 |      1.28      1.30  0.984 |      2.96      2.57  1.151 |   235.896   258.317  1.095
   60 1.1e+07 |      4.65      4.73  0.984 |      8.87      7.92  1.119 |    73.962    79.048  1.069
   60 4.3e+07 |     18.15     18.44  0.984 |     27.87     25.07  1.111 |    21.732    22.982  1.058
   60 1.1e+08 |     46.42     47.16  0.984 |     62.22     57.33  1.085 |     9.205     9.570  1.040
   60 2.6e+08 |    109.71    111.47  0.984 |    129.81    120.10  1.081 |     4.175     4.319  1.034
  100   3e+06 |      2.98      3.00  0.991 |      4.80      4.17  1.152 |   128.538   139.361  1.084
  100 1.1e+07 |     10.85     10.97  0.990 |     14.48     12.99  1.115 |    39.476    41.746  1.058
  100 4.3e+07 |     42.37     42.82  0.989 |     45.81     41.08  1.115 |    11.341    11.919  1.051
  100 1.1e+08 |    108.38    109.53  0.989 |    104.33     96.10  1.086 |     4.701     4.863  1.034
  100 2.6e+08 |    256.15    258.89  0.989 |    221.51    204.94  1.081 |     2.094     2.156  1.030
  155   3e+06 |      6.75      6.83  0.988 |      8.79      7.95  1.105 |    64.373    67.657  1.051
  155 1.1e+07 |     24.63     24.92  0.988 |     27.64     25.51  1.083 |    19.133    19.826  1.036
  155 4.3e+07 |     96.16     97.32  0.988 |     86.46     79.18  1.092 |     5.476     5.666  1.035
  155 1.1e+08 |    245.97    248.95  0.988 |    221.31    218.65  1.012 |     2.140     2.139  0.999
  155 2.6e+08 |    581.37    588.39  0.988 |    476.62    444.72  1.072 |     0.945     0.968  1.024
  200   3e+06 |     10.37     10.45  0.993 |     11.97     11.14  1.075 |    44.765    46.330  1.035
  200 1.1e+07 |     37.91     38.19  0.993 |     39.28     36.48  1.077 |    12.954    13.392  1.034
  200 4.3e+07 |    148.10    149.19  0.993 |    121.00    112.53  1.075 |     3.716     3.821  1.028
  200 1.1e+08 |    378.85    381.65  0.993 |    335.51    315.73  1.063 |     1.400     1.434  1.024
  200 2.6e+08 |    895.44    902.02  0.993 |    703.51    673.02  1.045 |     0.625     0.635  1.015
  250   3e+06 |     16.87     16.95  0.995 |     16.17     16.22  0.997 |    30.267    30.149  0.996
  250 1.1e+07 |     61.75     62.03  0.995 |     55.90     54.07  1.034 |     8.500     8.614  1.013
  250 4.3e+07 |    241.24    242.34  0.995 |    172.61    162.17  1.064 |     2.416     2.472  1.023
  250 1.1e+08 |    617.13    619.93  0.995 |    531.85    499.51  1.065 |     0.870     0.893  1.026
  250 2.6e+08 |   1458.61   1465.20  0.996 |   1056.85   1012.52  1.044 |     0.398     0.404  1.015
  270   3e+06 |     19.39     19.55  0.991 |     17.53     16.31  1.075 |    27.088    27.885  1.029
  270 1.1e+07 |     70.96     71.57  0.991 |     59.77     56.69  1.054 |     7.649     7.796  1.019
  270 4.3e+07 |    277.25    279.66  0.991 |    180.35    172.50  1.045 |     2.185     2.212  1.012
  270 1.1e+08 |    709.26    715.42  0.991 |    540.35    531.50  1.017 |     0.800     0.802  1.002
  270 2.6e+08 |   1676.36   1690.90  0.991 |   1083.51   1051.18  1.031 |     0.362     0.365  1.006
  300   3e+06 |     23.48     23.64  0.993 |     19.62     18.41  1.066 |    23.201    23.777  1.025
  300 1.1e+07 |     85.98     86.58  0.993 |     64.82     62.06  1.044 |     6.632     6.728  1.014
  300 4.3e+07 |    335.98    338.31  0.993 |    197.42    187.58  1.052 |     1.875     1.902  1.014
  300 1.1e+08 |    859.51    865.49  0.993 |    564.11    559.68  1.008 |     0.702     0.702  0.999
  300 2.6e+08 |   2031.49   2045.59  0.993 |   1195.27   1111.85  1.075 |     0.310     0.317  1.022
HEADLINE over 35 common cells: 3.8219 -> 3.9084 curves/s, speedup 1.0226x (+2.26%)
```

Stage 2 x1.01-1.15 at default S (only c250 3e6 0.997); the 110e6 cells of
c155/c270/c300 gain least (the sub-batch / tree-cache split, S3-4).  At
-dickson 3 (S3-1's harness, S2_final code -> S3-3), stage 2 per curve:
c200 11e6 30.12 -> 27.41 (-9.0 %), c200 110e6 173.78 -> 159.82 (-8.0 %),
c300 11e6 47.65 -> 44.67 (-6.3 %), c300 110e6 275.42 -> 258.73 (-6.1 %).

Remaining ideas (estimates for stage 2 at -dickson 3):
* reuse the Z/N storage of cached tree levels for the cache (S3-4): ~1 %
  at 110e6;
* G - F and the evaluation's additions inside the RNS conversions (RNS
  track): ~1 %;
* lazy kernels for the distributed (TPI >= 2) Z/N shapes, used above 32
  limbs (1000-1500 bits): the same 2-3x on those levels;

Correctness of the final tree: full kernel-set build (plain make) check_suite PASS
(residues, planted, test.gpuecm incl. its 24571-bit case).

### D. -gpu -param 2 and -param 1 (opt-in), judged by factors per hour

What: the GPU now also runs GMP-ECM's parametrizations 2 (curves with a
torsion point of order 6, full-size a24) and 1 (a24 = s^2/2^64); -param 3
stays the default with bit-identical results (SASS of every -param 3
stage-1 kernel checked identical before/after for solo L 21, 22, 31, 32;
s2_setup gained a run-time branch, the other stage-2 kernels identical).

* stage 1: one generic kernel per (L, solo/distributed shape),
  gpu_stage1_kernel<L, SOLO, 12>: for -param 2 dK = K * d, d per curve
  (Montgomery form) read from global memory each step like x0 of a
  resumed curve (one full product instead of the one-row gm_mul_ui);
  -param 1 two one-row products by s, chosen at run time
  (gpu_s1_const.param, uniform per launch) so it costs no extra compile.
  No wide / NTT kernels: -param 1/2 take inputs up to 24572 bits.  The
  planner times the generic kernels themselves (plans keyed by param).
  Bounds: gpu_dev/ladder_bounds.py (comment at the top of gpu_stage1.cu).
* curves: A and a24 from the CPU's own get_curve_from_param2 / the
  param-1 formula, sigma0 + i or the resumed sigmas; a curve whose making
  hits a non-invertible element reports that factor in step 1 (as
  ecm () does); messages print -sigma 2:S / 1:S.
* stage 2: the polynomial path takes the curves' A (unchanged code); BSGS
  s2_setup takes a full a24 per curve, s2_replay / s2_jump too.
* save / resume: PARAM=2 / PARAM=1 written; -resume batches lines of the
  same param on the GPU (stage 1 continued from B1done as before).

Why: GMP-ECM's model (rho.c with the smoothness corrections of ecm.c: 1
for param 2, 0.4164 for 1, 0.3305 for 3) gives a curve of -param 2 a
1.18-1.22x higher chance of finding a factor at these levels, -param 1
1.035-1.043x, for a slower ladder step.

Compile time (nvcc of one kernel set, side by side): gpu_kset_16 (solo
21-22) 61 -> 77 s, gpu_kset_21 (solo 31-32) 176 -> 219 s (+24-26 %; with
separate -param 1 and -param 2 kernels it was 102 s / 307 s, hence the
merged kernel).  Rebuilding everything (make -j16 GPU_KSETS=dev after a
gpu_common.cuh change) took 10:49 here under a load of other builds, with
gpu_kset_21 last; the other 8 sets then 3:42.  Adding -DGPU_NO_PARAM12 to
NVCCFLAGS (Makefile) leaves the generic kernels out (-param 1/2 then report
"no kernel").

Bench (full suite, this binary, GPU shared with other agents but every ecm
run holding the GPU lock; labels D_p3, D_p2, D_p1 = PARAM=3/2/1 bench.py):

| | curves/s headline | factors/hour (tlevel.py) | stage 1 vs -param 3 |
|---|---|---|---|
| -param 3 (default) | 3.3890 (C2_final 3.4046: -0.46 %, noise) | 1.1730 | 1 |
| -param 2 | 3.1914 (x0.942) | **1.3222 (x1.127, +12.7 %)** | x1.106 (c60) .. 1.136 (c200) |
| -param 1 | 3.3663 (x0.993) | 1.2093 (x1.031, +3.1 %) | x1.013 .. 1.025 |

Stage 2 does the same work for the three (A only changes the numbers);
its measured per-curve times differ by 0.95-1.05x between the runs, which
were hours apart on the shared GPU (noise; no cell-wise pattern).  Per cell (f/h = factors per hour; p2/p3, p1/p3:
ratios of f/h; s1: stage-1 time ratios; expected curves are the same at
every size):

| digits | B1 | exp curves p3 / p2 / p1 | f/h p3 | f/h p2 | f/h p1 | p2/p3 | p1/p3 | s1 p2/p3 | s1 p1/p3 |
|---|---|---|---|---|---|---|---|---|---|
| 60 | 3e+06 | 2872 / 2351 / 2753 | 252.7 | 303.5 | 265.3 | 1.201 | 1.050 | 1.113 | 1.023 |
|  | 1.1e+07 | 5429 / 4482 / 5208 | 38.04 | 44.61 | 39.55 | 1.173 | 1.040 | 1.108 | 1.024 |
|  | 4.3e+07 | 9009 / 7557 / 8704 | 7.135 | 8.271 | 7.344 | 1.159 | 1.029 | 1.106 | 1.024 |
|  | 1.1e+08 | 21207 / 17884 / 20479 | 0.9614 | 1.112 | 0.9921 | 1.156 | 1.032 | 1.106 | 1.024 |
|  | 2.6e+08 | 49588 / 42057 / 47888 | 0.1916 | 0.218 | 0.1973 | 1.137 | 1.030 | 1.106 | 1.024 |
| 100 | 3e+06 |  | 145.1 | 171.4 | 150 | 1.182 | 1.034 | 1.117 | 1.024 |
|  | 1.1e+07 |  | 21.56 | 25.34 | 22.56 | 1.175 | 1.046 | 1.114 | 1.025 |
|  | 4.3e+07 |  | 3.973 | 4.518 | 4.045 | 1.137 | 1.018 | 1.113 | 1.025 |
|  | 1.1e+08 |  | 0.5496 | 0.626 | 0.5611 | 1.139 | 1.021 | 1.113 | 1.025 |
|  | 2.6e+08 |  | 0.109 | 0.1218 | 0.1114 | 1.118 | 1.023 | 1.113 | 1.025 |
| 155 | 3e+06 |  | 77.07 | 89.32 | 79.88 | 1.159 | 1.037 | 1.124 | 1.015 |
|  | 1.1e+07 |  | 11.28 | 12.98 | 11.72 | 1.150 | 1.039 | 1.122 | 1.015 |
|  | 4.3e+07 |  | 2.021 | 2.278 | 2.089 | 1.127 | 1.034 | 1.122 | 1.015 |
|  | 1.1e+08 |  | 0.2854 | 0.3215 | 0.2982 | 1.127 | 1.045 | 1.122 | 1.015 |
|  | 2.6e+08 |  | 0.05552 | 0.06027 | 0.05764 | 1.086 | 1.038 | 1.122 | 1.015 |
| 200 | 3e+06 |  | 52.84 | 59.99 | 54.43 | 1.135 | 1.030 | 1.136 | 1.022 |
|  | 1.1e+07 |  | 7.56 | 8.748 | 7.789 | 1.157 | 1.030 | 1.134 | 1.022 |
|  | 4.3e+07 |  | 1.368 | 1.528 | 1.401 | 1.117 | 1.024 | 1.134 | 1.022 |
|  | 1.1e+08 |  | 0.1847 | 0.2074 | 0.1895 | 1.123 | 1.026 | 1.134 | 1.022 |
|  | 2.6e+08 |  | 0.03595 | 0.03983 | 0.03685 | 1.108 | 1.025 | 1.134 | 1.022 |
| 250 | 3e+06 |  | 36.05 | 41.49 | 37.06 | 1.151 | 1.028 | 1.120 | 1.024 |
|  | 1.1e+07 |  | 5.174 | 5.911 | 5.346 | 1.143 | 1.033 | 1.118 | 1.024 |
|  | 4.3e+07 |  | 0.9161 | 1.024 | 0.9326 | 1.118 | 1.018 | 1.118 | 1.024 |
|  | 1.1e+08 |  | 0.1275 | 0.1431 | 0.1326 | 1.123 | 1.040 | 1.118 | 1.024 |
|  | 2.6e+08 |  | 0.02457 | 0.02794 | 0.0248 | 1.137 | 1.009 | 1.118 | 1.024 |
| 270 | 3e+06 |  | 32.82 | 37.51 | 33.87 | 1.143 | 1.032 | 1.135 | 1.013 |
|  | 1.1e+07 |  | 4.745 | 5.379 | 4.929 | 1.134 | 1.039 | 1.134 | 1.013 |
|  | 4.3e+07 |  | 0.8321 | 0.9219 | 0.8577 | 1.108 | 1.031 | 1.133 | 1.013 |
|  | 1.1e+08 |  | 0.1184 | 0.1313 | 0.122 | 1.109 | 1.030 | 1.133 | 1.013 |
|  | 2.6e+08 |  | 0.02272 | 0.02506 | 0.02326 | 1.103 | 1.024 | 1.133 | 1.013 |
| 300 | 3e+06 |  | 28.78 | 32.69 | 29.72 | 1.136 | 1.033 | 1.134 | 1.017 |
|  | 1.1e+07 |  | 4.183 | 4.723 | 4.33 | 1.129 | 1.035 | 1.133 | 1.017 |
|  | 4.3e+07 |  | 0.7251 | 0.7986 | 0.7451 | 1.101 | 1.028 | 1.133 | 1.017 |
|  | 1.1e+08 |  | 0.1051 | 0.1167 | 0.1093 | 1.110 | 1.040 | 1.133 | 1.017 |
|  | 2.6e+08 |  | 0.02027 | 0.02208 | 0.02069 | 1.089 | 1.021 | 1.133 | 1.017 |

Every cell gains with -param 2 (x1.086 at c155 260e6 .. x1.201 at c60
3e6): the probability gain (x1.18-1.22, smaller at the higher levels)
outweighs the stage-1 cost (x1.11-1.14, a larger share of the time at
large sizes), less so where stage 1 dominates.  -param 1 gains 1-5 % per
cell; its stage 1 costs 1.3-2.5 %, more than the ~0.6 % one extra row
should (the run-time branch in the shared kernel; a separate -param 1
kernel was not timed, it would add ~25 % more kernel-set compile time).

Model check: the GPU runs' own -v tables equal tlevel.py's model
(c200 110e6 -param 2: 17884 curves for 55 digits; c300 260e6 -param 1:
47888 for 60; c155 43e6 -param 2: 7557 for 50; c100 11e6 -param 1: 5208
for 45; c250 3e6 -param 3: 2872 for 40), besides the CPU --validate.
The comparison rests on GMP-ECM's smoothness corrections for the three
families (averages derived for those families, ecm.c:46-56); nothing here
re-derives them.

**Recommendation: run production -gpu work with -param 2** (+12.7 %
factors per hour weighted, better in every cell; curves/s drops 5.8 %,
which is the wrong metric for this change).  -param 1 is a smaller gain
(+3.1 %).  The default stays -param 3 (bit-identical results, same
speed).  To switch: `ecm -gpu -param 2 B1 [B2]` or `-sigma 2:S`;
-save writes PARAM=2 lines and -gpu -resume takes them back as GPU
batches; a CPU run reproduces any curve with `ecm -param 2 -sigma 2:S`.
Limits: -param 1/2 only up to 24572 bits (no wide/NTT kernels).

Correctness: check_suite PASS (full build, 101 s + test.gpuecm): the 22
-param 3 residue comparisons as before; -param 2 residues = CPU ecm
-param 2 for c60/c155/c300 default batches (1x7, 1x17, 1x32), 32-curve
plans (1x7, 8x3, 8x4) and forced 1x13, 1x18, 1x22, 2x4, 4x6, 8x4, 32x2,
and two resumed batches (B1done 1e4 -> 2e4, c155 and c300); -param 1 the
same at c100/c155/c250 and forced 1x22, 4x8, plus a resumed batch; planted
factors through stage 1, polynomial and BSGS stage 2 for -param 2 (c60,
c155, c300: planted_p2.tsv) and -param 1 (c155, c270: planted_p1.tsv),
each confirmed by the CPU when generated; test.gpuecm (now runs -param
1/2 and refuses -param 0).  Curve making that hits a factor (-param 2,
N = 10007 * c60, sigma 2:9990..10021, B1 = 10): the GPU reports exactly
the CPU's finders 9992 9998 10007 10008 10009 10017, 10008 being the one
whose curve construction itself fails mod 10007.

### S4. RNS/NTT engine, round 3 (target: -param 2 -dickson 3; track, bench S4_final)

Measured at the coming GPU default, -param 2 (sigma 2:1000 resume files,
bench.py's c200 / c300 `.p2` stage-1 saves) with `-dickson 3`, and
secondarily at the default S.  Stage 2 per curve: marginal (T(2C) - T(C)) /
C and T(2C) / 2C, C = two full sub-batches, one run each
(gpu_dev/bench/work/s2m.py, not committed); run-to-run noise of these is
about 1-2 %, so kernel-level effects are also given from nsys (kernel sums
of one run of C curves, same binary pair back to back).

Fresh profile (git 0bab27b + nothing, dev ksets).  Phases (GMPECM_S2POLY_PROF,
synchronising; ms per curve at C curves):

| cell | roots setup | roots F | F, tree | 1/F, prep | roots G | G | G H mod F | eval | gcd | total |
|---|---|---|---|---|---|---|---|---|---|---|
| c200 11e6 d3 (B 40) | 0.46 | 1.12 | 2.26 | 1.23 | 3.16 | 6.71 | 2.66 | 4.32 | 0.20 | 22.11 |
| c200 110e6 d3 (B 9) | 2.08 | 4.93 | 11.37 | 5.17 | 16.98 | 45.09 | 15.67 | 21.34 | 0.78 | 123.40 |
| c300 11e6 d3 (B 27) | 0.47 | 1.93 | 4.03 | 2.01 | 4.99 | 12.05 | 4.60 | 7.68 | 0.78 | 38.55 |
| c300 110e6 d3 (B 6) | 2.13 | 10.73 | 19.95 | 8.50 | 24.97 | 79.79 | 27.13 | 37.59 | 3.00 | 213.79 |

("G" is G's product tree, i.e. RNS convolutions plus the Z/N low levels.)
Kernel shares of the stage-2 kernels (nsys, C curves; the stage-1 planner's
timing kernels left out):

| cell | kernels ms | roots step | roots setup/vec | Z/N tree+eval | k_ntt_rad | k_conv_fused | k_ntt_cols | to_z | from_z | Z/N lin/rev/prod | mul_corr |
|---|---|---|---|---|---|---|---|---|---|---|---|
| c200 11e6 | 2015 | 14.9 | 4.4 | 23.6 | 15.1 | 15.2 | 6.2 | 8.8 | 7.6 | 3.5 | 0.7 |
| c200 110e6 | 2232 | 15.3 | 4.4 | 14.0 | 20.1 | 13.8 | 9.5 | 10.3 | 8.2 | 3.5 | 0.9 |
| c300 11e6 | 2326 | 18.3 | 2.7 | 17.1 | 12.6 | 15.8 | 5.0 | 12.2 | 10.2 | 5.6 | 0.6 |
| c300 110e6 | 2847 | 17.3 | 2.4 | 15.7 | 16.0 | 13.2 | 7.5 | 12.7 | 9.6 | 4.8 | 0.7 |

So the RNS engine (transforms, conversions, products) is 54-63 % of the
stage-2 kernels at -dickson 3; the transforms (k_ntt_rad + k_conv_fused +
k_ntt_cols) 36-43 %, the conversions 16-23 %.  In-block 2^14 rows (1024
threads, 64 KB): c200 11e6 96 ms (4.3 %), c300 110e6 101 ms (3.3 %), at
173 GB/s; the 2^13 rows passes of the four-step transforms run at
226-232 GB/s.

Baseline stage 2, ms per curve (marginal / at 2C):

| cell | -dickson 3 | default S |
|---|---|---|
| c200 11e6 | 22.15 / 22.27 | 30.59 / 30.97 |
| c200 110e6 | 123.56 / 124.28 | 278.44 / 278.53 |
| c300 11e6 | 38.13 / 38.52 | 57.23 / 57.44 |
| c300 110e6 | 211.17 / 212.75 | 518.83 / 519.21 |

#### S4-1. to_z: the CRT's t_i from the inverse transforms, parallel column pass, RN 4

Where the time went (gpu_dev/bench/work/cvb.cu-style microbench, 2^19
coefficients at 997 bits, a version of k_to_z_mm with switches): of 1.42 ms,
the products 0.64 ms (1.8e12 MAC/s, at the IMAD.WIDE roofline), the
conversion y -> t_i = y M_i^-1 mod p_i (three loads of per-prime constants
and a Shoup product per residue) 0.20-0.25 ms, the tile skeleton
(barriers, tile stores) 0.25 ms, the one-thread-per-coefficient column
pass 0.17-0.25 ms, DRAM traffic mostly hidden (0.07 ms on top).  The memory
alone runs at 338 GB/s.  So the kernel is instruction/latency bound, not
memory bound, and the "parallel digit pass" alone is worth only ~5 %.

What (gpu_rns.cu):
* d_sct: the inverse transforms whose results go to to_z (conv,
  conv_prep, conv_monic, corr_kept: k_conv_fused's scaling, ntt_ex's
  last-pass / k_scale scaling) use a second scaling table, 2^-lg (2^32)
  times M_i^-1 mod p_i, so they leave t_i itself (canonical); to_z then
  skips the conversion (rns_tval: with PRE, t_i = y, or y - M_i^-1 for
  conv_monic's -1 at x^0).  The public gpu_rns_to_z still takes plain
  residues (tests).
* k_to_z_mm rewritten: column blocks only where A4 has columns (w0 <
  NL4; the at most two columns above, m N's top limb and the carry, in the
  last block's tail), so 32 limbs (c300) run RN 4 in one block of 32
  columns instead of RN 5 (40 columns, 8 of them zero products); RN from
  3..7 (tz_rn).  The column pass by four threads per coefficient (lanes 4c
  + k, segments of TN / 4 columns, each with carry-in 0, then three rounds
  of shuffles: a segment's carry-out for carry-in CIN < 2^64 is its own
  carry plus 1 iff the low two words plus CIN overflow and the other words
  are all ones; columns 0 and 1 are not written back since every lane
  reads them for m).  Three blocks per SM (80 registers).
* Not kept: a register prefetch of the next tile's residues and A4 words
  (needs ~125 registers, 2 blocks per SM: 1.16 vs 1.15 ms at 997 bits,
  worse at 664 bits); 4 or 5 blocks per SM for RN 3 (spills: 1.37 / 2.6 ms
  vs 1.31).

Microbench (2^19 coefficients at 997 bits, 2^20 at 664 bits, same
process, warm): 997 bits 1.47 -> 1.15 ms (raw residues) -> 1.10 ms (PRE);
664 bits 1.40-1.42 -> 1.37-1.40 ms raw, 1.33 ms PRE.  In stage 2 (nsys,
k_to_z_mm total): c300 11e6 283.0 -> 226.4 ms (-20 %, stage-2 kernels
-2.8 %), c300 110e6 362.3 -> 278.1 ms (-23 %, -2.5 %), c200 11e6 177.9 ->
177.9 ms (RN 3: no change; its products are the larger part and the
old kernel ran 5 blocks per SM).

Stage 2, ms per curve (marginal / at 2C), base -> S4-1:

| cell | -dickson 3 | default S |
|---|---|---|
| c200 11e6 | 22.15 / 22.27 -> 22.39 / 22.52 | 30.59 / 30.97 -> 31.29 / 31.49 |
| c200 110e6 | 123.56 / 124.28 -> 124.56 / 125.47 | 278.44 / 278.53 -> 281.06 / 281.67 |
| c300 11e6 | 38.13 / 38.52 -> 37.50 / 37.81 | 57.23 / 57.44 -> 56.44 / 56.65 |
| c300 110e6 | 211.17 / 212.75 -> 208.58 / 210.12 | 518.83 / 519.21 -> 512.00 / 515.88 |

c300 -1.2..-1.8 % (kernels -2.5..-2.8 %), c200 within noise (+0.8..+1.1 %;
kernel time identical).  Well short of the expected -3..-5 %: the
conversion's products are at the multiply roofline (0.55-0.64 ms of the
1.1 ms at c300), and what was overhead is now mostly gone.  Kept for c300.

Correctness: rns_test 16 / 18 and polyalg_test ALL OK; check_suite:
residues and planted ok, test.gpuecm only its 24571-bit case (dev ksets,
known); check_products PASS (17 cells) and PASS with EXTRA="-dickson 3".

#### S4-2. k_mul_corr folded into the inverse's first pass (>= 2^14): not done

k_mul_corr (corr_kept's product for lengths above k_conv_fused's 2^13) is
14.1 / 19.4 / 14.4 / 19.6 ms of the stage-2 kernels at c200 11e6 / c200
110e6 / c300 11e6 / c300 110e6 (-dickson 3): 0.6-0.9 %.  Folding it into
the inverse's first pass saves its write and one read of the rows (2 of
its 3 accesses; the gather from the kept child transforms through negmap
and the read of B's transforms stay), so at most ~0.4-0.6 %: below the 1 %
bar, not implemented.  (What it would take: ntt_fuse gets the kept
transforms and negmap, ntt_in a third input mode; k_ntt_rad and
k_ntt_small would carry it.)

#### S4-3. The transposed evaluation's additions inside to_z

What: each RNS level of gpu_poly_tpeval added T's high half of a node to
both halves of its result in two zn_lin passes after the conversion.
k_to_z_mm now takes an addend (gpu_rns_add: Y, stride SY, item shift;
gpu_rns_corr_kept and gpu_rns_conv_prep pass it on and return whether they
did it): limb j of Y goes into column j + 2 of the sums before the column
pass (64-bit add into Cl / Cm, carry into Ch; coalesced loads by the
store-phase mapping; the two tail columns by the tail lane), so the result
is x + Y < 4N; then minus 2N if not below it, by the same four segments
(borrow-out for borrow-in 1: own borrow or all-zero difference; three
rounds of shuffles).  Bit-identical to zn_lin's ZN_ADD (the representative
in [0, 2N)).  Only when the whole number is one column block (NL4 <= 8 RN:
up to 56 limbs, ~1780 bits) and P < 2^17; otherwise the caller's zn_lin as
before (GMPECM_RNS_NOADD forces that).  G - F (mulmod) and the reduction's
SUB/ADD stay zn_lin: G - F would need F's limbs in from_z's tiles (or
2 NL columns, beyond k_from_z_p's 32 at c300), and the reduction's sign
(low + high - QF) cannot come out of the CRT without a second
representation.

nsys, c300 11e6 d3 (54 curves), S4-1 -> S4-3: k_zn_lin_t 79.3 -> 37.6 ms
(82 -> 46 calls), k_to_z_mm 226.4 -> 231.2 ms; stage-2 kernels (without
the stage-1 planner) 2278 -> 2240 ms (-1.6 %).

Stage 2, ms per curve (marginal / at 2C), S4-1 -> S4-3:

| cell | -dickson 3 | default S |
|---|---|---|
| c200 11e6 | 22.39 / 22.52 -> 21.80 / 21.95 | 31.29 / 31.49 -> 30.74 / 30.92 |
| c200 110e6 | 124.56 / 125.47 -> 121.67 / 122.50 | 281.06 / 281.67 -> 276.44 / 277.22 |
| c300 11e6 | 37.50 / 37.81 -> 36.41 / 36.69 | 56.44 / 56.65 -> 54.96 / 55.38 |
| c300 110e6 | 208.58 / 210.12 -> 203.58 / 204.58 | 512.00 / 515.88 -> 509.17 / 509.71 |

-2.4..-3.0 % at -dickson 3 (at 2C; the kernel sum says -1.6 %, the rest
is run-to-run drift between the two sessions), -1.2..-2.2 % at default S.

Correctness: rns_test 16 / 18, polyalg_test ALL OK; check_suite residues
and planted ok (test.gpuecm: only the dev-kset 24571-bit case);
check_products PASS (17 cells) and PASS with -dickson 3 (17 cells).

#### S4-4. In-block 2^14 rows: radix-16 passes (reverted, below 1 %)

The 2^14 rows (one 64 KB block of 1024 threads per SM) are 3.3-4.3 % of the
stage-2 kernels at 173-179 GB/s.  Per byte they cost 1.3x the 2^13 rows
passes, which are themselves not bandwidth bound (226-232 GB/s at three
blocks per SM) but instruction / latency bound: a timing model (2^13 at
~13 us per row per SM, compute-throughput) gives the 2^14 row ~28 us of
compute plus ~13 us of unoverlapped DRAM time for 35 us measured.  A
split through the column kernel (2 x 2^13, four-step) costs one more DRAM
pass and is slower by the same model (0.89 vs 0.74 us per row of 128 KB
moved), as noted in S3.

Tried: ntt_rad_pass with R = 4 (16 values per thread; the 2^r twiddles of
a stage from the 16th roots of unity, stage 3's entries 8..15 of the
table) and k_ntt_rad<RMAX> with RMAX = 4 for 2^14 (passes 4+4+4+2 instead
of 3+3+3+3+2), RMAX = 3 (unchanged code) for the rest:
rns_ntt_bench 664 bits 2^14 x 2880 rows 2.115 -> 1.938 ms (-8 %); in stage
2 (nsys, -dickson 3) the 2^14 rows -8..-9 % (c200 11e6 69.8 -> 64.3 ms,
c300 110e6 77.9 -> 71.6 ms), k_ntt_rad -9 / -11 ms in all: -0.4 % of the
stage-2 kernels.  Reverted (patch kept in gpu_dev/bench/work, not
committed).  Not kept either:
* radix 16 for every in-block length, also in k_conv_fused (shared pass
  helper, 8-entry root table): k_conv_fused +50 % (spills at its 64
  registers), k_ntt_rad 2^13 rows +8 %: so the number of passes (barriers,
  shared-memory round trips) is not what limits these kernels;
* __launch_bounds__ (1024) on the RMAX = 3 kernel: 2^13 rows +10 %.

#### S4-5. Other engine costs looked at (no change)

* to_z at c200 (RN 3, 21 limbs, 8.8-10.3 % of the kernels): with S4-1 it
  takes the t_i directly but runs no faster in stage 2 (175.6 ms at 3
  blocks per SM; 4 blocks 177.4 ms with 44 B of spills, 5 blocks 263 ms).
  Its products are at the IMAD.WIDE rate; a faster to_z needs fewer
  products (the explicit CRT costs P NL per coefficient; tensor-core u8
  products, 16 per 32 x 32 bit product at ~8e13 MAC/s, would be ~2.5x on
  the products but are a project of their own).
* G - F inside from_z: the residues of G - F + 2N are linear in G and F,
  but the value is below 4N, and the contexts are made for inputs below 2N
  (M > 2^(K+1) (2N)^2): the conversion back would lose the CRT bound.  The
  reduction's low + high - QF likewise (the CRT cannot produce -QF).  These
  zn_lin passes stay (k_zn_lin_t 37.6 ms = 1.6 % at c300 11e6).
* k_ntt_cols: the column passes move 470-940 MB per call at 290-570 GB/s
  (the zero entries of a first pass are not read): at the DRAM bound.

#### S4-6. k_to_z_mm RN 1 and 2 (60-100 digits)

The full bench below (binary of b21be89) showed c60 stage 2 2.4-3.8 % slower
than verify_s3: at 7 limbs (NL4 8) S4-1's kernel ran RN 3 (24 columns, 16 of
them zero products) at 3 blocks per SM, where the old one ran 5.  tz_rn now
takes the narrowest single column block up to 56 limbs: RN 1 (8 limbs, c60)
and RN 2 (16, c100) are new instantiations (64 registers, 4 blocks per SM,
15 KB of shared memory); 155-300 digits keep RN 3 / 4 as before.  Stage 2
(param 3, marginal / at 2C), base (0bab27b) -> S4-3 -> S4-6: c60 3e6
2.03 / 2.06 -> 2.13 / 2.15 -> 2.00 / 2.03; c60 11e6 6.41 / 6.48 -> 6.63 /
6.69 -> 6.30 / 6.37; c100 11e6 10.68 / 10.77 -> 10.73 / 10.87 -> 10.56 /
10.65; c60 11e6 -dickson 3 5.49 / 5.58 -> 5.71 / 5.79 -> 5.38 / 5.46.
Correctness: rns_test 16 / 18 ALL OK; check_suite, check_products: see S4
final (all PASS).

#### S4 final

Full bench `S4_final` (full kernel-set build of b21be89 = S4-1 + S4-3,
before S4-6; default param 3 and S as every bench; GPU_LOCK per run on the
shared GPU) against `verify_s3` (gpu_dev/bench/results of the main tree):

```
old: # label=verify_s3 git=305d8e3 quick=0 reps=3 s2reps=3 headline_curves_per_s=4.141623 elapsed_s=1334 noise_med=0.0013 noise_max=0.0088
new: # label=S4_final git=b21be89+dirty quick=0 reps=3 s2reps=3 headline_curves_per_s=4.165957 elapsed_s=1881 noise_med=0.0020 noise_max=0.0763
 size      B1 |    s2 old    s2 new      x |   c/s old   c/s new      x
   60   3e+06 |      2.04      2.12  0.962 |   302.092   293.742  0.972
   60 1.1e+07 |      6.42      6.61  0.971 |    90.619    88.746  0.979
   60 4.3e+07 |     19.95     20.45  0.976 |    26.360    25.901  0.983
   60 1.1e+08 |     47.48     48.85  0.972 |    10.697    10.494  0.981
   60 2.6e+08 |    101.23    105.00  0.964 |     4.763     4.656  0.978
  100   3e+06 |      3.40      3.42  0.993 |   157.314   156.487  0.995
  100 1.1e+07 |     10.81     10.83  0.997 |    46.312    46.180  0.997
  100 4.3e+07 |     33.57     33.65  0.998 |    13.213    13.178  0.997
  100 1.1e+08 |     81.78     82.22  0.995 |     5.277     5.256  0.996
  100 2.6e+08 |    177.57    177.65  1.000 |     2.314     2.309  0.998
  155   3e+06 |      6.75      6.71  1.006 |    74.291    74.325  1.000
  155 1.1e+07 |     22.38     22.11  1.012 |    21.340    21.411  1.003
  155 4.3e+07 |     67.28     66.61  1.010 |     6.139     6.148  1.001
  155 1.1e+08 |    196.27    192.96  1.017 |     2.268     2.280  1.005
  155 2.6e+08 |    399.60    395.30  1.011 |     1.023     1.025  1.002
  200   3e+06 |      9.39      9.29  1.011 |    50.781    50.967  1.004
  200 1.1e+07 |     31.49     31.22  1.009 |    14.460    14.493  1.002
  200 4.3e+07 |     95.66     94.92  1.008 |     4.119     4.124  1.001
  200 1.1e+08 |    282.83    281.22  1.006 |     1.517     1.518  1.001
  200 2.6e+08 |    609.50    593.01  1.028 |     0.667     0.673  1.009
  250   3e+06 |     14.56     14.08  1.034 |    31.960    32.405  1.014
  250 1.1e+07 |     50.36     48.65  1.035 |     8.961     9.086  1.014
  250 4.3e+07 |    147.03    143.63  1.024 |     2.589     2.607  1.007
  250 1.1e+08 |    467.93    457.37  1.023 |     0.926     0.934  1.008
  250 2.6e+08 |    963.83    944.83  1.020 |     0.415     0.417  1.006
  270   3e+06 |     14.55     14.00  1.039 |    29.580    30.063  1.016
  270 1.1e+07 |     52.17     50.30  1.037 |     8.154     8.279  1.015
  270 4.3e+07 |    156.22    151.50  1.031 |     2.317     2.342  1.011
  270 1.1e+08 |    497.59    488.75  1.018 |     0.832     0.838  1.007
  270 2.6e+08 |    991.83    973.83  1.018 |     0.376     0.379  1.007
  300   3e+06 |     16.46     15.76  1.044 |    25.149    25.599  1.018
  300 1.1e+07 |     58.06     56.02  1.036 |     6.973     7.074  1.014
  300 4.3e+07 |    171.35    164.89  1.039 |     1.981     2.007  1.013
  300 1.1e+08 |    522.09    515.17  1.013 |     0.727     0.731  1.005
  300 2.6e+08 |   1041.50   1026.00  1.015 |     0.327     0.329  1.005
HEADLINE over 35 common cells: 4.1416 -> 4.1660 curves/s, speedup 1.0059x (+0.59%)
```

(stage-1 columns 0.990-1.000: unchanged code.)  Stage 2 at default S
x1.01-1.04 for 155-300 digits; the c60 loss is fixed by S4-6 (not in this
run; S4-6's own measurements above put c60 1-2 % ahead of the base).

At the target configuration (-param 2 -dickson 3, ms per curve at 2C),
base -> S4-3 (S4-6 does not change 155-300 digits):
c200 11e6 22.27 -> 21.95 (-1.4 %), c200 110e6 124.28 -> 122.50 (-1.4 %),
c300 11e6 38.52 -> 36.69 (-4.8 %), c300 110e6 212.75 -> 204.58 (-3.8 %);
default S: 30.97 -> 30.92, 278.53 -> 277.22, 57.44 -> 55.38 (-3.6 %),
519.21 -> 509.71 (-1.8 %).

Correctness: full kernel-set build check_suite PASS (residues, planted,
test.gpuecm incl. 24571 bits) at b21be89 and again with S4-6; S4-6 on the
dev build: check_products default S and -dickson 3 PASS (17 cells each).

Remaining ideas (estimates, stage 2 at -dickson 3):
* tensor-core (u8 mma.sync) matrix products for to_z and from_z: the
  conversions are 16-23 % of the kernels and their products run at the
  IMAD.WIDE rate; 16 u8 products per 32 x 32 bit product at ~8e13 MAC/s
  is ~2.5x on the products: -5..-8 %, a large piece of work.
* a 2^14 fused convolution (k_conv_fused at 1024 threads, 16 entries per
  thread; keeping xr in registers needs more than 64): ~-1 %.
* the reduction's two zn_lin passes as one A - B + C kernel in
  gpu_polyalg.cu (they cannot go into the CRT): ~-0.5..-1 % at c300.
* Shoup butterflies with twiddle pairs for all stages (the in-block passes
  look instruction bound, not pass bound, S4-4): unknown; S3 item 6 found
  twiddle loads as costly as the products they save.

### S5. Roots of F and G at the target configuration (track; bench S5_final)

#### S5-0. Roots of F and G at the target configuration: fresh measurement

Track: the roots (gpu_roots.cu and its kernel headers), judged first at
`-param 2 -dickson 3` (the coming GPU default), then at the default S.
Stage 2 is measured as in S3: marginal ms per curve (T(2C) - T(C)) / C,
C = two full sub-batches, one run each (gpu_dev/bench/work/s2m.py,
cells.sh, from -param 2 save files of sigma 2:1000; work/ is not
committed); phases with GMPECM_S2POLY_PROF + GMPECM_ROOTS_PROF (which
synchronise, so the roots lose their overlap with the polynomial work).

Phases at perf-loop 0bab27b, ms per curve (synchronised):

| cell (dF, k, sub-batch) | roots setup | roots of F | roots of G | roots | stage 2 | share |
|---|---|---|---|---|---|---|
| c200 11e6 -dickson 3 (2^15, 3, 38) | 0.48 | 1.14 | 3.19 | 4.81 | 22.26 | 21.6 % |
| c200 110e6 -dickson 3 (2^17, 4, 8) | 2.30 | 4.62 | 17.13 | 24.05 | 123.89 | 19.4 % |
| c300 11e6 -dickson 3 (2^15, 3, 26) | 0.47 | 2.01 | 4.81 | 7.29 | 38.81 | 18.8 % |
| c300 110e6 -dickson 3 (2^17, 4, 6) | 2.13 | 10.78 | 25.10 | 38.01 | 215.28 | 17.7 % |
| c200 11e6 default (S = 12) | 1.58 | 3.44 | 8.77 | 13.79 | 31.36 | 44 % |
| c300 110e6 default (S = 30) | 39.44 | 94.62 | 207.52 | 341.6 | 519.12 | 66 % |

Roots kernels (GMPECM_ROOTS_PROF), ms per curve: c200 11e6 -dickson 3
(shape 1 x 22): step 3.73, setup 0.47 (chain 0.08, fill 0.31, scalar
0.08), inversion 0.56 (up 0.13, down 0.32, final 0.10); c200 110e6: step
18.65, setup 2.29 (fill 1.38), inversion 2.85; c300 11e6 (4 x 8): step
6.08, setup 0.46, inversion 0.66; c300 110e6: step 32.2, setup 2.11,
inversion 3.34.

What a root costs at S = 3 (c200 11e6, 131072 roots per curve):
* the step: S = 3 unified Edwards additions (11 products each) + 3
  products for the projective root (numerator (3+A) Z + (3-A) Y,
  denominator 3g (Z - Y) of fd[0]): 36 products;
* the conversion: Montgomery's trick as a product tree on the GPU (up: 1
  product per root, down: 2, final num x inverse x 1: 2), one mpz_invert
  on the host per sub-batch: 5 products;
* setup: E K + K (2^w - 1) + K w additions per curve (E = 1862
  coefficients of F and G, K = 14 digits of w = 8 bits: 29.8 K
  additions), 0.23 additions = 2.5 products per root.
About 43.5 products per root; at the rate of 1 x 22 products in
registers (0.364 ns per product GPU-wide, 4.0 ns per addition) 2.08 ms
per curve, measured 4.81 ms: 43 %.  The step ran at 9.5 ns per addition
in place (4.0 in registers): per root it reads 3 table points and fd[S]
and writes 3 points and num/den, (3 + 1 + 3) x 4 + 2 = 30 numbers = 2.6
KB.  The fill (W[k][j] = W[k][j-1] + W[k][1], one thread per (curve,
digit): 532 threads, 254 dependent additions) ran at 87 ns per addition,
two thirds of the setup.

#### S5-1. Team step: a progression's table in registers (28a21ea; fix 7e1a9c0)

What (gpu_roots_team.cuh; solo kernels in gpu_roots_solo1..4.cu,
distributed TPI 2..32 kernels in the new gpu_roots_team.cu, compiled in
parallel with gpu_roots.cu): a team of S groups of TPI lanes in one warp
(floor (32 / (S TPI)) teams per warp) per progression; member t holds
fd[t] in registers for the whole launch.  A step is one addition per
member, all at once, bottom up (fd[t] += old fd[t+1], coefficients
!DESC): the second point is the next member's, read by warp shuffles
(volatile shfl, else common subexpressions keep coordinates live and
spill) at the moment rt_add_lean needs each coordinate, which is before
the neighbour rewrites it (all lanes run the same instructions).  The
top member adds fd[S] (one copy per curve, contiguous numbers so that
the limbs are at fixed offsets: the interleaved layout needed address
registers and spilled 640 B).  An instance with no step (G's last step)
adds the identity.  The root of fd[0]: W = Z - Y, numerator C1 W + 6 Y
(member 1), denominator C3 W (member 0), one product per member, the same
numbers as before (num < 14N; RV_FINAL bounds hold).  Setup writes the
team layout (RS_TSCALAR); state size within the old allocation.

Shape and plan: rt_shape_cands times every candidate (TPI 1..32, step and
team step; now 96/S steps per timing launch: with 2 steps the distributed
kernels' table loads counted and 2 x 12 timed 9.1 instead of 6.9 ns), and
gpu_roots_create takes the least modelled step time for the actual roots:
seconds per addition x fill x S x (F steps + G steps) of the plan of
progressions that fill gives (rt_fprog_make, rt_gprog_make).  The model
matters because the team step has S times fewer progressions (fill 256
threads per SM, or what is resident: rt_team_per_sm), and G's come in
multiples of phi (d2) = 10: at S = 12, c200 11e6, 38 curves the team
would get 10 G progressions per curve of 19.4 possible (half the GPU)
and was 11 % slower than the old step (34.56 against 31.06 ms/curve), so
the model keeps the old step there.  F's plan now takes the m (product
of primes >= 5 of d1) and kf with the fewest steps (largest m kf with
phi (m) kf within the target) instead of the greedy largest m: at
target 40 m = 5, kf = 10 instead of m = 35, kf = 1.  GMPECM_ROOTS_TEAM=0
/ 1 forbids / forces the team step; forced shapes (roots_test) take it
where there is one.

ns per Edwards addition (gpu_dev/roots_team_bench.cu, zeros, 256
threads per SM; old step / team step):

| shape | S = 1 | S = 2 | S = 3 | S = 12 | S = 30 |
|---|---|---|---|---|---|
| 1 x 22 | 12.11 / 5.64 | 9.72 / 4.70 | 9.64 / 5.16 | 8.44 / 5.87 | 8.26 / 4.74 |
| 1 x 24, 26, 28 | | | 11.4 / 6.14, 14.2 / 7.29, 18.2 / 8.56 | | |
| 1 x 30, 32 | | | 21.5 / 9.99, 27.1 / 16.5 (688 B spill) | 25.1 / 19.1 (1 x 32) | |
| 2 x 16 | | | 20.9 / 13.2 | 18.8 / 16.5 | |
| 2 x 12, 4 x 6, 4 x 8 | | | 9.56 / 7.99, 8.12 / 12.0, 12.7 / 19.1 | | |

The distributed old step is not table-bound (its products shuffle
anyway), so distributed teams win only where solo spilled (2 x 16).
Shapes now chosen (11e6, 40 curves): -dickson 3: c60 team 1 x 8 (12.8
against 13.0 ms modelled), c100 old 1 x 12, c155 team 1 x 18 (56.7
against 99.8), c200 team 1 x 22, c250 team 1 x 28 (66.7 against 117.2
for 4 x 8), c270 team 1 x 30, c300 team 2 x 16; default S: old steps
except c250 (team 1 x 28) and c200 at 110e6 (S = 30, team 1 x 22).

Bug found on the way (7e1a9c0): the old solo step at S = 1 staged fd[0]
for the next addition before storing the new fd[0] (stale point; roots
of G wrong in roots_test's new 1 x 32, S = 1 case).  S = 1 only comes
from -power 1 / -dickson 1.

Stage 2 marginal ms/curve (-param 2, same session, base = 0bab27b):

| cell | base | team step (no model) | + model |
|---|---|---|---|
| c200 11e6 -dickson 3 | 22.15 | 20.40 (-7.9 %) | 20.73 (base 22.61) |
| c200 110e6 -dickson 3 | 124.06 | 115.44 (-6.9 %) | 115.00 (base 125.50) |
| c300 11e6 -dickson 3 | 38.50 | 38.65 (4 x 8 kept) | 38.52 (base 38.98) |
| c300 110e6 -dickson 3 | 214.92 | 210.58 (-2.0 %) | 209.83 (base 215.83) |
| c200 11e6 default | 31.06 | 34.56 (+11 %) | 31.42 (base 31.49) |
| c200 110e6 default | 278.22 | 222.50 (-20 %) | 212.94 (base 282.17) |
| c300 11e6 default | 57.25 | 57.13 | 57.65 (base 57.81) |
| c300 110e6 default | 517.75 | 512.67 | 502.83 (base 520.42) |

(The "+ model" column: a binary with the model and S5-2, still timing 4
steps per candidate, in a later session against that session's base.)

Correctness: roots_test ALL OK (51 cases incl. 7 new solo/team ones: S =
1, 2, 3, 12, 30, an 8 x 4 team filling a warp; also with "noteam", "ntt"
and "big"); every "Product of G(f_i)" of 76 curves at c200 11e6
-dickson 3 identical to the base binary's.

#### S5-2. Fixed-base tables filled in rounds (5025175)

What: RS_CHAIN stores the doublings W[k][2^b] it passes (w - 1 more
after the last digit), and RS_FILLR round b = 1 .. w-1 computes W[k][j] =
W[k][j - 2^b] + W[k][2^b], 2^b < j < 2^(b+1), one addition per thread
(C K (2^b - 1) threads), instead of one thread per (curve, digit) adding
W[k][1] 254 times.  The NTT backend keeps its fill.  c200 11e6 -dickson
3 (76 curves): fill 23.5 -> 2.7 ms, roots setup 0.41 -> 0.15 ms/curve.

Stage 2 marginal ms/curve, same session (S5-1 binary -> S5-2):
-dickson 3 c200 11e6 20.62 -> 20.24 (-1.8 %), c200 110e6 115.28 ->
114.17 (-1.0 %), c300 11e6 38.30 -> 38.17, c300 110e6 209.58 -> 208.17;
default S -0.6 .. +1.3 % (noise).  Kept: >= 1 % at the target c200
cells, and the profile confirms it.

#### S5-3. Lowest inversion level fused with the final products (reverted)

What was tried: RV_DFINAL did the last RV_DOWN level and RV_FINAL at
once (the inverses of den were never stored), and the host gave the
root inverse as R / v instead of R^2 / v so that num x inverse is
already out of Montgomery form (4 instead of 5 products per root; num <
8N for the team step).  roots_test, check_products (default and
-dickson 3) passed.  Stage 2, same session: -dickson 3 20.70 -> 20.68,
115.11 -> 114.67, 38.48 -> 38.31, 210.50 -> 209.92; default 31.53 ->
31.47, 211.89 -> 213.17, 58.00 -> 58.00, 503.92 -> 499.75: below 1 %
everywhere, reverted (the inversion is 0.55 ms of 20.3 at c200 11e6, and
its kernels are bandwidth-bound: fusing one level saves two number
transfers per root of about nine).

#### S5-4. Tried and not done

* Streaming the second operand into the products (rt_mul_f: b's limbs
  from shuffles / loads row by row, the last four products rotated
  through the free T, so that P + one number + the products'
  accumulators would be live), to make solo L 28..32 teams spill-free:
  ptxas used more registers, not fewer (1 x 22: 228 -> 252, 1 x 28 spill
  132 -> 220 B, loads made volatile included).  Dropped.
* Dedicated (non-unified) 10-product addition (add-2008-hwcd-2): its
  exceptions are P1 = P2 or P1 - P2 of order 2 or 4.  The stage-1 point
  has odd order mod p (the 2-part is in s), so only P1 = P2 mod p
  remains, i.e. ord_p(Q) dividing Delta^t f (n) - Delta^(t+1) f (n);
  for a curve whose order is a stage-2 prime p (the curves that find p)
  that happens with probability ~ (additions per curve) / p (~1e-4 at
  p ~ 1e9), and then the formula gives (0 : GH : 0 : EH), a wrong
  invertible root, silently losing p.  No cheap test exists (it would
  need a gcd per addition), so not done.  Mixed addition (fd[S] with Z
  = 1): only the top member of a team would save a product, and the
  team runs in lockstep, so nothing.
* Starting tables by finite differences across progressions: the
  scalar setup is 1.7 ms of 1574 at c200 11e6 -dickson 3 (0.1 %): not
  worth it at the target; at default S it is (see remaining ideas).

#### S5 final: roots of F and G (S5-1, S5-2)

Stage 2 marginal ms/curve, -param 2, same session (0bab27b -> 5025175,
dev kset build; gpu_dev/bench/work/cells.sh):

| cell | base | S5 | x |
|---|---|---|---|
| c200 11e6 -dickson 3 | 22.10 | 20.24 | 0.916 |
| c200 110e6 -dickson 3 | 123.83 | 113.83 | 0.919 |
| c300 11e6 -dickson 3 | 38.89 | 38.17 | 0.981 |
| c300 110e6 -dickson 3 | 215.58 | 209.25 | 0.971 |
| c200 11e6 default (S = 12) | 30.96 | 31.03 | 1.002 |
| c200 110e6 default (S = 30) | 279.33 | 211.28 | 0.756 |
| c300 11e6 default (S = 12) | 57.46 | 57.48 | 1.000 |
| c300 110e6 default (S = 30) | 515.83 | 500.92 | 0.971 |

Roots (synchronised phases, ms/curve) base -> S5: c200 11e6 -dickson 3
4.81 -> 2.90 (step kernel 3.73 -> 2.13: 9.5 -> 5.4 ns per addition in
place), c200 110e6 24.05 -> 13.94, c300 11e6 7.29 -> 6.87 (2 x 16 team
instead of 4 x 8), c300 110e6 38.01 -> 32.87; default c300 110e6 F 94.6
-> 62.8 but setup 39.4 -> 52.5 (the better F plan has 480 instead of 288
progressions per curve, and the model counts only steps).

Full bench S5_final (full kset build of 5025175, param 3 and default S as
every bench; GPU shared, every ecm run under the lock) against verify_s3:

```
old: # label=verify_s3 git=305d8e3 quick=0 reps=3 s2reps=3 headline_curves_per_s=4.141623 elapsed_s=1334 noise_med=0.0013 noise_max=0.0088
new: # label=S5_final git=5025175 quick=0 reps=3 s2reps=3 headline_curves_per_s=4.282951 elapsed_s=1255 noise_med=0.0014 noise_max=0.0061
 size      B1 |    s1 old    s1 new      x |    s2 old    s2 new      x |   c/s old   c/s new      x
   60   3e+06 |      1.27      1.28  0.991 |      2.04      2.06  0.993 |   302.092   299.668  0.992
   60 1.1e+07 |      4.61      4.65  0.991 |      6.42      6.43  0.999 |    90.619    90.221  0.996
   60 4.3e+07 |     17.99     18.16  0.991 |     19.95     19.88  1.004 |    26.360    26.292  0.997
   60 1.1e+08 |     46.01     46.45  0.991 |     47.48     46.31  1.025 |    10.697    10.782  1.008
   60 2.6e+08 |    108.74    109.77  0.991 |    101.23    101.46  0.998 |     4.763     4.734  0.994
  100   3e+06 |      2.96      2.96  0.998 |      3.40      3.40  1.000 |   157.314   157.175  0.999
  100 1.1e+07 |     10.79     10.81  0.998 |     10.81     10.78  1.002 |    46.312    46.309  1.000
  100 4.3e+07 |     42.11     42.20  0.998 |     33.57     33.21  1.011 |    13.213    13.261  1.004
  100 1.1e+08 |    107.72    107.95  0.998 |     81.78     81.97  0.998 |     5.277     5.265  0.998
  100 2.6e+08 |    254.58    255.14  0.998 |    177.57    178.00  0.998 |     2.314     2.309  0.998
  155   3e+06 |      6.71      6.74  0.995 |      6.75      6.46  1.046 |    74.291    75.786  1.020
  155 1.1e+07 |     24.48     24.59  0.996 |     22.38     22.40  0.999 |    21.340    21.282  0.997
  155 4.3e+07 |     95.60     96.01  0.996 |     67.28     67.31  1.000 |     6.139     6.123  0.997
  155 1.1e+08 |    244.56    245.59  0.996 |    196.27    156.28  1.256 |     2.268     2.488  1.097
  155 2.6e+08 |    578.01    580.45  0.996 |    399.60    330.60  1.209 |     1.023     1.098  1.073
  200   3e+06 |     10.30     10.33  0.997 |      9.39      8.35  1.125 |    50.781    53.537  1.054
  200 1.1e+07 |     37.67     37.76  0.997 |     31.49     31.48  1.000 |    14.460    14.443  0.999
  200 4.3e+07 |    147.14    147.51  0.997 |     95.66     94.40  1.013 |     4.119     4.134  1.004
  200 1.1e+08 |    376.41    377.35  0.998 |    282.83    212.84  1.329 |     1.517     1.694  1.117
  200 2.6e+08 |    889.64    891.86  0.998 |    609.50    468.75  1.300 |     0.667     0.735  1.102
  250   3e+06 |     16.73     16.77  0.998 |     14.56     12.61  1.155 |    31.960    34.041  1.065
  250 1.1e+07 |     61.24     61.37  0.998 |     50.36     47.23  1.066 |     8.961     9.209  1.028
  250 4.3e+07 |    239.26    239.77  0.998 |    147.03    129.70  1.134 |     2.589     2.707  1.046
  250 1.1e+08 |    612.07    613.38  0.998 |    467.93    325.50  1.438 |     0.926     1.065  1.150
  250 2.6e+08 |   1446.63   1449.73  0.998 |    963.83    709.00  1.359 |     0.415     0.463  1.117
  270   3e+06 |     19.25     19.25  1.000 |     14.55     13.64  1.067 |    29.580    30.401  1.028
  270 1.1e+07 |     70.47     70.47  1.000 |     52.17     52.09  1.002 |     8.154     8.159  1.001
  270 4.3e+07 |    275.35    275.35  1.000 |    156.22    158.43  0.986 |     2.317     2.305  0.995
  270 1.1e+08 |    704.39    704.40  1.000 |    497.59    375.75  1.324 |     0.832     0.926  1.113
  270 2.6e+08 |   1664.84   1664.84  1.000 |    991.83    855.17  1.160 |     0.376     0.397  1.054
  300   3e+06 |     23.30     23.30  1.000 |     16.46     16.39  1.004 |    25.149    25.197  1.002
  300 1.1e+07 |     85.34     85.32  1.000 |     58.06     58.06  1.000 |     6.973     6.974  1.000
  300 4.3e+07 |    333.49    333.42  1.000 |    171.35    171.08  1.002 |     1.981     1.982  1.001
  300 1.1e+08 |    853.15    852.96  1.000 |    522.09    502.01  1.040 |     0.727     0.738  1.015
  300 2.6e+08 |   2016.42   2015.99  1.000 |   1041.50   1050.51  0.991 |     0.327     0.326  0.997
HEADLINE over 35 common cells: 4.1416 -> 4.2829 curves/s, speedup 1.0341x (+3.41%)
```

Headline 4.1416 -> 4.2829 curves/s (+3.41 %).  Stage 2 x1.20 .. x1.44 at
110e6 / 260e6 (S = 30: team steps, F plan), x1.05 .. x1.16 at 3e6 (S = 6)
for 155-270 digits; the S = 12 levels (11e6, 43e6) unchanged (the model
keeps the old step), c300 260e6 0.991 and c270 43e6 0.986 within the
run-to-run noise of these cells.  At -dickson 3 the roots share of stage
2 at c200 fell from 22 % to 14 %.

Correctness (final tree): roots_test ALL OK (default, noteam, ntt, big);
check_suite residues and planted PASS, test.gpuecm only its 24571-bit
case in the dev build; full kset build: check_suite PASS (incl. test.gpuecm
24571-bit case); check_products PASS at the default S (17 cells),
-dickson 3 (7 cells), -power 2, -dickson 1, -power 1, -dickson 2 (5
cells each: c60/c155 3e6, c200/c270/c300 11e6): every "Product of
G(f_i)" equal to GMP-ECM's CPU stage 2.

Remaining ideas (estimates for stage 2):
* Setup in the plan model, and the starting tables of the progressions
  by finite differences across progressions (their first arguments are
  arithmetic in the q index): at the default S = 30 the scalar setup is
  566 ms of 6036 at c300 110e6 (9 %): -5 .. -8 % there; ~0 at
  -dickson 3 (scalar 0.1 %).
* fd[S] of the team's curve from shared memory instead of L1 (6 L loads
  per addition by the top member; in place 5.4 ns per addition against
  4.0 x 12/11 x 32/30 = 4.65 for the arithmetic and the idle lanes):
  -0.5 .. -1 % at the target.
* A spill-free solo team at 32 limbs (1 x 32 team 16.5 ns, 688 B spill;
  2 x 16 team 13.2 is used; L^2 scaling of 1 x 24 gives ~10.9): needs an
  addition with fewer live numbers than rt_add_lean's 6 (the streamed
  products of S5-4 did not get there): -1 .. -2 % at c300 -dickson 3, a
  few % at c300 default S.
* Teams at S = 12 (2 per warp, a quarter of the lanes idle, G
  progressions in multiples of phi (d2)): teams across warp boundaries
  through shared memory, or two table points per lane for small L; the
  old step is kept there now (c200 11e6 default): up to -10 % stage 2 at
  the S = 12 cells (default configuration only).
* Inversion: a chunked Montgomery trick (prefix products per thread, one
  tree on M/8 numbers): ~1 % at the target (S5-3's fused level got
  0.1-0.4 %).

### V. Verification of the merged tip (abf0d8f): `final_identical`

The five tracks (stage 1; stage 2 batch + roots S2; RNS engine S3/S4;
Z/N levels S3-1..4; -param 1/2 D; roots S5) merged at abf0d8f touched
disjoint source files (only PERF_LOG.md and bench.py both), so this checks
that the merged tree is correct with the defaults of the whole campaign
(param 3, the CPU's choice of S): full kernel-set build (make -j14, 5 min
45 s), then

* check_suite.sh: PASS (100 s; 22 -param 3 residue comparisons incl. forced
  shapes, the -param 2 / 1 residue and resume checks, 12 + 9 + 6 planted
  factors through stage 1, polynomial and BSGS stage 2, test.gpuecm incl.
  the 24571-bit case);
* check_products.sh (17 cells: every size at 3e6 and 11e6, 155/200/300 at
  110e6) at the default S and with EXTRA="-dickson 3", "-power 2",
  "-dickson 1": PASS, every "Product of G(f_i)" equal to GMP-ECM's CPU
  stage 2;
* rns_test, polyalg_test, roots_test (default, ntt, noteam, big): ALL OK.

Nothing failed, so no track needed a fix.  Full bench `final_identical`
(param 3, default B2 / dF / k / S, the primary benchmark unchanged since
phase 0) against `baseline`:

```
old: # label=baseline git=15188ce+dirty quick=0 reps=3 s2reps=3 headline_curves_per_s=2.903588 elapsed_s=621 noise_med=0.0038 noise_max=0.0124
new: # label=final_identical git=abf0d8f quick=0 reps=3 s2reps=3 headline_curves_per_s=4.319856 elapsed_s=1236 noise_med=0.0015 noise_max=0.0074
 size      B1 |    s1 old    s1 new      x |    s2 old    s2 new      x |   c/s old   c/s new      x
   60   3e+06 |      1.53      1.27  1.202 |      3.69      2.00  1.848 |   191.568   305.736  1.596
   60 1.1e+07 |      5.58      4.64  1.204 |     12.75      6.31  2.022 |    54.538    91.361  1.675
   60 4.3e+07 |     21.80     18.10  1.205 |     37.50     19.41  1.932 |    16.863    26.663  1.581
   60 1.1e+08 |     55.76     46.29  1.205 |    126.00     45.22  2.787 |     5.502    10.928  1.986
   60 2.6e+08 |    131.79    109.40  1.205 |    270.00     99.68  2.709 |     2.489     4.783  1.922
  100   3e+06 |      3.92      2.95  1.332 |      5.60      3.32  1.686 |   105.049   159.641  1.520
  100 1.1e+07 |     14.32     10.74  1.333 |     19.56     10.55  1.854 |    29.509    46.955  1.591
  100 4.3e+07 |     55.92     41.95  1.333 |     57.13     32.55  1.755 |     8.845    13.424  1.518
  100 1.1e+08 |    143.06    107.30  1.333 |    201.51     80.44  2.505 |     2.902     5.327  1.835
  100 2.6e+08 |    338.12    253.59  1.333 |    408.51    174.86  2.336 |     1.339     2.334  1.743
  155   3e+06 |      8.75      6.72  1.301 |      9.44      6.42  1.470 |    54.975    76.064  1.384
  155 1.1e+07 |     32.00     24.54  1.304 |     33.82     22.05  1.533 |    15.194    21.461  1.412
  155 4.3e+07 |    125.01     95.83  1.305 |     99.38     66.74  1.489 |     4.456     6.151  1.380
  155 1.1e+08 |    319.80    245.12  1.305 |    343.76    155.69  2.208 |     1.507     2.495  1.656
  155 2.6e+08 |    755.87    579.34  1.305 |    714.02    330.30  2.162 |     0.680     1.099  1.616
  200   3e+06 |     13.16     10.30  1.278 |     13.19      8.22  1.605 |    37.948    53.999  1.423
  200 1.1e+07 |     48.17     37.67  1.279 |     49.38     31.13  1.586 |    10.252    14.535  1.418
  200 4.3e+07 |    188.19    147.14  1.279 |    141.38     93.79  1.507 |     3.034     4.151  1.368
  200 1.1e+08 |    481.43    376.41  1.279 |    534.76    211.78  2.525 |     0.984     1.700  1.728
  200 2.6e+08 |   1137.88    889.65  1.279 |   1116.52    466.00  2.396 |     0.444     0.738  1.663
  250   3e+06 |     21.00     16.73  1.255 |     17.72     12.08  1.466 |    25.829    34.700  1.343
  250 1.1e+07 |     76.89     61.24  1.256 |     64.88     46.81  1.386 |     7.054     9.255  1.312
  250 4.3e+07 |    300.47    239.26  1.256 |    193.25    125.34  1.542 |     2.025     2.743  1.354
  250 1.1e+08 |    768.67    612.07  1.256 |    707.26    317.65  2.227 |     0.678     1.076  1.587
  250 2.6e+08 |   1816.77   1446.64  1.256 |   1478.02    692.34  2.135 |     0.304     0.468  1.540
  270   3e+06 |     30.69     19.26  1.593 |     18.69     13.05  1.432 |    20.252    30.951  1.528
  270 1.1e+07 |    112.36     70.49  1.594 |     68.13     50.38  1.352 |     5.541     8.273  1.493
  270 4.3e+07 |    439.05    275.42  1.594 |    200.01    155.71  1.284 |     1.565     2.319  1.482
  270 1.1e+08 |   1123.20    704.58  1.594 |    720.02    367.00  1.962 |     0.543     0.933  1.720
  270 2.6e+08 |   2654.72   1665.28  1.594 |   1496.04    847.67  1.765 |     0.241     0.398  1.652
  300   3e+06 |     34.12     23.30  1.464 |     20.01     15.74  1.271 |    18.476    25.618  1.387
  300 1.1e+07 |    124.95     85.32  1.464 |     71.82     56.23  1.277 |     5.082     7.064  1.390
  300 4.3e+07 |    488.28    333.42  1.464 |    211.39    165.39  1.278 |     1.429     2.005  1.403
  300 1.1e+08 |   1249.16    852.96  1.464 |    744.52    493.42  1.509 |     0.502     0.743  1.481
  300 2.6e+08 |   2952.43   2015.98  1.465 |   1561.54   1031.84  1.513 |     0.222     0.328  1.481
HEADLINE over 35 common cells: 2.9036 -> 4.3199 curves/s, speedup 1.4878x (+48.78%)
```

Headline **2.9036 -> 4.3199 curves/s (x1.488, +48.8 %)**, with identical
results (same curves, same B2, dF, k and S, residues and stage-2 values
checked above).  Weighted over the cells stage 1 is x1.359 and stage 2
x1.651 faster.  Per size (geometric mean over the five B1 levels; stage 1
has the same ratio at every level):

| digits | shape (curves) | stage 1 | stage 2 (range) | curves/s (range) |
|---|---|---|---|---|
| 60 | 1x7 (35328) | x1.204 | x2.23 (1.85-2.79) | x1.74 (1.58-1.99) |
| 100 | 1x11 (23552) | x1.333 | x2.00 (1.69-2.51) | x1.64 (1.52-1.84) |
| 155 | 1x17 (11776) | x1.304 | x1.74 (1.47-2.21) | x1.49 (1.38-1.66) |
| 200 | 1x21 (11776) | x1.279 | x1.88 (1.51-2.53) | x1.51 (1.37-1.73) |
| 250 | 1x27 (11776) | x1.256 | x1.72 (1.39-2.23) | x1.42 (1.31-1.59) |
| 270 | 1x29 (11776) | x1.594 | x1.54 (1.28-1.96) | x1.57 (1.48-1.72) |
| 300 | 1x32 (11776) | x1.464 | x1.37 (1.27-1.51) | x1.43 (1.39-1.48) |

Against S5_final (5025175, before S4-6) +0.86 % (S4-6's c60/c100 to_z
kernels plus noise).  Factors per hour (tlevel.py, same p in both since
nothing that sets the probability changed): baseline 1.0050 ->
final_identical 1.4952 (x1.488, the same ratio as curves/s).


### E. GPU defaults: -param 2 and the GPU's own Brent-Suyama degree (3b90024, da3e1ed)

What (user decision: the -gpu defaults change; explicit flags override and
the old behaviour stays reachable, bit-identical):

* (a) Default parametrization -param 2 when neither -param nor a -sigma i:s
  is given (gpu_ecm, cudawrapper.c; -param 3 and -sigma 3:s give exactly
  the old curves).  Fallback to -param 3 with a message "GPU: using -param
  3 (...)" where -param 2 has no stage-1 kernel: inputs above 24572 bits,
  a GPU_NO_PARAM12 build, GMPECM_GPU_KERNEL forcing an NTT or wide shape
  (gpu_ecm_stage1_param_unsupported, gpu_stage1.cu).  An explicit -param 2
  above the limit stays an error.  main.c asks again for each new number
  (the GPU code writes its choice back to params->param, which -save, the
  printed "sigma=2:..." and the next number see).  Resume: the param of
  the save line, as before (a default run writes PARAM=2 lines, resumed as
  GPU batches).  Sigma numbering and range checks are those of -param 2
  (track D); -gpucurves, -cpustage2 and -gpubsgs work with it (D).
* (b) Default Brent-Suyama degree of the polynomial GPU stage 2 when no
  -power / -dickson is given: gpu_choose_S (cudawrapper.c), by B2 - B2min:
  x^1 below 1e7, x^2 below 1e8, Dickson(3) below 5e11, Dickson(6) above
  (choose_S: the same below 1e9, then Dickson(6) / (12) / (30) from 1e9 /
  1e10 / 3e11).  -cpustage2, -gpubsgs (S = 1), Fermat numbers (S = 1) and
  CPU runs are unchanged.  The "Using B1=..." line of a polynomial stage
  2 (GPU or -cpustage2) now prints the polynomial used.
* B2, dF and k rules unchanged.

Measurement of S (screening: full bench through `tlevel.py --measure
Sc_X --param 2 --extra "X"`, one run per measurement, REPS = S2REPS = 1;
results/Sc_*.tsv).  Factors per hour relative to the CPU's choose_S
(Sc_cpu: Dickson 6, 12, 12, 30, 30), weighted over the seven sizes per
level and over all cells:

| B1 (B2 - B1) | choose_S | Dickson(3) | x^2 | Dickson(2) | Dickson(6) | x^1 |
|---|---|---|---|---|---|---|
| 3e6 (5.7e9) | D6: 1 | **1.011** | **1.013** | 1.012 | 0.991 | 0.998 |
| 11e6 (3.5e10) | D12: 1 | **1.087** | 1.084 | 1.083 | 1.077 | 1.063 |
| 43e6 (2.4e11) | D12: 1 | **1.053** | 1.048 | 1.047 | 1.051 | 1.031 |
| 110e6 (7.8e11) | D30: 1 | 1.087 | 1.078 | 1.076 | **1.095** | 1.064 |
| 260e6 (3.2e12) | D30: 1 | 1.078 | 1.069 | 1.068 | **1.087** | 1.053 |
| weighted | 1.6599 f/h | 1.068 | 1.063 | 1.062 | 1.066 | 1.046 |

(Noise: the 3e6 cells of Sc_cpu and Sc_dickson6 run the same S and differ
by 0.9 %, so single-cell differences below ~1 % are noise; the level rows
average seven sizes.)  What decides it, c200: S = Dickson(3) -> (6) ->
(30) at 110e6 changes the expected curves 19533 -> 18991 -> 17884 (p x1.029
and x1.092) and the time per curve 546 -> 558 -> 640 ms (stage 2 113 ->
124 -> 211 ms): from 3 to 6 the time grows by 2.1 %, less than p, from 6
to 30 by 15 %, far more.  At 11e6 Dickson(6) costs 3.6 % for 3.1 % in p.
Dickson(6) beats Dickson(3) at 110e6 and 260e6 in every one of the seven
sizes (0.2-1.5 %), ties at 43e6 and loses below, so the rule switches at
B2 - B2min = 5e11 (between 2.4e11 and 7.8e11); x^2 / Dickson(2) are within
noise of Dickson(3) at 3e6 and below it elsewhere; x^1 is worst at every
level.  The ranking was the same at every size (dF 2^14 .. 2^18 follow the
level), so the rule depends on B2 only, and it is monotone (degree 1, 2,
3, 6 as B2 grows).  Below a stage-2 length of 1e9 (B1 below about 6e5)
nothing was measured and the rule keeps choose_S.  S = 1 and 2 were checked
against the CPU (check_products -power 1 / -power 2 / -dickson 1, the S5
fix 7e1a9c0) before being compared.  Rule vs the best candidate per level:
it takes the best or a tie (< 0.2 %) at every level.

B2 at the new defaults (not changed; `tlevel.py --measure B2xF --param 2
--smode gpu --b2 "F*(11.0/6*b1)**1.43"`, i.e. F times the nominal default
before bestD rounds it up; screening runs, results/B2x*.tsv; B2x1 is the
default itself in the same conditions):

| B1 | 0.5 x | 1 x (default) | 2 x | 4 x |
|---|---|---|---|---|
| 3e6 | 0.974 | 1 | 0.939 | 0.890 |
| 11e6 | 0.933 | 1 | 0.959 | 0.923 |
| 43e6 | 0.978 | 1 | 1.002 | 0.939 |
| 110e6 | 0.945 | 1 | **1.015** | 0.984 |
| 260e6 | 0.955 | 1 | **1.013** | 0.983 |
| weighted | 0.956 | 1 (1.7949 f/h) | 0.989 | 0.945 |

Per cell, 2 x B2 gains 1-3 % at 110e6 / 260e6 for 200-300 digits (dF
2^18 / 2^19, k = 2; 155 digits 0.2 %) and 0-2 % at 43e6 for 200-300 digits; 60-100 digits
gain up to 5 % with 0.5 x at B1 <= 43e6.  Since the default is the best
single choice weighted and the gains are near the noise, the default
stays; README.gpu recommends B2 = 2 x default (e.g. `ecm -gpu 110e6
1.6e12`, `ecm -gpu 260e6 6.4e12`) for long runs at B1 >= 110e6 on inputs
of 200 digits or more.  A k / dF retune at fixed B2 was not measured
(remaining ideas).

Final measurement of the new defaults, `final_defaults`: `tlevel.py
--measure final_defaults --param 2 --smode gpu` (full bench, REPS =
S2REPS = 3, binary of da3e1ed; the label says 3b90024+dirty because the
commit was made while it ran).  Curves/s 4.5374 (final_identical 4.3199:
-param 2 has the slower stage 1, the lower S the faster stage 2).  Factors
per hour per cell (target digits as in the metric's definition; expected
curves are the same at every size):

| digits | B1 | target | exp. curves p3 / p2 | f/h baseline | f/h final_identical | f/h final_defaults (S) | x vs baseline | x vs final_identical |
|---|---|---|---|---|---|---|---|---|
| 60 | 3e+06 | 40 | 2872 / 2431 | 240.1 | 383.3 | 446.6 (Dickson(3)) | 1.860 | 1.165 |
| 60 | 1.1e+07 | 45 | 5429 / 4741 | 36.16 | 60.58 | 71.94 (Dickson(3)) | 1.989 | 1.188 |
| 60 | 4.3e+07 | 50 | 9009 / 7959 | 6.738 | 10.65 | 12.22 (Dickson(3)) | 1.814 | 1.147 |
| 60 | 1.1e+08 | 55 | 21207 / 18991 | 0.9339 | 1.855 | 2.249 (Dickson(6)) | 2.408 | 1.212 |
| 60 | 2.6e+08 | 60 | 49588 / 44517 | 0.1807 | 0.3472 | 0.4142 (Dickson(6)) | 2.292 | 1.193 |
| 100 | 3e+06 | 40 | 2872 / 2431 | 131.7 | 200.1 | 229.1 (Dickson(3)) | 1.740 | 1.145 |
| 100 | 1.1e+07 | 45 | 5429 / 4741 | 19.57 | 31.13 | 36.14 (Dickson(3)) | 1.847 | 1.161 |
| 100 | 4.3e+07 | 50 | 9009 / 7959 | 3.534 | 5.364 | 6.021 (Dickson(3)) | 1.704 | 1.123 |
| 100 | 1.1e+08 | 55 | 21207 / 18991 | 0.4927 | 0.9043 | 1.08 (Dickson(6)) | 2.193 | 1.195 |
| 100 | 2.6e+08 | 60 | 49588 / 44517 | 0.09723 | 0.1694 | 0.1983 (Dickson(6)) | 2.040 | 1.170 |
| 155 | 3e+06 | 40 | 2872 / 2431 | 68.91 | 95.35 | 112.7 (Dickson(3)) | 1.636 | 1.182 |
| 155 | 1.1e+07 | 45 | 5429 / 4741 | 10.07 | 14.23 | 17.64 (Dickson(3)) | 1.751 | 1.240 |
| 155 | 4.3e+07 | 50 | 9009 / 7959 | 1.781 | 2.458 | 2.892 (Dickson(3)) | 1.624 | 1.177 |
| 155 | 1.1e+08 | 55 | 21207 / 18991 | 0.2558 | 0.4235 | 0.5084 (Dickson(6)) | 1.987 | 1.200 |
| 155 | 2.6e+08 | 60 | 49588 / 44517 | 0.04939 | 0.07981 | 0.09334 (Dickson(6)) | 1.890 | 1.170 |
| 200 | 3e+06 | 40 | 2872 / 2431 | 47.57 | 67.69 | 77.21 (Dickson(3)) | 1.623 | 1.141 |
| 200 | 1.1e+07 | 45 | 5429 / 4741 | 6.797 | 9.637 | 11.93 (Dickson(3)) | 1.755 | 1.238 |
| 200 | 4.3e+07 | 50 | 9009 / 7959 | 1.212 | 1.658 | 1.955 (Dickson(3)) | 1.613 | 1.179 |
| 200 | 1.1e+08 | 55 | 21207 / 18991 | 0.1671 | 0.2886 | 0.3404 (Dickson(6)) | 2.038 | 1.179 |
| 200 | 2.6e+08 | 60 | 49588 / 44517 | 0.0322 | 0.05355 | 0.06226 (Dickson(6)) | 1.933 | 1.163 |
| 250 | 3e+06 | 40 | 2872 / 2431 | 32.38 | 43.5 | 51.15 (Dickson(3)) | 1.580 | 1.176 |
| 250 | 1.1e+07 | 45 | 5429 / 4741 | 4.677 | 6.137 | 7.834 (Dickson(3)) | 1.675 | 1.277 |
| 250 | 4.3e+07 | 50 | 9009 / 7959 | 0.8093 | 1.096 | 1.269 (Dickson(3)) | 1.568 | 1.158 |
| 250 | 1.1e+08 | 55 | 21207 / 18991 | 0.115 | 0.1826 | 0.2188 (Dickson(6)) | 1.903 | 1.199 |
| 250 | 2.6e+08 | 60 | 49588 / 44517 | 0.02203 | 0.03394 | 0.04012 (Dickson(6)) | 1.821 | 1.182 |
| 270 | 3e+06 | 40 | 2872 / 2431 | 25.39 | 38.8 | 43.69 (Dickson(3)) | 1.721 | 1.126 |
| 270 | 1.1e+07 | 45 | 5429 / 4741 | 3.674 | 5.486 | 6.765 (Dickson(3)) | 1.841 | 1.233 |
| 270 | 4.3e+07 | 50 | 9009 / 7959 | 0.6253 | 0.9268 | 1.098 (Dickson(3)) | 1.756 | 1.185 |
| 270 | 1.1e+08 | 55 | 21207 / 18991 | 0.0921 | 0.1584 | 0.1889 (Dickson(6)) | 2.051 | 1.192 |
| 270 | 2.6e+08 | 60 | 49588 / 44517 | 0.01749 | 0.02889 | 0.03466 (Dickson(6)) | 1.982 | 1.200 |
| 300 | 3e+06 | 40 | 2872 / 2431 | 23.16 | 32.11 | 36.96 (Dickson(3)) | 1.596 | 1.151 |
| 300 | 1.1e+07 | 45 | 5429 / 4741 | 3.37 | 4.684 | 5.664 (Dickson(3)) | 1.681 | 1.209 |
| 300 | 4.3e+07 | 50 | 9009 / 7959 | 0.5711 | 0.8011 | 0.918 (Dickson(3)) | 1.607 | 1.146 |
| 300 | 1.1e+08 | 55 | 21207 / 18991 | 0.08515 | 0.1261 | 0.1572 (Dickson(6)) | 1.846 | 1.247 |
| 300 | 2.6e+08 | 60 | 49588 / 44517 | 0.01608 | 0.02382 | 0.02882 (Dickson(6)) | 1.792 | 1.210 |

Weighted factors per hour: baseline 1.0050, final_identical 1.4952,
**final_defaults 1.7817: x1.773 over the baseline, x1.192 over
final_identical** (per level x1.155 / 1.232 / 1.164 / 1.204 / 1.184 over
final_identical; every one of the 35 cells gains, x1.12 .. x1.28).  Of the
x1.192, -param 2 gives about x1.11 (Sc_cpu: param 2 with the old S,
1.6599) and the S rule about x1.07.  These rest on GMP-ECM's probability
model (see the metric's definition); nothing here re-derives the
smoothness corrections of the parametrizations or the Brent-Suyama
effect.

Tests: test.gpuecm now checks the default's sigma=2: line, -param 3 given
explicitly, the fallback above 24572 bits (and the error for an explicit
-param 2 there), a default save (PARAM=2) resumed on the GPU against a run
from scratch with -sigma 2:S, and GPU against CPU stage-2 values at B1 =
2e4 and 1.5e6 (where the GPU's and the CPU's S differ) for -param 2 and 3,
with the GPU's S given to the CPU and the CPU's S given to the GPU.
check.py adds the default's residues (random sigma, PARAM=2) against the
CPU's -param 2; check_products.sh runs both modes (new: -param 2 saves and
the GPU's S; old: -param 3 saves and the CPU's S); check_suite.sh runs it
on three cells.  The primary bench is unchanged (SMODE=cpu passes the old
S, sigma 3:1000).

Correctness (final tree da3e1ed, full kernel-set build): check_suite.sh
PASS (311 s: the -param 3 / 2 / 1 residue and resume checks, the new
default-param residues at c60 / c200 / c300, 12 + 9 + 6 planted factors,
check_products on 3 cells in both modes, test.gpuecm 165 s);
check_products.sh PASS in both modes on all 17 cells (new: Dickson(3) at
3e6 / 11e6, Dickson(6) at 110e6, -param 2 saves; old: Dickson(6) / (12) /
(30), -param 3 saves), and in the new mode with EXTRA="-power 1" (17
cells) and "-power 2" (3 cells).  The roots / RNS / polynomial code did not
change after section V (rns_test, polyalg_test, roots_test ALL OK there).

### F-H. Edwards parametrization (-param 4): host side and end-to-end result

What: a new, opt-in parametrization, `-param 4` / `-sigma 4:k`
(ECM_PARAM_EDWARDS_Z6 = 4, the slot ecm.h.in kept spare): twisted Edwards
curves -x^2 + y^2 = 1 + d x^2 y^2 (a = -1) with a rational point of order
6, stage 1 on the GPU in Edwards form (the kernel track's gpu_edw.h /
gpu_edw.cu / gpu_edw_kernel.cuh, merged at d34537d and 0d8a56d), and
everything around it here: the curves, the CPU reference, the GPU
plumbing, the stage-2 hand-off, save/resume, the probability model and
the tests.  The -gpu defaults are unchanged (-param 2; -param 1/2/3
results bit-identical, below).

Why: gpu_dev/curves/REPORT.md found this family ("T6") the best one with
an infinite, explicitly generated supply of curves with points (+4.0 %
per curve on smoothness against -param 2 at 40-60 digits), and
gpu_dev/EDW_PROTOTYPE.md measured an Edwards stage 1 at 0.80-0.93x the
-param 2 ladder's time per bit.

**Curves** (edwards.c; source: Bernstein, Birkner, Lange, "Starfish on
strike", Latincrypt 2010, Thm 5.4, as gpu_dev/curves/families.gp fam_T6).
Sigma k >= 2 is the curve of k Q0 on the theorem's rank-1 curve
V^2 = U^3 - U^2/2304 - 5U/221184 + 1/28311552, Q0 = (1/192, 1/4608),
computed in the integral short model y^2 = x^3 - 2495232 x + 1170284544,
Q = (1680, 41472) (x = 36 X - 48, X = 9216 U):

    s = (3408 - x)/(x + 48)    (= the theorem's sigma),  r = 576 y/(x + 48)^2
    d   = -(s-3)(s-1)^3(s+5)^3(3s+5) / ((s-5)^3 (s+1)^3 (s+3)(3s-5))
    x_E = 2 s r / ((s-1)(s+5)(s^2+5))
    y_E = (s-5)(s+1)(s^4+4s^3+6s^2-20s+25) / ((s-1)(s+5)(s^4-4s^3+6s^2+20s+25))

(k = 1 is sigma = 1, singular.)  The curve is Suyama's curve for the
rational sigma s, in Edwards form: its Montgomery form (A = 2(a+d)/(a-d),
u = (1+y)/(1-y)) has exactly Suyama's A and x0 = (s^2-5)^3/(4s)^3, and
the rank-1 condition is what puts x0 on the twist B = -4/(1+d) where the
Edwards x is rational.  gpu_dev/curves/t6_check.gp verifies this
symbolically, over Q for k = 2..120 (sigma and d = fam_T6's, point on the
curve, no degenerate sigma) and by point counts mod 200 random 40-bit
primes (#E = fam_T6's, 12 | #E).  k Q is computed as the anchor k - (k mod
256) by double-and-add followed by additions of Q, so a GPU batch of
consecutive sigmas costs one addition per curve (and one double-and-add
per 256 curves), and every curve is made with exactly the operations the
single-curve (CPU) function uses: the same curves, and the same factors
when a construction step is not invertible (e1 = Z of k Q, e2 = x + 48,
e3 = the product of the s-polynomials above; gcd (e, N), possibly N, as
get_curve_from_param2).  Three batched inversions per batch: 0.2-0.3 s for
a full batch (11776-29440 curves), 0.1 % of stage 1 at B1 = 3e6.

**CPU reference** (ecm.c): `ecm -param 4 -sigma 4:k` runs the curve as the
Montgomery curve (A, x0) above with GMP-ECM's own (non-batch, PRAC) stage
1 and its stage 2 (birational, same group).  Checked against the
Edwards side: gpu_dev/edw_curve_test (1203 vectors from t6_vectors.gp:
edw_t6_curve and the batch equal values computed in Q or over F_p from
the theorem's fractional model; the GMP reference Edwards stage 1 mapped
to Montgomery x equals an independent Montgomery ladder on (A, x0) at
B1 = 1e4, 2e4, w = 2..14; point orders mod small primes equal).

**GPU** (cudawrapper.c gpu_edw_run_stage1): s = compute_s (B1) (the batch
exponent, cached as for the other params), recoded once into the
kernel's op stream (gpu_edw_recode, w from gpu_edw_choose_w: 12 at every
bench size), gpu_edw_stage1 on gpu_edw_default_curves curves (or
-gpucurves; 29440 at c60, 23552 at c100, 11776 from c155).  End of stage
1: the Montgomery x = (Z+Y)/(Z-Y) of every curve with one batched
inversion; the stage-1 factor test is gcd (Z - Y, N): Z = Y mod p exactly
when [s]P is the Edwards neutral element (0:1) mod p, which is when the
Montgomery ladder's Z is 0 mod p (gcd (X, N) would also report the
2-torsion point (0:-1), which the CPU's Montgomery stage 1 does not).
A kernel table inversion that fails is a step-1 factor too.  Inputs above
gpu_edw_max_bits () are an error (no fallback: opt-in).  The messages,
"sigma=4:a-b", the timing lines and the factor lines are those of the
other params.  GMPECM_EDW_REF=1 runs edwards.c's GMP reference of the
kernel instead (same interface).

**Stage 2**: every curve's Montgomery (A, x), exactly what -param 2 hands
over, so the polynomial stage 2 (whose roots code converts to Edwards
itself), -cpustage2 and the GPU's S rule (entry E) are unchanged;
-gpubsgs gets a24 = (A+2)/4 and a -param 2 kernel plan, planned only when
needed.

**Save / resume**: PARAM=4; SIGMA=k; X=<Montgomery x>, the generic line a
CPU -param 4 run writes too.  The CPU resumes it with its own stage 1
(from B1done) and stage 2; -gpu -resume batches consecutive PARAM=4 lines
(main.c, as for 1/2/3): stage 2 directly when B1done = B1, else stage 1 is
continued from B1done on the -param 2 ladder with every curve's a24
(compute_s_range; the saved x has no Edwards y, and the ladder gives the
same point).

**Probability model**: ecm.c EXTRA_SMOOTHNESS_EDWARDS_Z6 = 1.268 (also in
tlevel_prob.c, so `ecm -v` tables, tlevel.py and --validate cover -param
4).  This is our own measurement (REPORT.md table A: exp (alpha_T6 -
alpha_Suyama) from 1.02 M group orders, se ~0.2 %; the 2-part alone gives
2^(1/3) = 1.260), not one of GMP-ECM's derived constants; REPORT.md part
C validated the model's family dependence at 20-30 digits to ±4 % of the
effect.  Expected curves for 40..60 digits at the bench defaults: 2330 /
4586 / 7698 / 18196 / 42990 against -param 2's 2431 / 4741 / 7959 / 18991
/ 44517 (x1.035-1.044 per curve).

**Measurement** (full bench, same binary for both except the kernel
commit: `FH_p2` = `tlevel.py --measure FH_p2 --param 2 --smode gpu` at
6006496, `FH_p4` = `--param 4` at 4ad28cd (kernel 0d8a56d); the Montgomery
code is identical in the two; GPU shared, every ecm run under the lock;
noise median 0.2 %).  Per cell (s1/s2: ms per curve; f/h: factors per
hour at the cell's level):

| digits | B1 | exp curves p2 / p4 | s1 ms p2 / p4 (ratio) | s2 ms p2 / p4 | curves/s p2 / p4 (ratio) | f/h p2 | f/h p4 | f/h p4/p2 |
|---|---|---|---|---|---|---|---|---|
| 60 | 3e+06 | 2431 / 2330 | 1.48 / 1.26 (0.849) | 1.91 / 1.89 | 295.246 / 317.713 (1.076) | 437.3 | 490.8 | 1.122 |
| 60 | 1.1e+07 | 4741 / 4586 | 5.37 / 4.56 (0.850) | 5.42 / 5.37 | 92.719 / 100.714 (1.086) | 70.41 | 79.07 | 1.123 |
| 60 | 4.3e+07 | 7959 / 7698 | 20.92 / 17.78 (0.850) | 16.99 / 16.79 | 26.377 / 28.926 (1.097) | 11.93 | 13.53 | 1.134 |
| 60 | 1.1e+08 | 18991 / 18196 | 53.50 / 45.47 (0.850) | 33.10 / 32.52 | 11.547 / 12.822 (1.110) | 2.189 | 2.537 | 1.159 |
| 60 | 2.6e+08 | 44517 / 42990 | 126.43 / 107.46 (0.850) | 73.83 / 73.08 | 4.993 / 5.539 (1.109) | 0.4038 | 0.4638 | 1.149 |
| 100 | 3e+06 | 2431 / 2330 | 3.45 / 2.88 (0.837) | 3.12 / 3.11 | 152.177 / 166.859 (1.096) | 225.4 | 257.8 | 1.144 |
| 100 | 1.1e+07 | 4741 / 4586 | 12.55 / 10.50 (0.837) | 8.83 / 8.85 | 46.771 / 51.662 (1.105) | 35.52 | 40.56 | 1.142 |
| 100 | 4.3e+07 | 7959 / 7698 | 48.95 / 40.99 (0.837) | 27.76 / 27.50 | 13.036 / 14.601 (1.120) | 5.896 | 6.828 | 1.158 |
| 100 | 1.1e+08 | 18991 / 18196 | 125.20 / 104.83 (0.837) | 54.27 / 53.77 | 5.572 / 6.305 (1.132) | 1.056 | 1.247 | 1.181 |
| 100 | 2.6e+08 | 44517 / 42990 | 295.89 / 247.76 (0.837) | 120.31 / 120.31 | 2.403 / 2.717 (1.131) | 0.1943 | 0.2275 | 1.171 |
| 155 | 3e+06 | 2431 / 2330 | 7.87 / 6.52 (0.828) | 5.55 / 5.55 | 74.518 / 82.850 (1.112) | 110.4 | 128 | 1.160 |
| 155 | 1.1e+07 | 4741 / 4586 | 28.70 / 23.77 (0.828) | 15.46 / 15.43 | 22.642 / 25.513 (1.127) | 17.19 | 20.03 | 1.165 |
| 155 | 4.3e+07 | 7959 / 7698 | 112.05 / 92.77 (0.828) | 48.11 / 48.29 | 6.244 / 7.089 (1.135) | 2.824 | 3.315 | 1.174 |
| 155 | 1.1e+08 | 18991 / 18196 | 286.62 / 237.29 (0.828) | 96.50 / 95.55 | 2.610 / 3.004 (1.151) | 0.4948 | 0.5944 | 1.201 |
| 155 | 2.6e+08 | 44517 / 42990 | 677.40 / 560.83 (0.828) | 211.90 / 210.01 | 1.124 / 1.297 (1.154) | 0.09093 | 0.1086 | 1.195 |
| 200 | 3e+06 | 2431 / 2330 | 12.13 / 10.10 (0.833) | 7.38 / 7.38 | 51.249 / 57.197 (1.116) | 75.9 | 88.36 | 1.164 |
| 200 | 1.1e+07 | 4741 / 4586 | 44.29 / 36.88 (0.833) | 20.66 / 19.58 | 15.394 / 17.709 (1.150) | 11.69 | 13.9 | 1.189 |
| 200 | 4.3e+07 | 7959 / 7698 | 172.97 / 144.02 (0.833) | 63.20 / 62.13 | 4.234 / 4.851 (1.146) | 1.915 | 2.269 | 1.185 |
| 200 | 1.1e+08 | 18991 / 18196 | 442.43 / 368.39 (0.833) | 126.06 / 124.45 | 1.759 / 2.029 (1.153) | 0.3334 | 0.4014 | 1.204 |
| 200 | 2.6e+08 | 44517 / 42990 | 1045.66 / 870.69 (0.833) | 280.75 / 278.00 | 0.754 / 0.871 (1.155) | 0.06097 | 0.0729 | 1.196 |
| 250 | 3e+06 | 2431 / 2330 | 19.52 / 17.00 (0.871) | 10.13 / 10.01 | 33.723 / 37.028 (1.098) | 49.95 | 57.2 | 1.145 |
| 250 | 1.1e+07 | 4741 / 4586 | 71.37 / 62.15 (0.871) | 28.02 / 27.44 | 10.062 / 11.162 (1.109) | 7.641 | 8.763 | 1.147 |
| 250 | 4.3e+07 | 7959 / 7698 | 278.75 / 242.79 (0.871) | 86.91 / 85.35 | 2.735 / 3.048 (1.114) | 1.237 | 1.425 | 1.152 |
| 250 | 1.1e+08 | 18991 / 18196 | 713.05 / 621.07 (0.871) | 175.07 / 171.86 | 1.126 / 1.261 (1.120) | 0.2134 | 0.2495 | 1.169 |
| 250 | 2.6e+08 | 44517 / 42990 | 1685.25 / 1467.87 (0.871) | 384.67 / 369.34 | 0.483 / 0.544 (1.127) | 0.03907 | 0.04558 | 1.167 |
| 270 | 3e+06 | 2431 / 2330 | 22.72 / 19.64 (0.864) | 11.85 / 11.74 | 28.927 / 31.874 (1.102) | 42.84 | 49.24 | 1.149 |
| 270 | 1.1e+07 | 4741 / 4586 | 83.10 / 71.84 (0.864) | 31.77 / 31.27 | 8.706 / 9.699 (1.114) | 6.611 | 7.614 | 1.152 |
| 270 | 4.3e+07 | 7959 / 7698 | 324.62 / 280.63 (0.864) | 96.77 / 95.00 | 2.373 / 2.662 (1.122) | 1.073 | 1.245 | 1.160 |
| 270 | 1.1e+08 | 18991 / 18196 | 830.41 / 717.87 (0.864) | 195.22 / 193.50 | 0.975 / 1.097 (1.125) | 0.1848 | 0.2171 | 1.175 |
| 270 | 2.6e+08 | 44517 / 42990 | 1962.64 / 1696.67 (0.864) | 420.83 / 420.84 | 0.420 / 0.472 (1.126) | 0.03393 | 0.03955 | 1.166 |
| 300 | 3e+06 | 2431 / 2330 | 27.45 / 24.05 (0.876) | 13.31 / 13.51 | 24.535 / 26.624 (1.085) | 36.34 | 41.13 | 1.132 |
| 300 | 1.1e+07 | 4741 / 4586 | 100.43 / 88.00 (0.876) | 36.74 / 36.93 | 7.290 / 8.004 (1.098) | 5.536 | 6.284 | 1.135 |
| 300 | 4.3e+07 | 7959 / 7698 | 392.34 / 343.82 (0.876) | 112.93 / 114.08 | 1.979 / 2.184 (1.103) | 0.8952 | 1.021 | 1.141 |
| 300 | 1.1e+08 | 18991 / 18196 | 1003.65 / 879.53 (0.876) | 233.92 / 235.17 | 0.808 / 0.897 (1.110) | 0.1532 | 0.1775 | 1.159 |
| 300 | 2.6e+08 | 44517 / 42990 | 2372.09 / 2078.74 (0.876) | 509.00 / 510.34 | 0.347 / 0.386 (1.113) | 0.02807 | 0.03234 | 1.152 |

| | curves/s headline | factors/hour weighted |
|---|---|---|
| FH_p2 (-param 2, the -gpu default, today) | 4.4337 | 1.7409 |
| **FH_p4 (-param 4)** | 4.9750 (x1.122) | **2.0266 (x1.164)** |
| final_defaults (entry E, -param 2, earlier session) | 4.5374 | 1.7817 (FH_p4 x1.137) |

Per size (f/h / curves/s, p4 over p2): c60 x1.138 / x1.097, c100 x1.160 /
x1.118, c155 x1.179 / x1.137, c200 x1.190 / x1.147, c250 x1.156 / x1.114,
c270 x1.161 / x1.119, c300 x1.144 / x1.103.  Per level: 3e6 x1.148, 11e6
x1.155, 43e6 x1.161, 110e6 x1.180, 260e6 x1.173.  Every one of the 35
cells gains (x1.122 .. x1.204).  Stage 1 per curve is 0.828-0.850 of
-param 2's at c60-c200 and 0.864-0.876 at c250-c300; stage 2 per curve is
the same within ±2 % (same work); the remaining gain is the per-curve
probability (x1.035-1.044).  With the first kernel version (d34537d,
c250-c300 stage 1 at 0.98-0.99 before the kernel track's L >= 23 fix) the
same measurement gave x1.121 weighted (c250-c300 x1.07-1.08).
FH_p2 is 2.3 % below final_defaults (same computation, an earlier
session): GPU drift / sharing, hence the same-session comparison.

Existing parametrizations: -param 1, 2 and 3 residues and stage-2
"Product of G(f_i)" (64 curves, c200, B1 = 2e4, default B2) are
byte-identical between the binary before this work (perf-loop + nothing)
and the final one; check_suite's -param 1/2/3 parts and test.gpuecm pass.
Speed, same session, interleaved (gpu_dev/edw_s1_ab.sh, stage-1 GPU ms at
B1 = 5e4, medians of 3, new/old): c200 -param 2 0.993, -param 3 1.009;
c300 -param 2 1.000, -param 3 0.983; stage 2 (c200 3e6, 328 curves
-param 3 -dickson 6 / 332 curves -param 2): 2757 / 2485 ms before, 2753 /
2486 ms after.  Unchanged within noise.  The primary bench (`FH_primary`,
-param 3 and the CPU's S as always) gives 4.2255 curves/s, 2.2 % below
final_identical (4.3199) from an earlier session: the same session-to-
session drift as FH_p2 against final_defaults (-2.3 %), not a change
(the A/B above shows none).

Final kernel: the kernel track's ced66e5 (rolled table build, code size)
was merged after the full measurement (made with 0d8a56d).  -param 4
stage-1 GPU time at B1 = 5e4, new/old: c200 0.979, c300 0.971 (the
table build is a larger share at this small B1; at the bench levels it
is <= 0.1 % of stage 1), so the measurement above stands as a slight
underestimate.  check_suite PASS again on the final tree.

Correctness (final tree incl. ced66e5; full kernel-set build):
check_suite.sh PASS (105 ok lines)
(-param 4 parts: residues = the CPU's at 60-300 digits, default and 32
curves, forced Edwards shapes 1:13, 1:18, 1:22, 1:32, 2:4, 4, 8:4, 32:2,
two resumed batches; curve making that meets a factor, N = 1000003 *
c60, sigma 4:250236..: 23 finders, the same on both; a tiny factor (N =
1009 * c60) found by all 32 curves on both; planted 25-digit factors at
c60/c155/c300 through stage 1, polynomial and BSGS stage 2
(planted_p4.tsv, found with the CPU reference: PARI point orders of the
starting points, planted_p4.gp, then confirmed by ecm -param 4);
check_products mode edw, 3 cells; test.gpuecm with the new -param 4
cases).  test.gpuecm's default-param test was made to accept a found
factor (random sigma; it failed once after the merge).

Caveats:
* The factors-per-hour gain rests on GMP-ECM's model with our own
  smoothness constant (above); no long planted-factor statistics at 40+
  digits were run.  REPORT.md bounds the model error at about ±0.5
  points on the smoothness gain.
* Curves are 32-bit k; curve making meets a factor p < 2^33 of N more
  often than kQ itself would (the anchor and the chain pass through other
  multiples of Q): a factor either way, the same on CPU and GPU.
* The Edwards formulas are not complete: an exceptional addition mod p
  (probability ~1/p per step) gives a wrong point and silently loses p
  for that curve, as for the Edwards roots of stage 2.
* Resumed -param 4 stage 1 (B1done < B1) runs on the -param 2 ladder, so
  it has -param 2's speed and size limit (24572 bits).
* The CPU stage 1 prints "Lchain_codes.dat file failed to open, using
  prac" like -param 0 (fixed in entry G).
### F-K. Edwards stage-1 kernel (GPU kernel track; gpu_edw.h / gpu_edw.cu / gpu_edw_kernel.cuh)

What: the production GPU kernels and host driver for stage 1 on twisted
Edwards curves -x^2 + y^2 = 1 + d x^2 y^2 (a = -1, the Z/6 family's form;
curve generation, recoding policy, integration, stage-2 hand-off and
save/resume are the host track's).  Why: the prototype
(gpu_dev/EDW_PROTOTYPE.md) measured 0.80-0.93x the -param 2 ladder's time
per bit, worth about x1.14 factors per hour for T6 (curves/REPORT.md), and
left the L >= 27 addition at ~40 % of the multiply rate unexplained.

API (gpu_edw.h, plain C, documented there):

    int gpu_edw_stage1 (mpz_t *X, mpz_t *Y, mpz_t *Z, mpz_t *factors,
                        const mpz_t N, const mpz_t *x0, const mpz_t *y0,
                        const mpz_t *d, unsigned ncurves,
                        const uint32_t *ops, size_t nops, int w, int verbose,
                        float *gputime, float *buildtime);
    uint32_t *gpu_edw_recode (const mpz_t s, int w, size_t *nops,
                              uint64_t *ndbl, uint64_t *nadd);
    size_t gpu_edw_max_bits (void);
    unsigned gpu_edw_default_curves (size_t bits);
    int gpu_edw_choose_w (size_t bits, unsigned ncurves, size_t free_mem);
    size_t gpu_edw_bytes_per_curve (size_t bits, int w);

* Scalar format ("op stream", one owner: gpu_edw_recode, width-w NAF):
  s = (...(e_0 2^n_1 + e_1) 2^n_2 ...) 2^n_m + e_m, one 32-bit word per k:
  bits 16-31 n_k (doublings before the addition, <= 65535), bit 13 NOADD
  (e_k = 0), bit 12 NEG, bits 0-11 (|e_k| - 1) / 2 < 2^(w-2).  op 0 is the
  leading digit (n_0 = 0, positive); every later addition has n_k >= 1 (the
  kernel takes the addition's T from the doubling before it; checked).
  w = 2 .. 14 (12 bits of index).
* Results: (X : Y : Z) = [s] P per curve, canonical residues mod N, and
  factors[i] = 0; a curve whose table inversion meets a non-invertible
  element gets factors[i] = gcd (that curve's product of table Z's, N) > 1
  (possibly N) and X = Y = Z = 0, the other curves unaffected.  Return:
  number of such curves (>= 0), or -1 no kernel, -2 N too big, -3 not even
  one block fits in memory, -4 bad argument.  The device is selected and
  initialised by the caller exactly as for gpu_ecm_stage1
  (select_and_init_GPU, cudacommon.cu); the API uses the current device.

How (gpu_edw.cu, gpu_edw_kernel.cuh):

1. Table: edw_build_kernel computes P_(j+1) = P_j + 2P (extended
   coordinates, add-2008-hwcd-3 with 2P precomputed, dbl-2008-hwcd for
   2P) for the 2^(w-2) odd multiples and stores (X_j Q_(j-1), Y_j Q_(j-1),
   Z_j) with Q_j = Z_0 .. Z_j, plus Q_last per curve; paced launches
   (gpu_pace, ~100 ms, the state between launches in a scratch buffer).
   Its products are rolled (one product per short loop; compile time: the
   L 29 build kernel 44176 -> 17736 instructions), as are the tree's and
   the normalisation's.
2. Batched inversion over the whole batch (all curves share N): a product
   tree of the Q_last on the GPU (edw_tree_kernel, up and down), one
   mpz_invert on the host (the "final gcd"; no other host GMP).  If the
   top is not invertible, the per-curve Q_last are read back, the curves
   with gcd > 1 get it as their result and their Q_last := 1, and the tree
   is redone (tested: the other curves stay right).
3. edw_norm_kernel (paced, top down): x_j, y_j from one running inverse,
   entries (y - x, y + x, 2d x y), each reduced below N (the prototype's
   bounds, gpu_dev/edw_bounds.py, assume entries < N).
4. edw_stage1_kernel over the op stream in ~100 ms launches (gpu_pace on
   the doubling count), the state X, Y, Z in global memory between them.
5. Shapes: solo L 1..32 (every L; even/odd products of entry C1) and
   distributed TPI 2..32 x L 2..24 (gm_mul_dist, no new arithmetic), timed
   against each other on a synthetic "12 doublings + 1 addition" stream
   like gpu_ecm_stage1_plan (solo L and L + 1 both timed);
   GMPECM_EDW_KERNEL=TPI[:L] forces a shape.  Curves by default: the
   kernel's occupancy fill (blocks/SM x SMs x 128 / TPI).
6. Memory: per curve (3 x 2^(w-2) + 17) n words (table 12 KB x L at
   w = 12, plus points, state, scratch, tree).  gpu_edw_choose_w takes the
   largest w <= 12 whose batch fits in the free memory (cudaMemGetInfo less
   64 MB, x 0.95); gpu_edw_stage1 runs sub-batches if the given w does not
   fit (GMPECM_EDW_MEM=bytes simulates a smaller GPU: tested).
7. Kernel sets: every gpu_kset_NN.cu instantiates the four Edwards kernels
   for its L (gpu_kernels.h: gpu_kernel_set.edw); GPU_KSETS=dev as before
   (solo 1..32, distributed 1..16: max 16380 bits); -DGPU_NO_EDW leaves
   them out (gpu_edw_max_bits () = 0).  The non-Edwards SASS of the sets is
   unchanged (cuobjdump of gpu_kset_00 / 16 / 21: all 94 / 10 / 10
   non-Edwards functions identical, whitespace-normalised).

#### The L >= 27 slowdown: instruction fetch (ncu)

ncu (`--set full`, one launch of ~1024 doublings of the real w = 12
stream at B1 = 2000, 11776 curves; ncu locks the clocks at 1.5 GHz) on the
prototype kernel, a=-1 affine, L = 22 against L = 27:

| counter | L = 22 | L = 27 |
|---|---|---|
| duration | 37.68 ms | 61.32 ms |
| sm__pipe_fmaheavy_cycles_active (the IMAD.WIDE pipe), % of peak | 95.5 | 87.9 |
| issued instructions per cycle per SM / issue slots busy | 1.21 / 30.2 % | 1.12 / 27.8 % |
| stall per issued instruction: wait (fixed latency) | 5.07 | 5.01 |
| stall: no_instruction | **0.019** | **0.562** |
| stall: long_scoreboard / math_pipe_throttle / dispatch | 0.003 / 0.126 / 0.353 | 0.005 / 0.156 / 0.383 |
| local memory (spills): L1 hit rate | - (none) | 98.9 % |
| L2 sectors from the SM's instruction / constant path (lts__t_sectors_srcnode_gpc - srcunit_tex) | 4.7 M | **38.8 M** |

Source-level sampling (SASS grouped by execution count): at L = 27 the
loop is 382 KB of SASS, the addition 200 KB (12543 instructions, 6
products, 82 LDG) and the doubling 182 KB (11407); 29 % of the addition's
stall samples are no_instruction against 4.3 % in the doubling.  At L = 22
the addition is 132 KB and the doubling 121 KB, with 1.0 % / 0.2 %.  The
same split on synthetic streams (doubling-only; alternating 1 doubling + 1
addition):

| stream | L | fmaheavy % | no_instruction | instruction-path L2 sectors |
|---|---|---|---|---|
| doubling only | 22 | 95.3 | 0.01 | 0.03 M |
| doubling only | 27 | 93.7 | 0.06 | 35.7 M |
| alternating | 22 | 91.7 | 0.40 | 49.5 M |
| alternating | 27 | **61.7** | **3.80** | 74.4 M |

Diagnosis: the instruction working set.  A 121 KB doubling loop runs
entirely from the SM's instruction caches (no L2 instruction traffic); a
182 KB one streams from L2 but its sequential misses stay hidden (93.7 %);
when the two paths of a 254-382 KB loop alternate, each comes in cold and
the warps (2 per scheduler) wait on instruction fetch.  Not the cause
(already ruled out by the prototype, confirmed here): table loads
(long_scoreboard 0.005), spills (L1 hits), divergence (none), issue
slots (28 % busy).

Fix (gpu_edw_kernel.cuh, "layout 2", from L = 23): shrink the code that a
step executes, without changing the products or their bounds:

* doubling front: the 4 squarings as one squaring in a 4-pass loop (the
  four slots X, Y, X+Y, Z rotate by register moves);
* the doubling and the addition share one output stage X3 = EF, Y3 = GH,
  Z3 = FG, itself one product in a 3-pass loop on four rotating slots
  (H, G, F, E): S0 <- S0 S1 then rotate gives HG, GF, FE;
* the doubling before an addition no longer computes T3 = EH (that product
  ran only there, once per ~13 doublings, always cold): it parks E, H in
  the state buffer (free while the kernel runs; st/ld.global.cg, which the
  compiler cannot forward) and the addition front computes T, A, B, C as
  one product in a 4-pass loop (operands rotating through three slots, the
  second one loaded: H, then the entry's y-x, y+x, 2dxy).

The L = 27 stage-1 kernel shrinks from 382 KB to 111 KB of SASS.  Steps, at
L = 27 in bench mode (`edw_bench` ONLY=1, w = 12, 11776 curves, linked with
a libecm without Edwards kernels; ratio = time per bit / adjacent -param 2
ladder runs):

| variant | addition (incl. T) vs in-register rate, alternating stream | stage 1 vs p2 |
|---|---|---|
| prototype (layout 0) | 39.7 % | 0.925 |
| shared 4M output stage, 3-pass addition front (layout 1) | 48.5 % | 0.912 |
| T moved into a 4-pass addition front, 3M output stage (squarings, output unrolled) | 49.5 % | 0.900 |
| + rolled squarings | 74.6 % | 0.846 |
| + rolled output stage (**layout 2, final**) | **90.5 %** (doubling 97.4 %) | **0.830** |

ncu on the final kernel (L = 27, same launches as above): no_instruction
0.562 -> **0.01** per issued instruction (real stream; alternating 3.80 ->
0.01), instruction-path L2 sectors 38.8 M -> 0.02 M, fmaheavy 87.8 % ->
**94.8 %** (alternating 61.7 -> 93.9 %), launch 61.3 -> 56.8 ms, 6.6 %
more instructions (the moves; issue slots stay ~30 % busy).  L = 32:
0.913 -> 0.839 (addition 87.2 %, doubling 95.5 %, 392 B of spills).

Where the rolled loops do not pay: they cost moves and the overlap
between consecutive products, so below the instruction-cache limit the
straight-line loop is faster: layout 2 at L 17 / 22: 0.873 / 0.831
against 0.833 / 0.815; layout 1 with rolled squarings (production path, L
11 / 17 / 21 / 22): 0.881 / 0.864 / 0.828 / 0.850 against 0.840 / 0.833 /
0.811 / 0.823; rolled squarings alone at L 7: 0.920 against 0.842.  At L
24 / 26 layout 2 gives 0.828 / 0.824 against 0.831 / 0.885.  So: layout 0
up to L = 22, layout 2 from 23 (gpu_edw_layout; -DGPU_EDW_SPLIT=k forces
one).  Pitfall found on the way: a benchmark that instantiates the same
kernel template as libecm and links libecm.a gets two copies of the
kernel under one host stub, and the CUDA runtime may run either; such
A/B runs must link a libecm built with the same settings (or none).

#### The ladders (ncu, for the record; not changed)

One 1024-bit launch of gpu_stage1_kernel, 11776 curves:

| kernel | fmaheavy (IMAD.WIDE pipe) | ALU pipe | issue slots | wait / no_instruction / dispatch stall | local (spill) sectors |
|---|---|---|---|---|---|
| -param 2, L = 21 | 92.8 % | 12.6 % | 29.9 % | 4.92 / 0.08 / 0.43 | 0 |
| -param 3, L = 21 | 93.4 % | 13.9 % | 30.6 % | 4.75 / 0.08 / 0.46 | 0 |
| -param 2, L = 32 | 93.9 % | 7.3 % | 27.5 % | 5.67 / 0.11 / 0.24 | 67.8 M |
| -param 3, L = 32 | 95.4 % | 8.0 % | 28.2 % | 5.65 / 0.04 / 0.25 | 30.2 M |

So the "92 % of the IMAD.WIDE peak" of entry C2 holds (92.8-93.4 % at
L = 21, measured).  Headroom: ~5-7 % at most, spread over dispatch stalls
(the IMAD.WIDE issue cadence at 2 warps per scheduler) and, for -param 2 at
L = 32, its spills and the d read per step (long_scoreboard 0.10).

#### Timing (production path, `edw_bench L api 3000000 12`)

gpu_edw_stage1 itself (table build, GPU inversion and normalisation
included) on a prefix of the w = 12 stream of s(3e6) with >= ~400 ms of
ladder time, at its own default curve count, 3 runs alternating with the
ladders; p2 / p3: the -param 2 / -param 3 ladder kernels in the same
process (medians of 3, measured before the API runs, see below), at their
own full-GPU count.  Totals: time per bit x bits(s) (4.33e6 / 1.59e8 at
B1 = 3e6 / 110e6) + the build once.

| L | curves (Edwards / ladders) | w | Edwards ns/curve-bit | build ns/curve | p2 | p3 | B1=3e6 vs p2 | vs p3 | B1=110e6 vs p2 | vs p3 | build share at 3e6 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 7 | 29440 / 35328 | 12 | 0.2797 | 966 | 0.3244 | 0.2899 | **0.863** | 0.966 | 0.862 | 0.965 | 0.08 % |
| 11 | 23552 / 23552 | 12 | 0.6460 | 1909 | 0.7637 | 0.6756 | **0.846** | 0.957 | 0.846 | 0.956 | 0.07 % |
| 17 | 11776 / 11776 | 12 | 1.4688 | 4160 | 1.7521 | 1.5486 | **0.839** | 0.949 | 0.838 | 0.948 | 0.07 % |
| 21 | 11776 / 11776 | 12 | 2.2044 | 6040 | 2.7233 | 2.3847 | **0.810** | 0.925 | 0.809 | 0.924 | 0.06 % |
| 22 | 11776 / 11776 | 12 | 2.4237 | 6586 | 2.9512 | 2.6010 | **0.822** | 0.932 | 0.821 | 0.932 | 0.06 % |
| 27 | 11776 / 11776 | 12 | 3.6878 | 9644 | 4.4020 | 3.8994 | **0.838** | 0.946 | 0.838 | 0.946 | 0.06 % |
| 29 | 11776 / 11776 | 12 | 4.2336 | 11073 | 5.1094 | 4.4687 | **0.829** | 0.948 | 0.829 | 0.947 | 0.06 % |
| 32 | 11776 / 11776 | 12 | 5.2089 | 14080 | 6.1388 | 5.4157 | **0.849** | 0.962 | 0.849 | 0.962 | 0.06 % |

Weighted with the bench's size weights (c60..c300 on L 7, 11, 17, 21, 27,
29, 32), stage 1 costs **0.835x** of -param 2 (prototype 0.874) and 0.947x
of -param 3; at 250-300 digits (L 27-32) 0.83-0.85 (target ~0.85 met;
prototype 0.913-0.926).  The prototype's projection "0.832 if the L >= 27
addition ran at 90 %" is what was measured.  Table build, GPU inversion and
normalisation: 1-14 us per curve, <= 0.08 % of stage 1 at 3e6.  Values of
an earlier session of the same kernels (and of the bench-mode runs above)
agree within ~1 % (L 27: 0.833 / 0.838; drift of the whole GPU, both
kernels slower by ~2 % in the later session).

Observation: with the first version of the table build (straight-line,
~1 KB of spills per thread at L >= 27), the -param 2 ladder at L = 32 ran
~7 % slower in the same process after the Edwards kernels had run (6.05 ->
6.51 ns per curve-bit; -param 3 and the other L unchanged), presumably
through the larger local-memory reservation.  With the rolled build the
effect is gone (6.139 before, 6.139 interleaved).

Occupancy: L 7 runs 5 blocks/SM (92 registers, 29440 curves; a cap of 6
blocks was tried: same speed at 35328 curves, dropped), L 11 4 blocks (cap
4, as the prototype measured), L >= 17 2 blocks.  Registers / spills of the
stage-1 kernel: L 21 246 / 0, L 22 254 / 0, L 27 254 / 0, L 29 255 / 0,
L 32 255 / 392 B.

Distributed shapes (planner's choice; dev kernel sets, B1 = 5000, ns per
curve-bit excluding the build, against `ecm -gpu -param 2` on the same
size, each at its own default curve count):

| bits | Edwards shape (curves) | Edwards | -param 2 shape (curves) | -param 2 | ratio |
|---|---|---|---|---|---|
| 1100 | 4 x 9 (5888) | 9.59 | 4 x 9 (4416) | 11.15 | 0.86 |
| 2000 | 4 x 16 (2944) | 27.4 | 4 x 16 (2944) | 32.7 | 0.84 |
| 4000 | 8 x 16 (1472) | 107 | 8 x 16 (1472) | 128 | 0.84 |
| 8000 | 16 x 16 (736) | 424 | 16 x 16 (736) | 506 | 0.84 |
| 16380 | 32 x 16 (368) | 1673 | 32 x 16 (368) | 2028 | 0.83 |

So the distributed kernels (gm_mul_dist, no new arithmetic) keep the
solo ratio; limit 32 x 24 limbs = 24572 bits, as -param 2 (full kernel
sets; the dev sets stop at 16380).  The table build is a larger share
there (3.7 ms per curve at 16380 bits, 0.05 % of stage 1 at 3e6).

#### Correctness

gpu_dev/edw_test.cu (`flock ... ./edw_test`, 5-9 min, most of it the host
reference at 24572 bits): the API's points against a host GMP scalar
multiplication with the unified projective addition add-2007-bl (11M,
nothing shared with the GPU formulas), compared projectively, and every
coordinate canonical (< N); random N = p q, random curves.  Cases: the op
stream sums back to s (200 scalars x w 2..14); solo L 2..32, every L, at
s(1e4) with w 12 / 10 / 8 / 6 (256 curves, 4 checked each);
distributed 2x2, 2x7, 4x4, 4x6, 8x3, 8x8, 16x2, 32x2, 2x16, 4x13, 32x5,
16x16, 32x24; w 2..12 at L 21; edge scalars 1, 2, 3, 4, 5, 7, 8, 1023,
1024, 2047, 2049, 4095, 65536 at w 2 / 4 / 12, 2^70001 + 1 and 2^70001
(doubling runs above 65535), random << 100; the factor-in-inversion path:
N = p q with one curve whose entry 3P = P + 2P meets the exceptional case
of the addition law mod p (d x1 y1 x2 y2 = 1, constructed: 3B^2 - (2A +
4)B - A^2 = 0 with A = x^2, B = y^2), at solo L 5 / 17 / 32 and 8 x 4: the
return value is 1, that curve gets a multiple of p and Z = 0, every other
curve is right; sub-batches (GMPECM_EDW_MEM: 1000 curves, 300 fit) with and
without a planted factor; the planner's own shape and curve count at 200 ..
24572 bits.  Final tree, full kernel sets: **112 cases ALL OK** (110 with
the dev sets).  The prototype's check (`edw_bench check`, now on the
shared kernels) passes for all four variants (a = +-1, extended /
affine) at L 11 and for the production one at L 17-32.

Existing kernels: cuobjdump of gpu_kset_00 / 16 / 21 before and after:
all 94 / 10 / 10 non-Edwards functions have identical SASS
(whitespace-normalised).  Stage-1 GPU time of the -param 2 / 3 ladders,
`gpu_dev/edw_s1_ab.sh` (old = the tip before this work, B1 = 5e4, medians
of 3, interleaved): c200 -param 2 2364 / 2363 ms, -param 3 2056 / 2056;
c300 -param 2 5313 / 5314, -param 3 4692 / 4714 (+0.5 %, within the
run-to-run spread; final full-kernel-set tree: 2301 / 2301, 2026 / 2030,
5236 / 5239, 4598 / 4608 ms, all within 0.2 %).  check_suite.sh (full kernel sets, GPU_LOCK):
PASS (residues, planted, check_products both modes, test.gpuecm).

#### Compile time

Per kernel set, nvcc of one gpu_kset_NN.cu with and without
-DGPU_NO_EDW, the two side by side (four sets at once, so absolute times
are contended; final tree):

| set | contents | without | with Edwards | growth |
|---|---|---|---|---|
| gpu_kset_00 | solo 1-8, distributed + wide 1-8 | 99 s | 174 s | +76 % |
| gpu_kset_16 | solo 21-22 | 165 s | 197 s | +19 % |
| gpu_kset_10 | distributed + wide 21 | 174 s | 216 s | +24 % |
| gpu_kset_20 | solo 29-30 | 283 s | 303 s | +7 % |
| sum | | 721 s | 889 s | +23 % |

ptxas time over a full build (its -v log): 605 s for the Edwards kernels
against 1569 s for all others (+39 %); full build `make -j16` 11:20 here,
on a machine shared with another agent (the log's 7:07 was quiet).  What
costs: the straight-line stage-1 kernel at L <= 22 (14 products of code;
at L 22 it compiles as long as s2_setup) and, in gpu_kset_00, the
distributed kernels of L 1-8 next to the solo ones.  Rolled layouts at
L <= 22 would halve the growth of those sets (probe: solo L 22 alone
44 s -> 64 s straight-line, 52-55 s rolled) at 2-5 % of stage-1 speed,
so the straight-line loop was kept; the table build, tree and
normalisation are rolled (L 29: 68.8k -> 38.4k Edwards instructions per
L), and the rolled layout from L 23 is also the smaller code
(gpu_kset_20: +7 %).  -DGPU_NO_EDW in NVCCFLAGS removes all of it.

#### Tried and dropped

* Layout 1 (shared output stage only) and layout 2 without rolled
  squarings: 0.912 / 0.900 at L 27 (table above).
* Rolled loops at L <= 22: slower (above).
* A register cap of 6 blocks at L 7: no gain.
* Forcing w = 12 when it does not fit: the sub-batches halve the
  occupancy and double the time (L 27 under memory pressure: 1.63x p2);
  gpu_edw_choose_w picks the window from the free memory instead.

Not done / limits: wide (TPI 64/128) and NTT shapes (N > 24572 bits:
gpu_edw_max_bits); a = 1 curves (Z/12, Z/2xZ/8) have no production kernel
(edw_bench keeps the prototype's a = 1 variants); the planner times one
synthetic stream (16-entry table), not w; the doubling's register cap is
fixed per L.

### F-V. Coordinator verification of the merged Edwards work (-param 4)

Merged tip 36cb70f (host track + kernel track final commits 654ef86/85f6183),
full kernel-set build.  `check_suite.sh`: PASS (105 ok lines, 0 failures).
Same-session `tlevel.py --measure ... --smode gpu`, full bench:

| run | weighted factors/hour | curves/s headline |
|---|---|---|
| verify_p2 (-param 2, the -gpu default) | 1.7727 | 4.5145 |
| verify_p4 (-param 4, Edwards Z/6)      | 2.0298 | 4.9829 |
| ratio                                  | x1.145 | x1.104 |

The host track's own figure was x1.164 (its -param 2 run measured 1.7409);
this independent run gives x1.145.  Against the campaign baseline (1.0050
factors/hour) -param 4 is x2.02.  -param 4 remains opt-in; factors/hour rests
on GMP-ECM's probability model with our measured constant 1.268 for this family.

### G. -param 4 is the -gpu default (a0d5b77, 1632a77, 4a4e763)

What (user decision; explicit flags keep every earlier behaviour):

* With neither -param nor a -sigma i:s, `-gpu` takes -param 4
  (gpu_default_param, cudawrapper.c).  Fallback (a), with one line "GPU:
  using -param 2 (why)": an input above gpu_edw_max_bits () (24572 bits in
  a full build), a -DGPU_NO_EDW build, GMPECM_GPU_KERNEL set (it forces a
  Montgomery ladder shape, which -param 4 never uses), or a
  GMPECM_EDW_KERNEL shape that does not exist (known only once the GPU is
  initialised: gpu_edw_default_curves () = 0, checked right after
  select_and_init_GPU).  Fallback (b), where -param 2 cannot run either
  (gpu_ecm_stage1_param_unsupported: above 24572 bits, GPU_NO_PARAM12, an
  NTT / wide GMPECM_GPU_KERNEL): -param 3 with "GPU: using -param 3 (why
  -param 4; why -param 2)".  Since -param 4 and -param 2 have the same
  24572-bit limit in a full build, an input above it goes straight to
  -param 3 (one message naming both reasons).  An explicit -param 4 that
  cannot run stays an error (test.gpuecm: 2^24572+1 and 2^24611-1).
* The choice is written back to params->param, which is what the save
  lines (PARAM=4), the "Using B1=..., sigma=4:a-b" line, the -v
  expected-curves table (print_expcurves with -param 4's constant 1.268;
  checked equal to the CPU's `ecm -v -param 4` table) and the later
  batches of `-c` see; main.c's per-number reset (entry E) asks again for
  each new input, so a large input does not change later ones (checked:
  2^24600+3, c60, 2^24600+3 on stdin give -param 3, 4, 3).
* Paths checked with the default: random sigma (the first sigma is drawn
  in [2, 2^32 - 2 - n], so the last curve's k <= 2^32 - 2: no 32-bit
  overflow, no k < 2; k = 1 is the only singular curve over Q, and t6_check
  covers k = 2..120 for degenerate sigma; a degenerate k mod p is a factor,
  as for -param 2); -gpucurves; -save (PARAM=4) and -resume on the GPU (one
  batch, stage 1 continued on the -param 2 ladder) and on the CPU (same
  residues as a run from scratch, test.gpuecm); -c with several batches
  (each batch -param 4, its own random sigma); -cpustage2; -gpubsgs; the
  stage-2 S rule (unchanged, the curves reach stage 2 in Montgomery form);
  low free GPU memory (GMPECM_EDW_MEM=2e8 at c300: w = 7 instead of 12,
  one sub-batch).
* Cosmetic: the CPU -param 4 no longer prints the "Lchain_codes.dat file
  failed to open, using prac" line of -param 0 (ecm_stage1 gets a
  quiet_lchain flag; 1632a77).
* Tests and tools: test.gpuecm (default sigma=4: and no fallback message;
  GMPECM_GPU_KERNEL=1:12 and GMPECM_EDW_KERNEL=1:3 give -param 2 with the
  message; explicit -param 2 and 3; above 24572 bits -param 3 and explicit
  -param 4 an error, at 24571 bits -param 4; a default save resumed on the
  GPU and on the CPU equals -sigma 4:S from scratch).  check.py (a''):
  default residues against the CPU's -param 4 at c60 / c200 / c300, and
  the two forced-shape fallbacks against the CPU's -param 2.
  check_products.sh modes: new = -param 4 + the GPU's S ("edw" kept as an
  alias), p2 = -param 2 + the GPU's S (the defaults of entry E), old =
  -param 3 + the CPU's S; default "new p2 old", check_suite runs all three.
  tlevel.py --measure without --param / --smode measures the -gpu
  defaults (PARAM=4 SMODE=gpu); bench.py's own defaults stay the primary
  bench (sigma 3:1000, the CPU's S), so the curves/s headline is unchanged.
  README.gpu, the -h text and ARCH_BRIEF state the new default.

Kept from the interrupted first attempt (an uncommitted diff of
cudawrapper.c / ecm.c / main.c): gpu_default_param and the post-init
GMPECM_EDW_KERNEL check as written, the Lchain flag and the -h text
(reworded).  Changed: an empty GMPECM_GPU_KERNEL no longer counts as a
forced shape; everything outside those three files (tests, gates, docs,
tlevel) was not done and is new here.

Correctness (full kernel-set build, a0d5b77 + 1632a77): check_suite.sh
PASS (106 ok lines; test.gpuecm failed once in the first run on my own new
case GMPECM_GPU_KERNEL=1:11, a shape too small for the 349-bit input,
fixed to 1:12); check_products.sh PASS on all 17 cells in each of the
three modes (51 ok); gpu_dev/edw_test 112 cases ALL OK; smoke matrix
c60..c300 at B1 = 5e4 with default B2 (sigma=4:, polynomial stage 2, c60
finds both p30 in stage 2), 2^24600+3 (-param 3 with both reasons),
GMPECM_GPU_KERNEL=1:21 (-param 2), =64:11 (-param 3), GMPECM_EDW_KERNEL=1:3
(-param 2; with an explicit -param 4 still an error).  Not run: a
-DGPU_NO_EDW build (its path is the gpu_edw_max_bits () == 0 test, not
exercised here).  -param 1/2/3 are unchanged by construction (the new code
only runs when params->param is ECM_PARAM_DEFAULT; ecm.c only silences a
message for -param 4), and their residue, planted and product checks pass.

Measurement (full bench, REPS = S2REPS = 3, binary of 4a4e763):
`tlevel.py --measure final_defaults_p4` (the default configuration:
-param 4, the GPU's S) and, right after, `--measure final_defaults_p4_p2
--param 2 --smode gpu`.  The machine was not quiet: other agents' jobs ran
GPU work under the same lock (alternating with these runs, which made them
slow) and kept the CPU load at 12-20; the -param 2 run has ten cells with
a run-to-run spread of 1.5-3.7 % (the -param 4 run none above 2.6 %).  A
second pair in the opposite order (-param 2 first) was started to check
the ratio and abandoned: the other jobs held the lock for minutes at a
time (one cell per ~20 min); its first 18 -param 2 cells (c60-c200) gave curves/s
-3.3 .. +1.1 % of final_defaults_p4_p2's (no faster, so the first -param 2
run was not depressed relative to the second), but the full second pair
was not measured.

| run | weighted factors/hour | curves/s headline |
|---|---|---|
| baseline (15188ce) | 1.0050 | 2.9036 |
| final_identical (-param 3, CPU S) | 1.4952 | 4.3199 |
| final_defaults (entry E: -param 2 default, earlier session) | 1.7817 | 4.5374 |
| verify_p2 / verify_p4 (F-V, earlier session) | 1.7727 / 2.0298 | 4.5145 / 4.9829 |
| final_defaults_p4_p2 (-param 2, this session) | 1.7459 | 4.4464 |
| **final_defaults_p4 (-param 4, the new default)** | **2.0606** | 5.0586 |

Ratios of final_defaults_p4: **x2.050 over the baseline** (per cell
x1.80 .. x2.72), x1.378 over final_identical, **x1.157 over
final_defaults** (per cell x1.098 .. x1.197), x1.015 over verify_p4 (the
same computation an earlier session), **x1.180 over -param 2 in the same
session** (every cell, x1.100 .. x1.219; per size c60 1.130, c100 1.161,
c155 1.176, c200 1.198, c250 1.178, c270 1.185, c300 1.175; per level 3e6
1.152, 11e6 1.161, 43e6 1.171, 110e6 1.191, 260e6 1.186, unweighted
geometric means).  Stage 1 per curve is 0.81-0.85 of -param 2's (0.808-
0.849; c250-c300 0.84-0.85, better than F-H's 0.86-0.88: the kernel
track's per-L layout trait, 654ef86), stage 2 the same within ±3.5 %, and
the per-curve probability x1.034-1.044.  The x1.180 is above F-V's x1.145
and F-H's x1.164: part of it is the -param 2 run being 1.5 % below
verify_p2 in this loaded session; the conservative figure is F-V's x1.145
(quiet machine), and the gain over the -param 2 era's own measurement
(final_defaults) is x1.157.

### H. Special-form inputs (2^n ± 1) in GPU stage 1

What: for N dividing F = 2^n - 1 or 2^n + 1, the -param 4 stage 1 (the
-gpu default and an explicit -param 4) runs its op-stream kernel modulo F
with a Montgomery reduction that has no multiplies, when that kernel is
faster than the generic plan for N (timed at run time).  Results modulo N
are identical to the generic path's.  Production port of the research
round's T5/T7 prototypes (`research/t5_special`, `research/t7_latency`:
"sps", 2.11x / 2.10x / 1.97x the Edwards kernel at L 16 / 22 / 32, 2^n - 1
only, even L only, n fixed at compile time).

Why: Cunningham-style inputs (cofactors of 2^n ± 1 with known factors
removed) are a large share of what ECM is run on; the CPU has had
base-2 arithmetic for them (mpmod.c, isbase2 / base2mod) for years, the GPU
had none.

#### Arithmetic (gpu_sp.cuh)

R = 2^(32 L) as for the generic kernels; s = 32 L - n spare bits, 4..35 for
2^n - 1 and 5..36 for 2^n + 1 (R >= 16F: the lazy rule of gpu_mont.cuh
with N replaced by F).  A product is the full 2L-limb product S = S_hi R +
S_lo, then (d = S_lo mod 2^s, field = the top s bits of S_lo):

* 2^n - 1 (T7's sps): t = field + d, kappa = carry; Q = S_lo with the
  field replaced by t mod 2^s (= -S F^-1 mod R); Y = S_hi + kappa +
  (Q >> s) = (S + Q F) / R, bit for bit the generic CIOS result.
* 2^n + 1 (new, the negated-quotient form in the same separated style):
  t = field - d, beta = borrow; Q likewise (= +S F^-1 mod R); Y = S_hi -
  beta - (Q >> s) + F = (S - Q F)/R + F.  The + 2^n is free (the funnel
  shift of the top limb fills the bits above n with ones, so the
  subtraction of (Q >> s) - 2^n is one L-limb borrow chain); the + 1 is a
  bias R in the product (the schoolbook accumulator starts at 1 at limb
  L; after a Karatsuba product a rippled add whose carry branch runs with
  probability 2^-32).  Y is the generic result except when S_lo = 0 (then
  Y = S_hi + F); in every case 0 < Y <= S/R + F, so products of inputs
  below 16F^2 stay below 2F: gpu_dev/edw_bounds.py holds with N -> F.

Both are L funnel shifts and one L-limb add (or subtract) chain plus ~8
instructions; the T5 row-wise form for + 1 (1.64-1.81x in the prototype)
was not needed.  Products: schoolbook with even/odd accumulators (every
multiply one aligned IMAD.WIDE; odd L needs nothing special, because the
full product has no row-by-row shift), from L = 24 one Karatsuba level
(h = floor(L/2), both products and squarings) and a "fence" between the
product and its reduction (a never-taken branch on the run-time word that
ends the basic block; without it ptxas interleaved the two and spilled
more: L 32 rolled 2.28 / 2.47 -> 2.21 ns, and the -1 / +1 kernels, which
differ only in the tail, stopped differing by up to 15 % at L 28-32).
n is a run-time value: the bit offset r = s mod 32 at run time (in the
kernels' np0 argument), the fold limb (L-1 for s < 32, L-2 for s >= 32,
i.e. n = 0 and 29..31 mod 32) a template parameter.  Run-time fold limb
measured: one select per limb 4-7 % slower (L 16: 1.89x against 2.04x;
L 22: 1.99x against 2.07x), a warp-uniform branch 8 % / 1-2 %; so four
kernels per solo L (2 signs x 2 fold limbs).

Checked by gpu_dev/sp_test.cu: products and squarings against GMP (the
congruence and the bound Y <= ab/R + F) and against the generic gm_mul /
gm_sqr with modulus F (bit-identical where S_lo != 0) for every L 2..32,
every s both signs take, 2048 random and edge pairs each (inputs up to 4F,
squares up to R/4, S_lo = 0 mod 2^s, a limb-L carry for the Karatsuba
bias): 8,097,792 checks, ALL OK; with -DGPU_SP_KARA=8 (Karatsuba from L 8)
another 4,194,304, ALL OK.

#### Kernels (gpu_edw_kernel.cuh, gpu_kernels.h, gpu_kset.cuh)

The Edwards stage-1 loop (edw_dbl / edw_add and the rolled pieces) takes
an arithmetic policy (gpu_edw_ar_mont: gm_mul / gm_sqr, the default;
gpu_sp_ar<sign, fold>).  The generic kernels' SASS is unchanged:
cuobjdump of gpu_kset_00 / 16 / 21 against gpu-perf, names demangled:
153 / 18 / 18 generic functions identical, plus 28 / 8 / 8 new special
ones (the same with -DGPU_NO_EDW_SP: identical, none new).  Each kernel
set instantiates edw_stage1_kernel<L, solo, -1, affine, gpu_sp_ar<±1,
0|1>> for its solo L >= 2 (gpu_edw_fns.sp[2][2]); GPU_KSETS=dev has every
solo L; -DGPU_NO_EDW_SP leaves them out.  Layout: straight line (layout 0)
up to L 23, rolled (layout 2) from 24 (measured per L, below; the rolled
one is ahead from L 24 together with Karatsuba).  Only the op-stream
kernel is special: the table build, the batched inversion and the
normalisation run modulo N with the generic solo kernels of the same L_F,
so their R is the special kernel's and a residue x R mod N is already a
valid lazy representative for the F-domain arithmetic (N | F): the
"lift" of entries, start point and curve constant into the F domain is
the identity, no conversion kernel.  The results (< 2F) are reduced mod N
on the host (with the R^-1 multiplication that was there).

Per L, the kernel alone (gpu_dev/sp_bench.cu: the planner's synthetic
stream, 12 doublings + 1 addition per op, random 16-entry table, each
kernel at its own full-GPU curve count, ns per curve-bit, one session,
the generic kernel at the same L):

| L | generic | 2^n-1, fold L-1 | 2^n+1, fold L-1 | 2^n-1, fold L-2 | 2^n+1, fold L-2 | layout / product | generic / special (-1, +1) |
|---|---|---|---|---|---|---|---|
| 4 | 0.0933 | 0.0653 | 0.0670 | 0.0706 | 0.0714 | 0, schoolbook | 1.43 / 1.39 |
| 8 | 0.3277 | 0.1815 | 0.1836 | 0.1859 | 0.1889 | 0, schoolbook | 1.81 / 1.78 |
| 12 | 0.7777 | 0.3619 | 0.3658 | 0.3719 | 0.3761 | 0, schoolbook | 2.15 / 2.13 |
| 16 | 1.2130 | 0.5893 | 0.5840 | 0.6012 | 0.5971 | 0, schoolbook | 2.06 / 2.08 |
| 17 | 1.3564 | 0.6493 | 0.6578 | 0.6663 | 0.6629 | 0, schoolbook | 2.09 / 2.06 |
| 20 | 1.8575 | 0.8916 | 0.8989 | 0.9121 | 0.9110 | 0, schoolbook | 2.08 / 2.07 |
| 22 | 2.2321 | 1.0690 | 1.0739 | 1.0753 | 1.0970 | 0, schoolbook | 2.09 / 2.08 |
| 23 | 2.4859 | 1.1569 | 1.1722 | 1.1748 | 1.1813 | 0, schoolbook | 2.15 / 2.12 |
| 24 | 2.6920 | 1.2394 | 1.2652 | 1.2459 | 1.2659 | 2, Karatsuba | 2.17 / 2.13 |
| 25 | 2.9063 | 1.3591 | 1.3881 | 1.3651 | 1.3943 | 2, Karatsuba | 2.14 / 2.09 |
| 26 | 3.1224 | 1.4399 | 1.4423 | 1.4490 | 1.4449 | 2, Karatsuba | 2.17 / 2.16 |
| 28 | 3.6149 | 1.6382 | 1.6581 | 1.6459 | 1.6655 | 2, Karatsuba | 2.21 / 2.18 |
| 30 | 4.1504 | 1.9519 | 1.9168 | 1.9512 | 1.9233 | 2, Karatsuba | 2.13 / 2.17 |
| 31 | 4.4744 | 2.1040 | 2.1038 | 2.1107 | 2.1122 | 2, Karatsuba | 2.13 / 2.13 |
| 32 | 4.7964 | 2.1941 | 2.1915 | 2.1997 | 2.1925 | 2, Karatsuba | 2.19 / 2.19 |

At the same L the special kernel is 2.06-2.21x the generic one from L 12
(prototype 2.11 / 2.10 / 1.97 at L 16 / 22 / 32), 1.43x at L 4 and 1.81x
at L 8 (the reduction's fixed ~8 instructions and the 2L-limb product's
extra additions weigh more there).  The four variants of an L are within
3 % of each other.

ncu (one real launch of the B1 = 1e5 stream, 11776 curves, ncu's locked
1.5 GHz clock):

| kernel | fmaheavy (IMAD.WIDE pipe) busy | ALU pipe | issue slots | no_instruction / wait / dispatch stall per issue | local-load sectors |
|---|---|---|---|---|---|
| generic L 16 | 94.5 % | 15.9 % | 32.4 % | 0.03 / 4.41 / 0.47 | 0 |
| special L 16 (2^499-1) | 81.9 % | 32.2 % | 36.8 % | 0.01 / 3.09 / 0.79 | 0 |
| special L 22, straight line (2^700-1) | 84.5 % | 24.3 % | 33.4 % | 0.02 / 3.86 / 0.72 | 13.9 M |
| special L 23, straight line (2^703+1) | 83.5 % | 24.2 % | 33.1 % | 0.02 / 3.86 / 0.74 | 13.1 M |
| generic L 32 | 94.1 % | 12.0 % | 30.0 % | 0.01 / 5.12 / 0.32 | 29.8 M |
| special L 32, rolled + Karatsuba (2^1019+1) | 75.4 % | 33.7 % | 39.8 % | 0.03 / 2.71 / 0.62 | 1271 M |

No instruction-fetch stalls (no_instruction <= 0.03 per issued
instruction, against 0.56 for the straight-line generic loop at L 27
before F-K's fix): the special straight-line loop at L 22-23 is about the
size of the generic one at L 16 (half the multiplies).  The multiply pipe
is 76-85 % busy instead of 94 %: the reduction tail, the Karatsuba
additions and (L >= 27) spills are ALU / LSU work, which T7's cost model
prices at ~1.2 multiply-pipe cycles per instruction; the special kernel
does about half the IMAD.WIDE work and finishes in 0.46-0.48 of the time.
Spills grow from L 27 (ptxas: 340-1170 bytes of spill stores at L 27-32,
the rolled loop holds 7L words besides the product); the L 32 kernel is
still 2.19x.

#### Host side (gpu_edw.cu, cudawrapper.c)

* Detection as the CPU's mpmod_init: -nobase2 (repr ECM_MOD_NOBASE2) off;
  -base2 n (|repr| >= 16) forces F = 2^|n| ± 1 (mpmod_init has already
  checked N | F), no timing; otherwise isbase2 (N, 2.0): the same function
  with the widest threshold it can decide (F with at most twice the bits
  of N; the CPU's BASE2_THRESHOLD 1.4 is a CPU cost rule and would hide
  the 0.7 fractions).  N | F is checked again on the GPU side.  Not for
  resumed batches (B1done < B1 continues on the -param 2 ladder; B1done =
  B1 has no stage 1), GMPECM_EDW_REF or GMPECM_EDW_KERNEL (a forced shape
  means the generic kernels).
* Decision (gpu_edw_sp_choose): the special kernel at L_F (the smallest
  solo L with the spare bits; above 32 limbs, i.e. n > 1020 / 1019, the
  generic path silently) is timed with the planner's synthetic stream
  (edw_time_plan) against the generic plan for N (its time recorded by
  edw_plan, or timed now if the plan had one candidate); special iff
  faster per curve-bit, each at its own full-GPU curve count.  Cached per
  (bits, n, sign).  One OUTPUT_VERBOSE line:
  `GPU: stage 1 modulo 2^1019+1 (special-form arithmetic, 2.26x the generic kernel's speed)`
  or `GPU: stage 1 with generic arithmetic (N divides 2^996+1, but its
  special-form kernel is 1.02x slower)` (forced: `..., forced by -base2),
  L=18`); before it, at -v, the two timings (as the shape planner prints
  its candidates), and later the run's "Edwards stage 1, ... arithmetic
  modulo 2^n±1 (TPI=1, L=..)" line.
* The default curve count and the window w follow the special plan
  (gpu_edw_default_curves_sp, gpu_edw_choose_w_sp); table build,
  inversion, normalisation, factor tests (table inversion, gcd (Z - Y,
  N)), the Montgomery (A, x) hand-off to stage 2, save lines and -resume
  are unchanged (they see the same residues mod N); stage 2 is unchanged.
* API (gpu_edw.h): gpu_edw_sp_choose, gpu_edw_default_curves_sp,
  gpu_edw_choose_w_sp, gpu_edw_stage1_sp (base2 = 0 is the generic path;
  gpu_edw_stage1 and the others are unchanged wrappers).

#### Measurement (full kernel-set build, same binary; special = -base2
±n, generic = -nobase2; gpu_dev/bench/sp_measure.py)

Stage-1 GPU time per curve at B1 = 3e5 ("ms of GPU time" / curves, the
default curve count of each path, table build included), N = products of
cyclotomic factors Phi_d(2) of 2^n ± 1 (n near 500 / 700 / 1000 with the
same L_F, chosen to hit the fraction; prime factors < 1000 removed; the
time depends on the bits only).  "default" is what the -gpu default chose
(planner's ratio in parentheses):

| n | sign | bits | fraction | L_F | special ms/curve (curves) | generic ms/curve (curves) | speedup | default chose |
|---|---|---|---|---|---|---|---|---|
| 503 | +1 | 502 | 0.998 | 16 | 0.2771 (11776) | 0.5737 (11776) | 2.070 | special 2.10x |
| 481 | +1 | 433 | 0.900 | 16 | 0.2793 (11776) | 0.4986 (17664) | 1.785 | special 1.81x |
| 480 | +1 | 384 | 0.800 | 16 | 0.2873 (11776) | 0.4301 (17664) | 1.497 | special 1.53x |
| 504 | +1 | 375 | 0.744 | 16 | 0.2824 (11776) | 0.3752 (17664) | 1.329 | special 1.35x |
| 483 | +1 | 335 | 0.694 | 16 | 0.2818 (11776) | 0.2947 (23552) | 1.046 | special 1.04x |
| 498 | +1 | 329 | 0.661 | 16 | 0.2884 (11776) | 0.2969 (23552) | 1.029 | special 1.04x |
| 507 | +1 | 313 | 0.617 | 16 | 0.2874 (11776) | 0.2457 (23552) | 0.855 | generic (sp 1.16x slower) |
| 480 | +1 | 279 | 0.581 | 16 | 0.2948 (11776) | 0.2052 (23552) | 0.696 | generic (sp 1.43x slower) |
| 487 | -1 | 487 | 1.000 | 16 | 0.2801 (11776) | 0.5737 (11776) | 2.048 | special 2.08x |
| 494 | -1 | 444 | 0.899 | 16 | 0.2801 (11776) | 0.4994 (17664) | 1.783 | special 1.80x |
| 483 | -1 | 386 | 0.799 | 16 | 0.2763 (11776) | 0.4258 (17664) | 1.541 | special 1.54x |
| 486 | -1 | 359 | 0.739 | 16 | 0.2820 (11776) | 0.3762 (17664) | 1.334 | special 1.33x |
| 492 | -1 | 344 | 0.699 | 16 | 0.2778 (11776) | 0.2848 (23552) | 1.025 | special 1.03x |
| 498 | -1 | 328 | 0.659 | 16 | 0.2929 (11776) | 0.2991 (23552) | 1.021 | special 1.03x |
| 483 | -1 | 299 | 0.619 | 16 | 0.2919 (11776) | 0.2462 (23552) | 0.844 | generic (sp 1.17x slower) |
| 486 | -1 | 278 | 0.572 | 16 | 0.2897 (11776) | 0.2038 (23552) | 0.704 | generic (sp 1.41x slower) |
| 677 | -1 | 677 | 1.000 | 22 | 0.5201 (11776) | 1.0923 (11776) | 2.100 | special 2.11x |
| 696 | -1 | 629 | 0.904 | 22 | 0.5055 (11776) | 0.8895 (11776) | 1.760 | special 1.74x |
| 693 | -1 | 551 | 0.795 | 22 | 0.5262 (11776) | 0.7444 (11776) | 1.415 | special 1.43x |
| 692 | -1 | 517 | 0.747 | 22 | 0.5268 (11776) | 0.6715 (11776) | 1.275 | special 1.28x |
| 676 | -1 | 472 | 0.698 | 22 | 0.5230 (11776) | 0.5322 (11776) | 1.018 | special 1.01x |
| 688 | -1 | 454 | 0.660 | 22 | 0.5299 (11776) | 0.5350 (11776) | 1.010 | special 1.02x |
| 690 | -1 | 424 | 0.614 | 22 | 0.5274 (11776) | 0.5158 (17664) | 0.978 | generic (sp 1.02x slower) |
| 690 | -1 | 397 | 0.575 | 22 | 0.5280 (11776) | 0.4444 (17664) | 0.842 | generic (sp 1.18x slower) |
| 719 | +1 | 718 | 0.999 | 23 | 0.5784 (11776) | 1.2303 (11776) | 2.127 | special 2.15x |
| 720 | +1 | 649 | 0.901 | 23 | 0.5652 (11776) | 0.9808 (11776) | 1.735 | special 1.75x |
| 720 | +1 | 576 | 0.800 | 23 | 0.5633 (11776) | 0.8077 (11776) | 1.434 | special 1.46x |
| 720 | +1 | 537 | 0.746 | 23 | 0.5655 (11776) | 0.6534 (11776) | 1.155 | special 1.18x |
| 720 | +1 | 505 | 0.701 | 23 | 0.5664 (11776) | 0.5858 (11776) | 1.034 | special 1.05x |
| 711 | +1 | 469 | 0.660 | 23 | 0.5773 (11776) | 0.5333 (11776) | 0.924 | generic (sp 1.07x slower) |
| 720 | +1 | 448 | 0.622 | 23 | 0.5746 (11776) | 0.5323 (11776) | 0.926 | generic (sp 1.07x slower) |
| 705 | +1 | 405 | 0.574 | 23 | 0.5770 (11776) | 0.4433 (17664) | 0.768 | generic (sp 1.29x slower) |
| 1019 | +1 | 1018 | 0.999 | 32 | 1.0550 (11776) | 2.3420 (11776) | 2.220 | special 2.26x |
| 999 | +1 | 900 | 0.901 | 32 | 1.0397 (11776) | 1.8751 (11776) | 1.804 | special 1.78x |
| 1000 | +1 | 800 | 0.800 | 32 | 1.0783 (11776) | 1.5481 (11776) | 1.436 | special 1.50x |
| 1008 | +1 | 760 | 0.754 | 32 | 1.0553 (11776) | 1.3006 (11776) | 1.232 | special 1.30x |
| 1015 | +1 | 710 | 0.700 | 32 | 1.0849 (11776) | 1.2313 (11776) | 1.135 | special 1.21x |
| 996 | +1 | 657 | 0.660 | 32 | 1.0600 (11776) | 1.0059 (11776) | 0.949 | generic (sp 1.02x slower) |
| 990 | +1 | 612 | 0.618 | 32 | 1.0459 (11776) | 0.9085 (11776) | 0.869 | generic (sp 1.12x slower) |
| 990 | +1 | 572 | 0.578 | 32 | 1.0496 (11776) | 0.7433 (11776) | 0.708 | generic (sp 1.37x slower) |
| 991 | -1 | 991 | 1.000 | 32 | 1.0583 (11776) | 2.3312 (11776) | 2.203 | special 2.29x |
| 1001 | -1 | 900 | 0.899 | 32 | 1.0548 (11776) | 1.8640 (11776) | 1.767 | special 1.86x |
| 992 | -1 | 796 | 0.802 | 32 | 1.0301 (11776) | 1.4098 (11776) | 1.369 | special 1.39x |
| 999 | -1 | 749 | 0.750 | 32 | 1.0419 (11776) | 1.2994 (11776) | 1.247 | special 1.29x |
| 1015 | -1 | 711 | 0.700 | 32 | 1.0363 (11776) | 1.2053 (11776) | 1.163 | special 1.19x |
| 1017 | -1 | 672 | 0.661 | 32 | 1.0678 (11776) | 1.1105 (11776) | 1.040 | special 1.07x |
| 1016 | -1 | 630 | 0.620 | 32 | 1.0724 (11776) | 0.9176 (11776) | 0.856 | generic (sp 1.12x slower) |
| 992 | -1 | 571 | 0.576 | 32 | 1.0592 (11776) | 0.7432 (11776) | 0.702 | generic (sp 1.38x slower) |

Realised break-even (the default switches; measured speedup 1.0): at
fraction 0.62-0.66 at n ~ 500 (1.02-1.03x at 0.66, 0.84x at 0.62),
~0.62 (2^n - 1, L_F 22) and ~0.68 (2^n + 1, L_F 23: one limb more) at
n ~ 700, 0.62-0.66 at n ~ 1000; T5's model said ~0.72.  At full size
2.05-2.22x, at 0.9 1.73-1.80x, at 0.8 1.37-1.54x, at 0.75 1.16-1.33x.
The planner's ratio agrees with the measured one within 0.07 everywhere
and picked the faster path in every one of the 48 cells (at 690-1 / 0.614,
measured 0.978, it chose generic).

End to end (stage 1 + the default stage 2, time per curve, the -gpu
defaults; gpu_dev/bench/sp_e2e.py: stage 1 measured at B1 = 3e6 and
scaled by bits(s(B1)), stage 2 from a save file rebased to B1, resumed
with 1024 and 2048 curves, slope + fixed / curves; stage 2 is the same
computation for both):

| input | bits | B1 | curves | stage 1 special | stage 1 generic | stage 2 | total special | total generic | speedup |
|---|---|---|---|---|---|---|---|---|---|
| (2^499-1)/c (0.97 of the bits) | 485 | 3e6 | 11776 | 2.74 ms | 5.72 ms | 4.92 ms | 7.66 ms | 10.64 ms | 1.39x |
| (2^499-1)/c | 485 | 43e6 | 11776 | 39.29 | 81.98 | 43.67 | 82.96 | 125.65 | 1.51x |
| (2^1019+1)/3 | 1018 | 3e6 | 11776 | 10.53 | 23.24 | 14.24 | 24.77 | 37.48 | 1.51x |
| (2^1019+1)/3 | 1018 | 43e6 | 11776 | 150.90 | 333.11 | 118.37 | 269.27 | 451.48 | 1.68x |

So a full-size special-form input gets 1.4-1.7x the curves per hour at
these levels (stage 1 2.1-2.2x, stage 2 unchanged); the probability per
curve is the same, so factors per hour move with it.

#### Correctness (final full kernel-set build)

* check_suite.sh PASS (all five parts; residues/planted unchanged from
  before, plus "special": 28 ok lines, below; check_products 3 cells x 3
  modes; test.gpuecm with the new special-form cases).
* check_products.sh, all 17 cells in each mode (new, p2, old): 51 ok, PASS.
* gpu_dev/edw_test: 112 cases ALL OK.
* check.py "special" (gpu_dev/check/special.tsv, made by make_special.py;
  inputs without the factors the check's curves would find, else ecm saves
  no residues): for 18 inputs 2^137-1 .. 2^1020-1 (L_F 5, 6, 7, 11, 16, 17,
  18, 18, 22, 23, 25, 26, 30, 32 x 4; both signs; fold limb L-1 and L-2:
  n = 158, 317, 512, 542, 543, 703, 767, 800, 989; s = 4 and 5), the 32
  residues of the forced special stage 1 (-base2) equal the generic ones
  (-nobase2) and the CPU's (-param 4, Montgomery form) at the first and
  last sigma; 2^1021-1 (no solo kernel): generic, no message; a 0.63
  cofactor of 2^720+1: the default chooses generic, same residues; the
  default on 2^499-1 and 2^1019+1: detected (isbase2), special arithmetic
  with its message, residues = -nobase2; a special-path save at B1/2
  resumed on the GPU to B1 = the CPU; planted factors (planted_sp.tsv:
  p19 of 2^709-1, p17 of 2^523+1, finders from find_planted.py's -param 4
  search) found by the GPU with the special stage 1 in stage 1, in the
  polynomial stage 2 and in the BSGS stage 2 (6 ok).
* gpu_dev/sp_test (arithmetic, above): ALL OK.

#### Generic inputs: speed unchanged

The generic kernels' SASS is identical (above), and the generic paths
add only host work (isbase2 on the input; nothing for other inputs).
Measured, gpu-perf binary (full build of the same tree minus this work)
against this one:

* stage-1 GPU time, gpu_dev/edw_s1_ab.sh (PARAMS="4 2 3", B1 = 5e4, 3
  interleaved runs, medians, new/old): c200 -param 4 0.998, -param 2
  1.000, -param 3 1.004; c300 -param 4 1.003, -param 2 0.998, -param 3
  1.000.
* primary bench, QUICK=1 (gpu_dev/bench, -param 3, CPU's S): 4.0663 ->
  4.0519 curves/s (-0.35 %); stage 1 per cell 0.992-1.000, stage 2
  0.968-1.022 (stage 2 code untouched: session noise).

#### Compile time

Per kernel set, nvcc of one gpu_kset_NN.cu (six at once, so contended),
gpu-perf / this tree with -DGPU_NO_EDW_SP / this tree:

| set | contents | gpu-perf | -DGPU_NO_EDW_SP | with special kernels | growth |
|---|---|---|---|---|---|
| gpu_kset_00 | solo 1-8, distributed + wide 1-8 | 109 s | 108 s | 121 s | +11 % |
| gpu_kset_16 | solo 21-22 | 167 s | 164 s | 204 s | +24 % |
| gpu_kset_21 | solo 31-32 | 319 s | 314 s | 335 s | +7 % |
| sum | | 594 s | 586 s | 660 s | +12.6 % |

ptxas time over the full build (its -v log): 60 s for the 124 special
kernels against 1752 s for all others (+3.4 %); the rest of the growth is
the front end.  The straight-line kernels of L 21-23 are the expensive
ones (1.2-2.3 s of ptxas each); the rolled ones from L 24 cost 0.25-0.85 s.

#### Not covered / limits

* Other bases (b^n ± 1, b > 2; the CPU has no special code for them
  either), generalised forms (k 2^n ± c), and F above 32 limbs (n > 1020 /
  1019: the generic path, silently); the distributed / wide shapes have no
  special kernels.
* Stage 2 (the roots and the RNS engine work modulo N): unchanged.
* Other parametrizations (-param 1/2/3, the -param 2 ladder of resumed
  batches): generic.
* The decision is per input and by stage-1 speed only, timed at each
  kernel's full occupancy (also when -gpucurves gives a smaller count).
* L 27-32 spill (340-1170 bytes); the kernels there are still 2.13-2.21x.
* Factors-per-hour figures were not measured with tlevel.py (the probability per curve
  is the same; time per curve is what changes).

### I. GPU default B2 rule and B1 guidance (20d7ee4, 83b83fc; tests and tools ac2e44e)

What (user request: put the t4 B1/B2 study into the product):

* With no B2 (and no B2min-B2max), no -k, and the polynomial GPU stage 2
  about to run, B2 is the GPU's own choice (gpu_rule_b2, cudawrapper.c),
  not GMP-ECM's default.  Explicit B2 or ranges, -k, -cpustage2, -gpubsgs,
  -treefile, -maxmem, Fermat numbers, the BSGS fallback and CPU runs keep
  GMP-ECM's default exactly; GMPECM_GPU_B2=cpu in the environment does too
  (the escape).  The S rule of entry E applies to the chosen B2 unchanged
  (B2 - B2min >= 5e11: Dickson(6)).  "Using B1=..., B2=..." prints the
  B2 as before; -v adds "GPU: default B2 of the GPU stage 2: B2 (dF, k;
  the largest dF the GPU memory holds)".
* B1: ECM has no default B1; README.gpu now has a table of recommended B1
  per target factor size for this GPU path (below).

Why: the t4 study (branch research, 6e08a28, gpu_dev/research/t4_b1b2:
REPORT.md, model.py) measured the stage-1 cost (linear in bits of s(B1))
and the stage-2 cost of every reachable (dF, k) point (155-300 digits,
-param 4, the GPU's S) and combined them with GMP-ECM's probability model.
The polynomial stage 2 can only end at the end of k blocks of a power-of-2
dF level, each level covering ~4x the B2 of the one below.  bestD's
default (smallest dF with at most 6 blocks) often lands on 4-6 blocks of a
level, which the GPU does less efficiently than 2-3 blocks of the next
one; "formula" rules for B2 inherit the 4x jumps.  At a given B1 the best
point is 2 or 3 blocks of a level that rises with B1.

The rule:

    T(B1, N) = 3.0e10 * (B1/1e7)^1.5 * (bits(N)/665)^0.5        target B2
    candidates: the ends of K = 2 and 3 blocks of every dF level with
      dF <= CAP, and of any K >= 2 at CAP itself
    choice: the candidate nearest to T in log(B2)

CAP = gpu_ecm_stage2_poly_fit (N, 2^24), the largest power-of-2 dF whose
stage 2 (one curve) fits the free GPU memory at that moment (2^20 at 155
digits, 2^19 at 200-300 digits on the 8 GB card); so the rule never
selects a point that cannot run, and the "dF lowered" path is not taken.
If no dF fits, the BSGS fallback runs with its own default as before.  The
ladder is enumerated with bestD itself (-k K and a B2 just past the
previous level's end gives the next level's end); beyond 3 blocks at CAP
the end of K blocks is located by bestD with a B2 half a block below it.
set_stage_2_params then runs with that B2 and k (bestD picks exactly that
level).  Everything is known at run time (B1, the size of N, the free
memory); no timing is needed.  T is monotone in B1 and so is the choice.

Fit (gpu_dev/bench/b2rule_fit.py, on the t4 model; loss = modelled
expected time per factor of the rule's point / that of the best measured
point at that B1 and size - 1; B1 = 1e6..1e9 in steps of 2^(1/8), the
target factor size of each B1 from the t4 recommended table):

| rule | mean loss (geo over 155/200/250/300) | max over B1 | worst cell |
|---|---|---|---|
| GMP-ECM's default B2 (bestD's k) | 1.49 % | 4.86 % | 6.0 % |
| T0 2.95e10, E 1.45, G 0.5 (first version, 20d7ee4) | 0.50 % | 2.00 % | 5.1 % |
| **T0 3.0e10, E 1.5, G 0.5 (83b83fc)** | **0.43 %** | 1.90 % | 5.1 % |
| best of the grid (T0 2.28e10, E 1.56, G 0.5) | 0.24 % | 1.38 % | 3.6 % |
| same without the size term (G 0) | 0.35 % | 1.68 % | 3.9 % |
| K in {2, 3, 4} instead of {2, 3} | 0.83 % | 3.3 % | 5.9 % |

With the standard-table factor sizes instead ("--map std") the rule's mean
loss is 0.42 %.  The worst points are B1 just below a level change, where
155-digit inputs want the smaller level and 300-digit ones the larger
(even the best single point per B1 loses up to 2.6 % in a cell there).
The size term (bits/665)^0.5 lowers B2 for small inputs, which entry E had
found better at 60-100 digits.  Why not the grid's best constants: the
first version (on the plateau) took 3 blocks of 2^18 at B1 = 2.6e8 for
200-250 digits, which measured 0.8 % and 1.2-1.5 % below GMP-ECM's default
there (I2 below, two rounds, round-to-round 0.2 %), while 2 blocks of 2^19
measured +0.7 % and +2.3 %: the model's 2^19 costs (sub-batches of 1-2
curves, +-1-6 % between t4 sessions) are too high.  T0 = 3.0e10, E = 1.5
take 2^19 there and stay on the model's plateau (0.43 %); the grid's best
(lower T) would take 2^18 k = 3 again.  The rule reproduces the t4
recommended B2 for the recommended B1 (below) except k = 2 instead of 3
at 50 digits up to ~210 digits and at 55-60 digits for 155 digits (model:
within +0.23 / -0.13 %).

Measurement (`tlevel.py --measure`, -param 4, the GPU's S; B2MODE=cpu =
GMP-ECM's default B2 (GMPECM_GPU_B2=cpu) vs B2MODE=gpu = the rule; binary
83b83fc (labels say +dirty: README.gpu was being edited); each size one
session, the two modes back to back in alternating order, REPS = S2REPS =
3; ten B1 (the five standard and the five recommended); results/I_cpu*,
I_gpu* (merged: I_cpu.tsv, I_gpu.tsv)).  Stage 1 is the same computation
in both modes, so each cell uses the mean of the two runs' stage-1 time
(they differed by 0.98 % median, 2.2 % max: the machine was loaded, load
average 10-11, another agent's GPU jobs between ours); stage 2 and p are
each mode's own.  Noise: the 14 cells where both modes run the same B2
show new/old between 0.988 and 1.007 (|.| median 0.2 %, max 1.2 %, both
extremes at c155, which ran during the heaviest contention).  The model's
expected curves equal the GPU runs' printed ones in every cell.

| B1 (target digits) | GMP-ECM's default -> rule, dF level and k (155 / 200 / 250 / 300) | f/h new / old: 155 / 200 / 250 / 300 |
|---|---|---|
| 3e6 (40) | 2^14 k2 everywhere (same B2) | 0.991 / 0.997 / 1.005 / 1.001 |
| 11e6 (45) | 2^15 k3 everywhere (same B2) | 0.988 / 0.997 / 1.000 / 1.001 |
| 43e6 (50) | 2^16 k5 -> 2^16 k3 / 2^17 k2 / 2^17 k2 / 2^17 k2 | 1.024 / 1.019 / 1.031 / 1.037 |
| 110e6 (55) | 2^17 k4 -> 2^18 k2 (all) | 0.996 / 1.008 / 1.027 / 1.032 |
| 260e6 (60) | 2^18 k4 -> 2^18 k3 / 2^19 k2 / 2^19 k2 / 2^19 k2 | 0.997 / 1.009 / 1.026 / 1.032 |
| 7.8e6 (40) | 2^14 k6 -> 2^15 k2 (all) | 1.036 / 1.034 / 1.040 / 1.045 |
| 2.4e7 (45) | 2^16 k2 -> same / same / 2^16 k3 / 2^16 k3 | 1.002 / 0.999 / 1.002 / 1.004 |
| 6e7 (50) | 2^17 k2 -> same / same / 2^17 k3 / 2^17 k3 | 0.998 / 0.999 / 1.004 / 1.003 |
| 1.7e8 (55) | 2^18 k2 -> same / 2^18 k3 / k3 / k3 | 1.001 / 1.006 / 1.014 / 1.025 |
| 4.4e8 (60) | 2^19 k2 -> same / 2^19 k3 / k3 / k3 | 1.007 / 1.003 / 1.014 / 1.017 |

No cell where the B2 changed loses more than 0.4 % (c155 at 110e6 and
260e6, -0.4 / -0.3 %, inside the noise of identical cells); the model
had them at +0.3 / 0.  Weighted factors per hour (bench weights,
155-300 digits, each B1 set weighted by its level's weight):

| | GMP-ECM's default B2 | the rule | ratio |
|---|---|---|---|
| standard B1 (3e6 .. 260e6) | 1.8396 | 1.8642 | **x1.0134** (per level 0.999, 0.997, 1.028, 1.017, 1.017) |
| recommended B1 (7.8e6 .. 4.4e8) | 1.8894 | 1.9057 | x1.0086 (1.039, 1.002, 1.001, 1.012, 1.011) |
| recommended B1 + rule vs standard B1 + default B2 | 1.8396 | 1.9057 | **x1.0359** (40..60 digits: 1.041, 1.035, 1.036, 1.031, 1.045) |

QUICK check, 60 and 100 digits (same method, results/Iq_*; c100's two
runs were repeated back to back after the first pair was cut by a
timeout; c60's rule run took 37 min of lock waits, ratios unaffected: its
identical cells are within 0.2-0.8 %): the rule takes a smaller B2 here
(the size term), e.g. 2^13 k3 instead of 2^14 k2 at 3e6.

| B1 | f/h new / old: 60 / 100 | | B1 | 60 / 100 |
|---|---|---|---|---|
| 3e6 | 1.123 / 1.059 | | 7.8e6 | 1.121 / 1.026 |
| 11e6 | 1.043 / 1.031 | | 2.4e7 | 1.008 / 1.000 (same B2) |
| 43e6 | 1.058 / 1.043 | | 6e7 | 1.004 / 1.000 (same) |
| 110e6 | 1.022 / 1.012 | | 1.7e8 | 1.007 / 1.001 (same) |
| 260e6 | 1.023 / 1.011 | | 4.4e8 | 1.002 / 1.000 (same) |

Weighted (60/100 digits): standard B1 x1.0355, recommended B1 x1.0067,
recommended B1 + rule vs standard B1 + GMP-ECM's B2 x1.0517 (per level
40..60 digits: 1.082, 1.069, 1.050, 1.024, 1.054).  No cell loses.

The first version of the constants (2.95e10, 1.45; results/I0_*, I0q_*,
the same method an hour earlier) gave x1.0129 at the standard B1
(155-300), x1.0338 at 60/100 digits, and -0.8 / -1.1 % at c200 / c250
260e6, the cells re-measured in I2 (results/I2_*: GMP-ECM's default 2^18
k4, rule v1 2^18 k3, 2^19 k2; 2 rounds; f/h relative to the default
0.991 / 0.992 and 0.983 / 0.989 for k3, 1.007 / 1.007 and 1.022 / 1.025
for 2^19 k2), which led to 83b83fc.

B1 guidance (README.gpu): recommended `ecm -gpu B1` per target size, no B2
needed with the rule:

| target digits | standard B1 | recommended B1 | the rule's B2 | measured gain over standard B1 + GMP-ECM's B2 (155-300) |
|---|---|---|---|---|
| 40 | 3e6 | 7.8e6 | 2.34e10 (2^15 k2) | +4.1 % |
| 45 | 11e6 | 2.4e7 | 9.62e10 (2^16 k2); 1.44e11 (k3) from ~230 digits | +3.5 % |
| 50 | 43e6 | 6e7 | 3.88e11 (2^17 k2); 5.82e11 (k3) from ~230 digits | +3.6 % |
| 55 | 110e6 | 1.7e8 | 1.59e12 (2^18 k2) at 155 digits; 2.38e12 (k3) above | +3.1 % |
| 60 | 260e6 | 4.4e8 | 6.36e12 (2^19 k2) at 155 digits; 9.54e12 (k3) above | +4.5 % |
| 65 | 850e6 | keep 850e6 | 2^19, k by the rule | not measured |

t4 recommended B2 (2.34e10, 9.6e10, 5.8e11, 2.38e12, 9.5e12) against the
rule at the recommended B1: the same at 40 digits (all sizes), 45 digits
(up to ~230 digits; above, the rule takes k3 = 1.44e11: +0.2-0.4 %
measured over k2), 55-60 digits from 200 digits; at 50 digits below ~230
digits and at 55-60 digits for 155 digits the rule takes 2 blocks where
t4 had 3 (model: -0.13..+0.23 %).  Measured at c200 (results/I3_*, the
rule and the t4 B2 back to back, 2 rounds in opposite order): at 1.7e8
and 4.4e8 both are the same point (2^18 / 2^19, k3); at 6e7 (rule 2^17
k2, t4 k3) the t4 B2 gives 0.990 and 0.997 of the rule's factors per hour,
and the identical cells of the same pairs 0.990 and 1.001 (the machine
slowed by ~1.4 % between the first two runs): a tie (t4's k3 at most
0.3 % behind).

Tests and tools: test.gpuecm compares the GPU's stage-2 values with the
CPU's given the GPU's printed S, B2 and -k, and the CPU's default with the
GPU under GMPECM_GPU_B2=cpu; checks the rule's B2 at B1 = 2e4 and 1.5e6
(1882662, 1426643410 for its 300-bit N) and that -k 2 keeps GMP-ECM's B2.
check_products.sh: new / p2 give the CPU the GPU's B2 and -k; old runs
the GPU with GMPECM_GPU_B2=cpu (the original defaults); B2 must agree.
check.py: the planted-factor runs use GMPECM_GPU_B2=cpu (the factors were
planted for GMP-ECM's default B2).  bench.py: B2MODE (cpu | gpu, default
SMODE's value), so the primary bench (SMODE=cpu) keeps GMP-ECM's default
B2 and its curves/s headline measures the same computation as before
(bench.py with no PARAM / SMODE / B2MODE has B2MODE cpu and sets
GMPECM_GPU_B2=cpu for every run, and the B2MODE=cpu runs above printed
GMP-ECM's B2, dF and k: 5706890290, 35133391030, 240490660426 (2^16 k5),
776278396540 (2^17 k4), 3178559884516 (2^18 k4)); tlevel.py --measure (SMODE=gpu) follows the rule,
--b2mode cpu gives the old default, and the recommended B1 are cells with
their level's digits and weight.  b2rule_fit.py: the fit;
b2rule_compare.py: the tables above from the per-size results.

Correctness (full kernel-set build of 83b83fc): check_suite.sh PASS (107
ok lines, 0 FAIL; residues, planted factors with GMPECM_GPU_B2=cpu,
check_products in its three modes on 3 cells, test.gpuecm 273 s);
check_products.sh PASS on all 17 cells in each of the modes new, p2 and
old (51 ok; new / p2 with the rule's B2, e.g. 2141548510 (2^13 k3) at
c60 3e6, 1589211473866 (2^18 k2) at c155-c300 110e6, the CPU given the
same B2 and -k; old with GMP-ECM's B2 through GMPECM_GPU_B2=cpu, e.g.
776278396540 at 110e6).  The B2 and k the binary chose in all 60
measured cells equal b2rule_fit.py's rule (with the inputs' exact bit
sizes; c155 at 110e6 sits within 0.1 % of the k3 / 2^18 k2 boundary of
T), and by hand at 1.2e9 (c155 2^20 k2; c300 capped, 2^19 k12); -k 2 and
an explicit B2 keep GMP-ECM's B2 (test.gpuecm); GMPECM_GPU_B2=cpu gives
GMP-ECM's (3804582 at 2e4 for the 300-bit N).

Caveats: the probability side is GMP-ECM's model (rho.c) with our -param 4
constant 1.268; the time side was measured on one RTX 3070 with 8 GB under
a shared load.  The cap depends on the free GPU memory when stage 2 is
planned: another process holding GPU memory lowers it (the rule then takes
more blocks of a smaller dF, still a point that runs).  The fit covers
B1 = 1e6..1e9 at 155-300 digits; outside (small B1, small or very large
inputs) the rule extrapolates (60/100 digits measured above; below B1 =
1e6 T is close to GMP-ECM's default formula, (11/6 B1)^1.43, within a
factor 2 down to B1 = 1e4).  At 65 digits the optimum would need dF
2^20-2^21, which does not fit 8 GB above 155 digits; the rule then takes
more blocks of 2^19 (k = 6-12 for B1 = 8.5e8..1.2e9 at 300 digits, not
measured).

### J. Stage 2: transform-length limit lifted (2ba617c)

**Problem.**  The polynomial stage 2 multiplies polynomials of dF
coefficients as cyclic convolutions of length 2 dF (gpu_poly_mulmod, the
reduction's rev(Q) = rev(high A) I, the first product of the transposed
evaluation, I's transforms) and dF (the top of F's tree, the last Newton
step, x^n + F, the evaluation's top level).  gpu_rns_create used one
prime set for every length: p = c 2^K + 1 < 2^30 with K = log2 (2 dF),
and enough of them that M = prod p > 2^(K+1) (2N)^2 (inputs below 2N;
the CRT's alpha needs every convolution value below M / 2).  The bound
depends on the length only through K bits, so every level of the tree
needs about the same number of primes; only their 2-adic order is set by
the top lengths.  With too few primes of order 2^K it lowered K,
gpu_ecm_stage2_poly_supported failed and cudawrapper.c printed "dF
lowered to ... to fit the GPU memory" whatever the memory.

Primes available (p < 2^30, p = 1 mod 2^K) and needed (N of the given
size, inputs below 2N; "- (n)": too few, n needed):

| K (length 2^K) | dF | supply | 332 b | 515 b | 664 b | 830 b | 894 b | 997 b | 1020 b |
|---|---|---|---|---|---|---|---|---|---|
| 17 | 2^16 | 822 | 23 | 36 | 46 | 57 | 61 | 68 | 69 |
| 19 | 2^18 | 216 | 23 | 36 | 46 | 57 | 61 | 68 | 70 |
| 20 | 2^19 | 111 | 24 | 36 | 46 | 57 | 62 | 69 | 71 |
| 21 | 2^20 | 58 | 24 | 36 | 47 | - (59) | - (64) | - (71) | - (73) |
| 22 | 2^21 | 22 | - (25) | - (37) | - (48) | - (59) | - (64) | - (71) | - (72) |
| 23 | 2^22 | 9 | - (24) | - (37) | - (47) | - (58) | - (63) | - (70) | - (72) |
| 24 | 2^23 | 3 | - | - | - | - | - | - | - |

So dF stopped at 2^20 for 155-200 digits and at 2^19 from ~820 bits
(250-300 digits), on any card.

Candidates, by analysis: (a) 31-bit primes give 40 of order 2^22 and 19
of 2^23, still short at 2^23 for every size above ~330 bits, and every
lazy bound of the engine would change (butterflies in [0, 4p) and
Montgomery inputs below 2p need 4p <= 2^32; from_z's four products per
64-bit sum; k_from_z_mm's Montgomery steps); rejected.  (c) a
polynomial-level Karatsuba split (three half-length products, 1.5x the
transforms of the top products) relieves one bit per level, and dF 2^22
at 1020 bits needs three (about 1.5^3); a split of the coefficients
needs s ~ 7 pieces with the 9 primes of order 2^23 ((2s - 1) / s the
inverse transforms, to_z per piece); rejected.  (d) 62-bit primes: a
second engine; rejected.  (b) a different transform structure for the
long lengths only: done, as follows.

**Remedy: twisted transforms (gpu_rns.cu).**  With primes of order 2^K,
K < lg = log2 (length), r = 2^T, T = lg - K <= 4:
Z[x] / (x^(2^lg) - 1) = (Z[y] / (y^(2^K) - 1)) [x] / (x^r - y), y = x^r.
A = sum_(i<r) x^i A_i (x^r): the r decimated polynomials A_i need only
transforms of length 2^K, and at y = w^f (w of order 2^K) the product is
one of two polynomials of degree < r mod x^r - w^f (r^2 products per r
entries).  The usual four-step transform of length 2^lg with every
stage's twiddle index k (and the four-step twiddle's n2) rounded down to a
multiple of r computes exactly that: the stages of distance >= r are the r
interleaved transforms of length 2^K, those of distance < r get twiddle 1
and do a Walsh-Hadamard transform H of each block of r entries.  The
block product (tw_mul) undoes H on both operands (H H = r), multiplies mod
x^r - w^f (64-bit sums, one Montgomery reduction per 8 products),
applies H and 2^-2T; the inverse transform (rounded tables, its own H, its
2^-lg) then gives the cyclic product.  Entries stay where they are, so
from_z, to_z, the fused first passes (zero padding; the product folded
into the inverse's first rows pass: tw_load in k_ntt_rad<T>) and every
caller are unchanged; the one exception is gpu_rns_corr_kept (no negmap at
those lengths: gpu_polyalg_treecache keeps no level whose transforms are
twisted).  gpu_rns_create twists only when the primes of order
2^lg_want are too few: it takes primes of the largest order K >= 8 that
has enough for the bound of length 2^lg_want; lengths up to 2^K are the
ordinary transforms, unchanged.  New tables: two rounded copies of the
2^14-entry stage table per twist and prime.  GMPECM_RNS_TWIST=t forces
the twisted transforms (primes of order 2^max (lg - t, 8)) at any size,
=0 forbids them.

Versions and their cost per product (rns_twist_bench, 664 bits, B pairs;
ns per coefficient of a product):

| version | 2^16 x 16 | 2^18 x 4 | 2^20 x 2 |
|---|---|---|---|
| ordinary transforms | 8.81 | 8.74 | 12.9 |
| v1: twisted lengths on the rows-of-2^14 path, k_mul_tw apart | 16.1 (x1.83) | - | 23.1 (x1.78) |
| v2: the fused column path (k_ntt_cols / k_ntt_small) | 11.5 (x1.30) | 12.2 (x1.37) | 12.9 |
| v3: product folded into the inverse's rows (k_ntt_rad) | 13.3 | 14.3 | 15.1 |
| v4: k_ntt_cols for twisted lengths too (ncol from the longest length) | 9.68 (x1.10) | 9.56 (x1.09) | - |
| v5 (kept): lean rows kernels (table twiddles only in the passes below T, the block product in its own instantiations: 56 -> 40 registers, 3 blocks per SM again) | 8.90 (x1.01) | 8.81 (x1.01) | 12.4 (x0.96) |

T = 1 .. 4 cost the same within 1 % in v5; 1000 bits, 2^18 x 4: 13.82
ordinary, 13.82 / 14.00 at T = 1 / 3; 2^19: 18.94 ordinary, 18.10 at T =
2; 830 bits 2^20: 16.34 ordinary, 15.59 at T = 1.

**Long transforms (k_ntt_c6).**  Lengths 2^21 .. 2^24 (2 dF of the new
dF) had rows of 2^14, columns of 2^7 .. 2^10 by k_ntt_rad on stride-2^14
data and a separate twiddle pass: 1.55x the cost per coefficient of
2^20.  Their columns are now a four-step themselves, two register passes
like k_ntt_cols (2^C1 then 2^C2 entries, C1 + C2 = 8 .. 10; the inner
twiddle w_(2^C)^(k1 t2) and the outer w^(k n2) from tlo / thi; the column
frequencies end in the same bit-reversed order, so negmap's designed
order and k_mul_tw's are unchanged).  ns per coefficient of a product
(GMPECM_RNS_OLDLONG: the old path):

| bits, length x B | old | k_ntt_c6 | ratio |
|---|---|---|---|
| 664, 2^21 x 1 (ordinary) | 20.41 | 11.61 | 1.76 |
| 664, 2^22 x 1 (twisted, K = 21) | 20.09 | 11.54 | 1.74 |
| 830, 2^21 / 2^22 x 1 (twisted, K = 20) | - | 14.68 / 14.80 | (2^20: 16.34) |
| 1000, 2^21 x 1 (twisted, K = 20) | 30.62 | 17.79 | 1.72 |
| 1000, 2^22 x 1 (twisted, K = 20) | 30.61 | 17.91 | 1.71 |

Per coefficient the long products now cost less than 2^19 / 2^20 (664
bits 11.5 against 12.3 / 12.9, 1000 bits 17.9 against 18.9 / 19.9): the
cost per coefficient of a product to extrapolate with, twisted or not, is
11.5 ns (664 bits), 14.7 ns (830), 17.9 ns (1000) from 2^21 up (one
product of two polynomials of dF coefficients at length 2 dF costs that
times 2 dF).  The same
kernel for columns of 2^6 / 2^7 (GMPECM_RNS_C6MIN=6) gives 4-11 % at
2^19 / 2^20 but is not enabled: it would change the kernels of sizes that
work today (the 260e6 bench cells); a candidate for later.

**Memory model and messages (gpu_s2poly.cu, cudawrapper.c).**
gpu_ecm_stage2_poly_fit used a rough per-curve formula (x1.25, without
the batch's margin); it now takes the batches' own model (s2p_bytes) for
one curve, with the Brent-Suyama degree that stage 2 will use
(gpu_choose_S, or -power / -dickson), the roots' numbers at the largest
kernel shape gpu_roots_create can pick (gpu_roots_shape_words: below 2
need limbs, e.g. 28 instead of 59 words at 830 bits), the twisted tables,
and 256 MB to spare.  The batch sizing itself is unchanged on this card
(gpu_roots_words, an upper bound by 10-20 %: c250 dF 2^18 with 1 / 2
curves allocates 1628 / 3142 MB against 1961 / 3711 MB modelled); the
tree cache's margin total / 20 + 256 MB is capped at 1 GB + 256 MB (the
same on 8 GB).  "dF lowered to D to fit the GPU memory" is printed only
when 2D passes the transform test; else "dF lowered to D: the longest
polynomial products for this N (too few NTT primes for dF = 2D)".  The -v
"polynomial continuation" line names the twisted lengths.

**New limits.**  Transform length up to 2^(K0 + 4), K0 the largest
order with enough primes for that length: dF <= 2^23 at 820-1020 bits
(K0 = 20, the block products 16 x 16), 2^24 at ~330-800 bits (K0 = 21),
2^25 at 200 bits.  T = 5 would need 32 x 32 block products (not built:
1024 products per 32 entries); from_z / to_z also count C B coefficients
in 32 bits (B < 512 at dF 2^23).  Memory, one curve, by the model (S =
Dickson(6)):

| dF | c155 | c200 | c250 | c270 | c300 / 1020 b |
|---|---|---|---|---|---|
| 2^19 | 2.3 GB | 2.8 | 3.4 | 3.7 | 4.0 / 4.1 |
| 2^20 | 4.7 | 5.7 | 7.0 | 7.5 | 8.2 / 8.3 |
| 2^21 | 9.5 | 11.5 | 14.2 | 15.2 | 16.7 / 16.8 |
| 2^22 | 19.2 | 23.4 | 28.9 | 31.0 | 34.0 / 34.2 |
| 2^23 | 39.0 | 47.6 | 58.7 | 62.9 | 69.0 / 69.5 |

Largest dF for one curve (free = 0.95 total - 0.3 GB): 8 GB (7.6 GB free
here) c155-c270 2^20, c300 2^19; 24 GB c155 2^22, c200-c300 2^21; 48 GB
c155 2^23, c200-c300 2^22; 96 GB c155 2^24, c200-c300 2^23 (several
curves per sub-batch need that much more each).

**Correctness.**  rns_test (new arguments LG TWIST MAXBITS; products that
do not fit are skipped and say so): ALL OK at LG 16 and 18 (512 .. 32768
bits; at 32768 bits LG 18 is now K = 18 with primes of order 2^15 and its
two largest products, 6.5 GB, are skipped on this card), forced T = 1 ..
4 at LG 10, 11, 12, 16, 18, 20 (512 .. 4096 bits), and the twisted
lengths the GPU needs anyway, 2^21, 2^22, 2^23 at 512 and 1024 bits and
2^24 at 512 bits.  polyalg_test ALL OK, now also with GMPECM_RNS_TWIST =
1, 2, 4 (F and its tree, the inverse, the reduction, the k-block chain mod
F, tpeval against Horner and against prod (g - f), 256 and 1024 bits, n =
256 and 1024, tree cache off and on).  check_products.sh: every "Product
of G(f_i)" equal to the CPU's: the default 17 cells x 3 modes on the final
full build; TWIST=3 at c60 3e6, c155 110e6, c300 11e6 and c300 110e6; BIG=1
(one curve each, against GMP-ECM's CPU stage 2 at the same dF): c100 dF
2^21 (B2 1e14, twisted above 2^21), c250 dF 2^20 (B2 3e13, twisted above
2^20), c60 dF 2^21 and c155 dF 2^20 (ordinary primes, k_ntt_c6).  Planted
factors with GMPECM_RNS_TWIST=2 (check.py planted, all four files; dF 2^9
there, so 2^10 .. 2^11 twisted): 0 failures.  check_suite.sh on the final
full kernel-set build: PASS (107 ok lines: residues, planted, products,
test.gpuecm).

**Cost.**  Regression, same session: QUICK=1 bench J_base_quick (binary of
764af65) then J_new_quick: stage 2 per cell x0.990 .. x1.012 (15 cells;
no bench cell has a length above 2^19, so they run the same kernels);
headline 4.1206 -> 4.0929 (-0.7 %), all of it stage 1, whose code is
untouched (x0.984 .. x0.992 in every cell: the drift of a loaded machine).
Stage 2 alone, base / new interleaved, two sub-batches, median of 3 (Step
2 ms of the run): c200 11e6 (78 curves) 1628 / 1624, c200 110e6 (18) 2277
/ 2274, c300 11e6 (54) 2008 / 2000, c300 110e6 (12) 2804 / 2804.

Newly reachable dF that fit 8 GB (one curve, Step 2 ms, median of 3; the
old binary at the same B2 lowered dF, saying "to fit the GPU memory"):

| cell | new: dF, k | ms | old: dF, k | ms |
|---|---|---|---|---|
| c100 110e6 B2 1e14 | 2^21, 2 (T = 1) | 1031 | 2^20, 8 | 1176 |
| c250 110e6 B2 3e13 | 2^20, 3 (T = 1) | 1550 | 2^19, 10 | 1742 |
| c270 110e6 B2 3e13 | 2^20, 3 (T = 1) | 1668 | 2^19, 10 | 1924 |
| c300 110e6 B2 3e13 | 2^19, 10 (memory) | 2282 | 2^19, 10 | 2292 |

Forced twisted transforms at dF that run without them (ms per curve,
Step 2 of two sub-batches / two curves, median of 3; T = 0 ordinary, T =
t: GMPECM_RNS_TWIST=t, the lengths 2^(l+2-t) .. 2^(l+1) twisted):

| cell (dF, curves per sub-batch) | T = 0 | T = 1 | T = 2 | T = 3 | T = 1 .. 3 / T = 0 |
|---|---|---|---|---|---|
| c300 11e6 (2^15, 27) | 37.9 | 38.1 | 38.5 | 38.6 | 1.005 .. 1.018 |
| c200 110e6 (2^17, 9) | 126.4 | 129.1 | 128.1 | 129.8 | 1.013 .. 1.027 |
| c300 110e6 (2^17, 6) | 237.2 | 238.8 | 237.8 | 238.2 | 1.003 .. 1.007 |
| c300 110e6 B2 1e13 (2^19, 1) | 1143.5 | 1133.5 | 1101.0 | 1092.5 | 0.955 .. 0.991 |
| c155 110e6 B2 3e13 (2^20, 1) | 911.0 | 909.0 | 837.5 | 824.0 | 0.905 .. 0.998 |

So the twisted path costs 0-3 % per curve at the bench's dF (the block
products and table twiddles, and at these batch sizes the tree levels it
does not cache) and is no slower, at T >= 2 even 4-10 % faster, at dF
2^19 / 2^20 with one curve (not analysed; the per-product bench shows
the same tendency, 2^20 at 664 bits 12.4 against 12.9 ns, and the tree
cache keeps different levels).  Per coefficient of a product: the
tables above (rns_twist_bench); the newly enabled dF run at the cost per
coefficient of the long lengths, 11.5 / 14.7 / 17.9 ns at 664 / 830 /
1000 bits.

Not done: the twisted lengths do not keep F's tree transforms for the
evaluation (gpu_rns_corr_kept would need a negmap of the twisted
algebra: the block of -f is a reversal with a twist by w^-f); at dF
2^20 on 8 GB the cache holds at most one level anyway.  k_ntt_c6 for
columns of 2^6 / 2^7 (above).  No real run above dF 2^21 (does not fit 8
GB); dF 2^22 / 2^23 are covered by rns_test (2^23 / 2^24 products) only.

### K. Integration of H, I and J

The three pieces were developed on the same base (764af65) and combined
here: H (special-form stage 1, bb41526 .. 686f41f), J (twisted transforms,
2ba617c, 9a980ef) and I (the GPU's default B2 rule, cherry-picked as
20d7ee4, ac2e44e, 83b83fc, c940b0c; hashes in entry I and in J's heading
updated to these).

Conflicts.  cudawrapper.c (20d7ee4): J's three-argument
gpu_ecm_stage2_poly_fit for the dF fit kept; the rule's CAP from the same
function.  check_products.sh / check_suite.sh (ac2e44e): both sides kept:
H's "special" part, J's TWIST and BIG=1 cells (a cell's B2 still goes to
both runs as given, no -k), I's new / p2 modes giving the CPU the GPU's
printed B2 and -k and old mode running the GPU with GMPECM_GPU_B2=cpu.
check.py: H's planted special-form factors (check_special_planted) run with
GMPECM_GPU_B2=cpu as I's other planted rows do (they were planted for
GMP-ECM's default B2).  PERF_LOG.md / README.gpu (c940b0c): all entries in
the order H, I, J (Summary rows 16-18), all README sections.

Interaction of I with J.
* CAP.  The rule's CAP is now J's memory model: the largest dF whose stage
  2 for one curve fits the free memory, for a Brent-Suyama degree S.  The
  model grows with |S| (the progression tables and the fixed-base table),
  so the CAP must be computed with the largest S stage 2 can then use:
  -6 for the GPU's S rule (gpu_choose_S picks 1, 2, -3 or -6), but a
  given -power / -dickson (which does not turn the rule off) can be
  larger.  Changed: the CAP uses the given S, else -6.  With that the
  later fit (with the S stage 2 will use, |S| <= the CAP's) is never
  smaller than the rule's dF, so the "dF lowered" path (which would drop
  the rule's k) is not taken; only a change of the free memory between
  the two calls could still do it, and that path runs (a point that
  fits).  Checked: -dickson 12 at c250 B1 1.2e9: CAP 2^20, the rule's
  point runs.
* CAP values on this 8 GB card (free ~7.6 GB): 2^20 at 155, 200, 250 and
  270 digits (2^19 at 200-300 before J), 2^19 at 300 digits.
* The rule's choices at B1 = 3e6, 11e6, 43e6, 110e6, 260e6 and 7.8e6,
  2.4e7, 6e7, 1.7e8, 4.4e8 for 155/200/250/300 digits (read from the
  binary's -v line): all 40 the same as entry I's table.  None of them
  reached k >= 4 at the old CAP, so a larger CAP changes nothing there.
* Where they moved: at 65 digits (B1 850e6, README's "keep" row) the old
  CAP 2^19 gave more blocks of 2^19 (2^19 k 7 at c200, k 8 at c250); now
  2 blocks of 2^20 (B2 2.60e13) at 155-270 digits (c300 unchanged: 2^19
  k 9, CAP 2^19).  At 1.2e9: 2^20 k 3 (c155-c250), k 4 (c270), 2^19 k 15
  (c300).  Measured (tlevel.py --measure, LEVELS=8.5e8 with 65 digits,
  -param 4, the GPU's S; rule vs the old point given as -k K and its B2,
  two rounds in alternating order; results/K_c200_*, K_c250_*): the new
  point gives more factors per hour, c250 x1.046 / x1.036 (s2 1166 against
  1397 ms per curve; same p), c200 x1.041 / x1.041 (p x1.023, s2 858
  against 921 ms).  No change to the rule.  README.gpu's 65-digit note
  updated.
* Tests that hard-code the rule's B2 (test.gpuecm at 2e4 / 1.5e6:
  1882662, 1426643410; -k 2 keeps 5026572) are far below any CAP and
  unchanged; the check scripts read B2 from the run.

Fixes made by the integration: check_products.sh compares, for a cell
with its own B2 (BIG=1), the "dF=..., k=..., d=..., d2=..., i0=..." lines
instead of the printed B2 (the GPU prints the end of its k blocks, the CPU
the B2 as given; I's B2 check had made the BIG cells fail).  bench.py's
stage-2 parameter pattern also takes J's twisted-transform line ("NTT
primes (of order 2^..: ..), ..."); the bench cells never reached it, the
8.5e8 cells did.  bench.py / tlevel.py: B1 = 8.5e8 is a 65-digit cell
(weight of 260e6, outside the weighted sets).

Special form with the new default B2 (2^800+1 cofactor, 225 digits,
B1 3e6, 32 curves sigma 4:1000): the special stage 1 (1.89x) and -nobase2
give the same 32 "Product of G(f_i)" with the rule's B2 (5706890290, 2^14
k 2), and the CPU stage 2 from the special run's save (-dickson 3 -k 2,
that B2) gives them too; the same save rebased to 43e6 (rule 3.88e11,
2^17 k 2): GPU = CPU on 8 curves.

Gates on the final full build (all 22 kernel sets full): check_suite.sh
PASS (135 ok: residues, planted, special, products, test.gpuecm);
check_products.sh: default 17 cells x new / p2 / old 51 ok; TWIST=3 51
ok; TWIST=0 (new) 17 ok; EXTRA="-dickson 3" 51 ok; EXTRA="-power 2"
(new, old; 4 cells) 8 ok; EXTRA="-k 3" (new; 2 cells) 2 ok; BIG=1 (new: 4
cells, dF 2^21 at c60 / c100, 2^20 at c155 / c250; p2 and old at c250) 6
ok; gpu_dev/edw_test 112 cases ALL OK; rns_test, polyalg_test ALL OK;
sp_test 16.2 M checks ALL OK.

Speed: primary bench QUICK=1 (K_primary_quick, -param 3, the CPU's S,
GMP-ECM's B2) 4.1852 curves/s against J_base_quick (764af65, before H, I
and J) 4.1206: every cell's time 0.959-0.990 of before, same B2, dF, k.
tlevel.py --measure QUICK=1 (the -gpu defaults, K_tlevel_quick): 2.0086
factors per hour, the same B2, dF, k and p in all 15 cells as entry I's
I_gpu, f/h 0.993-1.029 per cell of I's (another session).  The Summary's
figures stand: at the B1 sets they cover the rule chooses what it chose
in entry I.

