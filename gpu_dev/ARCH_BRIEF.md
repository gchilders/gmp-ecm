# GPU ECM: architecture brief for performance work

Scope: branch perf-loop, HEAD 15188ce. File:line refs are repo-relative (/home/harryw/gmp-ecm).
Everything below was read from source, the docs and commit messages; nothing was run.

**Update at the end of the campaign (after f7f84dd; read with gpu_dev/PERF_LOG.md,
whose "Summary" lists what changed).**  The line numbers below are those of
15188ce and have moved.  What is stale in the text below:
- -param 1 and 2 run on the GPU (entry D).  With -gpu the default
  parametrization is now -param 4 (entry G; gpu_default_param in
  cudawrapper.c): -param 2 with a "GPU: using -param 2 (...)" message when the
  input is above gpu_edw_max_bits (), the build has -DGPU_NO_EDW,
  GMPECM_GPU_KERNEL forces a ladder shape or GMPECM_EDW_KERNEL a missing
  Edwards shape; -param 3 where -param 2 cannot run either (above 24572 bits,
  no -param 1/2 kernels, an NTT / wide GMPECM_GPU_KERNEL;
  gpu_ecm_stage1_param_unsupported in gpu_stage1.cu).  main.c resets
  params->param for each new number.  (Entry E had made -param 2 the default.)
- The polynomial GPU stage 2 has its own default Brent-Suyama degree when no
  -power / -dickson is given (gpu_choose_S, cudawrapper.c; see PERF_LOG entry E);
  -cpustage2, -gpubsgs and CPU runs keep GMP-ECM's choose_S (BSGS: S = 1).  The
  "Using B1=..." line of a polynomial GPU stage 2 prints the S it uses.
- Solo stage-1 kernels go to L = 32 (GPU_SOLO_MAX_L / GPU_SOLO_ODD_MAX_L 32,
  kernel sets gpu_kset_20/21), even/odd products and squarings for all solo L,
  N from kernel parameters (entries A-C2).
- Stage 2: sub-batches sized by device memory (S2-A), solo and team roots kernels
  (gpu_roots_solo*.cu, gpu_roots_team.cu; S2-B, S5), lazy Z/N levels (S3-1),
  a rewritten RNS engine (S3, S4).
- Stage-2 RNS engine (PERF_LOG entry J): when the NTT primes of order 2 dF
  are too few (dF 2^21 at 155-200 digits, 2^20 from ~820 bits), the
  longest transforms are twisted ones (primes of order 2^K, lengths up to
  2^(K+4); gpu_rns.cu "Long products with too few primes",
  GMPECM_RNS_TWIST); lengths 2^21 .. 2^24 have their columns in two passes
  (k_ntt_c6); gpu_ecm_stage2_poly_fit uses the batches' memory model, and
  "dF lowered" says whether memory or the transform limit lowered it.
- Benchmarks: gpu_dev/bench_suite.sh (curves/s, pins -sigma 3:1000 and, through
  bench.py's SMODE cpu, the CPU's choice of S) and gpu_dev/bench/tlevel.py
  (factors per hour; `--measure L` measures the -gpu defaults, -param 4 and
  the GPU's S; `--param 2` the previous ones).  Gates: gpu_dev/check_suite.sh,
  gpu_dev/check_products.sh (both test the default -param 4 and explicit
  -param 2 and -param 3).
- **-param 4 (ECM_PARAM_EDWARDS_Z6, the -gpu default since entry G; PERF_LOG entry F-H).**  Twisted
  Edwards curves a = -1 with Z/6 torsion (Starfish Thm 5.4).  Host side:
  edwards.c (curve k from k Q on the rank-1 auxiliary curve, batched
  construction, batched Edwards -> Montgomery x, GMP reference of the
  kernel: edw_ref_stage1 / edw_ref_recode; get_curve_from_param4 for the
  CPU, which runs the curve in Montgomery form with ecm_stage1).  GPU:
  gpu_edw.h / gpu_edw.cu / gpu_edw_kernel.cuh (kernel track; Edwards
  kernels registered per L in the kernel sets).  cudawrapper.c
  gpu_edw_run_stage1: s = compute_s (B1) recoded once (gpu_edw_recode),
  gpu_edw_stage1, then x = (Z+Y)/(Z-Y) per curve (one batched inversion),
  factor test gcd (Z - Y, N); stage 2 receives (A, x) like -param 2
  (polynomial, -cpustage2) or a24 plus a -param 2 kernel plan (-gpubsgs);
  resumed -param 4 residues continue stage 1 on the -param 2 ladder.
  Save lines PARAM=4; SIGMA=k; X=Montgomery x (main.c batches them).
  Smoothness correction 1.268 (ecm.c EXTRA_SMOOTHNESS_EDWARDS_Z6, measured
  in gpu_dev/curves/REPORT.md).  Checks: check.py (a4), planted_p4.tsv,
  check_products.sh mode new (alias edw), test.gpuecm, gpu_dev/edw_curve_test.c,
  gpu_dev/curves/t6_check.gp.
- **Special-form inputs (PERF_LOG entry H).**  N dividing 2^n -/+ 1: the
  -param 4 op-stream kernel can run modulo F = 2^n -/+ 1 (gpu_sp.cuh:
  full product + closed-form Montgomery quotient, no reduction
  multiplies; four kernels per solo L, gpu_edw_fns.sp[sign][fold limb];
  -DGPU_NO_EDW_SP leaves them out).  gpu_edw.cu gpu_edw_sp_choose times it
  against the generic plan (cudawrapper.c gpu_edw_special: isbase2 (N, 2),
  -nobase2, -base2 n); table build / inversion / normalisation stay modulo
  N at the same R.  Gates: check.py part "special" (special.tsv,
  planted_sp.tsv), gpu_dev/sp_test.cu, test.gpuecm.
Figures quoted from gpu_dev/poly_stage2_design.md are the authors' A10 measurements, not re-checked.

## 1. Call flow

1. main.c:978-1013 parses -gpu (alias -cgbn), -cpustage2, -gpupoly, -gpubsgs, -gpucurves n, -gpudevice n.
   main.c:1167 sets params->gpu: 0 = CPU, 1 = BSGS stage 2 on GPU, 2 = stage 1 GPU + CPU stage 2, 3 = poly stage 2 on GPU (default with -gpu).
   main.c:1171-1173: B1done-B1 form needs -resume.
2. main.c:1682 -> ecm_factor (factor.c:121) -> factor.c:150-166: params->gpu != 0 calls gpu_ecm (cudawrapper.c:169) instead of ecm().
3. gpu_ecm (cudawrapper.c:169-~700):
   - checks: N size vs gpu_ecm_stage1_max_bits (~l.200), param must be ECM_PARAM_BATCH_32BITS_D (~l.207), no -go, sigma_is_A=0.
   - set_stage_2_params (GMP-ECM, ecm.c:1719) at cudawrapper.c:314, with use_ntt forced to 1 for poly (l.~318).
   - select_and_init_GPU (cudacommon.cu:57-96) once; rounds -gpucurves to a multiple of 32 (cudacommon.cu:80-84).
   - gpu_ecm_stage1_plan (cudawrapper.c:368) picks the kernel shape and curve count.
   - poly fit: gpu_ecm_stage2_poly_fit (cudawrapper.c:383) lowers dF, or falls back to BSGS if it returns 0 (l.~393-420).
   - stage 1: gpu_ecm_stage1 (cudawrapper.c:584, body gpu_stage1.cu:446).
   - stage 2: gpu_ecm_stage2_poly (cudawrapper.c:633 -> gpu_s2poly.cu:179) or gpu_ecm_stage2 (cudawrapper.c:643 -> gpu_stage2.cu:500).
   - otherwise a CPU loop over curves (cudawrapper.c:~656+): montgomery_to_weierstrass and GMP-ECM stage2.
4. Resumed residues: main.c:421 gpu_resume_batch groups consecutive same-N, same-B1done param-3 lines (capped by -gpucurves, main.c:1328-1346). Other lines go to the CPU. B1 > B1done continues stage 1 from B1done (cudawrapper.c ~l.540-546, compute_s_range).
5. Kernel registry: gpu_kernels(tpi, L) (gpu_kernels.cu:~47-84) returns the set {s1, s2_setup, s2_norm, s2_main} filled by 20 gpu_kset_NN.cu files (see section 6).

## 2. Number representation

- Numbers: n 32-bit limbs, little-endian within a curve. n = TPI x L, L limbs per thread (compile-time template), TPI threads per curve (run time). gpu_mont.cuh:1-36 (header).
- n_min = ceil((bits + GPU_SPARE_BITS)/32), GPU_SPARE_BITS = 4 (gpu_stage1.cu:289; gpu_common.cuh:36). Input must be < 2^(32n - 4).
- TPI ("threads per instance" = threads per curve):
  - 1 = "solo": one thread per curve, no shuffles (gpu_stage1_kernel.cuh:161, template SOLO=true).
  - 2..32 = "distributed": lanes of one warp, shuffles via gm_group (gpu_mont.cuh:73-~130).
  - 64 or 128 = "wide" (gm_wgroup, gpu_mont.cuh:142): warps of one block exchange crossing words through shared memory and named barriers (bar.sync, gpu_mont.cuh:170). One block holds GPU_TPB/TPI curves (gpu_stage1.cu:120-127 padded_curves; launch at l.102).
- Limits: GPU_SOLO_MAX_L 28 (gpu_common.cuh:29), GPU_SOLO_ODD_MAX_L 16 (:32), GPU_DIST_MAX_L 24 (:33), GPU_WIDE_MAX_TPI 128 (:34). So solo tops at 28 x 32 = 896 bits (892 usable); TPI <= 32 tops at 24 x 32 x 32 = 24572 bits; wide tops at 128 x 24 limbs = 98300 bits.
- Stage 1 data per curve: 4 numbers (aX, aZ, bX, bZ), each n limbs (gpu_stage1.cu:486-545, layout dp[k], dp[n+k], ...).
- Lazy arithmetic: R = 2^(32n) with 16N <= R; products with inputs whose product < 16N^2 are < 2N (gpu_mont.cuh:17-30; the ladder bounds table at gpu_stage1.cu:21-60). No conditional subtraction in the hot path.
- TPI in the planner and kernels: tpi = 1 for solo, dist for 2..32, wide for 64/128 (gpu_stage1.cu:340-360).

### Montgomery product variants (gpu_mont.cuh)

| variant | used for | where |
|---|---|---|
| gm_mul_eo, even/odd accumulators (P/Q pairs, aligned 64-bit chains) | solo, even L >= 2 (incl. gm_sqr, gm_mul_ui) | gm_mul_eo :1082; gm_use_eo :1103-1106; gm_mul :1110-1118 |
| gm_rows rotating accumulator + gm_fold | solo, odd L <= 16 (and L = 1) | gm_mul else-branch :1119-1135 |
| gm_mul_dist, two rows per step (gm_step2 :515) | distributed, L >= 2 | gm_mul_dist(gm_group) :649; gm_mul :1113 |
| gm_mul_dist(gm_wgroup), form chosen by gm_wide_lead_better (L >= 16 -> gm_mul_wide_lead<L,4>, else gm_mul_wide_block<L,2>) | wide, L >= 4 | :948-964; gm_wide_lead_better :247-250; GM_WIDE_MAXK 4 :134 |
| generic gm_rows loop over TPI passes | wide with L < 4 (and dist L = 1) | gm_mul :1119-1135 |
| gm_mul_ui (one row, scalar d = sigma) | ladder dK = K x sigma | gm_mul_ui :1268; eo variant gm_mul_ui_eo |

Montgomery constant mp0 = -N^-1 mod 2^32 (gpu_common.cuh:~92-102, gpu_find_np0).
Solo odd L above 16 is not compiled, so an odd n above 16 is planned as L+1 (gpu_stage1.cu:359; kset rule gpu_kset.cuh:~20-28).

## 3. Stage 1 (Montgomery ladder, x-only)

- Curve: GMP-ECM parametrization 3 only (cudawrapper.c param check). Curve i uses sigma = sigma0 + i, or sigmas[i] for a resumed batch (cudawrapper.c:498, CURVE_SIGMA). Kernel constant d = sigma/2^32 mod N (gpu_stage1.cu:~486-500 comment; d read at gpu_stage1_kernel.cuh:126).
- Starting point: P = (2:1), 2P = (9 : 64 d + 8) (gpu_stage1.cu:~486-520). Resumed: P = (x0:1) with 2P from the doubling formula (gpu_stage1.cu:~500-512).
- Scalar: s = GMP-ECM batch product of prime powers <= B1 (compute_s, cudawrapper.c ~l.540-546), shared by all curves. The top bit is covered by the initial 2P (gpu_stage1.cu:~642, s_partial = 1).
- Ladder step: ladder_step in gpu_stage1_kernel.cuh (defined from line ~24, body to ~68). Per bit: 4 gm_mul (CB, DA, AA x BB, new aZ), 4 gm_sqr (AA, BB, new bX, new bZ), 1 gm_mul_ui (dK = K sigma), plus adds/subs; for a resumed curve one more gm_mul (x0 factor) replaces the doubling. The bit loop is gpu_stage1_body, gpu_stage1_kernel.cuh:130-141; swaps on a bit change are warp-uniform because s is shared.
- Kernel entry: gpu_stage1_kernel<L,SOLO> (gpu_stage1_kernel.cuh:161), gpu_stage1_wide_kernel<L> (:178). Every thread runs its curve to the end (no early exit).
- Chunking: gpu_stage1.cu:642-676. Each launch processes `batch_size` bits; starts at 16 bits (:638), then gpu_pace (gpu_common.cuh:82-100) retargets to 80-120 ms per launch, changing by at most x2 per step. Host waits on each launch (cudaEventSynchronize, :671). Results copied back once at the end (gpu_stage1.cu:~680).
- Result: x = aX/aZ mod N via mpz_invert (gpu_stage1.cu:~705-730); a non-invertible z gives a stage 1 factor (ECM_FACTOR_FOUND_STEP1).
- Number of curves (default): fill_curves (gpu_stage1.cu:136-147) = maxActiveBlocksPerSM x SMs x (GPU_TPB/TPI). For the NTT path, gpu_ntt_fill_curves (gpu_ntt.cu:662-675) = blocks x SMs x 2 (two waves). -gpucurves n overrides it (rounded up to a multiple of 32 only when given, cudacommon.cu:80-84).
- Autotune (gpu_ecm_stage1_plan, gpu_stage1.cu:280-430):
  - bits > 98300 -> NTT only (use_ntt, :305-306); 24572 < bits <= 98300 -> wide kernels and NTT timed against each other (:341-343, :378).
  - candidates: for tpi in 1..32 (or 128): L0 = ceil(n_min/tpi) (:348); skip tpi > 1 with L0 < 2 (:352); solo odd L0 also tried as L0+1 (:359).
  - each candidate timed by time_plan (gpu_stage1.cu:152-206): zeroed data, bit count doubled until a launch takes >= 20 ms (:189-191); cost per curve-bit.
  - plans cached per (n_min, requested curves) (plans vector, :91) and NTT wins per (n_min, curves) (ntt_wins, :94).
  - GMPECM_GPU_KERNEL=TPI[:L] or =ntt forces a shape (gpu_stage1.cu:293-306). -v prints every candidate.
  - Only L0 is tried for each TPI (plus L0+1 for odd solo), so padding waste (tpi x L - n) is not optimised. See section 10.
- Stage 1 on the NTT path (gpu_ntt.cu / gpu_ntt.cuh): one block per curve (block of NTT_MAX_THREADS = 1024 max, threads chosen for occupancy, gpu_ntt.cu:~530-555); W = L/2 limbs; product via 3-prime NTT (NTT_P0..P2, gpu_ntt.cuh:63-65) and Garner CRT; transforms in shared memory, radix-2 DIF/DIT with Shoup twiddles; kernel ntt_stage1_kernel at gpu_ntt.cu:86; gpu_ntt_launch :729. Lengths 2^10..2^14 (NTT_MIN_LG/MAX_LG, gpu_ntt.cuh:52-53), limit 262140 bits (gpu_ntt.cu:509-512).

## 4. Stage 2, BSGS variant (-gpubsgs, and fallback)

- Entry: gpu_ecm_stage2 (gpu_stage2.cu:500). Requires a kernel set with s2_main for the planned shape: gpu_ecm_stage2_supported (gpu_stage2.cu:488-497). The wide shapes have stage 2 only for L >= 7 (gpu_kset.cuh wide fill; gpu_kernels.h:47-50). If the chosen stage-1 shape has none, cudawrapper.c:448-453 moves stage 2 to the CPU silently (only in the BSGS case).
- Math (comment gpu_stage2.cu:1-41): baby steps jQ for j <= D/2 with gcd(j,D)=1 (stored as X/Z, shared denominator); giant steps G_k = kDQ; for each prime p in [B2min, B2], p = kD +- j, and the pair term X(G)BZ - bx_j Z(G) feeds one product accumulator. Result gcd with N.
- Choice of D (gpu_stage2.cu:532-555): tries D in {2310, 210, 30, 6}; takes the first with (lo + D/2)/D >= 2 and baby-table bytes < free GPU memory / 2; else D = 6. For D = 2310, nbaby = 240.
- Primes: segmented sieve (s2_primes, gpu_stage2.cu:97-150, SEG = 2^18 odd numbers); masks per chunk of S2_MAX_STEPS = 65536 giant steps (:80, :152-183).
- Pacing: budget starts at 64 (:636), costs S2_COST_SETUP 6, NORM 2, GIANT 7, PAIR 2 (:481-484), gpu_pace per launch.
- Jump: if k0 > 2 + S2_JUMP_MIN (16384, :429), the start state is computed on the HOST with GMP ladders for every curve (s2_jump, :436-478; uses s2_cpu).
- Factor with gcd N in a batch: redone on the CPU by s2_replay (gpu_stage2.cu:286, called :777).
- Parameters (cudawrapper.c:299-312): default B2 = GPU_STAGE2_DEFAULT_B2_FACTOR (100) x B1 (gpu_stage2.h:34). B2 must be < 2^62 for GPU stage 2 (cudawrapper.c:304-306, gpu_stage2.cu:~520). The GPU covers exactly [B2min, B2] (no Brent-Suyama, S = 1; cudawrapper.c ~l.322-326).
- Kernels: s2_setup / s2_norm / s2_main, solo and dist at gpu_stage2_kernel.cuh:259, 341, 456-469; wide at :278, :353, :470. Launch sites gpu_stage2.cu:653, 673, 725. S_COUNT = 10 state slots per curve (gpu_common.cuh:~52-56).
- Memory: baby tables = padded x n x 2 x nbaby words (gpu_stage2.cu:~560-575, checked against free memory above).
- NTT variant of stage 2 (gpu_ntt.cu:244, 311, 337) is the same algorithm on the one-block-per-curve layout.

## 5. Stage 2, polynomial variant (-gpu default, -gpupoly, params->gpu == 3)

Design and milestones: gpu_dev/poly_stage2_design.md. Summary of the code path (gpu_s2poly.cu:179-~375):

- Default B2 (no B2, no -k; not -treefile / -maxmem / Fermat; GMPECM_GPU_B2=cpu turns it off): the GPU's own rule, gpu_rule_b2 (cudawrapper.c): the end of 2 or 3 blocks of the dF level nearest in log to T = 3.0e10 (B1/1e7)^1.5 (bits/665)^0.5, dF capped by gpu_ecm_stage2_poly_fit (J's memory model, with the given S or else -6, the largest the S rule picks; any k >= 2 at the cap); the ladder is enumerated with bestD itself ("-k K", B2 just past the previous end), then set_stage_2_params runs with that B2 and k (PERF_LOG.md entry I; fit: gpu_dev/bench/b2rule_fit.py).
- Otherwise the parameters are GMP-ECM's: B2 default (ECM_COST x B1)^DEFAULT_B2_EXPONENT = (11/6 x B1)^1.43 (ecm.c:1746; ecm-impl.h:91,94); set_stage_2_params (ecm.c:1719-1760) calls bestD (bestd.c:97) with po2 forced by use_ntt (ecm.c:1755-1757) so dF is a power of 2; bestD chooses d1 (and k) so memory fits maxmem. d2 automatic. Dickson/x^S per GMP-ECM's S rule (ecm.c:~1775-1790).
- dF lowered to fit GPU memory: gpu_ecm_stage2_poly_fit (gpu_s2poly.cu:148-160) halves dF until s2p_mem (gpu_s2poly.cu:126-139) <= free memory and gpu_ecm_stage2_poly_supported (:112-124) holds. cudawrapper.c:381-420 then re-runs set_stage_2_params with that memory limit, or falls back to BSGS if no dF fits (e.g. N > 98300 bits, since gpu_roots_max_bits limits support).
- Batch: B curves at a time, B = max(1, 2^18 / dF) capped by memory with 0.9 x free (gpu_s2poly.cu:165-176; GMPECM_S2POLY_BATCH overrides). Curves whose factor is found drop out (:~300-320).
- Per batch (gpu_s2poly.cu:~285-360):
  1. gpu_roots_curves (curve setup) then gpu_roots_F: dF roots of F (gpu_roots.cu, `gpu_roots.h`).
  2. gpu_poly_from_roots: product tree of F (gpu_polyalg.cu); gpu_poly_inverse (1/rev F); gpu_poly_prepare.
  3. For each of the k blocks: gpu_roots_G (on rstream, overlapped with the previous block's work, :~330-340), gpu_poly_from_roots for G, gpu_poly_mulmod (H <- (G-F) H mod F, first block H = G-F).
  4. gpu_poly_tpeval: transposed multipoint evaluation of H over F's tree (gpu_polyalg.cu), giving H(-f_i).
  5. gpu_poly_prodvals: product of the values on GPU; the host copies them (cudaMemcpy2D, :~340-350), gcd with N per curve (mpz_gcd, :~352-365). Product printed at -v -v -v as "Product of G(f_i)".
- Tree cache: F's tree transforms kept for the top levels that fit (gpu_polyalg_treecache, gpu_polyalg.cu:435; gpu_s2poly.cu:~232-242; GMPECM_S2POLY_TREECACHE=0 disables).
- Low tree levels in Z/N instead of RNS: LOWMAX and MPMAX default 16 (gpu_s2poly.cu:~206-216; env GMPECM_S2POLY_LOWMAX / MPMAX).

### Roots (gpu_roots.cu, gpu_roots.h)
- Output: the same numbers as GMP-ECM's ecm_rootsF/ecm_rootsG (gpu_roots.h header comment): affine Weierstrass x of D_S(j d2) P (F) and D_S(d1 m) P (G).
- Progressions chosen by us (design doc "As built"); scalar multiplication windowed (w <= 4); curve arithmetic in projective Edwards coordinates.
- Two backends, both per curve instance:
  - schoolbook: gpu_mont.cuh products, shape from rt_shape (gpu_roots.cu:1361-1372). Roots L <= 12 (lmax), Z/N L <= 17; past the budget, any L. rt_Ls = {1,2,3,4,5,6,8,9,12,16,17,24} (:1284). Wide groups for >= 12284 bits (design doc).
  - NTT: gpu_nmul.cuh (2^8 .. 2^12 digits, two primes, R = B^D - 1). Chosen per size by rt_pick_ntt (gpu_roots.cu:2009-2067): from 12000 bits, the roots use NTT if its generic products time within 1.3x of schoolbook; Z/N levels separately (GMPECM_ROOTS_NTT / GMPECM_ROOTS_ZNTT override; GMPECM_ROOTS_SHAPE forces a shape).
- Limits: gpu_roots_max_bits = 32 x 128 x 24 - 4 = 98300 (gpu_roots.cu:1718-1726). The NTT roots are limited by nm_shape (lg <= NM_MAX_LG = 12, b <= (53-lg)/2, gpu_nmul.cuh:65-73; gpu_roots.cu:1524-1528). Computed from these constants (not timed): about 81.9K bits for D = 4096, so between ~81.9K and 98.3K bits the roots are schoolbook only.
- Inversion: batched (Montgomery trick); one inversion on the host (design doc; gpu_roots.h comment). Host round trip per batch.

### NTT / RNS engine (gpu_rns.cu, gpu_rns.h)
- Representation: a polynomial over Z/N is coefficient-major, NL limbs per coefficient, NL = ceil((bits+4+31)/32) (gpu_rns.cu:1439-1445; the spare bits give results below 2N).
- RNS rows: P primes p = c 2^K + 1 < 2^30 (RNS_PLIM = 2^30, gpu_rns.cu:145), chosen so that prod p > 2^(K+1) Bn^2 with Bn = 2^(32 NL), or 2N if below_2n (gpu_rns.cu:1446-1470). K is the longest transform; K >= lg_want when possible (s2poly asks l+1, i.e. transforms of length >= 2 dF; gpu_s2poly.cu:~116-124 and :~190).
- In-block transforms up to 2^14 (R->base = min(K,14), gpu_rns.cu:~1466-1470), radix-8 passes; longer lengths four-step through global memory (k_ntt_cols, gpu_rns.cu:1939; split at :~1975-1990). Environment switches for the old paths: GMPECM_RNS_RADIX2, OLDCOLS, OLDFROMZ, OLDTOZ (gpu_rns.cu:1723, 1802, 1880, 1930, 1969).
- Conversions: limbs -> RNS as matrix product (k_from_z, gpu_rns.cu:1733-1751; CV_TK = 32, CV_TM = 64, CV_QM = 2 at :288-290); RNS -> limbs with floating-point alpha (k_to_z, :1776-1843).
- Products: pointwise Montgomery, convolution (gpu_rns_conv, _conv_prep, _conv_monic and gpu_rns_corr_kept for the transposed evaluation; header gpu_rns.h).
- Polynomial algorithms (gpu_polyalg.cu): tree build, inverse, reduce, mulmod, tpeval, prodvals; Z/N kernels k_zn_* (gpu_polyalg.cu:299-340).
- Memory per curve (design doc, gpu_s2poly.cu:126-139): about (l+7) dF NL + 12 dF NL words of numbers, 11 P dF words of RNS scratch, plus roots. Estimate formula in s2p_mem is rough (P estimated as (2x32xNL + l + 1)/29 + 4).

## 6. Kernel instantiation ranges (gpu_kset_NN.cu)

Each file defines SOLO_LO/HI and DIST_LO/HI and includes gpu_kset.cuh. gpu_kset.cuh: solo kernels for L <= 16 all, above 16 even L only (fill rule); distributed kernels for L 1..24 in TPI 2..32; wide kernels: stage 1 for L >= 2, stage 2 for L >= 7 (files 00-13 only).

| file | solo L | distributed L (TPI 2..32) |
|---|---|---|
| gpu_kset_00.cu | 1-8 | 1-8 |
| gpu_kset_01.cu | 9-11 | 9-11 |
| gpu_kset_02.cu | 12-13 | 12-13 |
| gpu_kset_03.cu | 14 | 14 |
| gpu_kset_04.cu | 15 | 15 |
| gpu_kset_05.cu | 16 | 16 |
| gpu_kset_06..13.cu | none | 17, 18, 19, 20, 21, 22, 23, 24 (one each) |
| gpu_kset_14.cu | 18 (17 not compiled) | none |
| gpu_kset_15.cu | 20 (19 not compiled) | none |
| gpu_kset_16.cu | 22 | none |
| gpu_kset_17.cu | 24 | none |
| gpu_kset_18.cu | 26 | none |
| gpu_kset_19.cu | 28 | none |

Wide (TPI 64/128) kernels exist for L 2..24 in files 00-13.

Mapping of 200-1000 bits (60-300 decimal digits): n = (bits + 35) / 32 (n_min). Planner candidates (L0 = ceil(n/TPI)):

| bits | n | solo | dist candidates (TPI: L) |
|---|---|---|---|
| 200 | 7 | L7 (k00) | 2:4, 4:2 |
| 300 | 10 | L10 (k01) | 2:5, 4:3, 8:2 |
| 500 | 16 | L16 (k05) | 2:8, 4:4, 8:2 |
| 600 | 19 | L20 (k15; L19 has no kernel) | 2:10, 4:5, 8:3, 16:2 |
| 700 | 22 | L22 (k16) | 2:11, 4:6, 8:3, 16:2 |
| 800 | 26 | L26 (k18) | 2:13, 4:7, 8:4, 16:2 |
| 900 | 29 | none (L30 > 28) | 2:15, 4:8, 8:4, 16:2 |
| 1000 | 32 | none | 2:16, 4:8, 8:4, 16:2 |

Solo covers up to 892 bits. Above that the planner uses TPI >= 2; 1000 bits is the first size where the planner has no solo candidate at all. Wide is never considered below 24573 bits (gpu_stage1.cu:342).

## 7. Tunables and heuristics (performance-relevant)

Compile-time:
- GPU_TPB 128 threads per block (gpu_common.cuh:28). All stage-1 and stage-2 kernels use it.
- GPU_SOLO_MAX_L 28, GPU_SOLO_ODD_MAX_L 16, GPU_DIST_MAX_L 24, GPU_WIDE_MAX_TPI 128, GPU_SPARE_BITS 4 (gpu_common.cuh:29-36).
- ECM_GPU_CURVES_BY_BLOCK 32 (ecm-gpu.h:11): rounding of an explicit -gpucurves.
- GPU_STAGE2_DEFAULT_B2_FACTOR 100 (gpu_stage2.h:34).
- GM_WIDE_MAXK 4 (gpu_mont.cuh:134); gm_wide_lead_better L >= 16 (:247-250); GM_WIDE_FORM / GM_WIDE_STEPS override (gpu_mont.cuh:~952-963).
- NTT_NPRIMES 3, NTT_MIN_LG 10, NTT_MAX_LG 14, NTT_MAX_THREADS 1024 (gpu_ntt.cuh:51-54).
- NM_MIN_LG 8, NM_MAX_LG 12, NM_SPARE_BITS 10 (gpu_nmul.cuh:65-67).
- RT_SLICE 32 (gpu_roots.cu:92), NT_ZMAX 16 (:1125), GPU_ROOTS_MAX_L 24 (:88).
- RNS_PLIM 2^30 (gpu_rns.cu:145), RNS_CT 16 (:207), CV_TK 32 / CV_TM 64 / CV_QM 2 (:288-290), base 14 and split 13 (gpu_rns.cu:~1466-1470, ~1975-1980).
- S2_MAX_STEPS 65536 (gpu_stage2.cu:80), S2_JUMP_MIN 16384 (:429), S2_COST_* 6/2/7/2 (:481-484), BSGS D list {2310,210,30,6} (:532), initial budget 64 (:636), free/2 rule for baby tables (:544).
- Stage 1: time_plan target 20 ms (gpu_stage1.cu:191); first batch 16 bits (:638); pacing target 80-120 ms and max x2 change (gpu_common.cuh:82-100, the window check at its first lines).
- Roots shape: roots L <= 12, Z/N L <= 17 (gpu_roots.cu:1274-1283 comment, :1361-1368 code); rt_pick_ntt threshold 12000 bits and 1.3x (:2004, :2009-2012).
- s2poly: batch 2^18 / dF (gpu_s2poly.cu:~168-170); 0.9 x free memory batch cap (:172); memory model factor 1.25 and 64 MB + roots scratch (:139); LOWMAX/MPMAX 16 (:206-216); tree cache margin total/20 + 256 MB (:~236-240); stream overlap (:253).

Run time / CLI:
- -gpu (poly, default), -gpubsgs (BSGS, B2 = 100 x B1), -cpustage2 (CPU stage 2), -gpupoly (alias, kept), -gpucurves n, -gpudevice n, -save, -resume, -v (prints plan timings, kernel info, dF, k, d1, d2).
- -v -v -v prints "Product of G(f_i)" for comparisons (gpu_s2poly.cu:~365).
- Environment: GMPECM_GPU_KERNEL=TPI[:L] or ntt (gpu_stage1.cu:293); GMPECM_NTT_THREADS (gpu_ntt.cu:555); GMPECM_S2POLY_{PROF,BATCH,LOWMAX,MPMAX,TREECACHE,NOOVERLAP} (gpu_s2poly.cu:70, 167, 210, 213, 236, 253); GMPECM_ROOTS_{PROF,NR,FILL,NTT,ZNTT,SHAPE,ZSHAPE} (gpu_roots.cu:1405, 1700, 1707, 2011, 2074-2076, 2118); GMPECM_RNS_{PROF,RADIX2,OLDCOLS,OLDFROMZ,OLDTOZ} (gpu_rns.cu:108, 1723, 1802, 1880, 1930). The NR, FILL and ZSHAPE knobs were not read in detail.

## 8. Build and configuration

- configure: --enable-gpu[=XX], --with-cuda, --with-cuda-bin etc. (README.gpu:14-70). Compute capabilities 3.5 to 9.0 by default (README.gpu:23). Commit 5ec835f says the build can target below 7.0 (GPU_MIN_CC; gpu_nmul.cuh:111-116 uses it). I did not find GPU_MIN_CC in configure.ac by grep, so check how it is set.
- gpu_kernels.cu and gpu_kset_NN.cu are compiled in parallel (Makefile.am:58-60); each gpu_kset file has its own template instantiations. Build time is dominated by the kset files and the NTT/roots kernels (gpu_kset.cuh comment; gpu_kernels.h:14-18).

## 9. Benchmark and test tools

Tests run by make check: test.gpuecm (Makefile.am:183, 214). Run standalone: `./test.gpuecm ./ecm` (needs a GPU; uses -gpucurves 32). Covers: BSGS vs expected factor counts (test.gpuecm:119-172), GPU poly vs CPU -cpustage2 product for 32 curves at N300 (:178-186), GPU-generated save files, resume batches (:245-287), -gpu stage 1 curve counts (:131-141). sage check_gpuecm.sage ./ecm (README.gpu:73) does randomized checks.

Root-level scripts:
- gpu_throughput_test.sh [ECM_CMD] [GPUCURVES]: sweeps curve counts at 256, 512, 1024, 2048 bits, B1 = 128000 (lines 1-25); prints TPI, timings.
- coverage_gpu.sh: coverage build from a remote clone (out of date; probably not runnable as is).

gpu_dev/ (standalone nvcc programs; the header of each gives the build line; most hardcode -arch=sm_86, arith_test uses sm_89):
- gpu_bench.sh NEW REF: stage-1 throughput sweep over sizes (SIZES, SWEEP env).
- gpu_compare.sh NEW REF: stage-1 residues vs REF (or gpu_ref_ladder.py on REFCURVES curves).
- gpu_ref_ladder.py EXPR SIGMA B1 [SAVE [INDEX]]: independent Python ladder for param 3.
- gpu_s2_check.py P SIGMA0 CURVES B1 B2: which curves must find a known prime.
- gpu_arith_test.cu: gpu_mont.cuh primitives vs GMP over (TPI, L) shapes.
- gpu_op_bench.cu: single ops vs CGBN (needs cgbn headers, which the build no longer uses; probably stale).
- wide_mul_bench.cu: wide-group product forms and steps (GM_WIDE_FORM/GM_WIDE_STEPS choice).
- nmul_test.cu, ntt_modmul_bench.cu: NTT modular product vs GMP and its timing.
- ntt_mul_test.cu (includes ../gpu_ntt.cu), ntt_phase_bench.cu (LADDER_BITS, CURVES env): stage-1 NTT check and phase timing.
- fft_field_bench.cu: butterfly throughput.
- rns_test.cu, rns_conv_bench.cu, rns_ntt_bench.cu, polyalg_test.cu, polyalg_bench.cu: RNS engine and polynomial algorithms.
- roots_test.cu (needs roots_ref.o and libecm.a, GPU_ROOTS_MAX_L=6), roots_ref.c, roots_zn_test.cu, roots_add_bench.cu: roots vs GMP-ECM's ecm_rootsF/G.
- s2poly_bench.cu (needs libecm.a): whole poly stage 2 per curve, per-phase with GMPECM_S2POLY_PROF.
- gpu_dev/poly_stage2_design.md: design, milestones, A10 tables.

## 10. Known slow spots, unfinished work, and inconsistencies

Stated by the authors (design doc, README, commits):
- Above 98300 bits the roots and Z/N kernels have only the NTT backend, which is limited to about 81.9K bits (computed above). Between about 81.9K and 98.3K, roots are schoolbook (design doc, "Large N"; gpu_roots.cu:1718).
- Dedicated Edwards addition not done: the roots use the unified 11-product addition (design M6); a dedicated 9M+1 form fails when two points are equal.
- Number-dimension (prime95-style) transform for the conversions: deferred (design M7 step 3); the conversions grow as NL^2 and dominate at very large N in theory.
- NTT roots at d = 4096 spill (136-360 bytes at 64 regs; design "Open"). NT_ZMAX = 16 bounds the Z/N scratch; LOWMAX 32 untested.
- No 3 x 2^k transform lengths: the 21.5K to 24.6K bit dip (design "Open").
- Limb shapes with waste: 1537 to 1664 limbs (49152 bits) run 128 x 16 (a third wasted); L = 13 and L = 20 would close them but need compile time (design M7).
- commit 85250f3: solo even/odd product gives 1.15-1.34x at 500-800 bits. The planner still never tries shapes other than L0 (+1 for odd solo), so a shape with fewer padding limbs is not searched (gpu_stage1.cu:348-359).
- Stage 1 synchronises the host after every launch (gpu_stage1.cu:671) and does not overlap with CPU work. Its input s_bits is copied once (not in chunks; TODO.gpu item 3).
- BSGS jump (s2_jump, gpu_stage2.cu:436-478) runs GMP ladders on the host for every curve when k0 > 16386.
- Poly stage 2 does a host round trip per batch: the values are copied to the host and gcd'd per curve (gpu_s2poly.cu ~l.340-365); the root inversions also go through the host (design doc).
- BSGS stage 2 is silently on the CPU when the planned shape has no s2 kernel (cudawrapper.c:448-453). In practice that is a wide shape (TPI 64/128) with L < 7; gpu_kernels.h:47-50 and gpu_kset.cuh wide fill. Solo and distributed shapes always have one.
- Memory model in s2p_mem is an estimate (gpu_s2poly.cu:126-139); the fit also depends on cudaMemGetInfo at run time.

Stale or inconsistent docs (not fixed; "do not modify other files"):
- README.gpu:143-150 and TODO.gpu: the -gpucurves rule "multiple of the number of multiprocessors" is out of date; the code rounds to 32 (cudacommon.cu:80-84, ecm-gpu.h:11).
- TODO.gpu (last reviewed 2022, written for CGBN): "Big improvements" item 1 (automatic TPB/gpucurves tuning) is done for stage 1 by the planner (commit 47c44fb, gpu_stage1.cu:280-430). Its "tried and rejected" list refers to CGBN code.
- gpu_dev/poly_stage2_design.md:96-100 says the poly stage 2 is opt-in (-gpupoly); commit ded7971 made it the default with -gpu (main.c:1167).
- README.gpu:159-165 says the NTT stage 1 is used above 24572 bits and only kernel above 98300; consistent with gpu_stage1.cu:305-343.

## 11. What I did not check

- Nothing was compiled or run; no GPU was used. Performance numbers are from the design doc (A10) and were not re-measured.
- gpu_roots.cu, gpu_rns.cu and gpu_ntt.cu were only sampled (structure, constants, dispatch); the inner kernels were not traced line by line.
- The exact stage-2 NTT-path behaviour and the Dickson/x^S choice in ecm.c were not traced.
- GMPECM_ROOTS_NR, GMPECM_ROOTS_FILL and GMPECM_ROOTS_ZSHAPE are not explained here.
