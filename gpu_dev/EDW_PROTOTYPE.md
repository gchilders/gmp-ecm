# Twisted Edwards stage 1 on the GPU: speed prototype against the -param 2 ladder

Question (gates the decision in gpu_dev/curves/REPORT.md). How fast would a
stage-1 kernel for twisted Edwards curves run, per scalar bit and per curve,
compared with the production `-param 2` Montgomery ladder (the -gpu default)
and the `-param 3` ladder, at the limb counts the bench sizes use? The
thresholds: a time per bit <= 0.93x param 2 justifies the full
implementation, <= 0.987x gives +5 % factors/hour (T6 family), and > 1.055x
loses.

**Update (production kernels, gpu_dev/PERF_LOG.md entry F-K):** the
L >= 27 addition slowdown of section 5 is instruction fetch (ncu: warps
stalled on "no instruction", 8x the instruction-path L2 traffic of L 22);
a rolled loop from L 23 fixes it: L 27 / 29 / 32 now 0.84 / 0.83 / 0.85 of
-param 2, size-weighted 0.835 (production path, table build included).
The kernels below now live in gpu_edw_kernel.cuh.

**Answer (measured, RTX 3070, same binary, same curve count, back to back).**

| L (bench size) | best kernel | stage-1 time vs p2 | vs p3 |
|---|---|---|---|
| 7 (c60) | a=-1, affine table, w=12 | 0.844 | 0.944 |
| 11 (c100) | same | 0.843 | 0.954 |
| 17 (c155) | same | 0.833 | 0.941 |
| 21 (c200) | same | **0.803** | 0.917 |
| 22 | same | 0.817 | 0.926 |
| 27 (c250) | same | **0.926** | 1.045 |
| 29 (c270) | same | 0.918 | 1.049 |
| 32 (c300) | same | 0.913 | 1.049 |
| size-weighted (bench weights) | | **0.874** | |

The a = 1 kernel (needed for Z/12 and Z/2xZ/8) is 1-2.5 % slower: 0.841 to
0.946, size-weighted 0.888. Plugged into the factors-per-hour model of
curves/REPORT.md table D, these give **x1.142 for T6 (Z/6, a=-1)**, x1.150
for T2x4h, x1.129 for E12 and x1.138 for E2x8. The M-count model had
predicted x1.155 / x1.173 for T6 at w = 8 / 10.

**Verdict.** The prototype clears the "justifies the full implementation"
bar (<= 0.93) at every size. At L <= 22 it clears it by a wide margin
(0.80-0.84, better than the 0.86-0.88 the multiply counts predicted). At
L = 27-32 the margin is thin (0.913-0.926), because there the table
addition runs at only ~40 % of the multiply roofline (section 5). That
inefficiency is not explained. If it were fixed, those sizes would drop to
about 0.83 and f/h would reach about x1.185 (a projection, not a
measurement). Even as measured, stage 1 is far from the break-even
threshold (1.055) and from the +5 % threshold (0.987).

Correctness: at B1 = 1e4 (14447-bit s), the final point of 6 curves per
configuration equals a host GMP affine Edwards scalar multiplication. This
covers all 8 limb counts x 4 windows x {a=-1, a=1} x {extended, affine}:
768/768 curves equal (`edw_results/check_*.out`; checked again on the
committed source).

## 1. What was built

`gpu_dev/edw_bench.cu` is one standalone binary per L. It contains the
Edwards kernels, the production ladders (`gpu_stage1_kernel<L, true, 12>`
with `kc.param = 2` and a full-size d per curve; `<L, true, 3>` for param 3),
and a GMP reference. Build and run lines are in its header.

* **Curves.** Random x, y mod N, with d = (a x^2 + y^2 - 1) / (x^2 y^2).
  N is a random prime of 32L - 4 bits, so that the reference's inversions
  never fail.
* **Scalar.** s = libecm's `compute_s (B1)`, the batch product that GPU stage
  1 uses, linked from `.libs/libecm.a`. It is recoded once on the host into a
  width-w NAF: odd digits, |d| < 2^(w-1), and at least w - 1 zeros between
  nonzero digits. The recoding is checked to sum back to s. The digit stream
  is shared by all curves (one 32-bit op word: doublings before the
  addition, sign, table index), so every branch is warp-uniform. The stream
  has 1 addition per 7.0 / 9.0 / 11.0 / 13.0 bits for w = 6 / 8 / 10 / 12.
* **Table.** The 2^(w-2) odd multiples P, 3P, ... are built on the GPU, one
  thread per curve: 2P, then P_(j+1) = P_j + 2P. They are stored
  curve-interleaved, so each warp load is 128 coalesced bytes. The stored
  form makes the addition cheapest:
  * a = -1: extended (Y-X, Y+X, 2dT, 2Z); affine (y-x, y+x, 2dxy).
  * a = 1: extended (X, Y, dT, Z); affine (x, y, dxy).

  For the affine form the GPU writes X, Y, Z, and the host normalises them
  with a per-curve Montgomery-trick inversion (OpenMP). Section 6 estimates
  what that step would cost on the GPU.
* **Kernel (solo, one thread per curve).** State X, Y, Z (T only when
  needed) is held in registers. N, 2N and 4N are passed by value in the
  kernel parameters (constant bank), as stage 1 does. The arithmetic is
  gm_mul / gm_sqr of gpu_mont.cuh, which dispatch to gm_mul_eo / gm_sqr_eo
  for even L and gm_mul_eox / gm_sqr_eox for odd L, in the same lazy
  representation (R >= 16N, no reduction below N). Each addition loads its
  table point from global memory. The doubling is one code copy with a
  uniform `if (wantT)` for its T product.
* **Launch pacing.** Each launch processes a fixed slice of the digit stream
  of about 1024 doublings, and the ladders process 1024 bits per launch, as
  stage 1 does in steady state. State is loaded and stored per launch.
* **Timing.** Each timed run covers a prefix of the real s(3e6) stream from
  the top, sized to about 400 ms of ladder time: 34606 bits at L = 7 down to
  5608 at L = 32. The ladders run on the same bits of s.
  * Every Edwards configuration is timed 3 times, alternating with 3 param-2
    ladder runs ("p2adj"); the ratio uses the two medians.
  * p3 and p2 are also timed 3 times at the start and at the end of each L's
    session; that is the "p3/p2" column.
  * Curve count: the production param-2 kernel's full-GPU count
    (blocks/SM x 46 x 128): 35328 at L = 7, 23552 at L = 11, 11776 above.
    These are the counts of `bench/results/final_defaults.tsv`, for every
    kernel.
* **Extra rates per kernel.** A doubling-only stream; a stream of "1 doubling
  with T + 1 addition" (random digits), from which the addition cost
  including the T product follows; an additions-only stream; and the
  in-register product and squaring rate (`edw_mulrate`: two numbers in
  registers, products back to back, GPU-wide). That last rate is the
  multiply roofline used below. At L = 21 it is 95 % of the IMAD.WIDE peak
  (875 IMAD.WIDE per product, 32 per SM per clock).

Compile-time variants kept in the source for the record (all default off):
`EDW_PREFETCH` (entry to shared memory with cp.async during the doublings),
`EDW_TABTEST` (diagnostic, wrong results: the table loads hit L1),
`EDW_TPB` / `EDW_SYNC` (256-thread blocks, `__syncthreads()` per op),
`EDW_MINB` (register cap).

## 2. Formulas and operation counts

M = full product (gm_mul), S = squaring (gm_sqr). Measured S/M is 0.76-0.81
(0.80 at L = 11, 0.77 at L = 21, 0.76 at L = 32). "lin" counts the L-limb
add, sub and dbl operations. Sources: Hisil-Wong-Carter-Dawson 2008
(EFD dbl-2008-hwcd, add-2008-hwcd, add-2008-hwcd-3) and Bernstein-Birkner-
Joye-Lange-Peters (dbl-2008-bbjlp = dbl-2008-hwcd without T). For the
doubling, no cheaper published formula exists for a generic d: 3M+4S is the
EFD minimum for projective twisted Edwards.

| operation | formula | products | lin |
|---|---|---|---|
| doubling (a=-1 and a=1), projective in, projective out | A=X^2, B=Y^2, C=2Z^2, E=(X+Y)^2-A-B, G=B+aA, F=G-C, H=aA-B; X3=EF, Y3=GH, Z3=FG | **3M + 4S** | 7 |
| + T3 = EH (only in the doubling before an addition) | | +1M | |
| addition a=-1, extended entry (add-2008-hwcd-3, k=2d) | A=(Y1-X1)(Y2-X2), B=(Y1+X1)(Y2+X2), C=T1 kT2, D=Z1 2Z2, E=B-A, F=D-C, G=D+C, H=B+A; X3=EF, Y3=GH, Z3=FG (no T3: a doubling always follows) | 7M | 6 |
| addition a=-1, affine entry (mixed) | D = 2Z1 | 6M | 7 |
| addition a=1, extended (add-2008-hwcd, unified, dT2 stored) | A=X1X2, B=Y1Y2, P=(X1+Y1)(X2+Y2), C=T1 dT2, D=Z1Z2, E=P-A-B, H=B-A, F=D-C, G=D+C; X3=EF, Y3=GH, Z3=FG | 8M | 7 |
| addition a=1, affine (mixed) | D = Z1 | 7M | 7 |
| negative digit | a=-1: swap Y-X / Y+X and swap F, G; a=1: X2 -> -X2, T2 -> -T2 folded into the signs of A, C and X2+Y2 (uniform branch) | 0 | 0 |
| table build per entry | P_(j+1) = P_j + 2P with T3 (extended addition, 2P in stored form) + kT for the stored form | a=-1 9M, a=1 10M | ~8 |

Per scalar bit, then: 3M + 4S + (addition + 1M) / (w + 1). For a=-1 affine
that is 3M + 4S + 7M/13 at w = 12, i.e. 6.66 M-eq/bit at S = 0.78M,
against the -param 2 ladder's 5M + 4S = 8.12 (ratio 0.82; with the measured
S/M at L = 21 it is 0.81). In the a = -1 doubling, F and H are both computed
negated (F' = C - G, H' = A + B). That negates all four outputs, which is
the same projective point, and it saves the 4N subtraction the a = 1 form
needs.

## 3. Value bounds (gpu_dev/edw_bounds.py)

The rules are those of gpu_dev/ladder_bounds.py:
* product < xy/16 + 1 (units of N, R >= 16N); the multiplicand must stay
  below 15N (gm_mul_eo's partial sums stay below a + N);
* squaring input < 4N (gm_sqr_eo/eox double the input);
* sums < 16N;
* gm_sub (a, b, m2) needs b <= m2 and returns < max(a, m2).

The script iterates the table build and any doubling/addition sequence to a
fixed point and asserts every constraint. It passes with m2 = 2N
everywhere, except the a = 1 doubling's F = G - C (C = 2Z^2 < 2.5N), which
uses m2 = 4N (a third constant, N4, in the kernel parameters).

| | table entries | loop state X, Y, Z | doubling's T |
|---|---|---|---|
| a=-1 extended | Y-X < 2.00, Y+X < 2.68, 2dT < 1.08, 2Z < 2.66 | < 1.29, 1.40, 1.33 | < 1.28 |
| a=-1 affine | all < 1 (host) | < 1.46, 1.53, 1.85 | < 1.28 |
| a=+1 extended | X < 1.44, Y < 1.31, dT < 1.09, Z < 1.31 | < 1.50, 1.31, 1.56 | < 1.25 |
| a=+1 affine | all < 1 | < 1.51, 1.36, 1.56 | < 1.25 |

The largest sum is 3.4N, the largest squaring input (X+Y) is < 3.4N, and no
conditional subtraction against N is needed anywhere.

## 4. Results per (L, w)

The raw outputs are `edw_results/bench_L.out`; `python3 gpu_dev/edw_fph.py
gpu_dev/edw_results/bench_*.out` regenerates every table below
(`edw_results/fph.md`).

**Rates.** All times are ns per curve-bit (or per curve-operation), GPU-wide,
at the production curve count.

| L | p2 ladder | p3 ladder | p3/p2 | in-register M, S | doubling (3M+4S) | addition incl. T, a=-1 ext / aff | a=+1 ext / aff | table build w=12, a=-1 aff (ns/curve) |
|---|---|---|---|---|---|---|---|---|
| 7 | 0.3273 | 0.2924 | 0.893 | 0.0385, 0.0313 | 0.254 | 0.351 / 0.304 | 0.389 / 0.347 | 347 |
| 11 | 0.7696 | 0.6800 | 0.884 | 0.0909, 0.0731 | 0.593 | 0.822 / 0.730 | 0.908 / 0.813 | 770 |
| 17 | 1.7486 | 1.5478 | 0.885 | 0.2132, 0.1646 | 1.333 | 2.127 / 1.653 | 2.293 / 1.880 | 1777 |
| 21 | 2.7092 | 2.3718 | 0.876 | 0.3238, 0.2489 | 2.000 | 4.315 / 2.483 | 4.169 / 2.843 | 4683 |
| 22 | 2.9328 | 2.5863 | 0.882 | 0.3489, 0.2705 | 2.198 | 5.625 / 2.718 | 5.910 / 3.014 | 5620 |
| 27 | 4.3567 | 3.8603 | 0.886 | 0.5287, 0.4057 | 3.317 | 10.30 / 8.877 | 11.69 / 10.12 | 9106 |
| 29 | 5.0540 | 4.4228 | 0.875 | 0.6014, 0.4667 | 3.814 | 11.82 / 10.59 | 12.83 / 12.02 | 10448 |
| 32 | 6.1546 | 5.3570 | 0.870 | 0.7349, 0.5590 | 4.692 | 13.59 / 12.40 | 15.80 / 14.26 | 12015 |

The p2 and p3 values are medians of 54 (p2, all runs of the session) and 6
runs. Doubling rates of the other three kernels are within 2 % of the a=-1
affine one, except a=+1 extended at L = 29 (+5 %); full lines are in
bench_L.out. Ratio checks: p3/p2 = 0.87-0.89
here, against 1/1.106-1.136 = 0.88-0.90 in entry D's whole-program bench.

**Stage-1 time per bit.** Each cell gives ns: ratio vs p2 (adjacent) / ratio
vs p3.

| L | kernel | w=6 | w=8 | w=10 | w=12 |
|---|---|---|---|---|---|
| 7 | a=-1 ext | 0.303: 0.925 / 1.036 | 0.292: 0.893 / 1.000 | 0.286: 0.873 / 0.977 | 0.280: 0.858 / 0.960 |
| 7 | a=-1 aff | 0.297: 0.903 / 1.011 | 0.287: 0.872 / 0.977 | 0.280: 0.855 / 0.957 | 0.275: **0.844** / 0.944 |
| 7 | a=+1 ext | 0.314: 0.952 / 1.066 | 0.301: 0.917 / 1.027 | 0.292: 0.892 / 0.998 | 0.287: 0.878 / 0.983 |
| 7 | a=+1 aff | 0.308: 0.933 / 1.045 | 0.296: 0.901 / 1.009 | 0.289: 0.882 / 0.988 | 0.283: 0.866 / 0.969 |
| 11 | a=-1 ext | 0.708: 0.919 / 1.040 | 0.682: 0.886 / 1.003 | 0.661: 0.863 / 0.977 | 0.650: 0.851 / 0.963 |
| 11 | a=-1 aff | 0.695: 0.903 / 1.022 | 0.673: 0.875 / 0.990 | 0.658: 0.855 / 0.968 | 0.644: **0.843** / 0.954 |
| 11 | a=+1 ext | 0.717: 0.927 / 1.049 | 0.685: 0.890 / 1.007 | 0.667: 0.867 / 0.981 | 0.655: 0.851 / 0.964 |
| 11 | a=+1 aff | 0.704: 0.910 / 1.030 | 0.674: 0.876 / 0.991 | 0.658: 0.856 / 0.968 | 0.647: 0.841 / 0.951 |
| 17 | a=-1 ext | 1.586: 0.912 / 1.030 | 1.529: 0.879 / 0.993 | 1.490: 0.856 / 0.968 | 1.467: 0.844 / 0.953 |
| 17 | a=-1 aff | 1.567: 0.893 / 1.008 | 1.505: 0.866 / 0.978 | 1.472: 0.846 / 0.956 | 1.449: **0.833** / 0.941 |
| 17 | a=+1 ext | 1.635: 0.932 / 1.053 | 1.571: 0.897 / 1.013 | 1.516: 0.871 / 0.985 | 1.488: 0.855 / 0.966 |
| 17 | a=+1 aff | 1.604: 0.915 / 1.034 | 1.545: 0.881 / 0.996 | 1.497: 0.860 / 0.972 | 1.476: 0.843 / 0.953 |
| 21 | a=-1 ext | 2.614: 0.967 / 1.105 | 2.506: 0.927 / 1.058 | 2.417: 0.893 / 1.020 | 2.354: 0.871 / 0.995 |
| 21 | a=-1 aff | 2.341: 0.861 / 0.984 | 2.266: 0.834 / 0.953 | 2.205: 0.816 / 0.932 | 2.171: **0.803** / 0.917 |
| 21 | a=+1 ext | 2.599: 0.957 / 1.093 | 2.487: 0.916 / 1.046 | 2.399: 0.887 / 1.013 | 2.336: 0.864 / 0.987 |
| 21 | a=+1 aff | 2.404: 0.883 / 1.009 | 2.310: 0.850 / 0.971 | 2.253: 0.830 / 0.948 | 2.204: 0.815 / 0.931 |
| 22 | a=-1 ext | 2.999: 1.023 / 1.160 | 2.864: 0.976 / 1.107 | 2.741: 0.935 / 1.060 | 2.660: 0.909 / 1.030 |
| 22 | a=-1 aff | 2.565: 0.874 / 0.991 | 2.484: 0.847 / 0.961 | 2.430: 0.828 / 0.939 | 2.395: **0.817** / 0.926 |
| 22 | a=+1 ext | 3.055: 1.041 / 1.181 | 2.896: 0.987 / 1.119 | 2.774: 0.945 / 1.072 | 2.686: 0.916 / 1.039 |
| 22 | a=+1 aff | 2.637: 0.893 / 1.013 | 2.533: 0.864 / 0.979 | 2.470: 0.842 / 0.955 | 2.427: 0.827 / 0.938 |
| 27 | a=-1 ext | 4.772: 1.095 / 1.236 | 4.448: 1.020 / 1.151 | 4.220: 0.973 / 1.098 | 4.081: 0.941 / 1.062 |
| 27 | a=-1 aff | 4.580: 1.050 / 1.185 | 4.338: 0.996 / 1.124 | 4.138: 0.955 / 1.078 | 4.012: **0.926** / 1.045 |
| 27 | a=+1 ext | 4.990: 1.145 / 1.292 | 4.621: 1.060 / 1.196 | 4.373: 1.003 / 1.132 | 4.205: 0.970 / 1.094 |
| 27 | a=+1 aff | 4.765: 1.092 / 1.232 | 4.455: 1.022 / 1.153 | 4.247: 0.975 / 1.100 | 4.103: 0.946 / 1.068 |
| 29 | a=-1 ext | 5.504: 1.094 / 1.250 | 5.138: 1.021 / 1.166 | 4.889: 0.971 / 1.109 | 4.718: 0.938 / 1.071 |
| 29 | a=-1 aff | 5.325: 1.047 / 1.196 | 4.978: 0.989 / 1.130 | 4.764: 0.943 / 1.077 | 4.622: **0.918** / 1.049 |
| 29 | a=+1 ext | 5.715: 1.126 / 1.286 | 5.281: 1.048 / 1.198 | 5.005: 0.990 / 1.131 | 4.829: 0.958 / 1.095 |
| 29 | a=+1 aff | 5.500: 1.084 / 1.238 | 5.132: 1.012 / 1.156 | 4.862: 0.962 / 1.099 | 4.695: 0.933 / 1.066 |
| 32 | a=-1 ext | 6.540: 1.043 / 1.199 | 6.125: 0.995 / 1.143 | 5.834: 0.948 / 1.090 | 5.646: 0.918 / 1.054 |
| 32 | a=-1 aff | 6.405: 1.022 / 1.174 | 6.044: 0.983 / 1.129 | 5.780: 0.940 / 1.080 | 5.606: **0.913** / 1.049 |
| 32 | a=+1 ext | 6.859: 1.107 / 1.272 | 6.350: 1.032 / 1.185 | 6.016: 0.977 / 1.123 | 5.805: 0.943 / 1.083 |
| 32 | a=+1 aff | 6.694: 1.080 / 1.241 | 6.224: 1.011 / 1.161 | 5.915: 0.962 / 1.105 | 5.713: 0.929 / 1.067 |

**Totals with the table build.** The per-curve cost is ns/bit x bits(B1) +
build (+ the estimated GPU normalisation for affine tables, section 6).
bits(s(B1)) = 4.33 M / 15.9 M / 159 M at B1 = 3e6 / 11e6 / 110e6. The build
is at most 0.11 % of stage 1 at B1 = 3e6. So the ratio vs p2 including the
build differs from the per-bit ratio by at most 0.0006 at 3e6 and less at
11e6 and 110e6, and **w = 12 is the best window at every L and every B1**
(edw_results/fph.md lists all of them). Examples: L = 32, a=-1 affine,
w = 12: 0.9143 / 0.9137 / 0.9134 at 3e6 / 11e6 / 110e6. L = 21: 0.8039 /
0.8033 / 0.8031.

## 5. Throughput against the multiply roofline

The roofline is the in-register product/squaring rate at the same curve
count. A kernel's efficiency is its products at that rate divided by its
measured time per bit.

| L | p2 ladder (5M+4S) | p3 ladder | Edwards a=-1 aff w=12 | Edwards a=-1 ext w=12 | doubling alone | addition incl. T (aff), alternating with doublings |
|---|---|---|---|---|---|---|
| 7 | 97.1 % | 97.4 % | 95.0 % | 94.3 % | 94.6 % | 88.6 % |
| 11 | 97.1 % | 97.7 % | 95.4 % | 95.5 % | 95.3 % | 87.1 % |
| 17 | 98.6 % | 98.4 % | 97.5 % | 97.4 % | 97.3 % | 90.3 % |
| 21 | 96.5 % | 97.2 % | 98.6 % | 92.0 % | 98.3 % | 91.3 % (ext 60.0 %) |
| 22 | 96.4 % | 96.4 % | 96.7 % | 88.1 % | 96.9 % | 89.9 % (ext 49.6 %) |
| 27 | 97.9 % | 97.3 % | **87.0 %** | 86.6 % | 96.7 % | **41.7 %** |
| 29 | 96.4 % | 97.1 % | 86.4 % | 85.6 % | 96.3 % | 39.7 % |
| 32 | 96.0 % | 97.0 % | 86.2 % | 86.6 % | 94.7 % | 41.5 % |

* **The doubling runs at 95-99 % of the roofline at every L, as close as the
  ladders do.** Doublings are 88-94 % of the products, so up to L = 22 the
  Edwards kernel is as close to the roofline as the ladder: 95-99 % with
  affine entries, against the ladder's 96-99 %. The ratio beats the M-count
  prediction because the 4 squarings per bit cost 0.77 M each, and the
  -param 2 ladder needs 5M+4S per bit where the Edwards loop needs
  3M + 4S + 7M/13.
* **Registers and spills** (ptxas). The Edwards loop needs X, Y, Z, T plus
  three to four temporaries and the product accumulators:
  * L = 7 / 11 / 17 / 21 / 22: 92-96 / 126-140 / 202-206 / 240-246 / 250-254
    registers, no spills;
  * L = 27 / 29 / 32: 255 registers, with spill stores of 148-272 /
    224-368 / 372-696 B (the ladders: 8-24 / 124-192 / 156-228 B).

  Blocks per SM are as for the ladder (2 from L = 17), except a=-1 at
  L = 11, which takes 3 blocks at ptxas's choice (140 regs). With
  `EDW_MINB=4` (128 regs, no spills) it takes 4 blocks and runs 1 % faster
  (w = 12 aff 0.834 instead of 0.843); a cap of 3 blocks at L = 17
  (168 regs, 48-88 B spills) is 5 % slower. So only L = 11 would take a
  cap, as in entry C2.
* **Table loads, L = 17-22, extended entries.** The addition with 4-number
  entries falls to 50-80 % of the roofline, while the 3-number affine entries
  stay at ~90 %. Additions alone (no doublings in between) run at 93 % for
  both forms. With half the curves (1 block/SM) the extended form returns to
  88 %. The loads are exposed: at 2 warps per scheduler there is nothing to
  overlap them with, and every warp of the GPU fetches the same entry index
  at the same time, about 4 MB per addition step for the whole batch at
  L = 21. Affine entries avoid most of it, and they are cheaper anyway, so
  this does not affect the choice.
* **The open problem: L >= 27.** There the addition runs at ~40 % of the
  roofline for both entry forms and both a. The doubling stays at 95-97 %.
  This costs ~0.07-0.08 of the ratio at L = 27-32.
  * **Ruled out, by measurement (all at L = 27):**
    * table traffic: with `EDW_TABTEST` every load hits L1, and the
      addition is still at 42 %;
    * extra instructions: the addition's instruction mix is 83 % IMAD, 1 %
      MOV, 81 LDG and 17 LDL, i.e. what its 6 products need;
    * spills: 56 spill instructions in the whole kernel;
    * warp drift: one 256-thread block per SM with `__syncthreads()` at
      every op runs at 41 %;
    * the cp.async prefetch of the entry into shared memory (`EDW_PREFETCH`,
      no gain at L = 21 or 27; the extended form then loses a block).
  * **What does change it:** the number of warps. At 5888 curves (1 block,
    4 warps per SM) the addition runs at 87-90 % (additions alone 90-92 %).
  * **Leading hypothesis (not proven; ncu has no counter access here):**
    instruction fetch. At L = 27 the Edwards loop is 385 KB of SASS (doubling
    210 KB, addition 175 KB), against 170 KB for the -param 2 ladder at
    L = 32. Two warps per scheduler may then stall on instruction fetch in
    the addition.
  * **What would test it in the full implementation:** shrink the code. The
    doubling and the addition share the output stage (E, F, G, H ->
    X3 = EF, Y3 = GH, Z3 = FG, T3 = EH), so one code copy of those 4 products
    would save 4 of the loop's 15 products of code. Alternatively, run the
    two halves of an addition as separate rolled passes.
  * **Projection.** If the L >= 27 addition reached 90 % like the smaller L,
    L = 27 / 29 / 32 would run at about 0.83 of p2. Then the size-weighted
    ratio would be 0.832 instead of 0.874, and T6's factors/hour x1.185
    instead of x1.142 (`edw_fph.py --fix 0.9`, `edw_results/fph_fix90.md`;
    this is a projection, not a measurement).

## 6. Table memory, batch size, batched inversion

Table size per curve is 2^(w-2) x {4, 3} x L x 4 bytes. At w = 12 that is
12 KB x L for affine entries (16 KB x L extended):

| L | w=12 aff / ext per curve | batch at the production count, aff / ext | curves that fit in 7.5 GB (aff, w=12) |
|---|---|---|---|
| 7 | 84 / 112 KB | 3.0 / 4.1 GB (35328 curves) | 87 K |
| 11 | 132 / 176 KB | 3.2 / 4.2 GB (23552) | 55 K |
| 17 | 204 / 272 KB | 2.5 / 3.3 GB (11776) | 36 K |
| 21 | 252 / 336 KB | 3.0 / 4.0 GB | 29 K |
| 27 | 324 / 432 KB | 3.9 / 5.2 GB | 23 K |
| 32 | 384 / 512 KB | 4.6 / 6.2 GB | 19 K |

w = 10 needs a quarter of that and w = 8 a sixteenth. The full batch fits in
8 GB at every L for w <= 12, and it is freed before stage 2.
* **w = 14 (not measured).** It would need 4x the memory (18 GB at L = 32,
  9.9 GB at L = 17), so it does not fit a full-occupancy batch from L = 17
  up. It would save about 1/13 - 1/15 = 0.010 additions per bit, which is
  about 1 % at L <= 22.
* **Affine normalisation on the GPU (estimate).** S5-0 measured the roots'
  GPU batched inversion (Montgomery's trick as a product tree, one host
  inversion per sub-batch) at 0.56 ms per curve for 131072 elements at 1 x
  22, i.e. 4.27 ns per element. Scaled by (L/22)^2 and with 4 products per
  entry for x, y, xy and kxy, that is 2.0 / 12.3 us per curve at L = 7 / 32
  for w = 12. The prototype did this step on the host (10-16 s per w = 12
  table, excluded from the timings). Build plus estimated normalisation is
  1-24 us per curve, 0.08-0.11 % of stage 1 at B1 = 3e6, and 0.03 % or less
  at 11e6. The totals of section 4 and the f/h figures include it.

## 7. Sensitivity

* **Affine against extended.** Affine is better at every L and w: 1 product
  fewer per addition, one number fewer to load, and no exposed loads at
  L = 17-22. It wins by 0.7-1.3 points at L <= 17, 6.8 points at L = 21 and
  9 points at L = 22 (w = 12), and by 0.5-2 points at L >= 27. The
  inversion costs 0.1 % or less.
* **a = -1 against a = 1** (+1M per addition): a=1 is 0-2.2 points slower at
  w = 12 with affine entries (L = 11 equal, L = 27 2.0, L = 32 1.6),
  size-weighted 0.888 against 0.874. With extended entries the gap is 1-3
  points.
* **Window.** Each step w -> w+2 gains 1.1-5.5 points (w = 6 -> 12 gains 6-13
  points). At w = 8, the M-count study's main case, the ratio is 0.83-0.88
  with affine entries at L <= 22 but 0.98-1.0 at L >= 27, which would fail the 0.93 bar there.
* **Run-to-run noise.** The adjacent p2 medians within a session spread
  by up to ~2 % (6.14-6.27 at L = 32, 2.70-2.72 at L = 21). In entry A's experience,
  between sessions the whole GPU drifts by up to 2-3 %, which cancels in the
  ratios because they are taken back to back.

## 8. Factors per hour (curves/REPORT.md table D, with measured costs)

`gpu_dev/edw_fph.py` is breakeven.py's model: the final_defaults.tsv s1/s2
split per cell, p_f/p_P2 from C_targets.tsv (c from part A), and the bench
weights. It uses the measured stage-1 cost ratio of the limb count each size
runs on (c60 L7, c100 L11, c155 L17, c200 L21, c250 L27, c270 L29, c300 L32)
at the best w per cell, including build and normalisation.

| family | kernel | **f/h vs param 2** | per level 3e6 / 11e6 / 43e6 / 110e6 / 260e6 | if the L>=27 addition were fixed (projection) |
|---|---|---|---|---|
| T6 (Z/6, a=-1) | a=-1 affine, w=12 | **x1.142** | 1.129 / 1.137 / 1.143 / 1.149 / 1.149 | x1.185 |
| T6 | a=-1 affine, w=10 | x1.124 | | x1.174 |
| T6 | a=-1 extended, w=12 | x1.121 | | |
| T2x4h (no family with points) | a=-1 affine, w=12 | x1.150 | | |
| E2x8 (Z/2xZ/8, a=1) | a=1 affine, w=12 | x1.138 | | x1.183 |
| E12 (Z/12, a=1) | a=1 affine, w=12 | x1.129 | | x1.173 |
| param-2 smoothness (speed alone) | a=-1 affine, w=12 | x1.098 | | x1.140 |

The M-count model of REPORT.md had T6 at x1.155 (w = 8) / x1.173 (w = 10),
and x1.126 / x1.140 with its 80 % derating. The measured kernel lands at
x1.142: within the derated band and below the un-derated figure, because
of the L >= 27 addition. The smoothness side carries REPORT.md's uncertainty
(+-0.2 points statistical, up to +-0.5 model), and GMP-ECM's probability
model has no correction for these families, which still needs its own
validation (REPORT.md).

## 9. What the full implementation still needs (and what could move the speed)

| item | estimate of the effect |
|---|---|
| curve generation (T6: k Q on the rank-1 curve mod N, Starfish Thm 5.4; 32-bit k), on the host, threaded | ~60 affine ops with inversions per curve: about 0.2 ms per curve on one core at L = 32, ~0.05 % of stage 1 at 3e6 with 16 threads, overlappable with the previous batch; a non-invertible step is a factor (report it as stage 1 does) |
| GPU batched inversion for the affine table (or the existing roots kernel's tree) | ~0.1 % at 3e6 (section 6); a host round trip per batch |
| fixing the L >= 27 addition (code size / instruction fetch, section 5) | worth 0.07-0.08 of the stage-1 ratio at c250-c300, +4 points of f/h; unknown effort, may not be fixable |
| register cap for L = 11 (`__launch_bounds__ (128, 4)`) | +1 % at c100 |
| conversion for stage 2: Edwards (x, y) -> Montgomery A = 2(a+d)/(a-d), x_M = (1+y)/(1-y) (one batched inversion per batch); the poly stage 2 takes A and x as today | negligible; stage 2 unchanged |
| exceptional cases: the a=-1 law (hwcd-3) and the a=1 unified law fail only when the summands differ, mod p, by a point of order 2 or 4 or a point at infinity; the summands are multiples of P, so this has probability ~1/p per addition | correctness only: a failure gives a wrong point and silently loses p (as in S5-4's note); a final Z = 0 mod p is caught by the final inversion |
| the 2-part of s: wNAF handles it as trailing doublings | none |
| -save / -resume (state is (X:Y:Z), not x alone; resume needs y or a re-derivation) | format work, no speed effect |
| planner: time the Edwards kernels like the ladders (shape, L or L+1) | none expected; here L = 21 beats L = 22 |
| compile time: 4 kernels per L (a = +-1 only needs the families used; affine only) | one or two kernels per L, ~+20-25 % kernel-set compile time like entry D |
| larger w on bigger GPUs, or w = 14 with a smaller batch | ~+1 % |
| GMP-ECM's probability model has no correction for the Edwards families | the f/h gain rests on curves/REPORT.md's model and must be validated (planted factors) |

## 10. Not done, uncertain

* The L >= 27 addition slowdown is measured and bounded but not explained
  (section 5); with no counter access, the instruction-fetch explanation is
  a hypothesis.
* The table normalisation ran on the host; its GPU cost is an estimate
  scaled from S5-0 (section 6). Its effect on the ratios is at most 0.001.
* Timings use a ~7-35 kbit prefix of s(3e6), not whole stage-1 runs. Stage 1
  is linear in bits (Benchmark definition), and the digit density of the
  prefix (1 per 13.0 bits at w = 12) equals the whole stream's.
* L = 7 was added (c60 needs it in the f/h model), and L = 22 is reported
  but not used (c200 runs on L = 21).
* The doubling's T is always computed in a separate product. Merging T into
  a "doubling-addition" formula, or using dedicated rather than unified a=1
  formulas, was not tried; for a = 1 that could save 1M per addition, about
  1-2 %.
* The sweep binaries predate the diagnostic switches and the additions-only
  rate in edw_bench.cu; with the defaults the kernels are the same code.
  The committed source was rebuilt for every L and re-checked (ALL OK,
  edw_results/check_*.out), and spot timings at L = 21 and 27 (w = 12)
  match the sweep within 0.2 %.
* Nothing in the existing source or build was changed. The files are
  gpu_dev/edw_bench.cu, edw_bounds.py, edw_fph.py, edw_results/ and this
  report.
