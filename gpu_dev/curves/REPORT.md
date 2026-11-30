# Curve families for GPU stage 1: how much smoother than -param 2?

CPU-only study (PARI/GP 2.17.1 point counting, GMP-ECM's own probability
model). The question: would a new twisted-Edwards stage-1 kernel with
large-torsion curves beat the current GPU default (-param 2) on factors per
hour, and by how much do those curves' group orders beat param 2's on
smoothness? Everything is reproducible with `./run.sh` (fixed seeds). The
data run took about 3.5 h on 16 threads. Raw records are in
`gpu_dev/bench/work/curves/raw` and are not committed. The tables are in
`results/`.

## Verdict

* **Smoothness alone.** The best families make a curve **+4.7 % (Z/2xZ/8
  a=1, and Z/2xZ/4 a=-1 with e=(g-1/g)/2)** or **+3.9-4.0 % (Z/12 a=1, Z/6
  a=-1, Suyama-11, Suyama-9/4)** more likely to find a 40-60 digit factor than
  a param-2 curve. These figures are level-weighted, at the GPU's B2 and
  Brent-Suyama settings. Statistical uncertainty is about ±0.2 points.
  Model-extrapolation uncertainty is about ±0.4 points: λ = 1.006 ± 0.042
  scales the gain. That is less than half of the stage-1 cost difference.
  **No family clears +5 % on smoothness alone.** The other a=-1 families are
  worse than param 2 per curve: Z/2xZ/4 generic −2.8 %, e=g² and Z/8 −1 %.
* **Best family overall.** Z/6 with a=-1 (Starfish Thm 5.4) is the best
  family that has an infinite, explicitly generated supply of curves with
  points: f/h **x1.155 (w=8) / x1.173 (w=10)** against param 2 by the M-count
  cost model. With the cost advantage derated to the 80 % that the
  param-2/param-3 stage-1 ratio actually realised, it is still x1.126 to
  x1.140. The Z/2xZ/4 a=-1 e=(g-1/g)/2 subfamily scores higher (x1.163 /
  x1.182), but it has no parametrisation with points: curves must be searched
  one by one (see "Caveats"). Z/2xZ/8 and Z/12 with a=1 score x1.142 to
  x1.172. **All of these clear +5 %**, but mostly because of the cheaper
  ladder (~14-16 % fewer M per bit): the curve choice adds about 4 points of
  that.
* **Break-even.** T6 needs a stage-1 time per bit ≤ 0.987 x param 2's to
  reach +5 %, and ≤ 1.055 x to break even (table D2). An a=-1 Edwards kernel
  at the M-count estimate (0.84-0.86 x) clears the bar comfortably. One that
  realises less than ~10 % of the M-count saving would not.
* **Cheap candidates in the existing Montgomery kernel (4) all lose.**
  Suyama-11, Suyama-9/4, and the Montgomery forms of the Z/12, Z/2xZ/8 and
  Z/6 a=-1 families have full-size A and x0, so they cost 4M+4S+2M = 9.12
  M-eq/bit (x1.123 of param 2). Their +4-5 % smoothness gives f/h **x0.954 to
  x0.962** (x0.967 to x0.982 with the cost derated). None comes from a source
  with a small x0. Z/2xZ/4, Z/8 and e=g² in the existing kernel are worse
  still (x0.89-0.91).

## What GMP-ECM's smoothness constants mean

`ecmprob (B1, B2, N, nr, S)` in rho.c evaluates Dickman/Brent-Suyama
probabilities for a number of size N / exp(δ), with δ =
ECM_EXTRA_SMOOTHNESS = 3.134 (rho.c:46-55). δ is the average "extra
log-size" that a Suyama group order sheds into small primes relative to a
random integer, in nats:

    α = Σ_ℓ (E[v_ℓ(#E)] − 1/(ℓ−1)) · ln ℓ

(the comment there quotes Kruppa's 2^3.323 · 3^1.687). `print_expcurves`
(ecm.c:1553) passes N = 10^(digits−0.5) / c, so c = exp(α_param − α_Suyama)
is a multiplicative correction on the effective size, and ln c is an
additive shift of α. The two constants come from Barbulescu-Bouvier's
Galois-theoretic averages of v2 and v3 only:

* param 1: c = 2^(1/3) / (3 · 3^(1/128)) = 0.41638. v2 is +1/3 (11/3 vs
  10/3), and v3 is −(1 + 1/128): the generic 87/128 vs Suyama's 27/16.
* param 3: c = 1 / (3 · 3^(1/128)) = 0.33048. v3 changes the same way and v2
  does not.

Param 2 gets 1.0, i.e. the same as Suyama. This study measures all three
(table A2): P1 0.4188, P3 0.3317, P2 0.9985 relative to P0. The Suyama
family's total α (ℓ ≤ 13 measured, ℓ ≥ 17 generic) is 3.147 against the
3.134 that rho.c uses. **The constants are confirmed.** Below, every family
gets c_f = exp(α_f − α_P2) in the same units, and the model is
`ecmprob (B1, B2, 10^(d−0.5)/c_f, dF²k, S)`, exactly as tlevel.py uses it
for params 1 and 3.

## Method

* **Primes.** Part A uses random primes of 30, 40 and 60 bits (2e5, 2e5 and
  1e5 primes). Part B uses primes uniform in [c/√2, c√2] with c =
  10^(d−0.5), for d = 20, 25, 30 (250k, 150k and 120k primes). Sample j uses
  `setrand(code*10^9 + j)`. Every family is evaluated on the same p_j, each
  with its own random curve index, so the comparisons are paired.
* **Curves.** Each family's curve is built mod p exactly as the source
  constructs it over Q, from a random index:
  * GMP-ECM sigma: 32-bit for params 0, 1 and 3, 64-bit for param 2, as
    `get_curve_from_random_parameter` does.
  * k·P with k a random 32-bit integer, on the source's rank-1 auxiliary
    curve. For Suyama-11 a random torsion translate is added.
  * g = i/j with |i| < 2^16 and 0 < j ≤ 2^16, for the subfamilies that are
    parametrised by a rational number.

  The curve is converted to Weierstrass form (Montgomery: Y² = X³ + AB X² +
  B² X; twisted Edwards via A = 2(a+d)/(a−d), B = 4/(a−d)). A Montgomery
  curve defined by (A, x0) is the twist that contains x0, B = x0³ + A x0² +
  x0, as GMP-ECM works on it.
* **Point counting.** `ellcard` (SEA, with PARI's seadata modular polynomials
  installed locally: 10x faster), then factoring over primes ≤ 2^20 plus a
  primality test of the cofactor. 6.8 M orders in part B and 8.0 M in part A
  (the part A valuations pool all six classes, 1.02 M per main family). Only
  one curve over the whole run was degenerate and was redrawn.
* **Success rule (part B).** Stage 1 removes ℓ^⌊log_ℓ B1⌋ for every ℓ ≤ B1.
  The curve succeeds if the remainder is 1, or is one prime q ≤ B2. B2 is
  GMP-ECM's default for that B1 (read from `ecm`), and Brent-Suyama is not
  counted. This is the group order, not the order of the starting point (see
  "Caveats").
* **Statistics.** Each family's success count is paired against param 2's,
  and the ratio's standard error comes from the delta method with the paired
  covariance.

## Generators (all verified: "Checks" below)

| id | family | construction (mod p) | source |
|---|---|---|---|
| P0 | Suyama, GMP-ECM param 0 | u=σ²−5, v=4σ, x0=u³/v³, A=(v−u)³(3u+v)/(4u³v)−2 | parametrizations.c `get_curve_from_param0` |
| P1 | param 1 | d=σ²/2^64, A=4d−2, x0=2 | `get_curve_from_param1` |
| P2 | param 2 | (x,y)=σ(−3,3) on y²=x³+36, x3=(3x+y+6)/(2(y−3)), A=−(3x3⁴+6x3²−1)/(4x3³), x0=2 | `get_curve_from_param2` |
| P3 | param 3 | d=σ/2^32, A=4d−2, x0=2 | `get_curve_from_param3` |
| E12 | Edwards a=1, Z/12 (Montgomery's family) | (s,t)=k(−2,−4) on T²=S³−12S, d=−(s−2)³(s+6)³(s²−12s−12)/(1024s²t²) | Bernstein-Birkner-Lange-Peters, "ECM using Edwards curves" (eecm-20111008), Thm 7.8 |
| E2x8 | Edwards a=1, Z/2xZ/8 (Atkin-Morain) | (s,t)=k(12,40) on T²=S³−8S−32, α=1/((t+25)/(s−9)+1), β=2α(4α+1)/(8α²−1), x8=2β−1, d=(2x8²−1)/x8⁴ | same, Thm 7.2/7.3 |
| T2x4 | a=−1, Z/2xZ/4, d=−e⁴ | (u,v)=k(36,−864/5) on V²=U³−11664U/25, e=(270u+25v+1944)/(30u−25v+1944) | Bernstein-Birkner-Lange, "Starfish on strike" (a1ecm-20100614), Thm 3.3 |
| T2x4g2 | Z/2xZ/4, subfamily e=g² | (x,y)=k(−3,9) on y²=x³−36x, t=(x+6)/(x−6), e=3(t²−1)/(8t) | Barbulescu-Bos-Bouvier-Kleinjung-Montgomery, arXiv:1202.4285 (BBBKM), Thm 3.7 + Cor 3.8 |
| T2x4h | Z/2xZ/4, subfamily e=(g−1/g)/2 (16 \| #E) | g=i/j random | BBBKM 3.4.2, Cor 3.5 (no infinite family with points) |
| T2x4q, T2x4r, T2x4e | Z/2xZ/4, e=g²/2, e=(2g²+2g+1)/(2g+1), e=g (part A only) | g=i/j random | BBBKM Table 3 (the second formula was read from garbled PDF text and confirmed by its 29/6) |
| T6 | a=−1, Z/6 (= Suyama-11 in disguise) | (u,v)=k(1/192,1/4608) on V²=U³−U²/2304−5U/221184+1/28311552, σ=(1−96u)/(96u), r=v/u², α=σ²−5, β=4σ, d=(β+α)³(β−3α)/(r(β−α))² | Starfish Thm 5.4 |
| T8 | a=−1, Z/8 | (r,s)=k(4,−16) on S²=R³+48R, u=2r/s, d=16u⁴/(4u⁴−1)² | Starfish Thm 4.4 |
| S11 | Montgomery, Suyama-11 | (u,v)=k(−6,30)[+(−12,0)] on v²=u³−u²−120u+432, σ=120/(u−24)+5, then Suyama | BBBKM 3.5.1 |
| S94 | Montgomery, Suyama-9/4 | (u,v)=k(−1,2) on v²=u³−5u, σ=u, then Suyama | BBBKM 3.5.3 |

GMP-ECM's torsions.c offers Z5, Z7, Z9, Z10, Z2xZ8 (Atkin-Morain, the same
curve as E2x8 in Montgomery form), Z3xZ3, Z3xZ6 and Z4xZ4, but no Z/12,
Z/2xZ/4 or Z/6 a=−1. Its CPU code was not reused: the formulas above are
short and E2x8 is the same family. Montgomery forms of the Edwards families
are birational to them (BBBKM Remark 3.1), so they have identical group
orders. "Montgomery Z/12 / Z/2xZ/4" in (4) therefore have E12's and T2x4's
smoothness, and only their cost differs.

**Checks** (results/check.txt):

* The A and x0 of params 0-3 equal what `ecm -v -v -param P -sigma S`
  printed: 12/12, mod a 116-digit prime.
* `elltors` over Q for three members of each family gives exactly the
  claimed group: [6], [2], [6], [2], [12], [8,2], [4,2] x6, [6], [8], [6],
  [6].
* Over 300 random 41-bit primes per family, the claimed divisor (12, 16, 8,
  16 for T2x4h, ...) divides #E(F_p), and the claimed group embeds in
  `ellgroup`: 300/300 for every family.
* σ=11 is P+P2 on the Suyama-11 curve, and σ=9/4 is 2P on the Suyama-9/4
  curve.
* The T2x4g2 e values are rational squares.

## A. Average valuations (1.02 M (curve, p) pairs per family, p of 30-100 bits pooled)

alpha = Σ_{ℓ≤13} (E v_ℓ − 1/(ℓ−1)) ln ℓ. The same quantity for ℓ ≥ 17 is
generic for every family (0.0607) and cancels in Δα. The standard error is
0.001-0.002 on v2 and 0.002 on alpha. Across the six size classes v2 is
stable to ±0.01 (A_valuations.tsv has the per-class values).

| fam | family | E v2 | E v3 | E v5 | E v7 | published v2 / v3 | alpha | Δalpha vs P2 | c = exp(Δalpha) |
|---|---|---|---|---|---|---|---|---|---|
| P0 | Suyama (param 0) | 3.332 | 1.686 | 0.300 | 0.191 | 10/3 / 27/16 | 3.086 | +0.001 | 1.001 |
| P1 | param 1 | 3.667 | 0.679 | 0.301 | 0.191 | (11/3 / 87/128, ecm.c) | 2.216 | −0.869 | 0.419 |
| P2 | **param 2** | 3.330 | 1.684 | 0.303 | 0.191 | (= Suyama, ecm.c) | 3.084 | 0 | 1 |
| P3 | param 3 | 3.334 | 0.680 | 0.301 | 0.191 | (10/3 / 87/128, ecm.c) | 1.982 | −1.102 | 0.332 |
| E12 | Edwards Z/12 | 3.666 | 1.686 | 0.301 | 0.191 | ≈11/3 / ≈5/3 (EECM §7) | 3.320 | +0.236 | 1.266 |
| E2x8 | Edwards Z/2xZ/8 | 5.334 | 0.680 | 0.302 | 0.191 | 16/3 (BBBKM 3.4.1) | 3.371 | +0.287 | 1.332 |
| T2x4 | a=−1 Z/2xZ/4 | 4.668 | 0.679 | 0.302 | 0.192 | 14/3 / 87/128 | 2.909 | −0.175 | 0.839 |
| T2x4g2 | e=g² | 4.834 | 0.682 | 0.302 | 0.191 | 29/6 / 87/128 | 3.029 | −0.056 | 0.946 |
| T2x4h | e=(g−1/g)/2 | 5.334 | 0.681 | 0.301 | 0.191 | 16/3 / 87/128 | 3.370 | +0.285 | 1.330 |
| T6 | a=−1 Z/6 | 3.667 | 1.686 | 0.303 | 0.192 | 11/3 / 27/16 | 3.322 | +0.238 | 1.268 |
| T8 | a=−1 Z/8 | 4.832 | 0.681 | 0.302 | 0.191 | – | 3.024 | −0.061 | 0.941 |
| S11 | Suyama-11 | 3.668 | 1.685 | 0.301 | 0.191 | 11/3 / 27/16 | 3.319 | +0.235 | 1.264 |
| S94 | Suyama-9/4 | 3.667 | 1.688 | 0.301 | 0.192 | 11/3 / 27/16 | 3.324 | +0.240 | 1.271 |
| T2x4q | e=g²/2 (0.5 M) | 4.828 | 0.680 | 0.300 | 0.191 | 29/6 | 3.015 | −0.070 | 0.933 |
| T2x4r | e=(2g²+2g+1)/(2g+1) | 4.834 | 0.679 | 0.302 | 0.192 | 29/6 | 3.028 | −0.056 | 0.945 |
| T2x4e | e=g generic | 4.669 | 0.683 | 0.302 | 0.193 | 14/3 | 2.919 | −0.165 | 0.848 |

Generic values for comparison: v3 = 87/128 = 0.680 and v5 = 695/2304 =
0.302 (BBBKM Table 2). Theory for ℓ = 7 gives 0.191.

**Sanity check against the published values.** Every published v2 and v3
(BBBKM Table 4 and Sec. 3.3-3.4) is reproduced within 0.006, i.e. within
2-3 standard errors. That includes:

* 10/3 → 11/3 for Suyama-11 and Suyama-9/4;
* 14/3, 29/6 and 16/3 for the Z/2xZ/4 subfamilies;
* the statement that the e=(g−1/g)/2 family reaches the Z/2xZ/8 a=1
  valuation.

Z/12's v3 is 27/16 (1.686), not the "close to 5/3" that EECM §7 quotes from
Montgomery's small experiment: the difference is 20 standard errors. GMP-ECM
constants (A2):

| | measured exp(α_f − α_P0) | ecm.c | 95 % CI |
|---|---|---|---|
| param 1 | 0.4188 | 0.4164 | [0.4161, 0.4216] |
| param 3 | 0.3317 | 0.3305 | [0.3295, 0.3338] |
| param 2 | 0.9985 | 1 | [0.9920, 1.0050] |
| Suyama α, all ℓ | 3.147 | 3.134 (rho.c) | |

Theoretically there are three tiers above param 2:

* Δα = 2 ln 2 − (129/128) ln 3 = +0.279 for the "16/3, generic 3" families
  (Z/2xZ/8, e=(g−1/g)/2);
* Δα = (1/3) ln 2 = +0.231 for the "11/3, 27/16" families (Z/12, Z/6
  a=−1, Suyama-11, Suyama-9/4);
* Δα < 0 for every a=−1 family other than those two. The 2-power they gain
  does not make up for the 3-torsion that Z/6-type curves have and they lack.

## B. Direct success rates at 20-30 digits (ratio to param 2, ±1 se)

The probabilities per curve are 1.5e-3 to 4.7e-2 (the main B1 of each class,
in bold, gives 0.75-1.3e-2). B2 is GMP-ECM's default and Brent-Suyama is not
counted.

| digits | B1 | B2 | n | p(P2) | P0 | P1 | P3 | E12 | E2x8 | T2x4 | T2x4g2 | T2x4h | T6 | T8 | S11 | S94 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 20 | 3000 | 2.24e5 | 250000 | 2.14e-3 | 1.073±.064 | 0.745±.049 | 0.800±.052 | 1.019±.062 | 1.124±.067 | 0.976±.060 | 1.011±.062 | 1.082±.065 | 1.110±.066 | 1.030±.063 | 1.120±.067 | 1.079±.065 |
| 20 | **11000** | 1.87e6 | 250000 | 1.31e-2 | 1.013±.025 | 0.816±.021 | 0.783±.021 | 1.063±.026 | 1.084±.026 | 0.973±.024 | 1.018±.025 | 1.087±.026 | 1.065±.026 | 1.011±.025 | 1.085±.026 | 1.086±.026 |
| 20 | 50000 | 1.27e7 | 250000 | 4.65e-2 | 1.007±.013 | 0.851±.011 | 0.813±.011 | 1.033±.013 | 1.079±.014 | 0.977±.013 | 0.988±.013 | 1.063±.013 | 1.032±.013 | 0.980±.013 | 1.043±.013 | 1.052±.013 |
| 25 | 20000 | 3.80e6 | 150000 | 1.47e-3 | 0.968±.093 | 0.727±.076 | 0.841±.084 | 0.995±.095 | 1.041±.098 | 0.932±.090 | 1.109±.103 | 1.182±.108 | 1.173±.107 | 1.000±.095 | 1.150±.106 | 1.095±.102 |
| 25 | **100000** | 4.09e7 | 150000 | 9.21e-3 | 0.985±.037 | 0.817±.033 | 0.794±.032 | 1.067±.040 | 1.050±.039 | 0.966±.037 | 1.035±.039 | 1.060±.040 | 1.105±.041 | 0.991±.038 | 1.123±.041 | 1.019±.038 |
| 25 | 500000 | 3.48e8 | 150000 | 3.09e-2 | 0.998±.020 | 0.865±.018 | 0.833±.018 | 1.007±.021 | 1.027±.021 | 0.977±.020 | 1.022±.021 | 1.035±.021 | 1.018±.021 | 0.978±.020 | 1.041±.021 | 1.036±.021 |
| 30 | 250000 | 1.29e8 | 120000 | 2.02e-3 | 1.079±.096 | 0.872±.082 | 0.855±.081 | 1.198±.104 | 1.120±.099 | 1.000±.091 | 1.107±.098 | 1.157±.102 | 1.103±.098 | 1.091±.097 | 1.066±.095 | 1.120±.099 |
| 30 | **1e6** | 1.05e9 | 120000 | 7.51e-3 | 1.032±.048 | 0.888±.043 | 0.875±.043 | 1.082±.050 | 1.059±.049 | 0.984±.046 | 1.088±.050 | 1.115±.051 | 1.090±.050 | 1.027±.048 | 1.082±.050 | 1.024±.048 |

**Precision.** At the main B1 the relative standard error of one ratio is
2.5 % at 20 digits, 3.8 % at 25 and 4.7 % at 30. The 25- and 30-digit
classes have fewer samples than planned (150k and 120k instead of 250k)
because the run took 2.3x longer than the single-process timing on the 16
hyperthreads. Their individual ratios therefore miss the 2-3 % target. The
pooled test below, which is what the extrapolation uses, reaches ±4 % on
the gain's scale and ±0.4 points on the final answer.

All ratios within a row share param 2's count, so their errors are
correlated. This is why most families sit slightly above their model values
at d=25 and d=30 (P0, which should be 1, is 1.03 at 30 digits).

## C. The model with these corrections

**Check at 20-30 digits** (results/C_model_check.md, 96 cells). The model
uses N = p/c_f with c_f from part A, averaged over the sampled primes. Its
ratios to param 2 match the observed ones with residuals of −1.5 to +1.9 se,
and no family is systematically off.

A pooled test removes the common-mode noise of a single reference. In each
cell, every family is compared with the mean of all 13 families, and the
following is fitted, weighted by the success counts:

    ln(obs_f / obs_mean) = a + λ · ln(model_f / model_mean)

| cells | families | λ | χ² / dof |
|---|---|---|---|
| main B1 of 20/25/30 digits (independent) | all 13 | **1.006 ± 0.042** | 29.2 / 37 |
| main B1 | without P1, P3 (c in 0.84-1.33 only) | 0.974 ± 0.111 | 26.1 / 31 |
| all 8 cells (correlated, so the se is optimistic) | all 13 | 0.998 ± 0.024 | 85.1 / 102 |

So GMP-ECM's model, with a correction c = exp(Δα) taken from the
valuations, reproduces how success probability depends on the family at
20-30 digits to within ±4 % (1 se) of the effect. A fit of c_f to part B
family by family (C_targets.md, column "c fitted to B") gives c_f that agree
with part A within 1-2.3 se. They are biased upward together by param 2's
count (P0 comes out at 1.04).

**Real targets** (B2, dF, k and S from results/final_defaults.tsv, the GPU's
own Brent-Suyama degree; ratios averaged over ±0.25 decades to remove
rho.c's grid jitter). Model success probability per curve relative to
param 2, with c from part A:

| fam | c | 40 dig, 3e6 | 45, 11e6 | 50, 43e6 | 55, 110e6 | 60, 260e6 | level-weighted |
|---|---|---|---|---|---|---|---|
| P2 (default) | 1 | 1 (p=4.1e-4) | 1 | 1 | 1 | 1 | 1 |
| P0 Suyama | 1.001 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| P1 | 0.419 | 0.854 | 0.862 | 0.871 | 0.874 | 0.876 | 0.868 |
| P3 | 0.332 | 0.818 | 0.828 | 0.839 | 0.842 | 0.845 | 0.836 |
| **E2x8** Z/2xZ/8 a=1 | 1.332 | 1.054 | 1.050 | 1.047 | 1.045 | 1.044 | **1.048** |
| **T2x4h** e=(g−1/g)/2 | 1.330 | 1.053 | 1.049 | 1.047 | 1.045 | 1.044 | **1.047** |
| **T6** Z/6 a=−1 | 1.268 | 1.043 | 1.041 | 1.040 | 1.038 | 1.037 | **1.040** |
| E12 Z/12 a=1 | 1.266 | 1.043 | 1.041 | 1.039 | 1.038 | 1.036 | 1.039 |
| S11 Suyama-11 | 1.264 | 1.043 | 1.041 | 1.039 | 1.037 | 1.036 | 1.039 |
| S94 Suyama-9/4 | 1.271 | 1.043 | 1.041 | 1.040 | 1.038 | 1.037 | 1.040 |
| T2x4g2 e=g² | 0.946 | 0.990 | 0.990 | 0.992 | 0.992 | 0.991 | 0.991 |
| T8 Z/8 a=−1 | 0.941 | 0.989 | 0.989 | 0.991 | 0.990 | 0.991 | 0.990 |
| T2x4 Z/2xZ/4 a=−1 | 0.839 | 0.969 | 0.970 | 0.974 | 0.973 | 0.974 | 0.972 |

**Uncertainty of the extrapolation.**

1. *Statistical.* c is known to ±0.2 % from part A. The scale of the gain is
   known to ±4 % (λ, 1 se) from part B. The +4.7 % gain is therefore
   +4.7 ± 0.2 (1 se), and at 95 % it lies in [4.3, 5.1].
2. *Model.* The validation was done at u = log N / log B1 ≈ 4-5. At the
   targets u ≈ 6-7, and Brent-Suyama contributes. Both enter the same rho.c
   machinery that tlevel.py already trusts for params 1 and 3. A shift-of-
   log-size model can only be wrong in second order. The valuations for
   ℓ ≥ 5 are identical across families, so the families differ only in the
   2- and 3-parts. For those, "as smooth as a number exp(Δα) smaller" is
   exact for the stage-1 part, apart from the cap ℓ^⌊log_ℓ B1⌋, which is
   irrelevant at B1 ≥ 3e6.

   I would put the model error at ≤ ±0.5 points on these gains. The gain
   shrinks slowly with size, from 5.4 % at 40 digits to 4.4 % at 60.

## D. Factors per hour against the current default

t_f = s1 · (cost_f / cost_P2) + s2 per cell, using the measured s1/s2 split
of final_defaults.tsv. The weighted stage-1 share is 0.727, and stage 2 is
unchanged: an Edwards curve converts to the same Montgomery A for stage 2.
f/h = p_f/p_P2 · t_P2/t_f, combined as tlevel.py does (weighted geometric
mean over 35 cells, SIZE_W x LEVEL_W).

Costs per scalar bit in M-equivalents, with S = 0.78M:

* param 2: 4M+4S + 1M (d) = 8.12.
* param 3: 7.05 (given). Param 1: 7.15.
* Full A and full x0 in the existing kernel: 9.12.
* Edwards: 3M+4S per doubling + one table addition of 8M (a=−1) or 9M (a=1)
  every w+1 bits, i.e. 7.01 / 6.85 (a=−1, w=8 / 10) and 7.12 / 6.94 (a=1).

"Derated": only 80 % of the M-count difference is realised. Entry D
measured param 2/param 3 stage 1 at x1.106-1.136, against the M-count's
8.12/7.05 = 1.152.

| fam | stage-1 variant | M-eq/bit | s1 cost / P2 | **f/h vs P2** [λ ±2se] | low: λ−2se, cost derated | per level 3e6 / 11e6 / 43e6 / 110e6 / 260e6 |
|---|---|---|---|---|---|---|
| P2 | existing kernel (default) | 8.12 | 1 | 1 | 1 | 1 |
| P3 | existing kernel (small d) | 7.05 | 0.868 | 0.924 | 0.918 | 0.892 / 0.911 / 0.929 / 0.938 / 0.944 |
| P1 | existing kernel (small s) | 7.15 | 0.881 | 0.951 | 0.944 | |
| **T6** | **Edwards a=−1, w=8** | 7.01 | 0.863 | **1.155** [1.151, 1.159] | 1.126 | 1.140 / 1.149 / 1.156 / 1.161 / 1.162 |
| **T6** | **Edwards a=−1, w=10** | 6.85 | 0.843 | **1.173** [1.170, 1.177] | 1.140 | 1.156 / 1.167 / 1.175 / 1.182 / 1.183 |
| T2x4h | Edwards a=−1, w=8 | 7.01 | 0.863 | 1.163 [1.159, 1.168] | 1.134 | |
| T2x4h | Edwards a=−1, w=10 | 6.85 | 0.843 | 1.182 [1.178, 1.187] | 1.148 | |
| E2x8 | Edwards a=1, w=8 | 7.12 | 0.877 | 1.151 [1.147, 1.156] | 1.124 | |
| E2x8 | Edwards a=1, w=10 | 6.94 | 0.854 | 1.172 [1.167, 1.177] | 1.140 | |
| E12 | Edwards a=1, w=8 | 7.12 | 0.877 | 1.142 [1.138, 1.146] | 1.116 | |
| E12 | Edwards a=1, w=10 | 6.94 | 0.854 | 1.162 [1.159, 1.166] | 1.132 | |
| T2x4g2 | Edwards a=−1, w=10 | 6.85 | 0.843 | 1.119 | 1.091 | |
| T8 | Edwards a=−1, w=10 | 6.85 | 0.843 | 1.118 | 1.091 | |
| T2x4 | Edwards a=−1, w=10 | 6.85 | 0.843 | 1.097 | 1.072 | |
| S11 | existing kernel (full A, x0) | 9.12 | 1.123 | 0.954 | 0.967 | |
| S94 | existing kernel (full A, x0) | 9.12 | 1.123 | 0.954 | 0.967 | |
| E12, T6 Montgomery form | existing kernel (full A, x0) | 9.12 | 1.123 | 0.954 | 0.967 | |
| E2x8 Montgomery form | existing kernel (full A, x0) | 9.12 | 1.123 | 0.962 | 0.974 | |
| T2x4h Montgomery form | existing kernel (full A, x0) | 9.12 | 1.123 | 0.961 | 0.974 | |
| T2x4 Montgomery form | existing kernel (full A, x0) | 9.12 | 1.123 | 0.892 | 0.909 | |

(The "low" column is lower than the M-count column for the Edwards rows and
higher for the 9.12 rows, because derating shrinks the cost difference in
both directions.) The full table, including the c-fitted-to-B variant
(T6 1.171 [1.141, 1.204] at w=8), is results/D_fph.md.

Cross-check of this cost model on a measured pair: it gives param 3 at
x0.918-0.924 of param 2. Entry D measured x0.887 (1/1.127) with the older
Brent-Suyama default, which entry E then improved for param 2 by about 6 %.
So the model is roughly consistent, and if anything it understates the
current kernel's lead: it overstates what a cheaper-per-bit ladder gains, hence the derated column.

**D2. Break-even stage-1 cost** (per bit, relative to the param-2 ladder;
results/D_breakeven.md):

| family | smoothness gain per curve | s1 cost ratio for f/h x1.05 | for x1.00 |
|---|---|---|---|
| E2x8 / T2x4h | 1.048 / 1.047 | 0.997 | 1.066 |
| T6 / E12 / S11 / S94 | 1.040 | 0.987 | 1.055 |
| T2x4g2 / T8 | 0.991 / 0.990 | 0.923 | 0.987 |
| T2x4 | 0.972 | 0.898 | 0.962 |

## Caveats, and what was not generated or verified

* **T2x4h (e=(g−1/g)/2), the smoothest a=−1 option, has no known infinite
  family with explicit non-torsion points.** BBBKM say that the condition
  for a point is a rank-0 curve. They found points on 614 of 12231 g = i/j
  with j ≤ 200. Its numbers here are for random g (the group order does not
  depend on the point). Using it on the GPU would need a precomputed list of
  curves with points, searched e.g. with `ellrank`, and that list must be
  larger than the number of curves a t-level uses (10^3-10^4+). The same
  applies to T2x4q and T2x4r.

  T6, E12 and E2x8 do have infinite families with points (k·Q on a rank-1
  curve, cheap mod n). T6 is within 0.8 points of T2x4h and is the a=−1
  choice I recommend.
* The small-coefficient curves of EECM §8 (78 Z/12, 25 Z/2xZ/8) and Starfish
  §3-5 (793 Z/2xZ/4, 12 Z/6, 3 Z/8) were not studied. Their small d and
  small point would let the existing Montgomery kernel use one-row products,
  as for param 3 (≈7.05-7.2 M/bit). Their per-curve smoothness is that of
  their family, so a small Z/6- or Z/12-type curve would give roughly
  x1.040 × (8.12/7.1)^0.73 ≈ x1.14 in the existing kernel.

  But there are only tens of them. Starfish also shows a ±15 % spread
  between individual curves at 15-26 bits, much of it from luck. That is too
  few curves for GPU batches of thousands.
* Did not find or test a Suyama-11/Z/12-type family with x0 = 2 (the
  param-2 trick). Adding the x0 = 2 condition to a family that is already
  elliptic-parametrised gives a higher-genus condition, so presumably only
  finitely many such curves exist (not proved).
* The success criterion is the group order, not the order of the starting
  point. ECM succeeds if the point's order is smooth, which is slightly more
  often. The difference is a small and nearly family-independent cofactor.
  Brent-Suyama extras were ignored in B (as instructed) and modelled in C/D
  as tlevel.py does.
* Edwards costs are M-counts, not a kernel: no Edwards GPU kernel exists.
  The 80 % derating is calibrated on Montgomery kernels only. The
  w-dependent table (2^(w−2) points in extended coordinates per curve)
  costs memory and occupancy, which the M-count does not see. The
  precomputation itself is < 0.1 % of the ladder at B1 ≥ 3e6.
* Sources: Montgomery's and Atkin-Morain's original papers were not
  accessed. Their families were taken as restated in EECM (Thms 7.2, 7.3,
  7.8) and checked by torsion. The Starfish text used is
  eecm.cr.yp.to/a1ecm-20100614.pdf; cr.yp.to's "starfish" URLs returned
  404.

## Files

* `run.sh` — setup (seadata, model helper), checks, data, analysis.
* `families.gp` — all generators.
* `check.gp` — verification, output in results/check.txt.
* `worker.gp` — group orders for (family, p_j).
* `analyse.py` — tables A-D.
* `breakeven.py` — table D2.
* `model_prob.c` — ecmprob for an arbitrary N, linked with .libs/libecm.a.
* `results/*.tsv, *.md` — all tables (A_valuations, A_gmpecm_constants,
  B_success, C_model_check, C_lambda, C_targets, D_fph, D_breakeven).
