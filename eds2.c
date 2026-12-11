/* eds2.c - "EDS-BGS" stage 2 for ECM: elliptic divisibility sequences and
   shifts of evaluation values (an elliptic analogue of the Montgomery-Kruppa
   P+-1 fast stage 2).  Selected by "ecm -eds"; the default stage 2 is
   unchanged.

Copyright 2026 (EDS-BGS additions).

This file is part of the ECM Library.  It is distributed under the same
licence as the rest of the library (GNU LGPL version 3 or later).

MATHEMATICS (README.research is the self-contained account; the CPU
implementation's working log and measurements are in eds_research/.  The
derivation notes and their independent review, with the Python reference
edsr.py, are not part of this repository).

  Q = (x, y) is the stage-1 residue on y^2 = x^3 + a x + b over Z/NZ (the
  Weierstrass point produced by montgomery_to_weierstrass in ecm.c).
  psi_k = psi_k(Q) are the division-polynomial values, normalised by
  psi_0 = 0, psi_1 = 1, psi_2 = 2y, psi_{-k} = -psi_k: an elliptic
  divisibility sequence.  psi_k = 0 (mod p) iff kQ = O on E mod p.

  (I1) x(mQ) - x(jQ) = -psi_{m+j} psi_{m-j} / (psi_m^2 psi_j^2), so the
       stage-2 product over giant steps g and baby steps z is, up to factors
       whose vanishing also reveals p, prod_g Theta_Z[g] with
       Theta_S[v] := prod_{z in S} psi_{v - z}.
       Here D = 2M, M odd squarefree, h = D/2, giant steps g_m = (2m+1) h,
       and Z is a set of representatives of (Z/DZ)^* written as a sumset of
       symmetric arithmetic progressions (Montgomery-Kruppa):
       Z = sum_{p | M} (D/p) R_{p-1}, R_{f r} = r R_f + R_r,
       R_f = {-(f-1), -(f-3), ..., f-1}.  Every unit u is g_m - z for exactly
       one (m, z), so prod_m Theta_Z[g_m] contains psi_u for every unit u in
       [g_{m0} + max Z, g_{m1} - max Z].
  (I2) along an index progression s(j) = psi_{e + jD}:
       s(j+2) s(j-2) psi_D^2 = s(j+1) s(j-1) psi_{2D}^2 - s(j)^2 psi_{3D} psi_D,
       the same coefficients for every e.  We run C chains in lock-step and
       share one batched inversion per step (8 multiplications per term,
       and the inverses 1/s(j) come for free), or a projective form
       (15 per term, one inversion per sequence).
  (I3) shift: for |S| = n, sources v_j = v0 + jD (j < n), c = sum(S) - sum v_j
       (must be non-zero):
       Theta_S[w] = sum_k Theta_S[v_k] prod_{j!=k} psi_{w - v_j}
                    psi_{w - v_k - c} / (prod_{j!=k} psi_{v_k - v_j} psi_{-c}).
       For targets w_i = w0 + iD this is diagonal . Toeplitz . diagonal with
       kernel psi_{delta - c + dD} / psi_{delta + dD} (delta = w0 - v0):
       ONE middle product of length n + M - 1 plus O(n + M) multiplications.
  (I4) Theta_Z is built on a home window of giant-step indices
       k in [k0, k0+n), k0 = -(n/2)+1 (off-centre: the exactly symmetric
       window would give c = 0), using Theta_{S+A}[v] = prod_{t in A}
       Theta_S[v - t] and Theta_S[-v] = (-1)^{|S|} Theta_S[v]; one shift per
       pair +-t of each summand.  Then one final shift (split in blocks of
       one NTT length each) moves Theta_Z onto all giant steps of
       [B2min, B2]; the outputs are multiplied and the gcd with N is taken.
       In the final shift the per-target factor prod_j psi_{w_i - v_j} and
       the constant 1/psi_{-c} are units mod p once their inverses exist, so
       they are dropped.

  Traps handled explicitly (each has a test in test_eds.c): c = 0 (error),
  a target on the source grid (would divide by psi_0: error), a recurrence
  passing through index 0 (error), coverage of both ragged ends (extra giant
  steps), and non-invertible elements (a proper factor is reported through
  the normal step-2 path; gcd = N is reported as the existing stage 2 does).

  WHAT STAGE 2 RECEIVES (ecm.c).  eds_stage2 is called with P = (x, y) and
  A such that (x, y) is an affine point of y^2 = x^3 + A x + b, b being
  implied (b = y^2 - x^3 - A x is recomputed here, so only x, y, A matter):
   * Montgomery curves (-param 0..4 incl. the Montgomery x of the Edwards
     point for -param 4, -A/-x0, -torsion Z2xZ8 and Z4xZ4): stage 1 is x-only
     and returns x = X/Z (an inversion; failure = factor in step 1);
     montgomery_to_weierstrass takes g = x^3 + A x^2 + x (the point (x, 1)
     on g Y^2 = x^3 + A x^2 + x, a quadratic twist with the same x-only
     arithmetic, hence the same order as the x-only stage-1 point) and maps
     it to ((3x+A)/(3g), 1/g) on Y^2 = X^3 + (3-A^2)/(3g^2) X + B; the
     inversion of 3g^2 fails only if g = 0 mod p (Q of order 2) and then
     reports the factor in step 1, so stage 2 is not reached.
   * Weierstrass curves (-param 5, -torsion Z5, Z7, Z9, Z10): stage 1
     (ecm_stage1_W) ends with an inversion of Z (homogeneous law) or keeps
     z = 1 (affine law); A is the user's or the torsion curve's a4.
   * Hessian curves (-param 6, -torsion Z3xZ3, Z3xZ6) and twisted Hessian
     (-param 7): hessian_to_weierstrass (inversion of D u + v + 1; failure
     = factor in step 1) gives a point of Y^2 = X^3 - 27 D (D^3 + 8) X + B,
     then mult_by_3 replaces it by 3 times itself (if that multiplication
     fails, GMP-ECM keeps the point unchanged: still a valid point of the
     same curve, so stage 2 stays sound but may see a 3-part of the order).
   With -gpu -eds, gpu_ecm (cudawrapper.c) converts each GPU stage-1 residue
   with montgomery_to_weierstrass and calls eds_stage2 per curve, as above.
   Nothing else reaches eds_stage2 (a factor found in stage 1 or in a
   conversion ends the curve).

  TORSION AND SMALL ORDERS.  Let o = ord(Q mod p) for a prime p | N
  (rational torsion of the curve only makes the group order divisible by a
  small, B1-smooth number, which stage 1 removes from o; what matters is o).
  Over F_p, psi_k(Q) = 0 iff kQ = O, i.e. iff o | k, for every k != 0
  (psi_k is the k-division polynomial evaluated at Q).  Hence psi_k(Q) or a
  value we invert can be 0 mod p only when o divides some index we use, and
  then gcd(value, N) is a multiple of p: an inversion fails only by
  revealing a factor of N (handled by inv_robust: recorded, stage 2
  continues modulo the cofactor).  The small cases: o = 1 cannot occur for
  an affine point (Q = O would have made the inversion of Z / g fail in
  stage 1); o = 2 means y = 0 mod p, so psi_2 = 2y is not invertible and p
  is revealed at once (eds_curve_setup); o = 3, 4, 6 or any o | jD (D is
  even and divisible by 3) makes psi_{jD} = 0 and p is revealed by the
  inversions of the psi_{jD} table or of the final kernel; any other small o
  divides covered units and p is caught by the final gcd.  A curve that is
  singular mod p (discriminant 0 mod p) only changes the group to the
  multiplicative or additive group; the same argument holds there (and
  psi_2 = 2y = 0 again means 2Q = O).  The constructed tests are in
  eds_research/small_order.py.
*/

#include "config.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
#include "ecm-impl.h"
#include "sp.h"
#ifdef _OPENMP
#include <omp.h>
#define EDS_TID omp_get_thread_num ()
#else
#define EDS_TID 0
#endif


/* cost-model constants (see eds_final_cost) */
#define EDS_CB 150.0     /* build, per phi(D), in mulmods */
#define EDS_CS 13.0      /* final: sequence + kernel + product, per term */
#define EDS_CI 4.0       /* CRT into RNS, per coefficient */
#define EDS_CO 3.0       /* CRT out of RNS, per coefficient */
#define EDS_CN 0.52e-9   /* NTT, seconds per prime, point and level */
#define EDS_TIE 0.03     /* plans within 3% of the cheapest: least memory */
/* the GPU's (see eds_gpu_step), seconds per curve on a T4 at 512 bits, and
   the exponents of bits / 512 */
#define EDS_GA 20.9e-9   /* per giant step */
#define EDS_GAE 1.98
#define EDS_GT 31.6e-9   /* per transform point, per block */
#define EDS_GTE 0.11
#define EDS_GK0 0.88     /* blocked: work per block of l / 2 giant steps, */
#define EDS_GK1 0.18     /* GK0 + GK1 per l / 2 terms of the home window */
#define EDS_GKE 0.47
#define EDS_GB 0.335e-6  /* build and home window, per phi at phi = 1e5, */
#define EDS_GBE 1.69
#define EDS_GBL 0.081    /* ... times (phi / 1e5)^GBL */
#define EDS_GF 0.139e-3  /* per curve, whatever the plan */
#define EDS_GFE 1.91

#define EDS_OK     0
#define EDS_FOUND  1
#define EDS_ERR   -1

#define EDS_NCOEF 32
#define EDS_MAXSUM 64

/* Factors found by failed inversions (shared by all workers).  See
   inv_robust for why recording them and continuing modulo the cofactor
   cannot lose any other prime factor. */
typedef struct
{
  mpz_t found;       /* product of the factors found so far by inversions */
  mpz_t R;           /* N / found: the live modulus */
  mpres_t e, ome;    /* e = 1 mod R, 0 mod found; ome = 1 - e */
  int n;             /* number of factors recorded */
} eds_dead_t;

typedef struct eds_s
{
  __mpmod_struct *mod;
  mpz_ptr N;
  mpres_t x, y, a, b;
  mpres_t p2, p3, p4, p5, ip2;
  mpres_t one, rawone;      /* value 1, and raw representative 1 (= 1/rho) */
  mpres_t t0, t1, t2, t3;
  mpz_t f;
  int status;
  const char *where;
  int mode;                 /* 0 = chains, 1 = projective */
  long chain_len;           /* 0 = automatic */
  /* cache of recurrence coefficients for a step */
  int ncoef;
  int64_t cstep[EDS_NCOEF];
  mpres_t cA[EDS_NCOEF], cB[EDS_NCOEF];
  /* IF[k] = 1 / prod_{d=1..k} psi_{dD}, k < nIF */
  int64_t D;
  size_t nIF;
  mpres_t *IF;
  /* NTT */
  mpzspm_t mpzspm;
  spv_size_t ntt_max;
  /* statistics */
  unsigned long long nmul, ninv, nconv, convlen, nsingle, nseq, seqterms;
  long t_ntt, t_crt, t_seq;   /* ms (cputime) */
  long tf_in, tf_ntt, tf_out; /* final shift: CRT in, NTT, CRT out */
  long tb_seq;                /* build: time in progressions (ms) */
  double t_mul;               /* seconds per mulmod (cost model) */
  unsigned long long nmul_single, nmul_seqb;
  size_t peak_res;            /* residues live in the largest phase (est.) */
  /* OpenMP workers: shallow copies with their own modulus and temporaries */
  int nthr;
  struct eds_s **wk;
  eds_dead_t *dead;            /* shared */
} eds_t;

#define WK(E) ((E)->nthr > 1 ? (E)->wk[EDS_TID] : (E))
/* parallel loops only above this many iterations */
#define EDS_PAR_MIN 2048
#define PAR(E,n) ((E)->nthr > 1 && (n) >= EDS_PAR_MIN)

#define MUL(E,r,s1,s2) do { mpres_mul (r, s1, s2, (E)->mod); (E)->nmul++; } while (0)
#define SQR(E,r,s1)    do { mpres_sqr (r, s1, (E)->mod); (E)->nmul++; } while (0)

/* ------------------------------------------------------------------ */
/* vectors of residues                                                  */

static mpres_t *
vec_init (size_t n, eds_t *E)
{
  size_t i;
  mpres_t *v = (mpres_t *) malloc ((n ? n : 1) * sizeof (mpres_t));
  if (v == NULL)
    {
      outputf (OUTPUT_ERROR, "EDS: out of memory (%lu residues)\n",
               (unsigned long) n);
      exit (EXIT_FAILURE);
    }
  for (i = 0; i < n; i++)
    mpres_init (v[i], E->mod);
  return v;
}

static void
vec_clear (mpres_t *v, size_t n, eds_t *E)
{
  size_t i;
  if (v == NULL)
    return;
  for (i = 0; i < n; i++)
    mpres_clear (v[i], E->mod);
  free (v);
}

static void
workers_init (eds_t *E, int nthr)
{
  int i;
  E->nthr = nthr;
  E->wk = NULL;
  if (nthr <= 1)
    return;
  E->wk = (eds_t **) malloc (nthr * sizeof (eds_t *));
  for (i = 0; i < nthr; i++)
    {
      eds_t *W = (eds_t *) malloc (sizeof (eds_t));
      memcpy (W, E, sizeof (eds_t));
      W->mod = (__mpmod_struct *) malloc (sizeof (__mpmod_struct));
      mpmod_init_set (W->mod, E->mod);
      W->N = W->mod->orig_modulus;
      mpres_init (W->t0, W->mod);
      mpres_init (W->t1, W->mod);
      mpres_init (W->t2, W->mod);
      mpres_init (W->t3, W->mod);
      mpz_init (W->f);
      W->nmul = W->ninv = 0;
      W->status = EDS_OK;
      W->nthr = 1;
      W->wk = NULL;
      E->wk[i] = W;
    }
}

/* merge counters and status of the workers into E */
static void
workers_merge (eds_t *E)
{
  int i;
  for (i = 0; i < E->nthr && E->wk != NULL; i++)
    {
      eds_t *W = E->wk[i];
      E->nmul += W->nmul;
      E->ninv += W->ninv;
      W->nmul = W->ninv = 0;
      if (W->status != EDS_OK && E->status == EDS_OK)
        {
          E->status = W->status;
          mpz_set (E->f, W->f);
          E->where = W->where;
        }
      W->status = EDS_OK;
    }
}

static void
workers_clear (eds_t *E)
{
  int i;
  for (i = 0; i < E->nthr && E->wk != NULL; i++)
    {
      eds_t *W = E->wk[i];
      mpres_clear (W->t0, W->mod);
      mpres_clear (W->t1, W->mod);
      mpres_clear (W->t2, W->mod);
      mpres_clear (W->t3, W->mod);
      mpz_clear (W->f);
      mpmod_clear (W->mod);
      free (W->mod);
      free (W);
    }
  free (E->wk);
  E->wk = NULL;
  E->nthr = 1;
}

static void
norm (mpz_t x, eds_t *E)
{
  if (mpz_sgn (x) < 0 || mpz_cmp (x, E->N) >= 0)
    mpz_mod (x, x, E->N);
}

static void
found (eds_t *E, const mpz_t g, const char *where)
{
  if (E->status == EDS_OK)
    {
      mpz_set (E->f, g);
      E->status = EDS_FOUND;
      E->where = where;
    }
}

static void
error (eds_t *E, const char *msg)
{
  if (E->status == EDS_OK)
    {
      outputf (OUTPUT_ERROR, "EDS stage 2 error: %s\n", msg);
      E->status = EDS_ERR;
      E->where = msg;
    }
}

/* Inversion when the product of the values is not invertible modulo N.

   Invariant kept by the whole stage 2: every residue it computes is the
   correct value modulo R, where R = N / found is the product of the prime
   factors of N not yet found (found = 1 at the start).  Ring operations
   modulo N preserve this (Z/N -> Z/R is a ring homomorphism).  The only
   other operation is inversion; we invert, instead of each x, the adjusted
   x' = x e + (1 - e) with e = 1 mod R, e = 0 mod found (CRT), so that
   x' = x mod R and x' = 1 mod found: 1/x' is the correct inverse of x modulo
   R whenever x is a unit modulo R, and garbage only modulo the primes
   already found.  If the product of the x' is still not invertible, then
   g = gcd(product, N) divides R and is > 1: g is recorded as a factor,
   R <- R / g, e is recomputed, and the inversion is retried from the
   original values; every retry removes at least one prime from R, so this
   terminates.  Hence when stage 2 ends, the accumulated product is, modulo
   R, exactly the product that a stage 2 run modulo R from the start would
   compute (same operations, all inverses correct modulo R; the units that
   the final shift drops are units modulo R because their inverses were
   computed this way).  A prime q | R whose order divides a covered unit u
   has psi_u = 0 mod q in that product, so q divides gcd(product, R): a
   second (third, ...) prime cannot be lost because an inversion revealed
   another one.  The factor reported at the end is found * gcd(product, R),
   the product of every prime revealed by an inversion and every prime
   caught by the final gcd; it contains every prime the standard stage 2
   reports for the same covered range.  If R becomes 1, every prime of N was
   found and N is reported (as stage 2 does when the gcd is N).  Updates of
   the shared state are serialised (OpenMP critical); the fast path (a
   successful inversion) never reads it. */
static int
inv_robust_locked (eds_t *E, mpz_ptr *dst, mpz_ptr *src, size_t n,
                   const char *where)
{
  eds_dead_t *X = E->dead;
  mpres_t *orig = vec_init (n, E), *adj = vec_init (n, E), *pre = vec_init (n, E);
  mpz_t g, t;
  size_t i;
  int r = EDS_OK;
  mpz_init (g);
  mpz_init (t);
  for (i = 0; i < n; i++)
    mpres_set (orig[i], src[i], E->mod);
  for (;;)
    {
      for (i = 0; i < n; i++)
        {
          if (X->n > 0)
            {
              MUL (E, adj[i], orig[i], X->e);
              mpres_add (adj[i], adj[i], X->ome, E->mod);
            }
          else
            mpres_set (adj[i], orig[i], E->mod);
          if (i == 0)
            mpres_set (pre[0], adj[0], E->mod);
          else
            MUL (E, pre[i], pre[i - 1], adj[i]);
        }
      E->ninv++;
      if (mpres_invert (E->t0, pre[n - 1], E->mod))
        {
          for (i = n - 1; i > 0; i--)
            {
              MUL (E, E->t1, E->t0, adj[i]);
              MUL (E, dst[i], E->t0, pre[i - 1]);
              mpz_swap (E->t0, E->t1);
            }
          mpres_set (dst[0], E->t0, E->mod);
          break;
        }
      mpres_gcd (g, pre[n - 1], E->mod);
      mpz_gcd (g, g, X->R);
      if (mpz_cmp_ui (g, 1) <= 0)
        {
          error (E, "inversion failed modulo the live cofactor without a factor");
          r = E->status;
          break;
        }
      mpz_mul (X->found, X->found, g);
      mpz_divexact (X->R, X->R, g);
      X->n++;
      outputf (OUTPUT_VERBOSE, "EDS: factor %Zd revealed by an inversion (%s); "
               "continuing modulo the cofactor\n", g, where);
      if (mpz_cmp_ui (X->R, 1) == 0)
        {
          found (E, E->N, where);       /* every prime found: report N */
          r = E->status;
          break;
        }
      /* e = found * (found^-1 mod R) mod N */
      mpz_invert (t, X->found, X->R);
      mpz_mul (t, t, X->found);
      mpz_mod (t, t, E->N);
      mpres_set_z (X->e, t, E->mod);
      mpres_sub (X->ome, E->one, X->e, E->mod);
    }
  vec_clear (orig, n, E);
  vec_clear (adj, n, E);
  vec_clear (pre, n, E);
  mpz_clear (g);
  mpz_clear (t);
  return r;
}

static int
inv_robust (eds_t *E, mpz_ptr *dst, mpz_ptr *src, size_t n, const char *where)
{
  int r;
#ifdef _OPENMP
#pragma omp critical (eds_dead)
#endif
  r = inv_robust_locked (E, dst, src, n, where);
  return r;
}

static int
inv1 (eds_t *E, mpres_t r, const mpres_t s, const char *where)
{
  E->ninv++;
  if (!mpres_invert (r, s, E->mod))
    {
      mpz_ptr pd = r, ps = (mpz_ptr) s;
      return inv_robust (E, &pd, &ps, 1, where);
    }
  return EDS_OK;
}

/* dst[i] = 1/src[i] (Montgomery's trick), correct modulo the live cofactor
   (see inv_robust).  dst[i] may alias src[i].  pre: scratch of n. */
static int
batch_inv_p (eds_t *E, mpz_ptr *dst, mpz_ptr *src, size_t n, mpres_t *pre,
             const char *where)
{
  size_t i;
  if (n == 0)
    return EDS_OK;
  mpres_set (pre[0], src[0], E->mod);
  for (i = 1; i < n; i++)
    MUL (E, pre[i], pre[i - 1], src[i]);
  E->ninv++;
  if (!mpres_invert (E->t0, pre[n - 1], E->mod))
    return inv_robust (E, dst, src, n, where);
  for (i = n - 1; i > 0; i--)
    {
      MUL (E, E->t1, E->t0, src[i]);
      MUL (E, dst[i], E->t0, pre[i - 1]);
      mpz_swap (E->t0, E->t1);
    }
  mpres_set (dst[0], E->t0, E->mod);
  return EDS_OK;
}

static int
batch_inv (eds_t *E, mpres_t *dst, mpres_t *src, size_t n, const char *where)
{
  mpz_ptr *pd, *ps;
  mpres_t *pre;
  size_t i;
  int r;
  if (n == 0)
    return EDS_OK;
  pd = (mpz_ptr *) malloc (n * sizeof (mpz_ptr));
  ps = (mpz_ptr *) malloc (n * sizeof (mpz_ptr));
  for (i = 0; i < n; i++)
    {
      pd[i] = dst[i];
      ps[i] = src[i];
    }
  pre = vec_init (n, E);
  r = batch_inv_p (E, pd, ps, n, pre, where);
  vec_clear (pre, n, E);
  free (pd);
  free (ps);
  return r;
}

/* ------------------------------------------------------------------ */
/* psi at one index: block double-and-add on [psi_{k-3} .. psi_{k+4}]   */

static void
psi_single (eds_t *E, mpres_t r, int64_t n)
{
  mpres_t blk[8], nb[8], sq[8];
  uint64_t un;
  int neg = 0, bit, i, t, j, base;
  int64_t k;

  E->nsingle++;
  E->nmul_single -= E->nmul;
  if (n == 0)
    {
      mpz_set_ui (r, 0);
      return;
    }
  if (n < 0)
    {
      neg = 1;
      n = -n;
    }
  un = (uint64_t) n;
  for (i = 0; i < 8; i++)
    {
      mpres_init (blk[i], E->mod);
      mpres_init (nb[i], E->mod);
      mpres_init (sq[i], E->mod);
    }
  mpres_neg (blk[0], E->p2, E->mod);
  mpres_neg (blk[1], E->one, E->mod);
  mpz_set_ui (blk[2], 0);
  mpres_set (blk[3], E->one, E->mod);
  mpres_set (blk[4], E->p2, E->mod);
  mpres_set (blk[5], E->p3, E->mod);
  mpres_set (blk[6], E->p4, E->mod);
  mpres_set (blk[7], E->p5, E->mod);
  k = 1;
  for (bit = 62; bit >= 0 && ((un >> bit) & 1) == 0; bit--);
  for (bit--; bit >= 0; bit--)
    {
      int b = (un >> bit) & 1;
      for (i = 0; i < 8; i++)
        SQR (E, sq[i], blk[i]);
      base = (int) (2 * 0 + b - 3);   /* t - 2k */
      for (j = 0; j < 8; j++)
        {
          /* target index T = 2k + base + j; blk[i] holds psi_{k-3+i} */
          t = base + j;               /* T - 2k */
          if ((t & 1) == 0)
            {
              /* T = 2m, m = k + t/2: psi_2m = psi_m (psi_{m+2} psi_{m-1}^2
                 - psi_{m-2} psi_{m+1}^2) / (2y) */
              i = t / 2 + 3;
              MUL (E, E->t0, blk[i + 2], sq[i - 1]);
              MUL (E, E->t1, blk[i - 2], sq[i + 1]);
              mpres_sub (E->t0, E->t0, E->t1, E->mod);
              MUL (E, E->t0, E->t0, blk[i]);
              MUL (E, nb[j], E->t0, E->ip2);
            }
          else
            {
              /* T = 2m+1, m = k + (t-1)/2: psi_{2m+1} = psi_{m+2} psi_m^3
                 - psi_{m-1} psi_{m+1}^3 */
              i = (t - 1) / 2 + 3;
              MUL (E, E->t0, blk[i + 2], blk[i]);
              MUL (E, E->t0, E->t0, sq[i]);
              MUL (E, E->t1, blk[i - 1], blk[i + 1]);
              MUL (E, E->t1, E->t1, sq[i + 1]);
              mpres_sub (nb[j], E->t0, E->t1, E->mod);
            }
        }
      for (i = 0; i < 8; i++)
        mpz_swap (blk[i], nb[i]);
      k = 2 * k + b;
    }
  ASSERT_ALWAYS ((uint64_t) k == un);
  if (neg)
    mpres_neg (r, blk[3], E->mod);
  else
    mpres_set (r, blk[3], E->mod);
  E->nmul_single += E->nmul;
  for (i = 0; i < 8; i++)
    {
      mpres_clear (blk[i], E->mod);
      mpres_clear (nb[i], E->mod);
      mpres_clear (sq[i], E->mod);
    }
}

/* recurrence coefficients for step s: A = psi_2s^2/psi_s^2, B = psi_3s/psi_s */
static int
get_coef (eds_t *E, int64_t s, mpz_ptr *A, mpz_ptr *B)
{
  int i;
  for (i = 0; i < E->ncoef; i++)
    if (E->cstep[i] == s)
      {
        *A = E->cA[i];
        *B = E->cB[i];
        return EDS_OK;
      }
  if (E->ncoef == EDS_NCOEF)
    i = (int) (E->nsingle % EDS_NCOEF);   /* overwrite some entry */
  else
    i = E->ncoef++;
  psi_single (E, E->t2, s);
  if (inv1 (E, E->t3, E->t2, "inverse of psi_D") != EDS_OK)
    return E->status;
  psi_single (E, E->cA[i], 2 * s);
  MUL (E, E->cA[i], E->cA[i], E->t3);
  SQR (E, E->cA[i], E->cA[i]);
  psi_single (E, E->cB[i], 3 * s);
  MUL (E, E->cB[i], E->cB[i], E->t3);
  E->cstep[i] = s;
  *A = E->cA[i];
  *B = E->cB[i];
  return EDS_OK;
}

/* ------------------------------------------------------------------ */
/* psi along a progression (I2)                                        */

static int prog (eds_t *E, mpres_t *out, mpres_t *inv, int64_t e,
                 int64_t step, size_t L);

static size_t
chain_len (eds_t *E, size_t L)
{
  /* C chains: enough to amortise the one inversion per step (and to give
     every thread its own group), as few as possible otherwise, since each
     chain needs 4 start terms from the coarse progressions.  E->chain_len
     (ECM_EDS_CHAIN) overrides the target number of chains. */
  size_t C = (E->chain_len > 0) ? (size_t) E->chain_len : 128, Lc;
  if (E->nthr > 1 && C < (size_t) (16 * E->nthr))
    C = 16 * E->nthr;
  Lc = (L + C - 1) / C;
  if (Lc < 16)
    Lc = 16;
  if (Lc > L)
    Lc = L;
  return Lc;
}

/* projective variant: s_i = n_i / d_i, one batched inversion at the end */
static int
prog_proj (eds_t *E, mpres_t *out, mpres_t *inv, int64_t e, int64_t step,
           size_t L, mpz_ptr A, mpz_ptr B)
{
  mpres_t *d;
  size_t i;
  int r;
  for (i = 0; i < 4; i++)
    psi_single (E, out[i], e + (int64_t) i * step);
  d = vec_init (L, E);
  for (i = 0; i < 4; i++)
    mpres_set (d[i], E->one, E->mod);
  for (i = 4; i < L; i++)
    {
      size_t m = i - 2;
      MUL (E, E->t0, out[m + 1], out[m - 1]);   /* X */
      MUL (E, E->t1, d[m + 1], d[m - 1]);       /* Y */
      SQR (E, E->t2, d[m]);                     /* d_m^2 */
      SQR (E, E->t3, out[m]);                   /* n_m^2 */
      MUL (E, E->t0, E->t0, A);
      MUL (E, E->t0, E->t0, E->t2);
      MUL (E, E->t3, E->t3, B);
      MUL (E, E->t3, E->t3, E->t1);
      mpres_sub (E->t0, E->t0, E->t3, E->mod);
      MUL (E, out[i], E->t0, d[m - 2]);
      MUL (E, E->t1, E->t1, E->t2);
      MUL (E, d[i], E->t1, out[m - 2]);
    }
  r = batch_inv (E, d + 4, d + 4, L - 4, "progression (projective)");
  if (r == EDS_OK)
    for (i = 4; i < L; i++)
      MUL (E, out[i], out[i], d[i]);
  vec_clear (d, L, E);
  if (r == EDS_OK && inv != NULL)
    r = batch_inv (E, inv, out, L, "progression inverses");
  return r;
}

/* lock-step recurrence for the chains c in [c_lo, c_hi) of a progression laid
   out chain-major (term t of chain c at c*Lc + t; all chains have Lc terms
   except the last, chain C-1, which has Llast).  The 4 start terms of each
   chain are in place.  One batched inversion per step for the group. */
static int
chains_group (eds_t *W, mpres_t *out, mpres_t *inv, size_t Lc, size_t C,
              size_t Llast, size_t c_lo, size_t c_hi, mpz_ptr A, mpz_ptr B)
{
  size_t G = c_hi - c_lo, c, t, act, k;
  mpres_t *pre, *tinv = NULL;
  mpz_ptr *ps, *pd;
  int r = EDS_OK;
  pre = vec_init (4 * G, W);
  ps = (mpz_ptr *) malloc (4 * G * sizeof (mpz_ptr));
  pd = (mpz_ptr *) malloc (4 * G * sizeof (mpz_ptr));
  if (inv == NULL)
    tinv = vec_init (G, W);
  for (t = 4; t < Lc && r == EDS_OK; t++)
    {
      act = c_hi;
      if (t >= Llast && c_hi == C)
        act = C - 1;          /* the last chain is shorter */
      if (act <= c_lo)
        break;
      for (c = c_lo, k = 0; c < act; c++, k++)
        {
          ps[k] = out[c * Lc + t - 4];
          pd[k] = (inv != NULL) ? inv[c * Lc + t - 4] : tinv[k];
        }
      r = batch_inv_p (W, pd, ps, k, pre, "progression (chains)");
      if (r != EDS_OK)
        break;
      for (c = c_lo, k = 0; c < act; c++, k++)
        {
          size_t o = c * Lc + t;
          MUL (W, W->t0, out[o - 1], out[o - 3]);
          MUL (W, W->t0, W->t0, A);
          SQR (W, W->t1, out[o - 2]);
          MUL (W, W->t1, W->t1, B);
          mpres_sub (W->t0, W->t0, W->t1, W->mod);
          MUL (W, out[o], W->t0, pd[k]);
        }
    }
  if (r == EDS_OK && inv != NULL)
    {
      /* inverses of the last (up to) 4 terms of every chain */
      size_t cnt = 0;
      for (c = c_lo; c < c_hi; c++)
        {
          size_t len = (c + 1 < C) ? Lc : Llast;
          for (t = (len > 4) ? len - 4 : 0; t < len; t++)
            {
              ps[cnt] = out[c * Lc + t];
              pd[cnt] = inv[c * Lc + t];
              cnt++;
            }
        }
      r = batch_inv_p (W, pd, ps, cnt, pre, "progression (chain ends)");
    }
  if (tinv != NULL)
    vec_clear (tinv, G, W);
  vec_clear (pre, 4 * G, W);
  free (ps);
  free (pd);
  return r;
}

/* lock-step chains: C chains of Lc terms (the last one may be shorter); the
   divisions of one step share ONE batched inversion (per thread); chain
   starts come from 4 coarse progressions of step Lc*step.  Inverses of all
   terms are produced as a by-product (into inv if non-NULL). */
static int
prog_chains (eds_t *E, mpres_t *out, mpres_t *inv, int64_t e, int64_t step,
             size_t L, mpz_ptr A0, mpz_ptr B0)
{
  size_t Lc = chain_len (E, L), C, Llast, c, t;
  mpres_t *st, A, B;
  int r = EDS_OK;

  /* private copies: the coefficient cache may be refilled by the recursion */
  mpres_init (A, E->mod);
  mpres_init (B, E->mod);
  mpres_set (A, A0, E->mod);
  mpres_set (B, B0, E->mod);
  C = (L + Lc - 1) / Lc;
  Llast = L - (C - 1) * Lc;
  st = vec_init (C, E);
  /* starts: term t of chain c = psi_{e + (c Lc + t) step} */
  for (t = 0; t < 4 && t < Lc && r == EDS_OK; t++)
    {
      size_t Ct = (t < Llast) ? C : C - 1;
      if (Ct == 0)
        continue;
      r = prog (E, st, NULL, e + (int64_t) t * step, (int64_t) Lc * step, Ct);
      for (c = 0; c < Ct && r == EDS_OK; c++)
        mpz_swap (out[c * Lc + t], st[c]);
    }
  vec_clear (st, C, E);
  if (r == EDS_OK)
    {
      int ng = E->nthr;
      if (ng > 1 && C >= (size_t) (16 * ng))
        {
          int g;
#ifdef _OPENMP
#pragma omp parallel for schedule(static, 1) num_threads(ng)
#endif
          for (g = 0; g < ng; g++)
            {
              eds_t *W = E->wk[EDS_TID];
              size_t lo = C * (size_t) g / ng, hi = C * (size_t) (g + 1) / ng;
              chains_group (W, out, inv, Lc, C, Llast, lo, hi, A, B);
            }
          workers_merge (E);
          r = E->status;
        }
      else
        r = chains_group (E, out, inv, Lc, C, Llast, 0, C, A, B);
    }
  mpres_clear (A, E->mod);
  mpres_clear (B, E->mod);
  return r;
}

/* out[j] = psi_{e + j step}, j < L; inv[j] = 1/out[j] if inv != NULL */
static int
prog (eds_t *E, mpres_t *out, mpres_t *inv, int64_t e, int64_t step, size_t L)
{
  mpz_ptr A = NULL, B = NULL;
  size_t j;
  if (L == 0)
    return EDS_OK;
  E->nseq++;
  E->seqterms += L;
  if (step != 0 && (-e) % step == 0)
    {
      int64_t j0 = -e / step;
      if (j0 >= 0 && (uint64_t) j0 < L)
        {
          error (E, "progression passes through index 0");
          return E->status;
        }
    }
  if (step == 0 && e == 0)
    {
      error (E, "progression passes through index 0");
      return E->status;
    }
  if (L < 8)
    {
      for (j = 0; j < L; j++)
        psi_single (E, out[j], e + (int64_t) j * step);
      if (inv != NULL)
        return batch_inv (E, inv, out, L, "short progression");
      return EDS_OK;
    }
  if (get_coef (E, step, &A, &B) != EDS_OK)
    return E->status;
  if (E->mode == 1 || L < 64)
    return prog_proj (E, out, inv, e, step, L, A, B);
  return prog_chains (E, out, inv, e, step, L, A, B);
}

/* ------------------------------------------------------------------ */
/* middle product                                                      */

static spv_size_t
next_pow2 (size_t L)
{
  spv_size_t l = 1;
  while (l < L)
    l <<= 1;
  return l;
}

/* ---- parallel helpers (OpenMP; sequential when E->nthr == 1) ---- */

static void
norm_vec (eds_t *E, mpres_t *v, size_t n)
{
  long i;
#ifdef _OPENMP
#pragma omp parallel for if (PAR (E, n)) num_threads (E->nthr) schedule (static)
#endif
  for (i = 0; i < (long) n; i++)
    norm (v[i], E);
}

/* r = prod p[i] (r must not be one of the p[i]) */
static void
prod_p (eds_t *E, mpres_t r, mpz_ptr *p, size_t n)
{
  size_t i;
  if (n == 0)
    {
      mpres_set (r, E->one, E->mod);
      return;
    }
  if (!PAR (E, n))
    {
      mpres_set (r, p[0], E->mod);
      for (i = 1; i < n; i++)
        MUL (E, r, r, p[i]);
      return;
    }
  {
    int nt = E->nthr, g;
    mpres_t *part = vec_init (nt, E);
#ifdef _OPENMP
#pragma omp parallel for num_threads (nt) schedule (static, 1)
#endif
    for (g = 0; g < nt; g++)
      {
        eds_t *W = WK (E);
        size_t lo = n * (size_t) g / nt, hi = n * (size_t) (g + 1) / nt, j;
        mpres_set (part[g], W->one, W->mod);
        for (j = lo; j < hi; j++)
          MUL (W, part[g], part[g], p[j]);
      }
    workers_merge (E);
    mpres_set (r, part[0], E->mod);
    for (g = 1; g < nt; g++)
      MUL (E, r, r, part[g]);
    vec_clear (part, nt, E);
  }
}

static void
prod_vec (eds_t *E, mpres_t r, mpres_t *v, size_t n)
{
  mpz_ptr *p = (mpz_ptr *) malloc ((n ? n : 1) * sizeof (mpz_ptr));
  size_t i;
  for (i = 0; i < n; i++)
    p[i] = v[i];
  prod_p (E, r, p, n);
  free (p);
}

/* in place: v[i] <- v[0] * ... * v[i] */
static void
prefix_prod (eds_t *E, mpres_t *v, size_t n)
{
  size_t i;
  if (!PAR (E, n))
    {
      for (i = 1; i < n; i++)
        MUL (E, v[i], v[i], v[i - 1]);
      return;
    }
  {
    int nt = E->nthr, g;
    mpres_t *off = vec_init (nt, E);
#ifdef _OPENMP
#pragma omp parallel for num_threads (nt) schedule (static, 1)
#endif
    for (g = 0; g < nt; g++)
      {
        eds_t *W = WK (E);
        size_t lo = n * (size_t) g / nt, hi = n * (size_t) (g + 1) / nt, j;
        for (j = lo + 1; j < hi; j++)
          MUL (W, v[j], v[j], v[j - 1]);
      }
    mpres_set (off[0], E->one, E->mod);
    for (g = 1; g < nt; g++)
      MUL (E, off[g], off[g - 1], v[n * (size_t) g / nt - 1]);
#ifdef _OPENMP
#pragma omp parallel for num_threads (nt) schedule (static, 1)
#endif
    for (g = 1; g < nt; g++)
      {
        eds_t *W = WK (E);
        size_t lo = n * (size_t) g / nt, hi = n * (size_t) (g + 1) / nt, j;
        for (j = lo; j < hi; j++)
          MUL (W, v[j], v[j], off[g]);
      }
    workers_merge (E);
    vec_clear (off, nt, E);
  }
}

/* NTT steps of mpzspv_mul_ntt, parallel over the small primes */
static void
ntt_steps (eds_t *E, mpzspv_t r, mpzspv_t x, spv_size_t lenx, mpzspv_t y,
           spv_size_t leny, spv_size_t l, int steps)
{
  int i, sp_num = (int) E->mpzspm->sp_num;
  spv_size_t log2_l = ceil_log2 (l);
#ifdef _OPENMP
#pragma omp parallel for if (E->nthr > 1 && l >= 4096) num_threads (E->nthr) schedule (dynamic, 1)
#endif
  for (i = 0; i < sp_num; i++)
    {
      spv_size_t j;
      spm_t spm = E->mpzspm->spm[i];
      spv_t spvr = r[i], spvx = x[i], spvy = y[i];
      if (steps & NTT_MUL_STEP_FFT1)
        {
          for (j = l; j < lenx; j += l)
            spv_add (spvx, spvx, spvx + j, l, spm->sp);
          if (l > lenx)
            spv_set_zero (spvx + lenx, l - lenx);
          spv_ntt_gfp_dif (spvx, log2_l, spm);
        }
      if (steps & NTT_MUL_STEP_FFT2)
        {
          for (j = l; j < leny; j += l)
            spv_add (spvy, spvy, spvy + j, l, spm->sp);
          if (l > leny)
            spv_set_zero (spvy + leny, l - leny);
          spv_ntt_gfp_dif (spvy, log2_l, spm);
        }
      if (steps & NTT_MUL_STEP_MUL)
        spv_pwmul (spvr, spvx, spvy, l, spm->sp, spm->mul_c);
      if (steps & NTT_MUL_STEP_IFFT)
        {
          spv_ntt_gfp_dit (spvr, log2_l, spm);
          spv_mul_sp (spvr, spvr, spm->sp - (spm->sp - 1) / l, l, spm->sp,
                      spm->mul_c);
        }
    }
}

/* y[i] = (x[off + i] converted from RNS) mod N, i < len */
static void
to_mpzv_mod (eds_t *E, mpzspv_t x, spv_size_t off, mpres_t *y, size_t len)
{
  const size_t CH = 1024;
  long ch, nch = (long) ((len + CH - 1) / CH);
#ifdef _OPENMP
#pragma omp parallel for if (PAR (E, len)) num_threads (E->nthr) schedule (dynamic, 4)
#endif
  for (ch = 0; ch < nch; ch++)
    {
      size_t lo = (size_t) ch * CH, hi = MIN (len, lo + CH), i;
      mpzspv_to_mpzv (x, off + lo, y + lo, hi - lo, E->mpzspm);
      for (i = lo; i < hi; i++)
        mpz_mod (y[i], y[i], E->N);
    }
}

/* y[i] = sum_{k<n} u[k] ker[i - k + n - 1], i < M (raw representatives;
   the caller accounts for the Montgomery factor).  u, ker are normalised
   in place. */
static void
middle_product (eds_t *E, mpres_t *y, mpres_t *u, size_t n, mpres_t *ker,
                size_t M)
{
  size_t L = n + M - 1, i, k;
  long st;
  E->nconv++;
  norm_vec (E, u, n);
  norm_vec (E, ker, L);
  if (L < 48 || E->mpzspm == NULL)
    {
      for (i = 0; i < M; i++)
        {
          mpz_set_ui (y[i], 0);
          for (k = 0; k < n; k++)
            mpz_addmul (y[i], u[k], ker[i - k + n - 1]);
          mpz_mod (y[i], y[i], E->N);
        }
      return;
    }
  {
    /* blocked: the targets are split in nb blocks of Mb = lb - n + 1 that
       share the transform of u; lb minimises (1 + 2 nb) transforms of
       length lb plus the extra (nb - 1) n conversions of the overlapping
       kernel slices (cost model of eds_final_cost) */
    spv_size_t l, lb = 0;
    double best = 0., sp = (double) E->mpzspm->sp_num;
    mpzspv_t U, K;
    size_t i0, Mb, nb;
    for (l = next_pow2 (n + 1); l <= next_pow2 (L); l <<= 1)
      {
        double c;
        Mb = l - n + 1;
        nb = (M + Mb - 1) / Mb;
        c = (1.0 + 2.0 * nb) * sp * (double) l * log2 ((double) l) * EDS_CN
            + (double) (nb - 1) * n * EDS_CI * E->t_mul;
        if (lb == 0 || c < best)
          {
            lb = l;
            best = c;
          }
      }
    Mb = lb - n + 1;
    ASSERT_ALWAYS (lb <= E->ntt_max);
    st = cputime ();
    U = mpzspv_init (lb, E->mpzspm);
    K = mpzspv_init (lb, E->mpzspm);
    ASSERT_ALWAYS (U != NULL && K != NULL);
    mpzspv_from_mpzv (U, 0, u, n, E->mpzspm);
    E->t_crt += elltime (st, cputime ());
    st = cputime ();
    ntt_steps (E, U, U, n, U, n, lb, NTT_MUL_STEP_FFT1);
    E->t_ntt += elltime (st, cputime ());
    for (i0 = 0; i0 < M; i0 += Mb)
      {
        size_t Mj = MIN (Mb, M - i0), Lj = n + Mj - 1;
        E->convlen += lb;
        st = cputime ();
        mpzspv_from_mpzv (K, 0, ker + i0, Lj, E->mpzspm);
        E->t_crt += elltime (st, cputime ());
        st = cputime ();
        ntt_steps (E, K, U, n, K, Lj, lb, NTT_MUL_STEP_FFT2 | NTT_MUL_STEP_MUL
                   | NTT_MUL_STEP_IFFT);
        E->t_ntt += elltime (st, cputime ());
        st = cputime ();
        to_mpzv_mod (E, K, n - 1, y + i0, Mj);
        E->t_crt += elltime (st, cputime ());
      }
    mpzspv_clear (U, E->mpzspm);
    mpzspv_clear (K, E->mpzspm);
  }
}

/* ------------------------------------------------------------------ */
/* R_k table: IF[k] = 1/prod_{d=1..k} psi_{dD}                          */

static int
make_IF (eds_t *E, size_t nmax)
{
  mpres_t *seq;
  size_t k;
  E->IF = vec_init (nmax, E);
  E->nIF = nmax;
  {
    int i;
    for (i = 0; i < E->nthr && E->wk != NULL; i++)
      {
        E->wk[i]->IF = E->IF;
        E->wk[i]->nIF = nmax;
      }
  }
  mpres_set (E->IF[0], E->one, E->mod);
  if (nmax <= 1)
    return EDS_OK;
  seq = vec_init (nmax - 1, E);
  /* IF[1..] temporarily holds 1/psi_{dD} */
  if (prog (E, seq, E->IF + 1, E->D, E->D, nmax - 1) != EDS_OK)
    {
      vec_clear (seq, nmax - 1, E);
      return E->status;
    }
  vec_clear (seq, nmax - 1, E);
  prefix_prod (E, E->IF, nmax);
  (void) k;
  return EDS_OK;
}

/* 1/R_k, R_k = prod_{j!=k, j<n} psi_{(k-j)D} = F_k F_{n-1-k} (-1)^{n-1-k} */
static void
inv_R (eds_t *E, mpres_t r, size_t k, size_t n)
{
  MUL (E, r, E->IF[k], E->IF[n - 1 - k]);
  if ((n - 1 - k) & 1)
    mpres_neg (r, r, E->mod);
}

/* ------------------------------------------------------------------ */
/* the shift (I3)                                                      */

/* out[i] = Theta_S[w0 + iD], i < M, from T[j] = Theta_S[v0 + jD], j < n,
   S symmetric (sum 0), |S| = n.  If scaled != 0, out[i] is only correct up
   to a factor that is a unit modulo every prime for which all inversions
   succeeded (used by the final shift, whose outputs are only multiplied). */
static int
shift (eds_t *E, mpres_t *out, mpres_t *T, size_t n, int64_t v0, int64_t w0,
       size_t M)
{
  double t1, t2;
  int64_t c, delta, D = E->D;
  size_t L = n + M - 1, Ls, i, k;
  mpres_t *seq, *sinv, *bseq = NULL, *ker, *u;
  mpz_ptr *a, *b;
  int r;

  if (E->status != EDS_OK)
    return E->status;
  if (n > E->nIF)
    {
      error (E, "shift: R table too small");
      return E->status;
    }
  /* c = -(n v0 + D n (n - 1) / 2): both terms checked in double precision
     (far from the bound in practice), then summed exactly in 64 bits */
  t1 = (double) n * (double) v0;
  t2 = (double) D * ((double) n * (double) (n - 1) / 2.0);
  if (fabs (t1) > 0x1p60 || fabs (t2) > 0x1p60
      || fabs (t1 + t2) > (double) (INT64_MAX / 4))
    {
      error (E, "shift: c out of range");
      return E->status;
    }
  c = -((int64_t) n * v0 + D * (int64_t) (n * (n - 1) / 2));
  if (c == 0)
    {
      error (E, "shift: c = 0 (exactly symmetric source window)");
      return E->status;
    }
  delta = w0 - v0;
  /* a(d) = psi_{delta + dD}, d = -(n-1) .. M-1: a target on the source grid
     makes some a(d) = psi_0 */
  if (delta % D == 0)
    {
      int64_t d0 = -delta / D;
      if (d0 >= -(int64_t) (n - 1) && d0 <= (int64_t) M - 1)
        {
          error (E, "shift: a target lies on the source grid (psi_0)");
          return E->status;
        }
    }
  a = (mpz_ptr *) malloc (L * sizeof (mpz_ptr));
  b = (mpz_ptr *) malloc (L * sizeof (mpz_ptr));
  if (c % D == 0 && -c / D >= 0)
    {
      /* b(d) = a(d - c/D): one sequence of length L + off */
      int64_t off = -c / D;
      Ls = L + (size_t) off;
      seq = vec_init (Ls, E);
      sinv = vec_init (Ls, E);
      long st = cputime ();
      E->nmul_seqb -= E->nmul;
      r = prog (E, seq, sinv, delta - (int64_t) (n - 1) * D, D, Ls);
      E->nmul_seqb += E->nmul;
      E->tb_seq += elltime (st, cputime ());
      for (i = 0; i < L; i++)
        {
          a[i] = seq[i];
          b[i] = seq[i + off];
        }
    }
  else
    {
      Ls = L;
      seq = vec_init (Ls, E);
      sinv = vec_init (Ls, E);
      bseq = vec_init (L, E);
      long st = cputime ();
      E->nmul_seqb -= E->nmul;
      r = prog (E, seq, sinv, delta - (int64_t) (n - 1) * D, D, L);
      if (r == EDS_OK)
        r = prog (E, bseq, NULL, delta - c - (int64_t) (n - 1) * D, D, L);
      E->nmul_seqb += E->nmul;
      E->tb_seq += elltime (st, cputime ());
      for (i = 0; i < L; i++)
        {
          a[i] = seq[i];
          b[i] = bseq[i];
        }
    }
  if (r != EDS_OK)
    goto done;
  ker = vec_init (L, E);
  u = vec_init (n, E);
  /* 1/psi_{-c}, times the raw one (1/rho) for the Montgomery factor */
  psi_single (E, E->t2, -c);
  if (inv1 (E, E->t3, E->t2, "inverse of psi_{-c}") != EDS_OK)
    {
      r = E->status;
      goto done2;
    }
  MUL (E, E->t3, E->t3, E->rawone);
  {
    long kk, ii;
    mpz_ptr t3 = E->t3;
#ifdef _OPENMP
#pragma omp parallel for if (PAR (E, n)) num_threads (E->nthr) schedule (static)
#endif
    for (kk = 0; kk < (long) n; kk++)
      {
        eds_t *W = WK (E);
        inv_R (W, u[kk], (size_t) kk, n);
        MUL (W, u[kk], u[kk], t3);
        MUL (W, u[kk], u[kk], T[kk]);
      }
#ifdef _OPENMP
#pragma omp parallel for if (PAR (E, L)) num_threads (E->nthr) schedule (static)
#endif
    for (ii = 0; ii < (long) L; ii++)
      {
        eds_t *W = WK (E);
        MUL (W, ker[ii], b[ii], sinv[ii]);
      }
    workers_merge (E);
    E->peak_res = MAX (E->peak_res, 2 * Ls + L + (bseq ? L : 0) + n + M);
    middle_product (E, out, u, n, ker, M);
    /* out_i *= P_i = prod_{j<n} a(i - j)  (a index i - j + n - 1):
       ker[0] = P_0, ker[i] = a(i+n-1)/a(i-1), then prefix products */
    prod_p (E, ker[0], a, n);
#ifdef _OPENMP
#pragma omp parallel for if (PAR (E, M)) num_threads (E->nthr) schedule (static)
#endif
    for (ii = 1; ii < (long) M; ii++)
      {
        eds_t *W = WK (E);
        MUL (W, ker[ii], a[ii + n - 1], sinv[ii - 1]);
      }
    prefix_prod (E, ker, M);
#ifdef _OPENMP
#pragma omp parallel for if (PAR (E, M)) num_threads (E->nthr) schedule (static)
#endif
    for (ii = 0; ii < (long) M; ii++)
      {
        eds_t *W = WK (E);
        MUL (W, out[ii], out[ii], ker[ii]);
      }
    workers_merge (E);
  }
  (void) i;
  (void) k;
done2:
  vec_clear (ker, L, E);
  vec_clear (u, n, E);
done:
  vec_clear (seq, Ls, E);
  vec_clear (sinv, Ls, E);
  if (bseq != NULL)
    vec_clear (bseq, L, E);
  free (a);
  free (b);
  return r == EDS_OK ? E->status : r;
}

/* ------------------------------------------------------------------ */
/* sumset decomposition and the build (I4)                             */

typedef struct
{
  int64_t s;
  int f;
} summand_t;

static int
odd_primes (int64_t D, int64_t *ps)
{
  int64_t d = D / 2, q;
  int np = 0;
  for (q = 3; d > 1; q += 2)
    if (d % q == 0)
      {
        ps[np++] = q;
        d /= q;
        if (d % q == 0)
          return -1;            /* not squarefree */
      }
  return np;
}

/* returns the number of summands, or -1 if D is unsuitable */
static int
summands (int64_t D, summand_t *sm)
{
  int64_t ps[32];
  int np, i, ns = 0;
  if (D < 6 || D % 4 != 2)
    return -1;
  np = odd_primes (D, ps);
  if (np <= 0)
    return -1;
  for (i = 0; i < np; i++)
    {
      int64_t p = ps[i], s = D / p, rest = p - 1, m = p - 1, q;
      for (q = 2; m > 1; q++)
        while (m % q == 0)
          {
            m /= q;
            rest /= q;
            sm[ns].s = s * rest;
            sm[ns].f = (int) q;
            ns++;
          }
    }
  /* odd f first (largest first), f = 2 last */
  for (i = 1; i < ns; i++)
    {
      summand_t x = sm[i];
      int j = i - 1;
      while (j >= 0 && ((sm[j].f == 2 && x.f != 2) ||
                        ((sm[j].f == 2) == (x.f == 2) && sm[j].f < x.f)))
        {
          sm[j + 1] = sm[j];
          j--;
        }
      sm[j + 1] = x;
    }
  return ns;
}

static int64_t
eulerphi_D (int64_t D)
{
  int64_t ps[32], ph = 1;
  int np = odd_primes (D, ps), i;
  for (i = 0; i < np; i++)
    ph *= ps[i] - 1;
  return ph;
}

static int64_t
zmax_D (int64_t D)
{
  summand_t sm[EDS_MAXSUM];
  int ns = summands (D, sm), i;
  int64_t z = 0;
  for (i = 0; i < ns; i++)
    z += sm[i].s * (sm[i].f - 1);
  return z;
}

static int64_t
window (size_t n)
{
  return (n % 2 == 0) ? -(int64_t) (n / 2) + 1 : -(int64_t) ((n - 1) / 2);
}

typedef struct
{
  int64_t k0;
  size_t n;
  mpres_t *T;        /* T[i] = Theta_S[(2(k0+i)+1) h], |S| = n */
} home_t;

/* out[i] = Theta_S[(2(kstart+i)+1)h], i < cnt, from the home window H */
static int
get_home (eds_t *E, mpres_t *out, home_t *H, int64_t kstart, size_t cnt)
{
  int64_t h = E->D / 2, k, r, rmax = INT64_MIN, rbeg = H->k0 + (int64_t) H->n;
  int sign = (H->n % 2) ? -1 : 1;
  mpres_t *ext = NULL;
  size_t i, Mext = 0;
  for (i = 0; i < cnt; i++)
    {
      k = kstart + (int64_t) i;
      r = (k >= H->k0) ? k : -1 - k;
      ASSERT_ALWAYS (r >= H->k0);
      if (r >= rbeg && r > rmax)
        rmax = r;
    }
  if (rmax >= rbeg)
    {
      Mext = (size_t) (rmax - rbeg + 1);
      ext = vec_init (Mext, E);
      if (shift (E, ext, H->T, H->n, (2 * H->k0 + 1) * h, (2 * rbeg + 1) * h,
                 Mext) != EDS_OK)
        {
          vec_clear (ext, Mext, E);
          return E->status;
        }
    }
  for (i = 0; i < cnt; i++)
    {
      int sg = 1;
      k = kstart + (int64_t) i;
      if (k >= H->k0)
        r = k;
      else
        {
          r = -1 - k;
          sg = sign;
        }
      if (r < rbeg)
        mpres_set (out[i], H->T[r - H->k0], E->mod);
      else
        mpres_set (out[i], ext[r - rbeg], E->mod);
      if (sg < 0)
        mpres_neg (out[i], out[i], E->mod);
    }
  if (ext != NULL)
    vec_clear (ext, Mext, E);
  return EDS_OK;
}

/* Theta_Z on the home window; Z = Z(D) */
static int
build_home (eds_t *E, home_t *H)
{
  summand_t sm[EDS_MAXSUM];
  int ns = summands (E->D, sm), si, ai;
  int64_t h = E->D / 2;
  size_t n = 1;
  H->T = NULL;
  H->n = 1;
  H->k0 = 0;
  for (si = 0; si < ns && E->status == EDS_OK; si++)
    {
      int64_t s = sm[si].s;
      int f = sm[si].f;
      size_t n2 = n * (size_t) f;
      int64_t k0n = window (n2);
      int sign = (n % 2) ? -1 : 1;
      int first = 1;
      mpres_t *newT = vec_init (n2, E);
      for (ai = 1; ai <= f && E->status == EDS_OK; ai++)
        {
          int64_t a = s * (2 * ai - f - 1);
          if (a < 0)
            continue;
          if (a == 0)
            {
              mpres_t *vals = vec_init (n2, E);
              if (H->T == NULL)
                prog (E, vals, NULL, (2 * k0n + 1) * h, E->D, n2);
              else
                get_home (E, vals, H, k0n, n2);
              if (E->status == EDS_OK)
                {
                  long ii;
#ifdef _OPENMP
#pragma omp parallel for if (PAR (E, n2)) num_threads (E->nthr) schedule (static)
#endif
                  for (ii = 0; ii < (long) n2; ii++)
                    {
                      eds_t *W = WK (E);
                      if (first)
                        mpz_swap (newT[ii], vals[ii]);
                      else
                        MUL (W, newT[ii], newT[ii], vals[ii]);
                    }
                  workers_merge (E);
                }
              first = 0;
              vec_clear (vals, n2, E);
            }
          else
            {
              int64_t jlo = MIN (k0n, -1 - (k0n + (int64_t) n2 - 1));
              int64_t jhi = MAX (k0n + (int64_t) n2 - 1, -1 - k0n);
              size_t M = (size_t) (jhi - jlo + 1);
              int64_t w0 = (2 * jlo + 1) * h - a;
              mpres_t *vals = vec_init (M, E);
              if (H->T == NULL)
                prog (E, vals, NULL, w0, E->D, M);
              else
                shift (E, vals, H->T, H->n, (2 * H->k0 + 1) * h, w0, M);
              if (E->status == EDS_OK)
                {
                  long ii;
#ifdef _OPENMP
#pragma omp parallel for if (PAR (E, n2)) num_threads (E->nthr) schedule (static)
#endif
                  for (ii = 0; ii < (long) n2; ii++)
                    {
                      eds_t *W = WK (E);
                      int64_t k = k0n + (int64_t) ii;
                      mpz_ptr lo = vals[k - jlo], hi = vals[-1 - k - jlo];
                      MUL (W, W->t0, lo, hi);
                      if (sign < 0)
                        mpres_neg (W->t0, W->t0, W->mod);
                      if (first)
                        mpres_set (newT[ii], W->t0, W->mod);
                      else
                        MUL (W, newT[ii], newT[ii], W->t0);
                    }
                  workers_merge (E);
                }
              first = 0;
              vec_clear (vals, M, E);
            }
        }
      if (H->T != NULL)
        vec_clear (H->T, H->n, E);
      H->T = newT;
      H->n = n2;
      H->k0 = k0n;
      n = n2;
    }
  return E->status;
}

/* ------------------------------------------------------------------ */
/* the final shift: Theta_Z (home window) onto giant steps [ms, me)    */

/* acc *= prod_{m in [ms, me)} Theta_Z[(2m+1)h] (up to units), ms >= k0+n.
   Blocks of Mb = l - n + 1 giant steps share the transform of u. */
static int
final_shift (eds_t *E, home_t *H, int64_t ms, int64_t me, spv_size_t l,
             mpres_t acc, long *t_seq, long *t_conv, mpres_t *yout)
{
  size_t n = H->n, Mmax, Mb, L, i, k, W;
  int64_t D = E->D, s0, jbase;
  mpres_t *u, *A, *IA, *ker, *y;
  mpzspv_t Uh, Kv;
  long st, st2;
  int r = EDS_OK, firstblock = 1;
  size_t have = 0;    /* number of valid entries at the start of A/IA */

  if (me <= ms)
    return EDS_OK;
  ASSERT_ALWAYS (ms >= H->k0 + (int64_t) n);
  ASSERT_ALWAYS (l >= n + 1 && l <= E->ntt_max);
  Mmax = l - n + 1;
  if ((size_t) (me - ms) < Mmax)
    Mmax = (size_t) (me - ms);
  W = Mmax + 2 * n - 1;          /* sequence window per block */
  u = vec_init (n, E);
  A = vec_init (W, E);
  IA = vec_init (W, E);
  ker = vec_init (Mmax + n - 1, E);
  y = vec_init (Mmax, E);
  E->peak_res = MAX (E->peak_res, n + 2 * W + (Mmax + n - 1) + Mmax);
  /* u_k = T_k / R_k  (constants dropped) */
  {
    long kk;
#ifdef _OPENMP
#pragma omp parallel for if (PAR (E, n)) num_threads (E->nthr) schedule (static)
#endif
    for (kk = 0; kk < (long) n; kk++)
      {
        eds_t *W = WK (E);
        inv_R (W, u[kk], (size_t) kk, n);
        MUL (W, u[kk], u[kk], H->T[kk]);
        norm (u[kk], W);
      }
    workers_merge (E);
  }
  (void) k;
  st = cputime ();
  Uh = mpzspv_init (l, E->mpzspm);
  Kv = mpzspv_init (l, E->mpzspm);
  ASSERT_ALWAYS (Uh != NULL && Kv != NULL);
  mpzspv_from_mpzv (Uh, 0, u, n, E->mpzspm);
  ntt_steps (E, Uh, Uh, n, Uh, n, l, NTT_MUL_STEP_FFT1);
  *t_conv += elltime (st, cputime ());
  vec_clear (u, n, E);

  /* index j of A[p]: psi_{jD}, j = jbase + p; block at s0 needs
     j in [s0 - k0 - n + 1, s0 - k0 + Mb + n - 1] */
  for (s0 = ms; s0 < me && r == EDS_OK; s0 += (int64_t) Mb)
    {
      Mb = MIN (Mmax, (size_t) (me - s0));
      L = n + Mb - 1;
      jbase = s0 - H->k0 - (int64_t) n + 1;
      st = cputime ();
      if (!firstblock)
        {
          /* keep the last 2n-1 entries of the previous block */
          size_t keep = 2 * n - 1, off = have - keep;
          for (i = 0; i < keep; i++)
            {
              mpz_swap (A[i], A[i + off]);
              mpz_swap (IA[i], IA[i + off]);
            }
          have = keep;
        }
      /* need entries [0, Mb + 2n - 1) */
      if (have < Mb + 2 * n - 1)
        {
          size_t need = Mb + 2 * n - 1 - have;
          r = prog (E, A + have, IA + have, (jbase + (int64_t) have) * D, D,
                    need);
          have += need;
        }
      firstblock = 0;
      if (r != EDS_OK)
        break;
      {
        long ii;
#ifdef _OPENMP
#pragma omp parallel for if (PAR (E, L)) num_threads (E->nthr) schedule (static)
#endif
        for (ii = 0; ii < (long) L; ii++)
          {
            eds_t *W = WK (E);
            MUL (W, ker[ii], A[ii + n], IA[ii]);
            norm (ker[ii], W);
          }
        workers_merge (E);
      }
      *t_seq += elltime (st, cputime ());
      st = cputime ();
      mpzspv_from_mpzv (Kv, 0, ker, L, E->mpzspm);
      E->tf_in += elltime (st, cputime ());
      st2 = cputime ();
      ntt_steps (E, Kv, Uh, n, Kv, L, l,
                 NTT_MUL_STEP_FFT2 | NTT_MUL_STEP_MUL | NTT_MUL_STEP_IFFT);
      E->tf_ntt += elltime (st2, cputime ());
      st2 = cputime ();
      to_mpzv_mod (E, Kv, n - 1, y, Mb);
      E->tf_out += elltime (st2, cputime ());
      E->nconv++;
      E->convlen += l;
      *t_conv += elltime (st, cputime ());
      st = cputime ();
      prod_vec (E, E->t2, y, Mb);
      MUL (E, acc, acc, E->t2);
      if (yout != NULL)       /* tests only */
        for (i = 0; i < Mb; i++)
          mpz_set (yout[s0 - ms + (int64_t) i], y[i]);
      *t_seq += elltime (st, cputime ());
    }
  mpzspv_clear (Uh, E->mpzspm);
  mpzspv_clear (Kv, E->mpzspm);
  vec_clear (A, W, E);
  vec_clear (IA, W, E);
  vec_clear (ker, Mmax + n - 1, E);
  vec_clear (y, Mmax, E);
  return r == EDS_OK ? E->status : r;
}

/* ------------------------------------------------------------------ */
/* context                                                             */

static void
eds_init (eds_t *E, mpmod_t modulus, mpres_t x, mpres_t y, mpres_t a)
{
  int i;
  memset (E, 0, sizeof (eds_t));
  E->mod = modulus;
  E->N = modulus->orig_modulus;
  mpz_init (E->f);
  mpres_init (E->x, modulus);
  mpres_init (E->y, modulus);
  mpres_init (E->a, modulus);
  mpres_init (E->b, modulus);
  mpres_init (E->p2, modulus);
  mpres_init (E->p3, modulus);
  mpres_init (E->p4, modulus);
  mpres_init (E->p5, modulus);
  mpres_init (E->ip2, modulus);
  mpres_init (E->one, modulus);
  mpres_init (E->rawone, modulus);
  mpres_init (E->t0, modulus);
  mpres_init (E->t1, modulus);
  mpres_init (E->t2, modulus);
  mpres_init (E->t3, modulus);
  for (i = 0; i < EDS_NCOEF; i++)
    {
      mpres_init (E->cA[i], modulus);
      mpres_init (E->cB[i], modulus);
    }
  mpres_set (E->x, x, modulus);
  mpres_set (E->y, y, modulus);
  mpres_set (E->a, a, modulus);
  mpres_set_ui (E->one, 1, modulus);
  mpz_set_ui (E->rawone, 1);
  E->status = EDS_OK;
  E->nthr = 1;
  E->wk = NULL;
  E->t_mul = 1e-7;
  E->dead = (eds_dead_t *) malloc (sizeof (eds_dead_t));
  mpz_init_set_ui (E->dead->found, 1);
  mpz_init_set (E->dead->R, E->N);
  mpres_init (E->dead->e, modulus);
  mpres_init (E->dead->ome, modulus);
  E->dead->n = 0;
}

/* sets b and psi_2..psi_5; b = y^2 - x^3 - a x */
static int
eds_curve_setup (eds_t *E)
{
  mpres_t x2, x3, x4, x6, t, u;
  __mpmod_struct *m = E->mod;
  mpres_init (x2, m);
  mpres_init (x3, m);
  mpres_init (x4, m);
  mpres_init (x6, m);
  mpres_init (t, m);
  mpres_init (u, m);
  SQR (E, x2, E->x);
  MUL (E, x3, x2, E->x);
  SQR (E, x4, x2);
  SQR (E, x6, x3);
  /* b */
  SQR (E, E->b, E->y);
  mpres_sub (E->b, E->b, x3, m);
  MUL (E, t, E->a, E->x);
  mpres_sub (E->b, E->b, t, m);
  /* psi_2 = 2y */
  mpres_add (E->p2, E->y, E->y, m);
  /* psi_3 = 3x^4 + 6ax^2 + 12bx - a^2 */
  mpres_mul_ui (E->p3, x4, 3, m);
  MUL (E, t, E->a, x2);
  mpres_mul_ui (t, t, 6, m);
  mpres_add (E->p3, E->p3, t, m);
  MUL (E, t, E->b, E->x);
  mpres_mul_ui (t, t, 12, m);
  mpres_add (E->p3, E->p3, t, m);
  SQR (E, t, E->a);
  mpres_sub (E->p3, E->p3, t, m);
  /* psi_4 = 4y (x^6 + 5ax^4 + 20bx^3 - 5a^2x^2 - 4abx - 8b^2 - a^3) */
  mpres_set (u, x6, m);
  MUL (E, t, E->a, x4);
  mpres_mul_ui (t, t, 5, m);
  mpres_add (u, u, t, m);
  MUL (E, t, E->b, x3);
  mpres_mul_ui (t, t, 20, m);
  mpres_add (u, u, t, m);
  SQR (E, t, E->a);
  MUL (E, t, t, x2);
  mpres_mul_ui (t, t, 5, m);
  mpres_sub (u, u, t, m);
  MUL (E, t, E->a, E->b);
  MUL (E, t, t, E->x);
  mpres_mul_ui (t, t, 4, m);
  mpres_sub (u, u, t, m);
  SQR (E, t, E->b);
  mpres_mul_ui (t, t, 8, m);
  mpres_sub (u, u, t, m);
  SQR (E, t, E->a);
  MUL (E, t, t, E->a);
  mpres_sub (u, u, t, m);
  MUL (E, u, u, E->y);
  mpres_mul_ui (E->p4, u, 4, m);
  /* psi_5 = psi_4 psi_2^3 - psi_3^3 */
  SQR (E, t, E->p2);
  MUL (E, t, t, E->p2);
  MUL (E, t, t, E->p4);
  SQR (E, u, E->p3);
  MUL (E, u, u, E->p3);
  mpres_sub (E->p5, t, u, m);
  mpres_clear (x2, m);
  mpres_clear (x3, m);
  mpres_clear (x4, m);
  mpres_clear (x6, m);
  mpres_clear (t, m);
  mpres_clear (u, m);
  return inv1 (E, E->ip2, E->p2, "inverse of 2y");
}

static void
eds_clear (eds_t *E)
{
  int i;
  __mpmod_struct *m = E->mod;
  mpz_clear (E->dead->found);
  mpz_clear (E->dead->R);
  mpres_clear (E->dead->e, m);
  mpres_clear (E->dead->ome, m);
  free (E->dead);
  if (E->IF != NULL)
    vec_clear (E->IF, E->nIF, E);
  if (E->mpzspm != NULL)
    mpzspm_clear (E->mpzspm);
  mpz_clear (E->f);
  mpres_clear (E->x, m);
  mpres_clear (E->y, m);
  mpres_clear (E->a, m);
  mpres_clear (E->b, m);
  mpres_clear (E->p2, m);
  mpres_clear (E->p3, m);
  mpres_clear (E->p4, m);
  mpres_clear (E->p5, m);
  mpres_clear (E->ip2, m);
  mpres_clear (E->one, m);
  mpres_clear (E->rawone, m);
  mpres_clear (E->t0, m);
  mpres_clear (E->t1, m);
  mpres_clear (E->t2, m);
  mpres_clear (E->t3, m);
  for (i = 0; i < EDS_NCOEF; i++)
    {
      mpres_clear (E->cA[i], m);
      mpres_clear (E->cB[i], m);
    }
}

/* ------------------------------------------------------------------ */
/* parameter choice                                                    */

/* the largest NTT length used by the build for D (power of 2) */
static spv_size_t
build_max_len (int64_t D)
{
  summand_t sm[EDS_MAXSUM];
  int ns = summands (D, sm), i;
  size_t n = 1, lmax = 1;
  for (i = 0; i < ns; i++)
    {
      size_t n2 = n * (size_t) sm[i].f;
      if (n > 1)
        {
          size_t L = n + n2 + 2;     /* shift n -> about n2 + 2 targets */
          if (next_pow2 (L) > lmax)
            lmax = next_pow2 (L);
        }
      n = n2;
    }
  return lmax;
}

/* candidate D values: 2 * product of small odd primes */
ATTRIBUTE_UNUSED static const int64_t eds_Dlist[] = {
  30, 210, 2310, 30030, 2 * 3 * 5 * 7 * 11 * 17,
  2 * 3 * 5 * 7 * 11 * 13 * 17, 2 * 3 * 5 * 7 * 11 * 13 * 19,
  2 * 3 * 5 * 7 * 11 * 13 * 23, 2 * 3 * 5 * 7 * 11 * 17 * 19,
  2 * 3 * 5 * 7 * 11 * 13 * 17 * 19, 2 * 3 * 5 * 7 * 11 * 13 * 17 * 23,
  2 * 3 * 5 * 7 * 11 * 13 * 19 * 23, 2LL * 3 * 5 * 7 * 11 * 13 * 17 * 19 * 23,
  0 };

/* Cost model, in seconds, fitted to single-thread measurements on c200 and
   c300 (eds_research/results.md, "cost model"):
     build      ~ EDS_CB * phi(D) * t_mul
     final      ~ t_mul * (EDS_CS * (K + 2 phi) + EDS_CI * (K + nb phi)
                           + EDS_CO * K)
                  + (2 nb + 1) * sp_num * l * log2(l) * EDS_CN
   with t_mul the time of one mpres_mul (measured at run time), K the
   number of giant steps needing the final shift, nb = ceil(K / (l-phi+1))
   blocks of NTT length l, sp_num the number of NTT primes. */

typedef struct
{
  double t_mul;        /* seconds per mulmod */
  double bits;         /* bits of N */
  double resbytes;     /* bytes per residue */
  double maxbytes;     /* memory limit (0: none) */
  double lmax;         /* longest final NTT (0: none; the GPU's otherwise) */
  double phimin;       /* smallest phi(D) (0: none) */
  double phimax;       /* largest phi(D) (0: none) */
  int gpu;             /* the GPU's cost model (eds_gpu_step) */
} eds_model_t;

static double
sp_num_est (double bits, spv_size_t l)
{
  return ceil ((2.0 * bits + log2 ((double) l) + 4.0 * SP_NUMB_BITS + 2.0)
               / (SP_NUMB_BITS - 1)) - 2.0;
}

static double
eds_final_cost (eds_model_t *mo, int64_t phi, int64_t K, spv_size_t l)
{
  double Mb = (double) (l - phi + 1), nb, sp = sp_num_est (mo->bits, l);
  if (K <= 0)
    return 0.;
  nb = ceil ((double) K / Mb);
  return mo->t_mul * (EDS_CS * ((double) K + 2.0 * phi)
                      + EDS_CI * ((double) K + nb * phi) + EDS_CO * (double) K)
         + (2.0 * nb + 1.0) * sp * (double) l * log2 ((double) l) * EDS_CN;
}

/* The GPU's model (gpu_eds.cu), per curve: GF, the build and
   home window ~ GB phi^(1 + GBL), and per giant step of the final shift
   GA + the transforms of length l (with the kernel's and sequence's numbers per
   block: ~ GT l log2(l) / 18 per block).  Unblocked, a block has l - phi + 1
   giant steps; blocked (phi + 2 > l, or blocks under l / 4: gpu_eds.cu's
   ed_blocked), l / 2 at GK times the work, GK = (GK0 + GK1 nbk) (bits /
   512)^GKE with nbk = ceil (phi / (l / 2)) products per block (the home
   window's phi terms in blocks of l / 2: gpu_eds.cu, ed_blocks).
   GA, GB, GF, GT ~ bits^e; all fitted on a T4 from 512 to 12000 bits and
   B2 1.2e7 to 4.8e13, batches of at least 4 curves: 7% rms
   (gpu_dev/eds_plan.md, "GPU cost model"). */
static int
eds_gpu_blocked (int64_t phi, double l)
{
  return (double) phi + 2.0 > l || 4.0 * (l - (double) phi + 1.0) < l;
}

static double
eds_gpu_step (eds_model_t *mo, int64_t phi, double l)
{
  double r = mo->bits / 512.0;
  double ga = EDS_GA * pow (r, EDS_GAE), gt = EDS_GT * pow (r, EDS_GTE);
  double blk = gt * l * log2 (l) / 18.0;
  if (eds_gpu_blocked (phi, l))
    {
      double nbk = ceil ((double) phi / (l / 2.0));
      return ga + (EDS_GK0 + EDS_GK1 * nbk) * pow (r, EDS_GKE) * blk
                  / (l / 2.0);
    }
  return ga + blk / (l - (double) phi + 1.0);
}

static double
eds_gpu_build (eds_model_t *mo, int64_t phi)
{
  double r = mo->bits / 512.0;
  return EDS_GB * pow (r, EDS_GBE) * (double) phi
         * pow ((double) phi / 1e5, EDS_GBL) + EDS_GF * pow (r, EDS_GFE);
}

/* peak memory in bytes: build (about 10 phi residues and two NTT vectors of
   the largest build length) or final (A, IA, ker, y windows, home window,
   R table, two NTT vectors of length l; the GPU's blocked final shift:
   blocks of nbk l / 2 giant steps, and the nbk transforms of the home
   window's blocks and of the kernel's windows) */
static double
eds_mem (eds_model_t *mo, int64_t phi, spv_size_t l, spv_size_t lb)
{
  double Mmax = (double) l - (double) phi + 1.0, nv = 2.0;
  double fin, bld;
  if (mo->gpu && eds_gpu_blocked (phi, (double) l))
    {
      double nbk = ceil ((double) phi / ((double) l / 2.0));
      Mmax = nbk * (double) l / 2.0;
      nv = 2.0 * nbk + 1.0;
    }
  fin = mo->resbytes * (4.0 * Mmax + 8.0 * phi)
        + nv * (double) l * sp_num_est (mo->bits, l) * 8.0;
  bld = mo->resbytes * 10.0 * phi
        + 2.0 * (double) lb * sp_num_est (mo->bits, lb) * 8.0;
  return MAX (fin, bld);
}

static spv_size_t build_max_len (int64_t D);

/* choose the final NTT length for D: minimise modelled cost under memory */
static spv_size_t
eds_choose_l (eds_model_t *mo, int64_t phi, int64_t K, spv_size_t lb,
              double *cost)
{
  spv_size_t l0 = next_pow2 ((size_t) (phi + 2)), l, lmax = l0, best = 0;
  spv_size_t ltop = (spv_size_t) 1 << 28;
  double bc = 0;
  if (mo->lmax > 0 && (double) ltop > mo->lmax)
    ltop = (spv_size_t) mo->lmax;
  if (mo->gpu)
    {
      /* the GPU: l0 .. lmax, or lmax blocked if phi + 2 > lmax */
      if (l0 > ltop)
        l0 = ltop;
      for (l = l0; l <= ltop; l <<= 1)
        {
          double c = (double) K * eds_gpu_step (mo, phi, (double) l);
          if (best == 0 || c < bc * (1.0 - EDS_TIE))
            {
              best = l;
              bc = c;
            }
        }
      *cost = bc;
      return best;
    }
  for (l = l0; l <= ltop; l <<= 1)
    {
      double c = eds_final_cost (mo, phi, K, l);
      if (l != l0 && mo->maxbytes > 0 && eds_mem (mo, phi, l, lb) > mo->maxbytes)
        break;
      lmax = l;
      if (best == 0 || c < bc)
        {
          best = l;
          bc = c;
        }
      if ((int64_t) (l - phi + 1) >= K)
        break;
    }
  /* within EDS_TIE of the cheapest, prefer the smallest l (least memory) */
  for (l = l0; l <= lmax; l <<= 1)
    {
      double c = eds_final_cost (mo, phi, K, l);
      if (c <= bc * (1.0 + EDS_TIE))
        {
          best = l;
          bc = c;
          break;
        }
    }
  *cost = bc;
  return best;
}

/* giant-step range for D and the modelled cost (seconds) */
static double
eds_total_cost (eds_model_t *mo, int64_t D, mpz_t B2min, mpz_t B2,
                spv_size_t *lout, int64_t *m0out, int64_t *m1out)
{
  int64_t phi = eulerphi_D (D), zmax = zmax_D (D), h = D / 2, m0, m1, K, kn;
  double cf = 0.;
  mpz_t t;
  spv_size_t l, lb = build_max_len (D);
  /* giant steps m0..m1: every unit u in [B2min, B2] is g_m - z with
     m in [ (B2min - zmax - h)/D, (B2 + zmax - h)/D ].  m0 may be negative
     (small B2min): those giant steps lie in the home window, and
     Theta_Z[-g] = Theta_Z[g] covers the units below the first giant step. */
  /* exact integer arithmetic (B2 < 2^62 is checked before stage 1) */
  mpz_init (t);
  mpz_set (t, B2min);
  mpz_sub_ui (t, t, (unsigned long) (zmax + h));
  mpz_fdiv_q_ui (t, t, (unsigned long) D);
  m0 = mpz_get_si (t);
  if (m0 < window ((size_t) phi))
    m0 = window ((size_t) phi);
  mpz_set (t, B2);
  mpz_add_ui (t, t, (unsigned long) zmax);
  mpz_sub_ui (t, t, (unsigned long) h);
  mpz_cdiv_q_ui (t, t, (unsigned long) D);
  m1 = mpz_get_si (t);
  mpz_clear (t);
  *m0out = m0;
  *m1out = m1;
  kn = window ((size_t) phi) + phi;     /* first giant step needing the shift */
  K = m1 + 1 - MAX (m0, kn);
  if (K < 0)
    K = 0;
  l = eds_choose_l (mo, phi, K > 0 ? K : 1, lb, &cf);
  *lout = l;
  if (mo->gpu)
    return eds_gpu_build (mo, phi) + cf;
  if (mo->maxbytes > 0 && eds_mem (mo, phi, l, lb) > mo->maxbytes)
    return 1e300;
  return EDS_CB * (double) phi * mo->t_mul + cf;
}

/* automatic D: all D = 2 * (squarefree product of odd primes <= 47) with
   phi(D) <= 2^28; the cheapest by the model */
static const int eds_oddp[] = {3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47};
#define EDS_NODDP 14

/* pass 0: cheapest modelled cost into *cbest; pass 1 (climit > 0): among
   the D whose cost is <= climit, the one with the least modelled memory
   (*mbest), ties broken by cost.  Deterministic for given N size, B2min,
   B2 and -maxmem. */
static void
eds_best_D (eds_model_t *mo, mpz_t B2min, mpz_t B2, int64_t *Dbest,
            double *cbest, double climit, double *mbest, int idx, int64_t D,
            int64_t phi)
{
  spv_size_t l;
  int64_t a0, a1;
  int i;
  if (D > 2 && (mo->phimin <= 0 || (double) phi >= mo->phimin))
    {
      double c = eds_total_cost (mo, D, B2min, B2, &l, &a0, &a1);
      if (climit <= 0.)
        {
          if (*Dbest == 0 || c < *cbest)
            {
              *Dbest = D;
              *cbest = c;
            }
        }
      else if (c <= climit)
        {
          double m = eds_mem (mo, phi, l, build_max_len (D));
          if (*Dbest == 0 || m < *mbest || (m == *mbest && c < *cbest))
            {
              *Dbest = D;
              *cbest = c;
              *mbest = m;
            }
        }
    }
  /* phi(D) <= 2^28, and phimax (the GPU's memory: see eds_plan) */
  for (i = idx; i < EDS_NODDP; i++)
    if (phi * (eds_oddp[i] - 1) <= ((int64_t) 1 << 28)
        && (mo->phimax <= 0
            || (double) (phi * (eds_oddp[i] - 1)) <= mo->phimax))
      eds_best_D (mo, B2min, B2, Dbest, cbest, climit, mbest, i + 1,
                  D * eds_oddp[i], phi * (eds_oddp[i] - 1));
}

/* Modelled time of one mulmod, a deterministic function of the number of
   limbs of N (so that D and l depend only on N's size, B2min, B2 and
   -maxmem, not on timing noise): fitted to the measured MODMULN times on
   the reference machine, 85 ns at 11 limbs and 165 ns at 16 limbs
   (t ~ limbs^1.78).  Only ratios to the NTT constant EDS_CN matter. */
static double
model_tmul (mpmod_t modulus)
{
  double n = (double) mpz_size (modulus->orig_modulus);
  if (n < 1.)
    n = 1.;
  return 85e-9 * pow (n / 11.0, 1.78);
}

/* ------------------------------------------------------------------ */
/* entry point                                                         */

/* Validation done by ecm () before stage 1: Dopt = 1 (automatic) or a valid
   D = 2 * odd squarefree > 1, and B2 < 2^62.  Returns 0 if valid. */
int
eds_check_params (long Dopt, mpz_t B2)
{
  summand_t sm[EDS_MAXSUM];
  if (Dopt > 1 && summands ((int64_t) Dopt, sm) < 0)
    {
      outputf (OUTPUT_ERROR, "Error, -edsD %ld: D must be 2 * (odd squarefree "
               "number > 1)\n", Dopt);
      return 1;
    }
  if (mpz_sgn (B2) < 0 || mpz_sizeinbase (B2, 2) > 61)
    {
      outputf (OUTPUT_ERROR, "Error, -eds needs B2 < 2^61\n");
      return 1;
    }
  return 0;
}

/* The plan eds_stage2 uses for these parameters (see eds_plan_t);
   exported so that the GPU port covers the same giant steps.  LMAX > 0
   caps the final transform length l (the GPU's longest: gpu_eds_lmax),
   automatic D has PHIMIN <= phi(D) <= PHIMAX (when > 0).  GPU: the GPU's
   cost model (gpu_eds.cu), where phi(D) + 2 > l makes a blocked final
   shift; otherwise the CPU's, with l >= phi(D) + 2.  Returns 0, 1 for a
   bad D or B2 (after an error message), or 2 if no D has PHIMIN <= phi(D)
   <= PHIMAX. */
int
eds_plan (eds_plan_t *pl, mpmod_t modulus, mpz_t B2min, mpz_t B2, long Dopt,
          double maxmem, unsigned long lmax, unsigned long phimin,
          unsigned long phimax, int gpu)
{
  int64_t D = 0, m0 = 0, m1 = 0;
  spv_size_t l = 0;
  double bestc = -1., climit;
  eds_model_t mo[1];
  char *env;

  if (mpz_sizeinbase (B2, 2) > 61)
    {
      outputf (OUTPUT_ERROR, "EDS stage 2: B2 too large\n");
      return 1;
    }
  mo->t_mul = model_tmul (modulus);
  mo->bits = (double) mpz_sizeinbase (modulus->orig_modulus, 2);
  mo->resbytes = (double) ((mpz_size (modulus->orig_modulus) + 1)
                           * sizeof (mp_limb_t) + 32);
  mo->maxbytes = maxmem;
  mo->lmax = (double) lmax;
  mo->phimin = (double) phimin;
  mo->phimax = (double) phimax;
  mo->gpu = gpu;
  if (Dopt > 1)
    {
      summand_t sm[EDS_MAXSUM];
      D = Dopt;
      if (summands (D, sm) < 0)
        {
          outputf (OUTPUT_ERROR, "EDS stage 2: D = %ld must be 2 * (odd "
                   "squarefree > 1)\n", (long) D);
          return 1;
        }
      mo->maxbytes = 0.;
      bestc = eds_total_cost (mo, D, B2min, B2, &l, &m0, &m1);
    }
  else
    {
      double mb = 0.;
      eds_best_D (mo, B2min, B2, &D, &bestc, 0., &mb, 0, 2, 1);
      if (D == 0)
        return 2;
      /* within EDS_TIE of the cheapest plan, the one with least memory */
      climit = bestc * (1.0 + EDS_TIE);
      D = 0;
      eds_best_D (mo, B2min, B2, &D, &bestc, climit, &mb, 0, 2, 1);
      bestc = eds_total_cost (mo, D, B2min, B2, &l, &m0, &m1);
    }
  pl->D = D;
  pl->phi = eulerphi_D (D);
  pl->zmax = zmax_D (D);
  pl->m0 = m0;
  pl->m1 = m1;
  pl->kn = window ((size_t) pl->phi) + pl->phi;
  pl->t_mul = mo->t_mul;
  pl->cost = bestc;
  pl->lb = build_max_len (D);
  pl->mem = eds_mem (mo, pl->phi, l, (spv_size_t) pl->lb);
  if ((env = getenv ("ECM_EDS_LOGL")) != NULL)
    l = (spv_size_t) 1 << atoi (env);
  if (l < (spv_size_t) pl->phi + 2 && !gpu)
    l = next_pow2 ((size_t) pl->phi + 2);
  pl->l = l;
  return 0;
}

/* The GPU's cost model (eds_gpu_step, eds_gpu_build) for the plan PL as it
   is (its D and l), seconds per curve */
double
eds_plan_gpu_cost (const eds_plan_t *pl, mpmod_t modulus)
{
  eds_model_t mo[1];
  int64_t K = pl->m1 + 1 - MAX (pl->m0, pl->kn);
  memset (mo, 0, sizeof (mo));
  mo->bits = (double) mpz_sizeinbase (modulus->orig_modulus, 2);
  mo->gpu = 1;
  if (K < 0)
    K = 0;
  return eds_gpu_build (mo, pl->phi)
         + (double) K * eds_gpu_step (mo, pl->phi, (double) pl->l);
}

/* EDS-BGS stage 2.  P holds the Weierstrass point (x, y) and a = P->A on
   y^2 = x^3 + a x + b (b implied).  Covers every unit in [B2min, B2].
   Dopt = 1 for automatic D, else D itself.  Returns ECM_NO_FACTOR_FOUND,
   ECM_FACTOR_FOUND_STEP2 (factor in f) or ECM_ERROR. */
int
eds_stage2 (mpz_t f, curve *P, mpmod_t modulus, mpz_t B2min, mpz_t B2,
            long Dopt, double maxmem)
{
  eds_t E[1];
  home_t H[1];
  eds_plan_t pl[1];
  int64_t D, m0, m1, kn, h, zmax, phi;
  spv_size_t l, lb;
  mpres_t acc;
  long st0, st, wt0, t_seq = 0, t_conv = 0, t_build, t_final;
  int youpi = ECM_NO_FACTOR_FOUND;
  char *env;

  st0 = cputime ();
  wt0 = realtime ();
  if (eds_plan (pl, modulus, B2min, B2, Dopt, maxmem, 0, 0, 0, 0) != 0)
    return ECM_ERROR;
  D = pl->D;
  l = (spv_size_t) pl->l;
  m0 = pl->m0;
  m1 = pl->m1;
  outputf (OUTPUT_VERBOSE, "EDS: modelled mulmod %.1fns, modelled stage 2 time %.2fs, "
           "memory %.0fMB\n", pl->t_mul * 1e9, pl->cost, pl->mem / 1048576.);
  if (getenv ("ECM_EDS_PLAN") != NULL)   /* print the plan only */
    {
      outputf (OUTPUT_NORMAL, "EDS plan: t_mul=%.1fns D=%ld phi=%ld l=2^%d K=%ld model %.2fs "
               "%.0fMB\n", pl->t_mul * 1e9, (long) D, (long) pl->phi,
               (int) ceil_log2 (l), (long) (m1 - m0 + 1), pl->cost,
               pl->mem / 1048576.);
      return ECM_NO_FACTOR_FOUND;
    }

  eds_init (E, modulus, P->x, P->y, P->A);
  E->D = D;
  E->t_mul = pl->t_mul;
  if ((env = getenv ("ECM_EDS_MODE")) != NULL)
    E->mode = (strcmp (env, "proj") == 0);
  if ((env = getenv ("ECM_EDS_CHAIN")) != NULL)
    E->chain_len = atol (env);
  h = D / 2;
  phi = eulerphi_D (D);
  zmax = zmax_D (D);
  kn = window ((size_t) phi) + phi;
  mpres_init (acc, modulus);
  mpres_set (acc, E->one, modulus);

  lb = (spv_size_t) pl->lb;
  E->ntt_max = MAX (l, lb);
  outputf (OUTPUT_VERBOSE, "EDS stage 2: D=%ld, phi(D)=%ld, giant steps "
           "m=%ld..%ld (K=%ld), covers units in [%ld, %ld]\n",
           (long) D, (long) phi, (long) m0, (long) m1, (long) (m1 - m0 + 1),
           (long) ((2 * m0 + 1) * h + zmax), (long) ((2 * m1 + 1) * h - zmax));
  st = cputime ();
  E->mpzspm = mpzspm_init (E->ntt_max, modulus->orig_modulus);
  if (E->mpzspm == NULL)
    {
      outputf (OUTPUT_ERROR, "EDS stage 2: mpzspm_init failed\n");
      youpi = ECM_ERROR;
      goto end;
    }
  outputf (OUTPUT_VERBOSE, "EDS: %u small primes, final NTT length 2^%d "
           "(%lu giant steps per block), mode %s\n",
           E->mpzspm->sp_num, (int) ceil_log2 (l),
           (unsigned long) (l - phi + 1), E->mode ? "projective" : "chains");

  if (eds_curve_setup (E) != EDS_OK)
    goto check;
  {
    int nthr = 1;
#ifdef _OPENMP
    nthr = omp_get_max_threads ();
#endif
    if ((env = getenv ("ECM_EDS_THREADS")) != NULL)
      nthr = atoi (env);
    if (nthr < 1)
      nthr = 1;
    workers_init (E, nthr);
  }
  if (make_IF (E, (size_t) phi) != EDS_OK)
    goto check;
  if (build_home (E, H) != EDS_OK)
    {
      if (H->T != NULL)
        vec_clear (H->T, H->n, E);
      H->T = NULL;
      goto check;
    }
  t_build = elltime (st, cputime ());
  outputf (OUTPUT_VERBOSE, "EDS: building Theta_Z on the home window took "
           "%ldms (shift progressions %ldms, NTT %ldms, CRT %ldms; mulmods: "
           "%llu total, %llu in shift progressions, %llu in psi singles)\n",
           t_build, E->tb_seq, E->t_ntt, E->t_crt, E->nmul, E->nmul_seqb,
           E->nmul_single);
  ASSERT_ALWAYS (H->n == (size_t) phi);
  ASSERT_ALWAYS (H->k0 + (int64_t) H->n == kn);
  st = cputime ();
  {
    int64_t m;
    /* giant steps inside the home window */
    for (m = m0; m <= m1 && m < kn; m++)
      MUL (E, acc, acc, H->T[m - H->k0]);
    if (m1 >= kn)
      final_shift (E, H, MAX (m0, kn), m1 + 1, l, acc, &t_seq, &t_conv, NULL);
  }
  vec_clear (H->T, H->n, E);
  t_final = elltime (st, cputime ());
  outputf (OUTPUT_VERBOSE, "EDS: final shift took %ldms (sequences and "
           "products %ldms, NTT and CRT %ldms: CRT in %ldms, NTT %ldms, CRT "
           "out %ldms)\n", t_final, t_seq, t_conv, E->tf_in, E->tf_ntt,
           E->tf_out);

check:
  if (E->status == EDS_OK && E->dead->n == 0
      && test_verbose (OUTPUT_RESVERBOSE))
    {
      /* reference value for other implementations (GPU): the product of
         Theta_Z over the home giant steps times the exact final-shift
         outputs; each raw convolution output carries one extra 1/rawone */
      mpz_t pr, ro;
      int64_t kf = (m1 >= kn) ? m1 + 1 - MAX (m0, kn) : 0;
      mpz_init (pr);
      mpz_init (ro);
      mpres_get_z (pr, acc, modulus);
      mpres_get_z (ro, E->rawone, modulus);
      mpz_powm_ui (ro, ro, (unsigned long) kf, E->N);
      mpz_mul (pr, pr, ro);
      mpz_mod (pr, pr, E->N);
      outputf (OUTPUT_RESVERBOSE, "EDS product (D=%ld, m=%ld..%ld): %Zd\n",
               (long) D, (long) m0, (long) m1, pr);
      mpz_clear (pr);
      mpz_clear (ro);
    }
  if (E->status == EDS_OK)
    {
      /* factor = (primes revealed by inversions) * gcd (product, cofactor):
         see inv_robust */
      mpz_gcd (f, acc, E->dead->R);
      mpz_mul (f, f, E->dead->found);
      if (E->dead->n > 0)
        outputf (OUTPUT_VERBOSE, "EDS: %d factor(s) revealed by inversions, "
                 "product %Zd; reported factor %Zd\n", E->dead->n,
                 E->dead->found, f);
      if (mpz_cmp_ui (f, 1) > 0)
        youpi = ECM_FACTOR_FOUND_STEP2;
    }
  else if (E->status == EDS_FOUND)
    {
      mpz_set (f, E->f);
      youpi = ECM_FACTOR_FOUND_STEP2;
      outputf (OUTPUT_VERBOSE, "EDS: factor found during %s\n", E->where);
    }
  else
    youpi = ECM_ERROR;
  outputf (OUTPUT_VERBOSE, "EDS: %llu mulmods (%.1f per phi(D)), %llu "
           "inversions, %llu psi singles, %llu progressions (%llu terms), "
           "%llu convolutions (total length %llu), conv cpu %ldms ntt / %ldms "
           "crt in the build\n", E->nmul, (double) E->nmul / (double) phi,
           E->ninv, E->nsingle, E->nseq, E->seqterms, E->nconv, E->convlen,
           E->t_ntt, E->t_crt);
end:
  mpres_clear (acc, modulus);
  workers_clear (E);
  eds_clear (E);
  outputf (OUTPUT_NORMAL, "Step 2 took %ldms\n", elltime (st0, cputime ()));
  outputf (OUTPUT_VERBOSE, "EDS: step 2 wall time %ldms\n",
           elltime (wt0, realtime ()));
  return youpi;
}
