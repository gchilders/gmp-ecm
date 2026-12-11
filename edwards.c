/* edwards.c - the twisted Edwards parametrization ECM_PARAM_EDWARDS_Z6
   (-param 4): curve construction, and a GMP reference for the GPU's
   Edwards stage 1.

Copyright 2026 Greg Childers.

This file is part of the ECM Library.

The ECM Library is free software; you can redistribute it and/or modify
it under the terms of the GNU Lesser General Public License as published by
the Free Software Foundation; either version 3 of the License, or (at your
option) any later version.

The ECM Library is distributed in the hope that it will be useful, but
WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY
or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU Lesser General Public
License for more details.

You should have received a copy of the GNU Lesser General Public License
along with the ECM Library; see the file COPYING.LIB.  If not, see
http://www.gnu.org/licenses/ or write to the Free Software Foundation, Inc.,
51 Franklin St, Fifth Floor, Boston, MA 02110-1301, USA. */

/* THE CURVES (ECM_PARAM_EDWARDS_Z6 = 4, "-sigma 4:k", k >= 2).

   Twisted Edwards curves  -x^2 + y^2 = 1 + d x^2 y^2  (a = -1) with a
   rational torsion point of order 6, from Bernstein, Birkner and Lange,
   "Starfish on strike" (Latincrypt 2010, eecm.cr.yp.to/a1ecm-20100614.pdf),
   Theorem 5.4: a point (u, v) on the rank-1 curve
       V^2 = U^3 - U^2/2304 - 5U/221184 + 1/28311552
   gives sigma = (1 - 96u)/(96u), r = v/u^2, alpha = sigma^2 - 5,
   beta = 4 sigma and d = (beta + alpha)^3 (beta - 3 alpha)/(r (beta - alpha))^2.
   Curve k is built from (u, v) = k Q0, Q0 = (1/192, 1/4608) the generator
   (k = 1 gives sigma = 1, a singular curve; k >= 2 never does over Q).
   This is gpu_dev/curves/families.gp's fam_T6 (family "T6" of
   gpu_dev/curves/REPORT.md, verified there by torsion and point counts).

   Here the same computation in an integral short Weierstrass model:
   X = 9216 U, Y = 884736 V (= 96^2 U, 96^3 V) gives
   Y^2 = X^3 - 4X^2 - 1920X + 27648 with Q0 = (48, 192), and
   x = 36X - 48, y = 216Y the short form
       E_aux:  y^2 = x^3 - 2495232 x + 1170284544,   Q = (1680, 41472)
   (rank 1, torsion Z/2 x Z/2; Q = 1 Q0).  In terms of (x, y) = k Q:
       s = (3408 - x)/(x + 48)       (= sigma),
       r = 576 y / (x + 48)^2        (r^2 = (s-5)(s+1)(s+3)(3s-5)),
   and the curve and its starting point are
       d   = -(s-3)(s-1)^3(s+5)^3(3s+5) / ((s-5)^3 (s+1)^3 (s+3)(3s-5))
       x_E = 2 s r / ((s-1)(s+5)(s^2+5))
       y_E = (s-5)(s+1)(s^4+4s^3+6s^2-20s+25)
             / ((s-1)(s+5)(s^4-4s^3+6s^2+20s+25)).
   (gpu_dev/curves/t6_check.gp derives these from the theorem's d and checks
   them: d equals fam_T6's d, (x_E, y_E) is on the curve.)

   The curve is Suyama's curve (GMP-ECM -param 0) for the rational sigma = s
   in Edwards form: its Montgomery form  B v^2 = u^3 + A u^2 + u  (Bernstein,
   Birkner, Joye, Lange, Peters, "Twisted Edwards curves", Thm 3.2:
   A = 2(a+d)/(a-d), B = 4/(a-d), u = (1+y)/(1-y), v = u/x) has exactly
   Suyama's
       A  = (4s - (s^2-5))^3 (3(s^2-5) + 4s) / (16 s (s^2-5)^3) - 2,
       u0 = (s^2-5)^3 / (4s)^3     (Suyama's x0, = (1+y_E)/(1-y_E)),
   and the rank-1 condition is what makes u0 a point of the twist B =
   -4/(1+d), i.e. what gives the Edwards point a rational x_E.  So the CPU
   runs -param 4 as Montgomery curve (A, u0) with GMP-ECM's ordinary stage 1
   (birational, same group), and the GPU's Edwards result (X:Y:Z) maps to
   the Montgomery x-coordinate (Z+Y)/(Z-Y) of the same multiple.

   HOW k Q IS COMPUTED.  In Jacobian coordinates mod N, as the anchor
   a = k - (k mod 256) times Q (left-to-right double-and-add; for a = 0
   the doubling 2Q) followed by k - a (or k - 2) additions of Q.  A GPU batch
   of consecutive sigmas therefore costs one addition per curve (and one
   double-and-add per 256 curves), and makes every curve with exactly the
   operations that the single-curve function uses for it: the results,
   including which curves meet a factor and the factor itself, are the same
   whether a curve is made alone (CPU) or in a batch (GPU).

   FACTORS DURING CONSTRUCTION.  Curve k inverts, in this order:
     e1 = Z of the Jacobian k Q (as above; Z = 0 mod p once a multiple of Q
          on the way is the point at infinity mod p),
     e2 = x + 48,
     e3 = s (s^2-5) (s-1)(s+5) (s^2+5) (s^4-4s^3+6s^2+20s+25) (s-5)(s+1)
          (s+3)(3s-5)
   and the first one that is not invertible mod N gives the factor
   gcd (e, N) (which may be N), as get_curve_from_param2 does for -param 2. */

#include <stdlib.h>
#include <string.h>
#include "ecm-impl.h"

#define AUX_A  "-2495232"
#define AUX_QX 1680
#define AUX_QY 41472

/* scratch for the arithmetic mod N */
typedef struct
{
  const __mpz_struct *N;
  mpz_t a, t1, t2, t3, t4, t5, t6, t7;
} edw_ctx;

static void
ctx_init (edw_ctx *c, const mpz_t N)
{
  c->N = N;
  mpz_init_set_str (c->a, AUX_A, 10);
  mpz_mod (c->a, c->a, N);
  mpz_init (c->t1);
  mpz_init (c->t2);
  mpz_init (c->t3);
  mpz_init (c->t4);
  mpz_init (c->t5);
  mpz_init (c->t6);
  mpz_init (c->t7);
}

static void
ctx_clear (edw_ctx *c)
{
  mpz_clear (c->a);
  mpz_clear (c->t1);
  mpz_clear (c->t2);
  mpz_clear (c->t3);
  mpz_clear (c->t4);
  mpz_clear (c->t5);
  mpz_clear (c->t6);
  mpz_clear (c->t7);
}

#define MULM(r, a, b) do { mpz_mul (r, a, b); mpz_mod (r, r, c->N); } while (0)
#define SQRM(r, a) do { mpz_mul (r, a, a); mpz_mod (r, r, c->N); } while (0)

/* Jacobian doubling on y^2 = x^3 + a x + b (dbl-2007-bl):
   XX=X^2, YY=Y^2, YYYY=YY^2, ZZ=Z^2, S=2((X+YY)^2-XX-YYYY), M=3XX+a ZZ^2,
   X3=M^2-2S, Y3=M(S-X3)-8YYYY, Z3=(Y+Z)^2-YY-ZZ.  A point of order 2 or
   the point at infinity (Z = 0 mod p) gives Z3 = 0 mod p. */
static void
jac_dbl (mpz_t X, mpz_t Y, mpz_t Z, edw_ctx *c)
{
  SQRM (c->t1, X);                  /* XX */
  SQRM (c->t2, Y);                  /* YY */
  SQRM (c->t3, c->t2);              /* YYYY */
  SQRM (c->t4, Z);                  /* ZZ */
  mpz_add (c->t5, X, c->t2);
  SQRM (c->t5, c->t5);
  mpz_sub (c->t5, c->t5, c->t1);
  mpz_sub (c->t5, c->t5, c->t3);
  mpz_mul_2exp (c->t5, c->t5, 1);
  mpz_mod (c->t5, c->t5, c->N);     /* S */
  SQRM (c->t6, c->t4);
  MULM (c->t6, c->t6, c->a);
  mpz_mul_ui (c->t7, c->t1, 3);
  mpz_add (c->t6, c->t6, c->t7);
  mpz_mod (c->t6, c->t6, c->N);     /* M */
  mpz_add (Z, Y, Z);
  SQRM (Z, Z);
  mpz_sub (Z, Z, c->t2);
  mpz_sub (Z, Z, c->t4);
  mpz_mod (Z, Z, c->N);             /* Z3 */
  SQRM (X, c->t6);
  mpz_submul_ui (X, c->t5, 2);
  mpz_mod (X, X, c->N);             /* X3 */
  mpz_sub (c->t5, c->t5, X);
  MULM (Y, c->t6, c->t5);
  mpz_submul_ui (Y, c->t3, 8);
  mpz_mod (Y, Y, c->N);             /* Y3 */
}

/* (X:Y:Z) += (x2, y2) affine (madd-2007-bl): Z1Z1=Z^2, U2=x2 Z1Z1,
   S2=y2 Z Z1Z1, H=U2-X, HH=H^2, I=4HH, J=H I, r=2(S2-Y), V=X I,
   X3=r^2-J-2V, Y3=r(V-X3)-2Y J, Z3=(Z+H)^2-Z1Z1-HH.  Z = 0 mod p (the
   point at infinity) and (X:Y:Z) = (x2, y2) mod p give Z3 = 0 mod p. */
static void
jac_madd (mpz_t X, mpz_t Y, mpz_t Z, unsigned long x2, unsigned long y2,
          edw_ctx *c)
{
  SQRM (c->t1, Z);                  /* Z1Z1 */
  mpz_mul_ui (c->t2, c->t1, x2);
  mpz_sub (c->t2, c->t2, X);
  mpz_mod (c->t2, c->t2, c->N);     /* H */
  MULM (c->t3, Z, c->t1);
  mpz_mul_ui (c->t3, c->t3, y2);
  mpz_sub (c->t3, c->t3, Y);
  mpz_mul_2exp (c->t3, c->t3, 1);
  mpz_mod (c->t3, c->t3, c->N);     /* r */
  SQRM (c->t4, c->t2);              /* HH */
  mpz_add (Z, Z, c->t2);
  SQRM (Z, Z);
  mpz_sub (Z, Z, c->t1);
  mpz_sub (Z, Z, c->t4);
  mpz_mod (Z, Z, c->N);             /* Z3 */
  mpz_mul_2exp (c->t4, c->t4, 2);   /* I */
  MULM (c->t5, c->t2, c->t4);       /* J */
  MULM (c->t6, X, c->t4);           /* V */
  SQRM (X, c->t3);
  mpz_sub (X, X, c->t5);
  mpz_submul_ui (X, c->t6, 2);
  mpz_mod (X, X, c->N);             /* X3 */
  mpz_sub (c->t6, c->t6, X);
  MULM (c->t6, c->t3, c->t6);
  MULM (c->t5, Y, c->t5);
  mpz_mul_2exp (c->t5, c->t5, 1);
  mpz_sub (Y, c->t6, c->t5);
  mpz_mod (Y, Y, c->N);             /* Y3 */
}

#define AUX_ANCHOR 256

/* (X:Y:Z) = k Q, k >= 2: the anchor a = k - (k mod AUX_ANCHOR) by
   left-to-right binary (a = 0: 2Q, doubled), then additions of Q up to k */
static void
aux_mul (mpz_t X, mpz_t Y, mpz_t Z, const mpz_t k, edw_ctx *c)
{
  long i;
  unsigned long r = mpz_fdiv_ui (k, AUX_ANCHOR);
  mpz_t a;
  mpz_init (a);
  mpz_sub_ui (a, k, r);
  mpz_set_ui (X, AUX_QX);
  mpz_set_ui (Y, AUX_QY);
  mpz_set_ui (Z, 1);
  if (mpz_sgn (a) == 0)
    {
      /* from 2Q (k >= 2; Q + Q is not an addition) */
      jac_dbl (X, Y, Z, c);
      r -= 2;
    }
  else
    for (i = (long) mpz_sizeinbase (a, 2) - 2; i >= 0; i--)
      {
        jac_dbl (X, Y, Z, c);
        if (mpz_tstbit (a, i))
          jac_madd (X, Y, Z, AUX_QX, AUX_QY, c);
      }
  for (; r > 0; r--)
    jac_madd (X, Y, Z, AUX_QX, AUX_QY, c);
  mpz_clear (a);
}

/* Batch inversion mod N (Montgomery's trick): inv[i] = 1/a[i] for the i
   with skip == NULL or skip[i] == 0.  An a[i] that is not invertible gets
   ok[i] = 0 and inv[i] = gcd (a[i], N) (then every element is inverted
   on its own, which is only the case when a factor is found).  Returns
   the number of such elements.  inv must not alias a. */
unsigned
edw_batch_invert (mpz_t *inv, int *ok, mpz_t *a, const int *skip,
                  unsigned n, const mpz_t N)
{
  unsigned i, last = n, bad = 0;
  mpz_t acc, t;
  mpz_init_set_ui (acc, 1);
  mpz_init (t);
  for (i = 0; i < n; i++)
    {
      ok[i] = 1;
      if (skip != NULL && skip[i])
        continue;
      mpz_mod (a[i], a[i], N);
      mpz_set (inv[i], acc);           /* prefix product before i */
      mpz_mul (acc, acc, a[i]);
      mpz_mod (acc, acc, N);
      last = i;
    }
  if (last == n)
    goto done;
  if (mpz_invert (acc, acc, N))
    {
      for (i = last + 1; i-- > 0;)
        {
          if (skip != NULL && skip[i])
            continue;
          mpz_mul (t, acc, inv[i]);   /* 1/a[i] */
          mpz_mul (acc, acc, a[i]);
          mpz_mod (acc, acc, N);
          mpz_mod (inv[i], t, N);
        }
    }
  else
    for (i = 0; i < n; i++)
      {
        if (skip != NULL && skip[i])
          continue;
        if (!mpz_invert (inv[i], a[i], N))
          {
            mpz_gcd (inv[i], a[i], N);
            ok[i] = 0;
            bad++;
          }
      }
 done:
  mpz_clear (acc);
  mpz_clear (t);
  return bad;
}

/* The s-polynomial factors of e3 for s: f[0..6] = s, s^2-5, (s-1)(s+5),
   s^2+5, s^4-4s^3+6s^2+20s+25, (s-5)(s+1), (s+3)(3s-5); returns e3 in E */
static void
t6_factors (mpz_t *f, mpz_t E, const mpz_t s, edw_ctx *c)
{
  int j;
  mpz_t *s2 = &c->t1;
  SQRM (*s2, s);
  mpz_set (f[0], s);
  mpz_sub_ui (f[1], *s2, 5);
  mpz_mul_2exp (f[2], s, 2);
  mpz_add (f[2], f[2], *s2);
  mpz_sub_ui (f[2], f[2], 5);            /* s^2+4s-5 */
  mpz_add_ui (f[3], *s2, 5);
  /* s^4-4s^3+6s^2+20s+25 = (s^2-2s)^2 + 2s^2 + 20s + 25 */
  mpz_submul_ui (*s2, s, 2);             /* s^2 - 2s */
  SQRM (f[4], *s2);
  SQRM (*s2, s);
  mpz_addmul_ui (f[4], *s2, 2);
  mpz_addmul_ui (f[4], s, 20);
  mpz_add_ui (f[4], f[4], 25);
  mpz_set (f[5], *s2);
  mpz_submul_ui (f[5], s, 4);
  mpz_sub_ui (f[5], f[5], 5);            /* s^2-4s-5 */
  mpz_mul_ui (f[6], *s2, 3);
  mpz_addmul_ui (f[6], s, 4);
  mpz_sub_ui (f[6], f[6], 15);           /* 3s^2+4s-15 */
  mpz_set_ui (E, 1);
  for (j = 0; j < 7; j++)
    {
      mpz_mod (f[j], f[j], c->N);
      MULM (E, E, f[j]);
    }
}

/* Given s, r and IE = 1/e3, the outputs (any may be NULL) */
static void
t6_finish (mpz_t d, mpz_t xE, mpz_t yE, mpz_t A, mpz_t u0, const mpz_t s,
           const mpz_t r, mpz_t *f, const mpz_t IE, edw_ctx *c)
{
  mpz_t inv[7], pre, t, u;
  int j;
  /* the inverses of the seven factors from 1/prod: inv[j] = prod_{i!=j} / prod */
  mpz_init (pre);
  mpz_init (t);
  mpz_init (u);
  for (j = 0; j < 7; j++)
    mpz_init (inv[j]);
  mpz_set_ui (pre, 1);
  for (j = 0; j < 7; j++)
    {
      mpz_set (inv[j], pre);
      MULM (pre, pre, f[j]);
    }
  mpz_set (pre, IE);                      /* 1/(f0..f6) */
  for (j = 7; j-- > 0;)
    {
      MULM (inv[j], inv[j], pre);         /* 1/f[j] */
      MULM (pre, pre, f[j]);
    }
  if (d != NULL)
    {
      /* -(s-3)(3s+5) f2^3 / (f5^3 f6) */
      mpz_sub_ui (t, s, 3);
      mpz_mul_ui (u, s, 3);
      mpz_add_ui (u, u, 5);
      MULM (t, t, u);
      SQRM (u, f[2]);
      MULM (u, u, f[2]);
      MULM (t, t, u);
      SQRM (u, inv[5]);
      MULM (u, u, inv[5]);
      MULM (t, t, u);
      MULM (t, t, inv[6]);
      mpz_neg (t, t);
      mpz_mod (d, t, c->N);
    }
  if (xE != NULL)
    {
      /* 2 s r / (f2 f3) */
      MULM (t, s, r);
      mpz_mul_2exp (t, t, 1);
      MULM (t, t, inv[2]);
      MULM (xE, t, inv[3]);
    }
  if (yE != NULL)
    {
      /* f5 (s^4+4s^3+6s^2-20s+25) / (f2 f4), the numerator quartic being
         f4 + 8s^3 - 40s */
      SQRM (u, s);
      MULM (u, u, s);
      mpz_mul_2exp (u, u, 3);
      mpz_submul_ui (u, s, 40);
      mpz_add (u, u, f[4]);
      MULM (t, f[5], u);
      MULM (t, t, inv[2]);
      MULM (yE, t, inv[4]);
    }
  if (A != NULL)
    {
      /* (4s - f1)^3 (3 f1 + 4s) / (16 f0 f1^3) - 2 */
      mpz_mul_2exp (t, s, 2);
      mpz_sub (t, t, f[1]);
      SQRM (u, t);
      MULM (t, t, u);
      mpz_mul_ui (u, f[1], 3);
      mpz_addmul_ui (u, s, 4);
      MULM (t, t, u);
      SQRM (u, inv[1]);
      MULM (u, u, inv[1]);
      MULM (t, t, u);
      MULM (t, t, inv[0]);
      /* / 16 (N odd) */
      for (j = 0; j < 4; j++)
        {
          if (mpz_odd_p (t))
            mpz_add (t, t, c->N);
          mpz_fdiv_q_2exp (t, t, 1);
        }
      mpz_sub_ui (t, t, 2);
      mpz_mod (A, t, c->N);
    }
  if (u0 != NULL)
    {
      /* f1^3 / (64 f0^3) */
      SQRM (u, f[1]);
      MULM (u, u, f[1]);
      SQRM (t, inv[0]);
      MULM (t, t, inv[0]);
      MULM (t, t, u);
      for (j = 0; j < 6; j++)
        {
          if (mpz_odd_p (t))
            mpz_add (t, t, c->N);
          mpz_fdiv_q_2exp (t, t, 1);
        }
      mpz_mod (u0, t, c->N);
    }
  for (j = 0; j < 7; j++)
    mpz_clear (inv[j]);
  mpz_clear (pre);
  mpz_clear (t);
  mpz_clear (u);
}

/* s, r from the affine aux point and 1/(x+48) */
static void
t6_sr (mpz_t s, mpz_t r, const mpz_t x, const mpz_t y, const mpz_t i48,
       edw_ctx *c)
{
  mpz_ui_sub (s, 3408, x);
  MULM (s, s, i48);
  SQRM (r, i48);
  MULM (r, r, y);
  mpz_mul_ui (r, r, 576);
  mpz_mod (r, r, c->N);
}

/* Curve k of -param 4, mod N (odd): the Edwards d, the starting point
   (xE, yE) and the Montgomery A and u0 (any output may be NULL).  Returns
   ECM_NO_FACTOR_FOUND; ECM_FACTOR_FOUND_STEP1 with the factor in F (which
   may be N) when an element of the construction is not invertible (see
   the top of the file); ECM_ERROR for k < 2. */
int
edw_t6_curve (mpz_t f, mpz_t d, mpz_t xE, mpz_t yE, mpz_t A, mpz_t u0,
              const mpz_t k, const mpz_t N)
{
  edw_ctx c[1];
  mpz_t X, Y, Z, e, s, r, fs[7];
  int j, ret = ECM_NO_FACTOR_FOUND;

  if (mpz_cmp_ui (k, 2) < 0)
    return ECM_ERROR;
  ctx_init (c, N);
  mpz_init (X);
  mpz_init (Y);
  mpz_init (Z);
  mpz_init (e);
  mpz_init (s);
  mpz_init (r);
  for (j = 0; j < 7; j++)
    mpz_init (fs[j]);

  aux_mul (X, Y, Z, k, c);
  /* e1 = Z */
  if (!mpz_invert (e, Z, N))
    {
      mpz_gcd (f, Z, N);
      ret = ECM_FACTOR_FOUND_STEP1;
      goto end;
    }
  SQRM (s, e);
  MULM (X, X, s);                         /* x = X/Z^2 */
  MULM (s, s, e);
  MULM (Y, Y, s);                         /* y = Y/Z^3 */
  /* e2 = x + 48 */
  mpz_add_ui (Z, X, 48);
  if (!mpz_invert (e, Z, N))
    {
      mpz_gcd (f, Z, N);
      ret = ECM_FACTOR_FOUND_STEP1;
      goto end;
    }
  t6_sr (s, r, X, Y, e, c);
  /* e3 */
  t6_factors (fs, Z, s, c);
  if (!mpz_invert (e, Z, N))
    {
      mpz_gcd (f, Z, N);
      ret = ECM_FACTOR_FOUND_STEP1;
      goto end;
    }
  t6_finish (d, xE, yE, A, u0, s, r, fs, e, c);

 end:
  for (j = 0; j < 7; j++)
    mpz_clear (fs[j]);
  mpz_clear (X);
  mpz_clear (Y);
  mpz_clear (Z);
  mpz_clear (e);
  mpz_clear (s);
  mpz_clear (r);
  ctx_clear (c);
  return ret;
}

/* The curves for the sigmas ks[0..n-1] (a GPU batch: consecutive sigmas
   cost one addition on E_aux each).  ret[i] is curve i's result as
   edw_t6_curve's return value, with the factor in f[i]; d, xE, yE, A as
   there (A may be NULL: then it is not computed).  The same results as
   edw_t6_curve for every curve (the same operations, see the top of the
   file), with three batched inversions for the batch. */
void
edw_t6_curves (int *ret, mpz_t *f, mpz_t *d, mpz_t *xE, mpz_t *yE, mpz_t *A,
               const uint32_t *ks, unsigned n, const mpz_t N)
{
  edw_ctx c[1];
  mpz_t *X, *Y, *Z, *I, *S, *R, *E, fs[7], kk, tmp;
  int *ok, *skip = NULL;
  unsigned i;
  int j;

  ctx_init (c, N);
  X = (mpz_t *) malloc (7 * (size_t) n * sizeof (mpz_t));
  ok = (int *) malloc (2 * (size_t) n * sizeof (int));
  ASSERT_ALWAYS (X != NULL && ok != NULL);
  Y = X + n; Z = Y + n; I = Z + n; S = I + n; R = S + n; E = R + n;
  skip = ok + n;
  for (i = 0; i < 7 * n; i++)
    mpz_init (X[i]);
  for (j = 0; j < 7; j++)
    mpz_init (fs[j]);
  mpz_init (kk);
  mpz_init (tmp);

  /* the chain: k Q by double-and-add where the sigma does not follow the
     previous one, else the previous point + Q */
  for (i = 0; i < n; i++)
    {
      ret[i] = ECM_NO_FACTOR_FOUND;
      skip[i] = 0;
      if (ks[i] < 2)
        {
          ret[i] = ECM_ERROR;
          skip[i] = 1;
          mpz_set_ui (Z[i], 1);
          continue;
        }
      if (i > 0 && ks[i] == ks[i - 1] + 1 && !skip[i - 1]
          && ks[i] % AUX_ANCHOR != 0)
        {
          mpz_set (X[i], X[i - 1]);
          mpz_set (Y[i], Y[i - 1]);
          mpz_set (Z[i], Z[i - 1]);
          jac_madd (X[i], Y[i], Z[i], AUX_QX, AUX_QY, c);
        }
      else
        {
          mpz_set_ui (kk, ks[i]);
          aux_mul (X[i], Y[i], Z[i], kk, c);
        }
    }
  /* e1 */
  edw_batch_invert (I, ok, Z, skip, n, N);
  for (i = 0; i < n; i++)
    {
      if (skip[i])
        continue;
      if (!ok[i])
        {
          mpz_set (f[i], I[i]);
          ret[i] = ECM_FACTOR_FOUND_STEP1;
          skip[i] = 2;                       /* done */
          continue;
        }
      SQRM (tmp, I[i]);
      MULM (X[i], X[i], tmp);
      MULM (tmp, tmp, I[i]);
      MULM (Y[i], Y[i], tmp);
      mpz_add_ui (E[i], X[i], 48);
    }
  /* e2 */
  edw_batch_invert (I, ok, E, skip, n, N);
  for (i = 0; i < n; i++)
    {
      if (skip[i])
        continue;
      if (!ok[i])
        {
          mpz_set (f[i], I[i]);
          ret[i] = ECM_FACTOR_FOUND_STEP1;
          skip[i] = 2;
          continue;
        }
      t6_sr (S[i], R[i], X[i], Y[i], I[i], c);
      t6_factors (fs, E[i], S[i], c);
    }
  /* e3 */
  edw_batch_invert (I, ok, E, skip, n, N);
  for (i = 0; i < n; i++)
    {
      if (skip[i])
        continue;
      if (!ok[i])
        {
          mpz_set (f[i], I[i]);
          ret[i] = ECM_FACTOR_FOUND_STEP1;
          continue;
        }
      t6_factors (fs, E[i], S[i], c);
      t6_finish (d[i], xE[i], yE[i], A != NULL ? A[i] : NULL, NULL, S[i],
                 R[i], fs, I[i], c);
    }

  for (i = 0; i < 7 * n; i++)
    mpz_clear (X[i]);
  for (j = 0; j < 7; j++)
    mpz_clear (fs[j]);
  mpz_clear (kk);
  mpz_clear (tmp);
  free (X);
  free (ok);
  ctx_clear (c);
}

/* -param 4 on the CPU: the Montgomery form (A, x0 = u0) of curve SIGMA,
   as the get_curve_from_param* functions (same return values). */
int
get_curve_from_param4 (mpz_t f, mpres_t A, mpres_t x0, mpz_t sigma,
                       mpmod_t n)
{
  mpz_t Az, uz;
  int ret;
  mpz_init (Az);
  mpz_init (uz);
  ret = edw_t6_curve (f, NULL, NULL, NULL, Az, uz, sigma, n->orig_modulus);
  if (ret == ECM_NO_FACTOR_FOUND)
    {
      mpres_set_z (A, Az, n);
      mpres_set_z (x0, uz, n);
    }
  mpz_clear (Az);
  mpz_clear (uz);
  return ret;
}

/* Montgomery x = (Z+Y)/(Z-Y) of the Edwards points (X[i]:Y[i]:Z[i]) of a
   batch (one batched inversion).  Z - Y = 0 mod p exactly when the point
   is the neutral element (0 : 1 : 1) mod p, i.e. the Montgomery point at
   infinity, so that is the stage-1 factor test: found[i] = 1 and
   xM[i] = gcd (Z - Y, N) (possibly N) for such a curve, else found[i] = 0
   and xM[i] the residue.  Curves with skip[i] set are left alone. */
void
edw_to_montgomery (mpz_t *xM, int *found, mpz_t *X, mpz_t *Y, mpz_t *Z,
                   const int *skip, unsigned n, const mpz_t N)
{
  mpz_t *e = (mpz_t *) malloc ((size_t) n * sizeof (mpz_t));
  int *ok = (int *) malloc ((size_t) n * sizeof (int));
  unsigned i;
  (void) X;
  ASSERT_ALWAYS (e != NULL && ok != NULL);
  for (i = 0; i < n; i++)
    {
      mpz_init (e[i]);
      if (skip == NULL || !skip[i])
        mpz_sub (e[i], Z[i], Y[i]);
    }
  edw_batch_invert (xM, ok, e, skip, n, N);
  for (i = 0; i < n; i++)
    {
      if (skip != NULL && skip[i])
        continue;
      found[i] = !ok[i];
      if (ok[i])
        {
          mpz_add (e[i], Z[i], Y[i]);
          mpz_mul (e[i], e[i], xM[i]);
          mpz_mod (xM[i], e[i], N);
        }
    }
  for (i = 0; i < n; i++)
    mpz_clear (e[i]);
  free (e);
  free (ok);
}

/******************************************************************************
*  GMP reference for the GPU's Edwards stage 1 (same interface and results   *
*  as gpu_edw_stage1 / gpu_edw_recode of gpu_edw.h)                          *
******************************************************************************/

#define EDW_OP_NOADD 0x2000u
#define EDW_OP_NEG   0x1000u
#define EDW_OP_IDX   0x0fffu
#define EDW_OP_SHIFT 16

/* width-W NAF of S > 0 as the op stream of gpu_edw.h, in time linear in
   the size of S: the nonzero digits are found from the low end (position
   and value only, about bits/(w+1) of them), then written from the top. */
uint32_t *
edw_ref_recode (const mpz_t s, int w, size_t *nops, uint64_t *ndbl,
                uint64_t *nadd)
{
  size_t bits, i, cap, nz = 0, m = 0, j;
  uint64_t *pos;
  int16_t *dig;
  uint32_t *ops;
  unsigned c = 0;
  uint64_t dbl = 0, add = 0, prev;

  if (mpz_sgn (s) <= 0 || w < 2 || w > 14)
    return NULL;
  bits = mpz_sizeinbase (s, 2);
  cap = bits / 2 + 2;     /* at most one nonzero digit in any two positions */
  pos = (uint64_t *) malloc (cap * sizeof (uint64_t));
  dig = (int16_t *) malloc (cap * sizeof (int16_t));
  ASSERT_ALWAYS (pos != NULL && dig != NULL);
  /* at position i the rest of s is floor (s / 2^i) + c, c in {0, 1} */
  for (i = 0; i < bits || c; )
    {
      unsigned b = (unsigned) mpz_tstbit (s, i) + c;
      long v;
      int k;
      if ((b & 1) == 0)
        {
          c = b >> 1;
          i++;
          continue;
        }
      v = (long) c;
      for (k = 0; k < w; k++)
        v += (long) mpz_tstbit (s, i + k) << k;
      if (v >= (1L << (w - 1)))
        {
          v -= 1L << w;
          c = 1;
        }
      else
        c = 0;
      ASSERT_ALWAYS (nz < cap);
      pos[nz] = i;
      dig[nz] = (int16_t) v;
      nz++;
      i += w;
    }
  ASSERT_ALWAYS (nz > 0 && dig[nz - 1] > 0);
  cap = 2 * nz + (size_t) (pos[nz - 1] / 65535) + 2;
  ops = (uint32_t *) malloc (cap * sizeof (uint32_t));
  ASSERT_ALWAYS (ops != NULL);
  ops[m++] = (uint32_t) ((dig[nz - 1] - 1) / 2);
  prev = pos[nz - 1];
  for (j = nz - 1; ; j--)
    {
      /* the doublings from prev down to the next digit (or to bit 0) */
      uint64_t to = j > 0 ? pos[j - 1] : 0, gap = prev - to;
      while (gap > 65535)
        {
          ops[m++] = (65535u << EDW_OP_SHIFT) | EDW_OP_NOADD;
          dbl += 65535;
          gap -= 65535;
        }
      if (j > 0)
        {
          int a = dig[j - 1] < 0 ? -dig[j - 1] : dig[j - 1];
          ops[m++] = ((uint32_t) gap << EDW_OP_SHIFT)
                     | (dig[j - 1] < 0 ? EDW_OP_NEG : 0)
                     | (uint32_t) ((a - 1) / 2);
          add++;
        }
      else if (gap > 0)
        ops[m++] = ((uint32_t) gap << EDW_OP_SHIFT) | EDW_OP_NOADD;
      dbl += gap;
      prev = to;
      if (j == 0)
        break;
    }
  ASSERT_ALWAYS (m <= cap);
  free (pos);
  free (dig);
  *nops = m;
  if (ndbl != NULL)
    *ndbl = dbl;
  if (nadd != NULL)
    *nadd = add;
  return ops;
}

/* extended twisted Edwards (a = -1) point (X : Y : Z : T), T = XY/Z */
typedef struct { mpz_t X, Y, Z, T; } ept;

/* doubling (dbl-2008-hwcd, a = -1): A=X^2, B=Y^2, C=2Z^2, D=-A,
   E=(X+Y)^2-A-B, G=D+B, F=G-C, H=D-B; X3=EF, Y3=GH, T3=EH, Z3=FG */
static void
ext_dbl (ept *P, edw_ctx *c)
{
  SQRM (c->t1, P->X);                     /* A */
  SQRM (c->t2, P->Y);                     /* B */
  SQRM (c->t3, P->Z);
  mpz_mul_2exp (c->t3, c->t3, 1);         /* C */
  mpz_add (c->t4, P->X, P->Y);
  SQRM (c->t4, c->t4);
  mpz_sub (c->t4, c->t4, c->t1);
  mpz_sub (c->t4, c->t4, c->t2);          /* E */
  mpz_sub (c->t5, c->t2, c->t1);          /* G = B - A */
  mpz_sub (c->t6, c->t5, c->t3);          /* F = G - C */
  mpz_add (c->t7, c->t1, c->t2);
  mpz_neg (c->t7, c->t7);                 /* H = -A - B */
  MULM (P->X, c->t4, c->t6);
  MULM (P->Y, c->t5, c->t7);
  MULM (P->T, c->t4, c->t7);
  MULM (P->Z, c->t6, c->t5);
}

/* P += (x2, y2) affine, k2 = 2d (add-2008-hwcd-3 with Z2 = 1, a = -1):
   A=(Y1-X1)(y2-x2), B=(Y1+X1)(y2+x2), C=T1 k2 x2 y2, D=2Z1, E=B-A, F=D-C,
   G=D+C, H=B+A; X3=EF, Y3=GH, T3=EH, Z3=FG */
static void
ext_madd (ept *P, const mpz_t x2, const mpz_t y2, const mpz_t k2xy,
          edw_ctx *c)
{
  mpz_sub (c->t1, P->Y, P->X);
  mpz_sub (c->t2, y2, x2);
  MULM (c->t1, c->t1, c->t2);             /* A */
  mpz_add (c->t2, P->Y, P->X);
  mpz_add (c->t3, y2, x2);
  MULM (c->t2, c->t2, c->t3);             /* B */
  MULM (c->t3, P->T, k2xy);               /* C */
  mpz_mul_2exp (c->t4, P->Z, 1);          /* D */
  mpz_sub (c->t5, c->t2, c->t1);          /* E */
  mpz_sub (c->t6, c->t4, c->t3);          /* F */
  mpz_add (c->t7, c->t4, c->t3);          /* G */
  mpz_add (c->t1, c->t2, c->t1);          /* H */
  MULM (P->X, c->t5, c->t6);
  MULM (P->Y, c->t7, c->t1);
  MULM (P->T, c->t5, c->t1);
  MULM (P->Z, c->t6, c->t7);
}

/* GMP reference of gpu_edw_stage1 (gpu_edw.h): for each curve the table
   P, 3P, ..., (2^(w-1)-1) P made affine with one batched inversion (a
   non-invertible element: factors[i] = gcd and X = Y = Z = 0), then the op
   stream.  Returns the number of curves whose table inversion failed. */
int
edw_ref_stage1 (mpz_t *X, mpz_t *Y, mpz_t *Z, mpz_t *factors,
                const mpz_t N, const mpz_t *x0, const mpz_t *y0,
                const mpz_t *d, unsigned ncurves, const uint32_t *ops,
                size_t nops, int w, int verbose, float *gputime,
                float *buildtime)
{
  edw_ctx c[1];
  unsigned i, nt = 1u << (w - 2), j;
  int bad = 0;
  mpz_t *tx, *ty, *tk, *tz, k2;
  int *ok;
  ept P, Q2;
  (void) verbose;

  if (gputime != NULL)
    *gputime = 0;
  if (buildtime != NULL)
    *buildtime = 0;
  ctx_init (c, N);
  tx = (mpz_t *) malloc (4 * (size_t) nt * sizeof (mpz_t));
  ok = (int *) malloc ((size_t) nt * sizeof (int));
  ASSERT_ALWAYS (tx != NULL && ok != NULL);
  ty = tx + nt; tk = ty + nt; tz = tk + nt;
  for (j = 0; j < 4 * nt; j++)
    mpz_init (tx[j]);
  mpz_init (k2);
  mpz_init (P.X); mpz_init (P.Y); mpz_init (P.Z); mpz_init (P.T);
  mpz_init (Q2.X); mpz_init (Q2.Y); mpz_init (Q2.Z); mpz_init (Q2.T);

  for (i = 0; i < ncurves; i++)
    {
      size_t o;
      mpz_set_ui (factors[i], 0);
      mpz_mul_2exp (k2, d[i], 1);
      mpz_mod (k2, k2, N);
      /* 2P in extended coordinates, then P_(j+1) = P_j + 2P (projective,
         unified addition with the affine 2P after normalising it would need
         an inversion: use the projective sum (add-2008-hwcd-3, general Z2) */
      mpz_mod (P.X, x0[i], N);
      mpz_mod (P.Y, y0[i], N);
      mpz_set_ui (P.Z, 1);
      MULM (P.T, P.X, P.Y);
      mpz_set (Q2.X, P.X); mpz_set (Q2.Y, P.Y); mpz_set (Q2.Z, P.Z);
      mpz_set (Q2.T, P.T);
      ext_dbl (&Q2, c);                   /* 2P */
      mpz_set (tx[0], P.X);
      mpz_set (ty[0], P.Y);
      mpz_set_ui (tz[0], 1);
      for (j = 1; j < nt; j++)
        {
          /* P += 2P, general addition: A=(Y1-X1)(Y2-X2), B=(Y1+X1)(Y2+X2),
             C=T1 k2 T2, D=2 Z1 Z2, ... */
          mpz_sub (c->t1, P.Y, P.X);
          mpz_sub (c->t2, Q2.Y, Q2.X);
          MULM (c->t1, c->t1, c->t2);
          mpz_add (c->t2, P.Y, P.X);
          mpz_add (c->t3, Q2.Y, Q2.X);
          MULM (c->t2, c->t2, c->t3);
          MULM (c->t3, P.T, Q2.T);
          MULM (c->t3, c->t3, k2);
          MULM (c->t4, P.Z, Q2.Z);
          mpz_mul_2exp (c->t4, c->t4, 1);
          mpz_sub (c->t5, c->t2, c->t1);
          mpz_sub (c->t6, c->t4, c->t3);
          mpz_add (c->t7, c->t4, c->t3);
          mpz_add (c->t1, c->t2, c->t1);
          MULM (P.X, c->t5, c->t6);
          MULM (P.Y, c->t7, c->t1);
          MULM (P.T, c->t5, c->t1);
          MULM (P.Z, c->t6, c->t7);
          mpz_set (tx[j], P.X);
          mpz_set (ty[j], P.Y);
          mpz_set (tz[j], P.Z);
        }
      /* affine table: one batched inversion of the Z */
      for (j = 0; j < nt; j++)
        mpz_set (tk[j], tz[j]);
      if (edw_batch_invert (tz, ok, tk, NULL, nt, N) != 0)
        {
          mpz_set_ui (k2, 1);
          for (j = 0; j < nt; j++)
            {
              mpz_mul (k2, k2, tk[j]);
              mpz_mod (k2, k2, N);
            }
          mpz_gcd (factors[i], k2, N);
          mpz_set_ui (X[i], 0);
          mpz_set_ui (Y[i], 0);
          mpz_set_ui (Z[i], 0);
          bad++;
          continue;
        }
      for (j = 0; j < nt; j++)
        {
          MULM (tx[j], tx[j], tz[j]);
          MULM (ty[j], ty[j], tz[j]);
          MULM (tk[j], tx[j], ty[j]);
          MULM (tk[j], tk[j], k2);          /* 2d x y */
        }
      /* the op stream */
      {
        uint32_t op = ops[0];
        unsigned idx = op & EDW_OP_IDX;
        mpz_set (P.X, tx[idx]);
        mpz_set (P.Y, ty[idx]);
        mpz_set_ui (P.Z, 1);
        MULM (P.T, P.X, P.Y);
      }
      for (o = 1; o < nops; o++)
        {
          uint32_t op = ops[o], nd = op >> EDW_OP_SHIFT, idx = op & EDW_OP_IDX;
          for (j = 0; j < nd; j++)
            ext_dbl (&P, c);
          if (op & EDW_OP_NOADD)
            continue;
          if (op & EDW_OP_NEG)
            {
              mpz_neg (Q2.X, tx[idx]);        /* -(x, y) = (-x, y) */
              mpz_neg (Q2.T, tk[idx]);
              ext_madd (&P, Q2.X, ty[idx], Q2.T, c);
            }
          else
            ext_madd (&P, tx[idx], ty[idx], tk[idx], c);
        }
      mpz_mod (X[i], P.X, N);
      mpz_mod (Y[i], P.Y, N);
      mpz_mod (Z[i], P.Z, N);
    }

  for (j = 0; j < 4 * nt; j++)
    mpz_clear (tx[j]);
  free (tx);
  free (ok);
  mpz_clear (k2);
  mpz_clear (P.X); mpz_clear (P.Y); mpz_clear (P.Z); mpz_clear (P.T);
  mpz_clear (Q2.X); mpz_clear (Q2.Y); mpz_clear (Q2.Z); mpz_clear (Q2.T);
  ctx_clear (c);
  return bad;
}
