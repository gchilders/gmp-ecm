/* edw_curve_test.c -- checks of edwards.c (-param 4), CPU only.

   Build (after make):
     gcc -O2 -I. -o gpu_dev/edw_curve_test gpu_dev/edw_curve_test.c \
         .libs/libecm.a -L/usr/local/lib -lgmp -lm
   (a -gpu build also needs -L/usr/local/cuda/lib64 -lcudart -lstdc++)

   gpu_dev/edw_curve_test vectors < FILE
       FILE: lines "N k d xE yE A u0" or "N k fail" from
       gpu_dev/curves/t6_check.gp's t6_vectors(): edw_t6_curve must give
       the same values (or a factor), and edw_t6_curves on the k of one N
       (runs of consecutive k chained) the same as edw_t6_curve.
   gpu_dev/edw_curve_test stage1 N B1 K0 COUNT W
       for curves K0 .. K0+COUNT-1: the GMP reference Edwards stage 1
       (edw_ref_stage1 with the width-W op stream of compute_s (B1)),
       mapped to the Montgomery x by edw_to_montgomery, against an
       independent Montgomery ladder on (A, u0) with the same s; the op
       stream summed back to s.
   gpu_dev/edw_curve_test order P K
       (P prime, small): the order of the Edwards point mod P by brute
       force against the Montgomery point's (birational equivalence).
   Exit status 1 on any mismatch. */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ecm-impl.h"

static int fails = 0;

static int
cmp_or_fail (const char *what, const mpz_t a, const mpz_t b, const mpz_t N,
             unsigned long k)
{
  mpz_t t;
  int r;
  mpz_init (t);
  mpz_sub (t, a, b);
  mpz_mod (t, t, N);
  r = mpz_sgn (t) != 0;
  if (r)
    {
      gmp_printf ("MISMATCH %s k=%lu N=%Zd\n  got %Zd\n  ref %Zd\n", what, k,
                  N, a, b);
      fails++;
    }
  mpz_clear (t);
  return r;
}

#define MAXV 4096

static void
vectors (void)
{
  char line[1 << 16];
  mpz_t N, lastN, f, v[5], g[5];
  static mpz_t refv[MAXV][5];
  static uint32_t ks[MAXV];
  static int reffail[MAXV];
  unsigned nk = 0, total = 0, small = 0, i;
  int j;
  mpz_init (N);
  mpz_init_set_ui (lastN, 0);
  mpz_init (f);
  for (j = 0; j < 5; j++)
    {
      mpz_init (v[j]);
      mpz_init (g[j]);
    }
  for (i = 0; i < MAXV; i++)
    for (j = 0; j < 5; j++)
      mpz_init (refv[i][j]);

  for (;;)
    {
      char *p = fgets (line, sizeof line, stdin), *tok;
      int fail = 0, ret;
      unsigned long k = 0;
      if (p != NULL)
        {
          tok = strtok (line, " \n");
          if (tok == NULL)
            continue;
          mpz_set_str (N, tok, 10);
          k = strtoul (strtok (NULL, " \n"), NULL, 10);
          tok = strtok (NULL, " \n");
          if (strcmp (tok, "fail") == 0)
            fail = 1;
          else
            for (j = 0; j < 5; j++)
              {
                mpz_set_str (v[j], tok, 10);
                tok = strtok (NULL, " \n");
              }
        }
      /* a new N (or the end): the batch over the previous one */
      if (p == NULL || mpz_cmp (N, lastN) != 0)
        {
          if (nk > 0)
            {
              mpz_t *bd = malloc (5 * nk * sizeof (mpz_t)), *bf = bd + 4 * nk;
              int *bret = malloc (nk * sizeof (int));
              for (i = 0; i < 5 * nk; i++)
                mpz_init (bd[i]);
              edw_t6_curves (bret, bf, bd, bd + nk, bd + 2 * nk, bd + 3 * nk,
                             ks, nk, lastN);
              for (i = 0; i < nk; i++)
                {
                  if (reffail[i])
                    continue;
                  if (bret[i] != ECM_NO_FACTOR_FOUND)
                    {
                      gmp_printf ("MISMATCH batch k=%u fails (%Zd)\n", ks[i],
                                  bf[i]);
                      fails++;
                      continue;
                    }
                  for (j = 0; j < 4; j++)
                    cmp_or_fail ("batch", bd[j * nk + i], refv[i][j], lastN,
                                 ks[i]);
                }
              for (i = 0; i < 5 * nk; i++)
                mpz_clear (bd[i]);
              free (bd);
              free (bret);
            }
          nk = 0;
          mpz_set (lastN, N);
        }
      if (p == NULL)
        break;
      total++;
      {
        mpz_t kk;
        mpz_init_set_ui (kk, k);
        ret = edw_t6_curve (f, g[0], g[1], g[2], g[3], g[4], kk, N);
        mpz_clear (kk);
      }
      if (fail)
        {
          if (ret != ECM_FACTOR_FOUND_STEP1)
            printf ("note: k=%lu: reference fails, C made a curve\n", k);
        }
      else if (ret != ECM_NO_FACTOR_FOUND && mpz_sizeinbase (f, 2) <= 33)
        /* allowed: k Q is computed through other multiples of Q (edwards.c),
           and for a prime p < 2^33 one of them can be O mod p (ord (Q mod
           p) < 2^33) while k Q is not: a factor met during construction */
        small++;
      else if (ret != ECM_NO_FACTOR_FOUND)
        {
          gmp_printf ("MISMATCH k=%lu: C finds %Zd, reference has a curve\n",
                      k, f);
          fails++;
        }
      else
        {
          static const char *nm[5] = { "d", "xE", "yE", "A", "u0" };
          for (j = 0; j < 5; j++)
            cmp_or_fail (nm[j], g[j], v[j], N, k);
        }
      if (nk < MAXV)
        {
          ks[nk] = (uint32_t) k;
          reffail[nk] = fail || ret != ECM_NO_FACTOR_FOUND;
          for (j = 0; j < 5; j++)
            mpz_set (refv[nk][j], v[j]);
          nk++;
        }
    }
  printf ("vectors: %u checked, %u small factors (< 2^33) met during "
          "construction, %d mismatches\n", total, small, fails);
}

/* x-only Montgomery ladder: x of [s](u0 : 1) on A, z in zout */
static void
mont_ladder (mpz_t xout, mpz_t zout, const mpz_t A, const mpz_t u0,
             const mpz_t s, const mpz_t N)
{
  mpz_t a24, x1, z1, x2, z2, t1, t2, t3, t4;
  long i;
  mpz_init (a24); mpz_init (x1); mpz_init (z1); mpz_init (x2); mpz_init (z2);
  mpz_init (t1); mpz_init (t2); mpz_init (t3); mpz_init (t4);
  /* a24 = (A+2)/4 */
  mpz_add_ui (a24, A, 2);
  mpz_set_ui (t1, 4);
  mpz_invert (t1, t1, N);
  mpz_mul (a24, a24, t1);
  mpz_mod (a24, a24, N);
  mpz_set_ui (x1, 1); mpz_set_ui (z1, 0);   /* O */
  mpz_set (x2, u0); mpz_set_ui (z2, 1);     /* P */
  for (i = (long) mpz_sizeinbase (s, 2) - 1; i >= 0; i--)
    {
      int b = mpz_tstbit (s, i);
      if (b) { mpz_swap (x1, x2); mpz_swap (z1, z2); }
      /* (x2:z2) <- (x1:z1) + (x2:z2), (x1:z1) <- 2 (x1:z1), difference P */
      mpz_add (t1, x1, z1); mpz_sub (t2, x1, z1);
      mpz_add (t3, x2, z2); mpz_sub (t4, x2, z2);
      mpz_mul (t3, t3, t2); mpz_mul (t4, t4, t1);
      mpz_add (x2, t3, t4); mpz_mul (x2, x2, x2); mpz_mod (x2, x2, N);
      mpz_sub (z2, t3, t4); mpz_mul (z2, z2, z2); mpz_mul (z2, z2, u0);
      mpz_mod (z2, z2, N);
      mpz_mul (t1, t1, t1); mpz_mul (t2, t2, t2);
      mpz_mul (x1, t1, t2); mpz_mod (x1, x1, N);
      mpz_sub (t3, t1, t2);
      mpz_mul (t4, t3, a24); mpz_add (t4, t4, t2);
      mpz_mul (z1, t3, t4); mpz_mod (z1, z1, N);
      if (b) { mpz_swap (x1, x2); mpz_swap (z1, z2); }
    }
  mpz_set (xout, x1);
  mpz_set (zout, z1);
  mpz_clear (a24); mpz_clear (x1); mpz_clear (z1); mpz_clear (x2);
  mpz_clear (z2); mpz_clear (t1); mpz_clear (t2); mpz_clear (t3);
  mpz_clear (t4);
}

static void
stage1 (const char *Ns, double B1, unsigned long k0, unsigned count, int w)
{
  mpz_t N, s, t, *d, *xe, *ye, *A, *u0, *X, *Y, *Z, *fac, *xm, kk, f;
  uint32_t *ops;
  size_t nops, o;
  uint64_t nd, na;
  unsigned i, nbad = 0, nfound = 0;
  int *found;
  mpz_init_set_str (N, Ns, 0);
  mpz_init (s);
  mpz_init (t);
  mpz_init (kk);
  mpz_init (f);
  compute_s (s, (ecm_uint) B1, NULL);
  ops = edw_ref_recode (s, w, &nops, &nd, &na);
  /* sum the stream back */
  mpz_set_ui (t, 2 * (ops[0] & 0xfff) + 1);
  for (o = 1; o < nops; o++)
    {
      mpz_mul_2exp (t, t, ops[o] >> 16);
      if (!(ops[o] & 0x2000))
        {
          unsigned long e = 2 * (ops[o] & 0xfff) + 1;
          if (ops[o] & 0x1000)
            mpz_sub_ui (t, t, e);
          else
            mpz_add_ui (t, t, e);
        }
    }
  if (mpz_cmp (t, s) != 0)
    {
      printf ("MISMATCH recode does not sum to s\n");
      fails++;
    }
  printf ("s: %zu bits, w=%d: %zu ops, %lu doublings, %lu additions\n",
          mpz_sizeinbase (s, 2), w, nops, (unsigned long) nd,
          (unsigned long) na);
  d = malloc (10 * count * sizeof (mpz_t));
  xe = d + count; ye = xe + count; A = ye + count; u0 = A + count;
  X = u0 + count; Y = X + count; Z = Y + count; fac = Z + count;
  xm = fac + count;
  found = malloc (count * sizeof (int));
  for (i = 0; i < 10 * count; i++)
    mpz_init (d[i]);
  for (i = 0; i < count; i++)
    {
      mpz_set_ui (kk, k0 + i);
      if (edw_t6_curve (f, d[i], xe[i], ye[i], A[i], u0[i], kk, N)
          != ECM_NO_FACTOR_FOUND)
        {
          gmp_printf ("curve %lu: factor %Zd in construction\n", k0 + i, f);
          mpz_set_ui (xe[i], 0); mpz_set_ui (ye[i], 1); mpz_set_ui (d[i], 2);
          mpz_set_ui (A[i], 0);
        }
    }
  nbad = edw_ref_stage1 (X, Y, Z, fac, N, (const mpz_t *) xe,
                         (const mpz_t *) ye, (const mpz_t *) d, count, ops,
                         nops, w, 0, NULL, NULL);
  edw_to_montgomery (xm, found, X, Y, Z, NULL, count, N);
  for (i = 0; i < count; i++)
    {
      mpz_t xr, zr, g;
      if (mpz_sgn (A[i]) == 0)
        continue;
      mpz_init (xr); mpz_init (zr); mpz_init (g);
      mont_ladder (xr, zr, A[i], u0[i], s, N);
      mpz_gcd (g, zr, N);
      if (mpz_sgn (fac[i]) != 0)
        gmp_printf ("curve %lu: table factor %Zd (Montgomery gcd %Zd)\n",
                    k0 + i, fac[i], g);
      else if (found[i])
        {
          nfound++;
          if (mpz_cmp (g, xm[i]) != 0)
            {
              gmp_printf ("MISMATCH curve %lu: Edwards factor %Zd, "
                          "Montgomery %Zd\n", k0 + i, xm[i], g);
              fails++;
            }
          else
            gmp_printf ("curve %lu: stage-1 factor %Zd (both)\n", k0 + i, g);
        }
      else if (mpz_cmp_ui (g, 1) != 0)
        {
          gmp_printf ("MISMATCH curve %lu: Montgomery finds %Zd, Edwards "
                      "not\n", k0 + i, g);
          fails++;
        }
      else
        {
          mpz_invert (zr, zr, N);
          mpz_mul (xr, xr, zr);
          mpz_mod (xr, xr, N);
          cmp_or_fail ("stage1 x", xm[i], xr, N, k0 + i);
        }
      mpz_clear (xr); mpz_clear (zr); mpz_clear (g);
    }
  printf ("stage1: %u curves, %u table factors, %u stage-1 factors, %d "
          "mismatches\n", count, nbad, nfound, fails);
  for (i = 0; i < 10 * count; i++)
    mpz_clear (d[i]);
  free (d);
  free (found);
  free (ops);
}

/* order of (x, y) on -x^2+y^2 = 1+dx^2y^2 mod p by repeated addition
   (affine, unified a = -1 law), and of the Montgomery x-only point */
static void
order (unsigned long p, unsigned long k)
{
  mpz_t P, f, d, xe, ye, A, u0, kk, x, y, t, u, v, w, s;
  unsigned long n, ordE = 0, ordM = 0;
  mpz_init_set_ui (P, p);
  mpz_init (f); mpz_init (d); mpz_init (xe); mpz_init (ye); mpz_init (A);
  mpz_init (u0); mpz_init_set_ui (kk, k);
  mpz_init (x); mpz_init (y); mpz_init (t); mpz_init (u); mpz_init (v);
  mpz_init (w); mpz_init (s);
  if (edw_t6_curve (f, d, xe, ye, A, u0, kk, P) != ECM_NO_FACTOR_FOUND)
    {
      printf ("order: curve fails mod p\n");
      return;
    }
  /* check on curve */
  mpz_mul (t, xe, xe); mpz_mul (u, ye, ye);
  mpz_sub (v, u, t);                       /* -x^2 + y^2 */
  mpz_mul (w, t, u); mpz_mul (w, w, d); mpz_add_ui (w, w, 1);
  mpz_sub (v, v, w); mpz_mod (v, v, P);
  if (mpz_sgn (v) != 0)
    {
      printf ("MISMATCH point not on curve mod %lu\n", p);
      fails++;
    }
  mpz_set (x, xe); mpz_set (y, ye);
  for (n = 1; n < 4 * p; n++)
    {
      if (mpz_sgn (x) == 0 && mpz_cmp_ui (y, 1) == 0)
        {
          ordE = n;
          break;
        }
      /* (x,y) + (xe,ye): x3 = (x y2 + y x2)/(1 + d x x2 y y2),
         y3 = (y y2 + x x2)/(1 - d x x2 y y2)   (a = -1) */
      mpz_mul (t, x, xe); mpz_mul (u, y, ye);
      mpz_mul (w, t, u); mpz_mul (w, w, d); mpz_mod (w, w, P);
      mpz_mul (v, x, ye); mpz_addmul (v, y, xe);
      mpz_add_ui (s, w, 1);
      if (!mpz_invert (s, s, P))
        break;                  /* an exceptional sum of the affine law */
      mpz_mul (v, v, s);
      mpz_add (u, u, t);
      mpz_ui_sub (s, 1, w); mpz_mod (s, s, P);
      if (!mpz_invert (s, s, P))
        break;
      mpz_mul (y, u, s); mpz_mod (y, y, P);
      mpz_mod (x, v, P);
    }
  /* Montgomery: smallest n with [n] u0 = O by the ladder */
  for (n = 1; n < 4 * p; n++)
    {
      mpz_set_ui (s, n);
      mont_ladder (x, t, A, u0, s, P);
      if (mpz_sgn (t) == 0)
        {
          ordM = n;
          break;
        }
    }
  if (ordE == 0)
    printf ("order mod %lu, k=%lu: Edwards: exceptional affine sum (not "
            "counted), Montgomery %lu\n", p, k, ordM);
  else
    printf ("order mod %lu, k=%lu: Edwards %lu, Montgomery %lu\n", p, k,
            ordE, ordM);
  if (ordE != 0 && ordE != ordM)
    fails++;
}

int
main (int argc, char **argv)
{
  if (argc >= 2 && strcmp (argv[1], "vectors") == 0)
    vectors ();
  else if (argc >= 7 && strcmp (argv[1], "stage1") == 0)
    stage1 (argv[2], atof (argv[3]), strtoul (argv[4], NULL, 10),
            (unsigned) atoi (argv[5]), atoi (argv[6]));
  else if (argc >= 4 && strcmp (argv[1], "order") == 0)
    order (strtoul (argv[2], NULL, 10), strtoul (argv[3], NULL, 10));
  else
    {
      fprintf (stderr, "usage: see the top of edw_curve_test.c\n");
      return 2;
    }
  return fails ? 1 : 0;
}
