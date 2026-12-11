/* eds_ref.c: eds2.c's own curve setup, psi_single, progressions and R_k
   table, the reference for eds_test.cu.  Includes eds2.c (its functions
   are static); built against libecm:

   gcc -O2 -I<build dir> -I.. -c eds_ref.c */

#include "../eds2.c"

static mpmod_t ref_mod;
static eds_t ref_E[1];
static int ref_live = 0;

static void
ref_free (void)
{
  if (ref_live)
    {
      eds_clear (ref_E);
      mpmod_clear (ref_mod);
      ref_live = 0;
    }
}

/* the curve y^2 = x^3 + a x + b through (x, y) mod N: CV6 = b, psi_2 ..
   psi_5, 1/(2y).  Returns 0, or nonzero if 2y is not invertible. */
int
eds_ref_init (const mpz_t N, const mpz_t x, const mpz_t y, const mpz_t a,
              mpz_t *cv6)
{
  mpres_t X, Y, A;
  int r;
  ref_free ();
  mpmod_init (ref_mod, N, ECM_MOD_DEFAULT);
  mpres_init (X, ref_mod);
  mpres_init (Y, ref_mod);
  mpres_init (A, ref_mod);
  mpres_set_z (X, x, ref_mod);
  mpres_set_z (Y, y, ref_mod);
  mpres_set_z (A, a, ref_mod);
  eds_init (ref_E, ref_mod, X, Y, A);
  ref_live = 1;
  mpres_clear (X, ref_mod);
  mpres_clear (Y, ref_mod);
  mpres_clear (A, ref_mod);
  r = eds_curve_setup (ref_E);
  mpres_get_z (cv6[0], ref_E->b, ref_mod);
  mpres_get_z (cv6[1], ref_E->p2, ref_mod);
  mpres_get_z (cv6[2], ref_E->p3, ref_mod);
  mpres_get_z (cv6[3], ref_E->p4, ref_mod);
  mpres_get_z (cv6[4], ref_E->p5, ref_mod);
  mpres_get_z (cv6[5], ref_E->ip2, ref_mod);
  return r != EDS_OK;
}

void
eds_ref_psi (int64_t k, mpz_t r)
{
  mpres_t t;
  mpres_init (t, ref_mod);
  psi_single (ref_E, t, k);
  mpres_get_z (r, t, ref_mod);
  mpres_clear (t, ref_mod);
}

/* OUT[j] = psi_{e + j step}, INV their inverses (if not NULL); MODE 0:
   chains, 1: projective.  Returns 0 or nonzero (eds2.c error). */
int
eds_ref_prog (int64_t e, int64_t step, size_t L, mpz_t *out, mpz_t *inv,
              int mode)
{
  mpres_t *o, *iv = NULL;
  size_t j;
  int r;
  ref_E->mode = mode;
  ref_E->status = EDS_OK;
  o = vec_init (L, ref_E);
  if (inv != NULL)
    iv = vec_init (L, ref_E);
  r = prog (ref_E, o, iv, e, step, L);
  for (j = 0; r == EDS_OK && j < L; j++)
    {
      mpres_get_z (out[j], o[j], ref_mod);
      if (inv != NULL)
        mpres_get_z (inv[j], iv[j], ref_mod);
    }
  vec_clear (o, L, ref_E);
  if (iv != NULL)
    vec_clear (iv, L, ref_E);
  return r != EDS_OK;
}

/* OUT[k] = 1/prod_{d=1..k} psi_{dD}, k < NMAX */
int
eds_ref_IF (int64_t D, size_t nmax, mpz_t *out)
{
  size_t k;
  int r;
  if (ref_E->IF != NULL)
    {
      vec_clear (ref_E->IF, ref_E->nIF, ref_E);
      ref_E->IF = NULL;
    }
  ref_E->D = D;
  ref_E->status = EDS_OK;
  r = make_IF (ref_E, nmax);
  for (k = 0; r == EDS_OK && k < nmax; k++)
    mpres_get_z (out[k], ref_E->IF[k], ref_mod);
  return r != EDS_OK;
}

/* eds2.c's shift for the current curve: OUT[i] = Theta_S[w0 + iD], i < M,
   from T[j], j < N1 (R_k table of D made for N1; schoolbook middle
   products).  Returns 0 or nonzero (eds2.c error). */
int
eds_ref_shift (int64_t D, mpz_t *T, size_t n1, int64_t v0, int64_t w0,
               size_t M, mpz_t *out)
{
  mpres_t *t, *o;
  size_t i;
  int r;
  if (ref_E->IF != NULL)
    {
      vec_clear (ref_E->IF, ref_E->nIF, ref_E);
      ref_E->IF = NULL;
    }
  ref_E->D = D;
  ref_E->status = EDS_OK;
  if (make_IF (ref_E, n1) != EDS_OK)
    return 1;
  t = vec_init (n1, ref_E);
  o = vec_init (M, ref_E);
  for (i = 0; i < n1; i++)
    mpres_set_z (t[i], T[i], ref_mod);
  r = shift (ref_E, o, t, n1, v0, w0, M);
  for (i = 0; r == EDS_OK && i < M; i++)
    mpres_get_z (out[i], o[i], ref_mod);
  vec_clear (t, n1, ref_E);
  vec_clear (o, M, ref_E);
  return r != EDS_OK;
}
