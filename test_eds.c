/* test_eds.c - unit tests for the EDS-BGS stage 2 (eds2.c).

   Build: make test_eds;  run: ./test_eds [seed] [quick]
   Exit status 0 iff every test passed.

   (a) psi_k against two independent computations: plain recursion on the
       division-polynomial formulas in mpz arithmetic, and x(kQ) = x -
       psi_{k-1} psi_{k+1} / psi_k^2 with x(kQ) from affine scalar
       multiplication;
   (b) progressions (both modes, with and without inverses) against psi_k;
   (c) the shift against Theta values computed directly, for both parities
       of n (one- and two-sequence forms) and random source/target offsets;
   (d) the build on the home window and the final shift (outputs up to the
       dropped units, which are recomputed here) against direct products;
   (e) the failure modes: c = 0, a target on the source grid, a recurrence
       through index 0, non-invertible values (factor found / gcd = N), and
       coverage of both ragged ends of [B2min, B2];
   all modulo primes and composites, in every modular representation. */

#include "eds2.c"

static gmp_randstate_t rs;
static int nfail = 0, ntest = 0;

#define CHECK(cond, ...) do { ntest++; if (!(cond)) { nfail++; \
  printf ("FAIL: "); } else printf ("ok:   "); \
  printf (__VA_ARGS__); printf ("\n"); fflush (stdout); } while (0)

static void
get (mpz_t r, const mpres_t x, eds_t *E)
{
  mpres_get_z (r, x, E->mod);
}

/* plain (mpz) division polynomials by the textbook recursion, k <= kmax */
static void
plain_psi (mpz_t *ps, int kmax, mpz_t N, mpz_t x, mpz_t y, mpz_t a, mpz_t b)
{
  int k;
  mpz_t t, u, i2y;
  mpz_inits (t, u, i2y, NULL);
  mpz_set_ui (ps[0], 0);
  mpz_set_ui (ps[1], 1);
  mpz_mul_ui (ps[2], y, 2);
  mpz_mod (ps[2], ps[2], N);
  /* psi3 = 3x^4 + 6ax^2 + 12bx - a^2 */
  mpz_pow_ui (t, x, 4); mpz_mul_ui (ps[3], t, 3);
  mpz_mul (t, x, x); mpz_mul (t, t, a); mpz_mul_ui (t, t, 6); mpz_add (ps[3], ps[3], t);
  mpz_mul (t, b, x); mpz_mul_ui (t, t, 12); mpz_add (ps[3], ps[3], t);
  mpz_mul (t, a, a); mpz_sub (ps[3], ps[3], t); mpz_mod (ps[3], ps[3], N);
  /* psi4 = 4y(x^6 + 5ax^4 + 20bx^3 - 5a^2x^2 - 4abx - 8b^2 - a^3) */
  mpz_pow_ui (u, x, 6);
  mpz_pow_ui (t, x, 4); mpz_mul (t, t, a); mpz_mul_ui (t, t, 5); mpz_add (u, u, t);
  mpz_pow_ui (t, x, 3); mpz_mul (t, t, b); mpz_mul_ui (t, t, 20); mpz_add (u, u, t);
  mpz_mul (t, a, a); mpz_mul (t, t, x); mpz_mul (t, t, x); mpz_mul_ui (t, t, 5); mpz_sub (u, u, t);
  mpz_mul (t, a, b); mpz_mul (t, t, x); mpz_mul_ui (t, t, 4); mpz_sub (u, u, t);
  mpz_mul (t, b, b); mpz_mul_ui (t, t, 8); mpz_sub (u, u, t);
  mpz_pow_ui (t, a, 3); mpz_sub (u, u, t);
  mpz_mul (u, u, y); mpz_mul_ui (u, u, 4); mpz_mod (ps[4], u, N);
  mpz_invert (i2y, ps[2], N);
  for (k = 5; k <= kmax; k++)
    {
      int m = k / 2;
      if (k & 1) /* psi_{2m+1} = psi_{m+2} psi_m^3 - psi_{m-1} psi_{m+1}^3 */
        {
          mpz_pow_ui (t, ps[m], 3); mpz_mul (t, t, ps[m + 2]);
          mpz_pow_ui (u, ps[m + 1], 3); mpz_mul (u, u, ps[m - 1]);
          mpz_sub (t, t, u);
        }
      else /* psi_2m = psi_m (psi_{m+2} psi_{m-1}^2 - psi_{m-2} psi_{m+1}^2)/2y */
        {
          mpz_mul (t, ps[m - 1], ps[m - 1]); mpz_mul (t, t, ps[m + 2]);
          mpz_mul (u, ps[m + 1], ps[m + 1]); mpz_mul (u, u, ps[m - 2]);
          mpz_sub (t, t, u); mpz_mul (t, t, ps[m]); mpz_mul (t, t, i2y);
        }
      mpz_mod (ps[k], t, N);
    }
  mpz_clears (t, u, i2y, NULL);
}

/* affine arithmetic: R = P + Q (inf flags); returns 0 if an inversion failed */
static int
aff_add (mpz_t rx, mpz_t ry, int *rinf, mpz_t px, mpz_t py, int pinf,
         mpz_t qx, mpz_t qy, int qinf, mpz_t a, mpz_t N)
{
  mpz_t l, t, x3;
  int ok = 1;
  if (pinf) { mpz_set (rx, qx); mpz_set (ry, qy); *rinf = qinf; return 1; }
  if (qinf) { mpz_set (rx, px); mpz_set (ry, py); *rinf = pinf; return 1; }
  mpz_inits (l, t, x3, NULL);
  mpz_sub (t, px, qx); mpz_mod (t, t, N);
  if (mpz_sgn (t) == 0)
    {
      mpz_add (t, py, qy); mpz_mod (t, t, N);
      if (mpz_sgn (t) == 0) { *rinf = 1; goto done; }
      /* doubling */
      mpz_mul (l, px, px); mpz_mul_ui (l, l, 3); mpz_add (l, l, a);
      mpz_mul_ui (t, py, 2);
      if (!mpz_invert (t, t, N)) { ok = 0; goto done; }
      mpz_mul (l, l, t); mpz_mod (l, l, N);
    }
  else
    {
      if (!mpz_invert (t, t, N)) { ok = 0; goto done; }
      mpz_sub (l, py, qy); mpz_mul (l, l, t); mpz_mod (l, l, N);
    }
  mpz_mul (x3, l, l); mpz_sub (x3, x3, px); mpz_sub (x3, x3, qx); mpz_mod (x3, x3, N);
  mpz_sub (t, px, x3); mpz_mul (t, t, l); mpz_sub (t, t, py); mpz_mod (ry, t, N);
  mpz_set (rx, x3);
  *rinf = 0;
done:
  mpz_clears (l, t, x3, NULL);
  return ok;
}

static int
aff_mul (mpz_t rx, mpz_t ry, int *rinf, uint64_t k, mpz_t px, mpz_t py,
         mpz_t a, mpz_t N)
{
  mpz_t qx, qy, sx, sy;
  int qinf = 1, sinf = 0, ok = 1;
  mpz_inits (qx, qy, sx, sy, NULL);
  mpz_set (sx, px); mpz_set (sy, py);
  while (k && ok)
    {
      if (k & 1)
        ok = aff_add (qx, qy, &qinf, qx, qy, qinf, sx, sy, sinf, a, N);
      k >>= 1;
      if (k && ok)
        ok = aff_add (sx, sy, &sinf, sx, sy, sinf, sx, sy, sinf, a, N);
    }
  mpz_set (rx, qx); mpz_set (ry, qy); *rinf = qinf;
  mpz_clears (qx, qy, sx, sy, NULL);
  return ok;
}

static void
random_prime (mpz_t p, int bits)
{
  mpz_urandomb (p, rs, bits);
  mpz_setbit (p, bits - 1);
  mpz_nextprime (p, p);
}

typedef struct { mpmod_t mod; eds_t E; curve P; } setup_t;

static void
setup (setup_t *S, mpz_t N, int repr)
{
  mpz_t t;
  mpz_init (t);
  mpmod_init (S->mod, N, repr);
  mpres_init (S->P.x, S->mod);
  mpres_init (S->P.y, S->mod);
  mpres_init (S->P.A, S->mod);
  mpz_urandomm (t, rs, N); mpres_set_z (S->P.x, t, S->mod);
  mpz_urandomm (t, rs, N); mpres_set_z (S->P.y, t, S->mod);
  mpz_urandomm (t, rs, N); mpres_set_z (S->P.A, t, S->mod);
  eds_init (&S->E, S->mod, S->P.x, S->P.y, S->P.A);
  ASSERT_ALWAYS (eds_curve_setup (&S->E) == EDS_OK);
  mpz_clear (t);
}

static void
unsetup (setup_t *S)
{
  eds_clear (&S->E);
  mpres_clear (S->P.x, S->mod);
  mpres_clear (S->P.y, S->mod);
  mpres_clear (S->P.A, S->mod);
  mpmod_clear (S->mod);
}

static void
use_ntt (eds_t *E, spv_size_t l)
{
  E->ntt_max = l;
  E->mpzspm = mpzspm_init (l, E->N);
}

/* (a) psi values */
static void
test_psi (mpz_t N, int repr)
{
  setup_t S;
  eds_t *E = &S.E;
  const int kmax = 300;
  mpz_t ps[301], x, y, a, b, v, w, t, X, Y;
  mpres_t r;
  int k, inf, ok = 1, okx = 1, nx = 0;
  setup (&S, N, repr);
  mpz_inits (x, y, a, b, v, w, t, X, Y, NULL);
  for (k = 0; k <= kmax; k++)
    mpz_init (ps[k]);
  mpres_init (r, E->mod);
  get (x, E->x, E); get (y, E->y, E); get (a, E->a, E); get (b, E->b, E);
  plain_psi (ps, kmax, N, x, y, a, b);
  for (k = -kmax; k <= kmax; k++)
    {
      psi_single (E, r, k);
      get (v, r, E);
      mpz_set (w, ps[k < 0 ? -k : k]);
      if (k < 0) { mpz_neg (w, w); mpz_mod (w, w, N); }
      if (mpz_cmp (v, w) != 0)
        {
          if (ok) gmp_printf ("  first mismatch k=%d\n  %Zd\n  %Zd\n", k, v, w);
          ok = 0;
        }
    }
  CHECK (ok, "psi_single vs plain recursion, repr %d", repr);
  /* x(kQ) = x - psi_{k-1} psi_{k+1} / psi_k^2 for large k */
  for (k = 0; k < 20; k++)
    {
      uint64_t kk = (k < 10) ? (uint64_t) (k + 2) * 7919 :
        (gmp_urandomb_ui (rs, 40) | 1);
      mpz_t pm, p0, pp;
      mpz_inits (pm, p0, pp, NULL);
      psi_single (E, r, (int64_t) kk - 1); get (pm, r, E);
      psi_single (E, r, (int64_t) kk); get (p0, r, E);
      psi_single (E, r, (int64_t) kk + 1); get (pp, r, E);
      if (aff_mul (X, Y, &inf, kk, x, y, a, N) && !inf)
        {
          mpz_mul (t, p0, p0);
          if (mpz_invert (t, t, N))
            {
              mpz_mul (t, t, pm); mpz_mul (t, t, pp);
              mpz_sub (t, x, t); mpz_mod (t, t, N);
              if (mpz_cmp (t, X) != 0) okx = 0;
              nx++;
            }
        }
      mpz_clears (pm, p0, pp, NULL);
    }
  CHECK (okx && nx > 10, "x(kQ) from psi vs scalar multiplication (%d checks), repr %d", nx, repr);
  for (k = 0; k <= kmax; k++)
    mpz_clear (ps[k]);
  mpz_clears (x, y, a, b, v, w, t, X, Y, NULL);
  mpres_clear (r, E->mod);
  unsetup (&S);
}

/* (b) progressions */
static void
test_prog (mpz_t N, int repr)
{
  setup_t S;
  eds_t *E = &S.E;
  int trial, ok = 1, okinv = 1;
  mpz_t v, w;
  mpres_t r;
  setup (&S, N, repr);
  mpz_inits (v, w, NULL);
  mpres_init (r, E->mod);
  for (trial = 0; trial < 24; trial++)
    {
      size_t L = (trial % 4 == 0) ? 3 + trial : (size_t) (50 + gmp_urandomm_ui (rs, 3000));
      int64_t step = 2 + (int64_t) gmp_urandomm_ui (rs, 100000);
      int64_t e = (int64_t) gmp_urandomm_ui (rs, 1000000) - 500000;
      size_t j;
      mpres_t *out, *inv;
      E->mode = trial & 1;
      E->chain_len = (trial % 3 == 0) ? 17 : 0;
      if ((-e) % step == 0) e++;
      /* avoid index 0 within the run */
      while (e <= 0 && e + (int64_t) L * step > 0 && (-e) % step == 0) e++;
      if (e <= 0 && (-e) % step == 0) e++;
      out = vec_init (L, E);
      inv = vec_init (L, E);
      E->status = EDS_OK;
      if (prog (E, out, (trial & 2) ? inv : NULL, e, step, L) != EDS_OK)
        {
          /* allowed only if the progression passes through 0 */
          int through0 = ((-e) % step == 0 && -e / step >= 0 && (size_t) (-e / step) < L);
          if (!through0) ok = 0;
          vec_clear (out, L, E); vec_clear (inv, L, E);
          continue;
        }
      for (j = 0; j < L; j += (L > 400 ? 37 : 1))
        {
          psi_single (E, r, e + (int64_t) j * step);
          get (v, r, E); get (w, out[j], E);
          if (mpz_cmp (v, w) != 0) ok = 0;
          if (trial & 2)
            {
              MUL (E, r, out[j], inv[j]);
              get (v, r, E);
              if (mpz_cmp_ui (v, 1) != 0) okinv = 0;
            }
        }
      /* always check the last terms */
      psi_single (E, r, e + (int64_t) (L - 1) * step);
      get (v, r, E); get (w, out[L - 1], E);
      if (mpz_cmp (v, w) != 0) ok = 0;
      vec_clear (out, L, E); vec_clear (inv, L, E);
    }
  CHECK (ok, "progressions (chains and projective) vs psi_single, repr %d", repr);
  CHECK (okinv, "progression inverses, repr %d", repr);
  /* through index 0 is detected */
  {
    mpres_t *out = vec_init (100, E);
    E->status = EDS_OK;
    CHECK (prog (E, out, NULL, -30 * 77, 77, 100) == EDS_ERR,
           "recurrence through index 0 detected");
    E->status = EDS_OK;
    CHECK (prog (E, out, NULL, -30 * 77 + 1, 77, 100) == EDS_OK,
           "recurrence next to index 0 accepted");
    vec_clear (out, 100, E);
    E->status = EDS_OK;
  }
  mpz_clears (v, w, NULL);
  mpres_clear (r, E->mod);
  unsetup (&S);
}

/* Theta_S[w] directly */
static void
theta_direct (eds_t *E, mpres_t r, int64_t *Sset, size_t n, int64_t w)
{
  size_t i;
  mpres_set (r, E->one, E->mod);
  for (i = 0; i < n; i++)
    {
      psi_single (E, E->t2, w - Sset[i]);
      MUL (E, r, r, E->t2);
    }
}

/* (c) the shift */
static void
test_shift (mpz_t N, int repr)
{
  setup_t S;
  eds_t *E = &S.E;
  int trial, ok = 1;
  mpz_t v, w;
  mpres_t r;
  setup (&S, N, repr);
  mpz_inits (v, w, NULL);
  mpres_init (r, E->mod);
  E->D = 2 * 3 * 5 * 7;
  use_ntt (E, 1024);
  make_IF (E, 400);
  for (trial = 0; trial < 16; trial++)
    {
      /* S: symmetric random set of n elements (n odd includes 0) */
      size_t n = 2 + gmp_urandomm_ui (rs, (trial < 8) ? 12 : 40), M, i;
      int64_t *Sset = (int64_t *) malloc (n * sizeof (int64_t));
      int64_t v0, w0, D = E->D;
      mpres_t *T, *out;
      for (i = 0; i + 1 < n; i += 2)
        {
          Sset[i] = 2 * (int64_t) (1 + gmp_urandomm_ui (rs, 5000));
          Sset[i + 1] = -Sset[i];
        }
      if (n & 1) Sset[n - 1] = 0;
      v0 = (int64_t) gmp_urandomm_ui (rs, 100000) - 50000;
      if (v0 % 2 == 0) v0++;
      if (trial % 4 == 0)   /* make c a multiple of D: one-sequence form */
        v0 = -(int64_t) ((n - 1) / 2) * D + (int64_t) (n % 2 == 0 ? 0 : 1) * D;
      M = 1 + gmp_urandomm_ui (rs, (trial < 8) ? 20 : 150);
      w0 = v0 + (int64_t) (n + 3 + gmp_urandomm_ui (rs, 50)) * D
           + (int64_t) gmp_urandomm_ui (rs, (unsigned long) D);
      if (trial & 1)
        w0 = v0 - 7 * D - 1 - 2 * (int64_t) gmp_urandomm_ui (rs, 1000);
      T = vec_init (n, E);
      out = vec_init (M, E);
      for (i = 0; i < n; i++)
        theta_direct (E, T[i], Sset, n, v0 + (int64_t) i * D);
      {
        eds_i128 sv = (eds_i128) n * v0 + (eds_i128) D * (n * (n - 1) / 2);
        if (sv == 0) { v0 += 2; for (i = 0; i < n; i++) theta_direct (E, T[i], Sset, n, v0 + (int64_t) i * D); }
      }
      E->status = EDS_OK;
      if (shift (E, out, T, n, v0, w0, M) != EDS_OK)
        {
          int ongrid = ((w0 - v0) % D == 0);
          if (!ongrid) { ok = 0; printf ("shift failed: %s\n", E->where); }
        }
      else
        for (i = 0; i < M; i += (M > 30 ? 13 : 1))
          {
            theta_direct (E, r, Sset, n, w0 + (int64_t) i * D);
            get (v, r, E); get (w, out[i], E);
            if (mpz_cmp (v, w) != 0) ok = 0;
          }
      vec_clear (T, n, E);
      vec_clear (out, M, E);
      free (Sset);
    }
  CHECK (ok, "shift vs direct Theta (n odd/even, one/two sequences), repr %d", repr);
  /* c = 0 is refused: sources symmetric about 0 */
  {
    int64_t D = E->D, Sset[4] = {2, -2, 4, -4};
    size_t n = 4, i;
    mpres_t T[4], out[3];
    int64_t v0 = -(int64_t) (n - 1) * D / 2;   /* v_j symmetric: sum = 0 */
    for (i = 0; i < n; i++) { mpres_init (T[i], E->mod); theta_direct (E, T[i], Sset, n, v0 + (int64_t) i * D); }
    for (i = 0; i < 3; i++) mpres_init (out[i], E->mod);
    E->status = EDS_OK;
    CHECK (shift (E, out, T, n, v0, v0 + 10 * D + 3, 3) == EDS_ERR,
           "c = 0 (exactly symmetric window) refused");
    /* a target on the source grid is refused (psi_0) */
    E->status = EDS_OK;
    CHECK (shift (E, out, T, n, v0 + 1, v0 + 1 + 2 * D, 3) == EDS_ERR,
           "target on the source grid refused");
    E->status = EDS_OK;
    for (i = 0; i < n; i++) mpres_clear (T[i], E->mod);
    for (i = 0; i < 3; i++) mpres_clear (out[i], E->mod);
  }
  mpz_clears (v, w, NULL);
  mpres_clear (r, E->mod);
  unsetup (&S);
}

/* (d) build + final against direct products, small D */
static void
test_pipeline (mpz_t N, int repr, int64_t D, int64_t m0, int64_t K, int mode)
{
  setup_t S;
  eds_t *E = &S.E;
  home_t H[1];
  int64_t h = D / 2, phi = eulerphi_D (D), k, kn, *Z;
  summand_t sm[EDS_MAXSUM];
  int ns = summands (D, sm), si, okh = 1, okf = 1;
  size_t nz = 1, i;
  mpz_t v, w;
  mpres_t r, acc;
  spv_size_t l;
  setup (&S, N, repr);
  E->mode = mode;
  mpz_inits (v, w, NULL);
  mpres_init (r, E->mod);
  mpres_init (acc, E->mod);
  E->D = D;
  /* Z by explicit sumset (small D only) */
  Z = (int64_t *) malloc (phi * sizeof (int64_t));
  Z[0] = 0;
  for (si = 0; si < ns; si++)
    {
      size_t n2 = nz * sm[si].f, j;
      int64_t *Z2 = (int64_t *) malloc (n2 * sizeof (int64_t));
      for (i = 0; i < nz; i++)
        for (j = 0; j < (size_t) sm[si].f; j++)
          Z2[i * sm[si].f + j] = Z[i] + sm[si].s * (2 * (int64_t) j + 1 - sm[si].f);
      memcpy (Z, Z2, n2 * sizeof (int64_t));
      free (Z2);
      nz = n2;
    }
  ASSERT_ALWAYS ((int64_t) nz == phi);
  /* Z is a set of representatives of the units mod D */
  {
    char *seen = (char *) calloc (D, 1);
    int okz = 1;
    for (i = 0; i < nz; i++)
      {
        int64_t u = ((h - Z[i]) % D + D) % D;
        if (seen[u]) okz = 0;
        {
          int64_t g = u, d = D, tt;
          while (d) { tt = g % d; g = d; d = tt; }
          if (g != 1) okz = 0;
        }
        seen[u] = 1;
      }
    free (seen);
    CHECK (okz, "h - Z is a set of representatives of (Z/%ldZ)^*", (long) D);
  }
  l = next_pow2 (phi + 2) * 2;
  use_ntt (E, MAX (l, build_max_len (D)));
  make_IF (E, phi);
  build_home (E, H);
  CHECK (E->status == EDS_OK, "build D=%ld", (long) D);
  for (i = 0; i < H->n && E->status == EDS_OK; i += (H->n > 100 ? 97 : 1))
    {
      theta_direct (E, r, Z, nz, (2 * (H->k0 + (int64_t) i) + 1) * h);
      get (v, r, E); get (w, H->T[i], E);
      if (mpz_cmp (v, w) != 0) okh = 0;
    }
  CHECK (okh, "home window Theta_Z vs direct product, D=%ld repr %d mode %d", (long) D, repr, mode);
  /* final shift: product of outputs vs product of exact values times the
     dropped units rho psi_{-c} / P_m (rho = 1/rawone) */
  kn = H->k0 + (int64_t) H->n;
  if (m0 < kn) m0 = kn;
  mpres_set (acc, E->one, E->mod);
  {
    int64_t n = (int64_t) H->n, c = -n * D, j, zm = zmax_D (D);
    int64_t tmax = (2 * (m0 + K) + 1) * h + zm, jmax = m0 + K - H->k0;
    int direct = (tmax < 1000000);     /* full product, else samples */
    mpres_t *yv = direct ? NULL : vec_init ((size_t) K, E);
    mpres_t ex, rho, pc, P, *tab = NULL, *tabD = vec_init ((size_t) jmax, E);
    mpres_set (acc, E->one, E->mod);
    final_shift (E, H, m0, m0 + K, l, acc, &(long){0}, &(long){0}, yv);
    CHECK (E->status == EDS_OK, "final shift ran, D=%ld", (long) D);
    if (direct)
      {
        tab = vec_init ((size_t) tmax, E);
        prog (E, tab, NULL, 1, 1, (size_t) tmax);   /* tab[t-1] = psi_t */
      }
    prog (E, tabD, NULL, D, D, (size_t) jmax);      /* tabD[j-1] = psi_{jD} */
    mpres_init (ex, E->mod); mpres_init (rho, E->mod);
    mpres_init (pc, E->mod); mpres_init (P, E->mod);
    mpres_invert (rho, E->rawone, E->mod);
    psi_single (E, pc, -c);
    mpres_set (ex, E->one, E->mod);
    for (k = m0; k < m0 + K; k += direct ? 1 : (K / 3 + 1))
      {
        int64_t g = (2 * k + 1) * h;
        if (direct)
          for (i = 0; i < nz; i++)
            {
              int64_t t = g - Z[i];
              if (t > 0) MUL (E, ex, ex, tab[t - 1]);
              else { ASSERT_ALWAYS (t < 0); MUL (E, ex, ex, tab[-t - 1]); mpres_neg (ex, ex, E->mod); }
            }
        else
          {
            theta_direct (E, ex, Z, nz, g);
          }
        MUL (E, ex, ex, rho);
        MUL (E, ex, ex, pc);
        mpres_set (P, E->one, E->mod);
        for (j = 0; j < n; j++)   /* g - v_j = (k - k0 - j) D, positive */
          MUL (E, P, P, tabD[k - H->k0 - j - 1]);
        mpres_invert (P, P, E->mod);
        MUL (E, ex, ex, P);
        if (!direct)
          {
            /* yv holds raw-product outputs: value rho * psi_{-c} Theta / P */
            MUL (E, P, yv[k - m0], E->one);
            get (v, ex, E); get (w, P, E);
            mpres_set (ex, E->one, E->mod);
            if (mpz_cmp (v, w) != 0) okf = 0;
          }
      }
    if (direct)
      {
        get (v, ex, E); get (w, acc, E);
        okf = (mpz_cmp (v, w) == 0);
        vec_clear (tab, (size_t) tmax, E);
      }
    else
      vec_clear (yv, (size_t) K, E);
    vec_clear (tabD, (size_t) jmax, E);
    mpres_clear (ex, E->mod); mpres_clear (rho, E->mod);
    mpres_clear (pc, E->mod); mpres_clear (P, E->mod);
  }
  CHECK (okf, "final shift product (K=%ld, m0=%ld, %ld blocks) vs direct, D=%ld repr %d",
         (long) K, (long) m0, (long) ((K + (int64_t) (l - phi)) / (int64_t) (l - phi + 1)), (long) D, repr);
  vec_clear (H->T, H->n, E);
  free (Z);
  mpz_clears (v, w, NULL);
  mpres_clear (r, E->mod);
  mpres_clear (acc, E->mod);
  unsetup (&S);
}

/* (e) coverage of [B2min, B2] including both ragged ends, without listing
   the covered integers: for each residue class z the covered run is
   [(2 m0 + 1) h - z, (2 m1 + 1) h - z] with step D. */
static void
test_coverage (void)
{
  int i, ok = 1;
  static const double b[][2] = {{1e4, 1e6}, {5e4, 5e7}, {1e6, 1e9}, {3e7, 1e10},
                                {1e5, 3.3e11}, {1e9, 1e13}, {1e11, 2e11}};
  for (i = 0; eds_Dlist[i]; i++)
    {
      int64_t D = eds_Dlist[i], h = D / 2, zmax = zmax_D (D), m0, m1;
      size_t j;
      spv_size_t l;
      for (j = 0; j < sizeof (b) / sizeof (b[0]); j++)
        {
          mpz_t lo, hi;
          mpz_init_set_d (lo, b[j][0]);
          mpz_init_set_d (hi, b[j][1]);
          eds_model_t mo = {1e-7, 600., 128., 0.};
          eds_total_cost (&mo, D, lo, hi, &l, &m0, &m1);
          /* lowest uncovered-above and highest covered-below over all z */
          if ((2 * m0 + 1) * h + zmax > b[j][0] && m0 > 0) ok = 0;
          if ((2 * m1 + 1) * h - zmax < b[j][1]) ok = 0;
          mpz_clear (lo);
          mpz_clear (hi);
        }
    }
  CHECK (ok, "giant-step range covers every unit of [B2min, B2] at both ends");
}

static void
reset_dead (eds_t *E)
{
  E->status = EDS_OK;
  E->dead->n = 0;
  mpz_set_ui (E->dead->found, 1);
  mpz_set (E->dead->R, E->N);
}

/* out[j] = psi_{e+j step} and out[j] inv[j] = 1, modulo q */
static int
check_modq (eds_t *E, mpres_t *out, mpres_t *inv, int64_t e, int64_t step,
            size_t L, mpz_t q)
{
  mpz_t v, w;
  mpres_t r;
  size_t j;
  int ok = 1;
  mpz_inits (v, w, NULL);
  mpres_init (r, E->mod);
  for (j = 0; j < L; j++)
    {
      psi_single (E, r, e + (int64_t) j * step);
      get (v, r, E); get (w, out[j], E);
      mpz_sub (v, v, w);
      if (!mpz_divisible_p (v, q)) ok = 0;
      if (inv != NULL)
        {
          MUL (E, r, out[j], inv[j]);
          get (v, r, E);
          mpz_sub_ui (v, v, 1);
          if (!mpz_divisible_p (v, q)) ok = 0;
        }
    }
  mpz_clears (v, w, NULL);
  mpres_clear (r, E->mod);
  return ok;
}

/* non-invertible values: N = p * q with Q of small order mod p */
static void
test_noninvertible (void)
{
  /* curve and point with psi_k = 0 mod p for k = ord(Q mod p): we pick a
     random curve mod N = p q with p small, compute ord by brute force */
  mpz_t p, q, N, X, Y, x, y, a;
  setup_t S;
  eds_t *E = &S.E;
  int inf, ok_found = 0, tries;
  mpz_inits (p, q, N, X, Y, x, y, a, NULL);
  mpz_set_ui (p, 1009);
  random_prime (q, 120);
  mpz_mul (N, p, q);
  for (tries = 0; tries < 5 && !ok_found; tries++)
    {
      uint64_t o;
      setup (&S, N, ECM_MOD_DEFAULT);
      get (x, E->x, E); get (y, E->y, E); get (a, E->a, E);
      /* order mod p */
      {
        mpz_t xp, yp, ap;
        mpz_inits (xp, yp, ap, NULL);
        mpz_mod (xp, x, p); mpz_mod (yp, y, p); mpz_mod (ap, a, p);
        for (o = 1; o < 3000; o++)
          {
            aff_mul (X, Y, &inf, o, xp, yp, ap, p);
            if (inf) break;
          }
        mpz_clears (xp, yp, ap, NULL);
      }
      if (o < 3000 && o > 60)
        {
          /* a progression over a multiple of o must record the factor p and
             go on, with every value and inverse still correct modulo q */
          mpres_t *out = vec_init (200, E), *inv = vec_init (200, E);
          int64_t e = 1;
          E->status = EDS_OK;
          prog (E, out, NULL, e, (int64_t) o, 200);   /* step o: psi_step = 0 mod p */
          CHECK (E->status == EDS_OK && mpz_cmp (E->dead->found, p) == 0
                 && check_modq (E, out, NULL, e, (int64_t) o, 200, q),
                 "progression with step ord(Q mod p): p recorded, values correct mod q");
          reset_dead (E);
          prog (E, out, inv, 4 * (int64_t) o - 50, 1, 200); /* hits 4 o */
          CHECK (E->status == EDS_OK && mpz_cmp (E->dead->found, p) == 0
                 && check_modq (E, out, inv, 4 * (int64_t) o - 50, 1, 200, q),
                 "progression through a multiple of ord(Q mod p): p recorded, values and inverses correct mod q");
          reset_dead (E);
          E->mode = 1;
          prog (E, out, inv, 4 * (int64_t) o - 50, 1, 200);
          CHECK (E->status == EDS_OK && mpz_cmp (E->dead->found, p) == 0
                 && check_modq (E, out, inv, 4 * (int64_t) o - 50, 1, 200, q),
                 "projective progression through a multiple of ord: p recorded, correct mod q");
          reset_dead (E);
          vec_clear (out, 200, E);
          vec_clear (inv, 200, E);
          ok_found = 1;
        }
      unsetup (&S);
    }
  CHECK (ok_found, "found a curve with small order mod p for the factor test");
  /* two small primes p1, p2 (orders o1, o2 < 3000) and a large q: one
     progression over [1, 3000] meets multiples of both orders; both must be
     recorded and everything must stay correct modulo q (the bug found by
     the review: the first factor used to abort stage 2) */
  {
    int done = 0;
    mpz_t p1, p2;
    mpz_inits (p1, p2, NULL);
    mpz_set_ui (p1, 1009);
    mpz_set_ui (p2, 1013);
    random_prime (q, 120);
    mpz_mul (N, p1, p2);
    mpz_mul (N, N, q);
    for (tries = 0; tries < 20 && !done; tries++)
      {
        uint64_t oo[2], o;
        mpz_t xp, yp, ap, pr, pp;
        int w;
        setup (&S, N, ECM_MOD_DEFAULT);
        get (x, E->x, E); get (y, E->y, E); get (a, E->a, E);
        mpz_inits (xp, yp, ap, pr, pp, NULL);
        for (w = 0; w < 2; w++)
          {
            mpz_set (pr, w ? p2 : p1);
            mpz_mod (xp, x, pr); mpz_mod (yp, y, pr); mpz_mod (ap, a, pr);
            for (o = 1; o < 3000; o++)
              {
                aff_mul (X, Y, &inf, o, xp, yp, ap, pr);
                if (inf) break;
              }
            oo[w] = o;
          }
        if (oo[0] < 1500 && oo[1] < 1500 && oo[0] > 20 && oo[1] > 20 && oo[0] != oo[1])
          {
            mpres_t *out = vec_init (3000, E), *inv = vec_init (3000, E);
            reset_dead (E);
            prog (E, out, inv, 1, 1, 3000);
            mpz_mul (pp, p1, p2);
            CHECK (E->status == EDS_OK && mpz_cmp (E->dead->found, pp) == 0
                   && check_modq (E, out, inv, 1, 1, 3000, q),
                   "two primes revealed by inversions (orders %lu, %lu): both recorded, correct mod q",
                   (unsigned long) oo[0], (unsigned long) oo[1]);
            reset_dead (E);
            vec_clear (out, 3000, E);
            vec_clear (inv, 3000, E);
            done = 1;
          }
        mpz_clears (xp, yp, ap, pr, pp, NULL);
        unsetup (&S);
      }
    CHECK (done, "found a curve for the two-prime inversion test");
    mpz_clears (p1, p2, NULL);
  }
  /* gcd = N: N = p q (p, q small), index = lcm of both orders, so psi is
     0 modulo N itself: reported as the factor N (as stage 2 does) */
  {
    int done = 0;
    mpz_set_ui (p, 1009);
    mpz_set_ui (q, 1013);
    mpz_mul (N, p, q);
    for (tries = 0; tries < 20 && !done; tries++)
      {
        uint64_t op = 0, oq = 0, o;
        mpz_t xp, yp, ap, pr;
        setup (&S, N, ECM_MOD_DEFAULT);
        get (x, E->x, E); get (y, E->y, E); get (a, E->a, E);
        mpz_inits (xp, yp, ap, pr, NULL);
        for (int w = 0; w < 2; w++)
          {
            mpz_set (pr, w ? q : p);
            mpz_mod (xp, x, pr); mpz_mod (yp, y, pr); mpz_mod (ap, a, pr);
            for (o = 1; o < 3000; o++)
              {
                aff_mul (X, Y, &inf, o, xp, yp, ap, pr);
                if (inf) break;
              }
            if (w) oq = o; else op = o;
          }
        mpz_clears (xp, yp, ap, pr, NULL);
        if (op < 3000 && oq < 3000 && op > 2 && oq > 2)
          {
            uint64_t g = op, h2 = oq, t;
            mpres_t *out = vec_init (2, E), *inv = vec_init (2, E);
            while (h2) { t = g % h2; g = h2; h2 = t; }
            E->status = EDS_OK;
            prog (E, out, inv, (int64_t) (op / g * oq), 1, 1);
            CHECK (E->status == EDS_FOUND && mpz_cmp (E->f, N) == 0,
                   "psi = 0 modulo N itself (index lcm(ord_p, ord_q) = %lu): gcd = N reported",
                   (unsigned long) (op / g * oq));
            E->status = EDS_OK;
            vec_clear (out, 2, E);
            vec_clear (inv, 2, E);
            done = 1;
          }
        unsetup (&S);
      }
    CHECK (done, "found a curve for the gcd = N test");
  }
  mpz_clears (p, q, N, X, Y, x, y, a, NULL);
}

int
main (int argc, char **argv)
{
  unsigned long seed = (argc > 1) ? strtoul (argv[1], NULL, 10) : 1;
  int quick = (argc > 2);
  mpz_t N, p, q;
  int reprs[] = {ECM_MOD_MPZ, ECM_MOD_MODMULN, ECM_MOD_REDC};
  int ir, nb;
  ECM_STDOUT = stdout;
  ECM_STDERR = stdout;
  set_verbose (1);
  gmp_randinit_default (rs);
  gmp_randseed_ui (rs, seed);
  mpz_inits (N, p, q, NULL);
  /* base-2 representation: N = (2^n+1)/3 style divisors of 2^n +- 1 */
  mpz_ui_pow_ui (N, 2, 389); mpz_add_ui (N, N, 1); mpz_divexact_ui (N, N, 3);
  {
    mpmod_t m;
    mpmod_init (m, N, ECM_MOD_DEFAULT);
    CHECK (m->repr == ECM_MOD_BASE2, "(2^389+1)/3 uses the base-2 reduction");
    mpmod_clear (m);
  }
  test_psi (N, ECM_MOD_DEFAULT);
  test_prog (N, ECM_MOD_DEFAULT);
  test_shift (N, ECM_MOD_DEFAULT);
  test_pipeline (N, ECM_MOD_DEFAULT, 210, 0, 300, 0);
  random_prime (p, 100); random_prime (q, 150); mpz_mul (N, p, q);
  test_pipeline (N, ECM_MOD_MODMULN, 30, 0, 50, 0);
  test_pipeline (N, ECM_MOD_MODMULN, 210, 1000, 200, 1);
  test_pipeline (N, ECM_MOD_REDC, 210, 0, 2000, 0);
  test_pipeline (N, ECM_MOD_MPZ, 2310, 300, 700, 0);
  if (!quick)
    test_pipeline (N, ECM_MOD_MODMULN, 30030, 3000, 1500, 0);
  for (nb = 0; nb < 3; nb++)
    {
      int bits = (nb == 0) ? 127 : (nb == 1) ? 500 : 1000;
      if (nb == 0)
        random_prime (N, bits);            /* prime modulus */
      else
        {
          random_prime (p, bits / 2);
          random_prime (q, bits - bits / 2);
          mpz_mul (N, p, q);
        }
      for (ir = 0; ir < 3; ir++)
        {
          test_psi (N, reprs[ir]);
          test_prog (N, reprs[ir]);
          test_shift (N, reprs[ir]);
        }
    }
  test_coverage ();
  test_noninvertible ();
  printf ("test_eds: %d tests, %d failures\n", ntest, nfail);
  mpz_clears (N, p, q, NULL);
  return nfail != 0;
}
