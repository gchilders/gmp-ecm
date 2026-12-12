#include "ecm-gpu.h"
#include <math.h>   /* pow, log, fabs: the GPU default B2s (gpu_rule_b2, gpu_eds_b2_mult) */

#ifdef WITH_GPU

#include "cudacommon.h"

#include "gpu_stage1.h"
#include "gpu_stage2.h"
#include "gpu_s2poly.h"
#include "gpu_edw.h"
#include "gpu_eds.h"


#define TWO32 4294967296 /* 2^32 */

/* Try to reduce all composite factors to primes.
 * This can be hard if factors overlap e.g. (a*b, a*c*d, b*c)
 */
void reducefactors (mpz_t *factors, int *array_found, unsigned int nb_curves)
{
  unsigned int i, j;
  unsigned int found;
  unsigned int updates;
  mpz_t gcd;
  mpz_init (gcd);

  found = 0;
  mpz_t *reduced = (mpz_t *) malloc (nb_curves * sizeof (mpz_t));
  ASSERT_ALWAYS (reduced != NULL);

  /* Add all unique factors to reduced */
  for (i = 0; i < nb_curves; i++)
    {
      if (array_found[i] == ECM_NO_FACTOR_FOUND)
        continue;

      /* Scan for match */
      updates = 0;
      for (j = 0; j < found; j++) {
          if (mpz_cmp (factors[i], reduced[j]) == 0) {
              updates = 1;
              break;
          }
      }
      if (!updates)
          mpz_init_set (reduced[found++], factors[i]);
    }

  do {
    outputf (OUTPUT_DEVVERBOSE, "GPU: Reducing %d factors\n", found);
    updates = 0;

    /* remove any trivial factor */
    for (i = 0; i < found; i++)
      {
        while (mpz_cmp_ui (reduced[i], 1) == 0) {
          found--;
          mpz_swap (reduced[i], reduced[found]);
          mpz_clear (reduced[found]);
          if (i == found)
              break;
        }
      }

    for (i = 0; i < found; i++)
      {
        /* Try to reduce an existing factor */
        for (j = i+1; j < found; j++)
          {
            /* if i == j remove reduced[j] */
            if (mpz_cmp (reduced[i], reduced[j]) == 0)
              {
                  updates += 1;
                  found--;
                  mpz_swap (reduced[j], reduced[found]);
                  mpz_clear (reduced[found]);
                  if (j == found)
                      break;
              }

            mpz_gcd (gcd, reduced[i], reduced[j]);
            if (mpz_cmp_ui (gcd, 1) > 0)
              {
                /* gcd(2*3, 2*3*5) remove 2*3 from F2 leaving 2*3 and 5 */
                if (mpz_cmp (gcd, reduced[i]) == 0)
                  {
                    updates += 1;
                    assert( mpz_divisible_p (reduced[j], gcd) );
                    mpz_divexact (reduced[j], reduced[j], gcd);
                  }
                /* gcd(2*3*5, 2*3) == 2*3 from F1 leaving 5 and 2*3 */
                else if (mpz_cmp (gcd, reduced[j]) == 0)
                  {
                    updates += 1;
                    assert( mpz_divisible_p (reduced[i], gcd) );
                    mpz_divexact (reduced[i], reduced[i], gcd);
                  }

                /* hard case gcd(2*3, 3*5) = 3, remove 3 from both, add 3 as new factor */
                else if (found < nb_curves)
                  {
                    updates += 1;
                    mpz_divexact (reduced[j], reduced[j], gcd);
                    mpz_divexact (reduced[i], reduced[i], gcd);

                    mpz_init (reduced[found]);
                    mpz_set (reduced[found], gcd);
                    found++;
                  }
              }
            if (mpz_cmp_ui (reduced[i], 1) == 0)
                break;
          }
      }
  } while (updates > 0);

  /* bubble_sort, fast enough because found < num_curves */
  do {
    updates = 0;
    for (j = 1; j < found; j++)
      {
        if (mpz_cmp(reduced[j-1], reduced[j]) > 0)
          {
            updates += 1;
            mpz_swap(reduced[j-1], reduced[j]);
          }
      }
  } while (updates > 0);

  outputf (OUTPUT_DEVVERBOSE, "GPU: Reduced to %d factors\n", found);
  /* write out reduced[i], update array_found */
  for (i = 0; i < found; i++)
    {
      mpz_swap(factors[i], reduced[i]);
      mpz_clear(reduced[i]);
      array_found[i] = ECM_FACTOR_FOUND_STEP1;
      outputf (OUTPUT_DEVVERBOSE, "GPU: Reduced factor %d: %Zd\n", i+1, factors[i]);
    }

  for (i = found; i < nb_curves; i++)
    array_found[i] = ECM_NO_FACTOR_FOUND;

  mpz_clear (gcd);
  free(reduced);
}


static void
A_from_sigma (mpz_t A, unsigned int sigma, mpz_t n)
{
  mpz_t tmp;
  int i;
  mpz_init_set_ui (tmp, sigma);
  /* Compute d = sigma/2^32 */
  for (i = 0; i < 32; i++)
    {
      if (mpz_tstbit (tmp, 0) == 1)
      mpz_add (tmp, tmp, n);
      mpz_div_2exp (tmp, tmp, 1);
    }
  mpz_mul_2exp (tmp, tmp, 2);           /* 4d */
  mpz_sub_ui (tmp, tmp, 2);             /* 4d-2 */

  mpz_set (A, tmp);

  mpz_clear (tmp);
}

/* the least batch for a blocked EDS-BGS final shift (phi(D) near or above
   the GPU's longest transform: large D, few curves per batch) */
#define GPU_EDS_BLK_CBMIN 4
/* a blocked plan must cost less than this times the capped one */
#define GPU_EDS_BLK_GAIN 0.97

/* The GPU's EDS-BGS plan for DOPT (1: automatic) with CURVES curves.
   Automatic: eds_plan's (CPU) cost model with phi(D) + 2 and l up to the
   GPU's longest transform LMAX, unless the GPU's cost model finds a plan
   blocked at LMAX (a final shift in blocks of LMAX / 2 giant steps: phi(D)
   + 2 > LMAX, or fewer than LMAX / 4 unblocked; gpu_eds.cu) at least 3%
   cheaper than that one (GPU_EDS_BLK_GAIN: the model's rms is 7%) and the
   GPU holds min (CURVES, GPU_EDS_BLK_CBMIN) of its curves at a time (else
   the next cheaper with smaller phi(D)); the capped plan needs batches
   of min (CURVES, CBMIN).  Both are costed by the GPU's
   model, each at the transform length it runs with.  The GPU's model was
   fitted on T4s from 512 to 12000 bits; its unblocked choices were no
   faster than the CPU model's (gpu_dev/eds_plan.md, "GPU cost model").
   An explicit D takes the GPU's model for l and is not checked.  Returns 0
   with *PL, 1 if there is none (eds_plan's errors, or nothing fits the
   GPU). */
static int
gpu_eds_plan (eds_plan_t *pl, mpmod_t modulus, mpz_t n, mpz_t B2min,
              mpz_t B2, long Dopt, double maxmem, unsigned int curves,
              unsigned int cbmin)
{
  unsigned long lmax = gpu_eds_lmax (n), phimin, phimax = 0, lf;
  eds_plan_t cap[1], b[1];
  double ccap;
  int r;
  if (Dopt > 1)
    return eds_plan (pl, modulus, B2min, B2, Dopt, maxmem, lmax, 0, 0, 1) != 0;
  if (lmax < 8 || eds_plan (cap, modulus, B2min, B2, 1, maxmem, lmax, 0,
                            lmax - 2, 0) != 0)
    return 1;
  ccap = eds_plan_gpu_cost (cap, modulus);
  /* blocked at lmax: phi + 2 > lmax, or 4 (lmax - phi + 1) < lmax */
  phimin = lmax - lmax / 4 + 2;
  for (;;)
    {
      r = eds_plan (b, modulus, B2min, B2, 1, maxmem, lmax, phimin, phimax, 1);
      if (r == 1)
        return 1;
      if (r != 0 || b->l != lmax || b->cost >= GPU_EDS_BLK_GAIN * ccap)
        break;
      /* the length it runs with (shorter if gpu_rns needs more primes) */
      lf = gpu_eds_final_lmax (n, b->phi);
      if (lf >= 8 && lf < lmax
          && eds_plan (b, modulus, B2min, B2, b->D, maxmem, lf, 0, 0, 1) != 0)
        return 1;
      if (lf >= 8 && b->cost < GPU_EDS_BLK_GAIN * ccap
          && gpu_eds_check (n, b->D, b->l, curves, GPU_EDS_BLK_CBMIN))
        {
          *pl = *b;
          return 0;
        }
      phimax = (unsigned long) b->phi - 1;
    }
  *pl = *cap;
  return gpu_eds_check (n, pl->D, pl->l, curves, cbmin) ? 0 : 1;
}


/* The Brent-Suyama degree S of the polynomial GPU stage 2 when the user
   gave none (-power / -dickson), for the stage-2 range [B2MIN, B2]: as
   GMP-ECM's choose_S below 1e9 (x^1, x^2, Dickson(3)), then Dickson(3) up
   to 5e11 and Dickson(6) above, where choose_S takes Dickson(6), (12) and
   (30).  On the GPU the roots of F and G (which cost S Edwards additions
   each) are a larger part of stage 2 than on the CPU, so the factors per
   hour (GMP-ECM's probability model over the measured time per curve) are
   best at a lower degree: measured at -param 2 for 60-300 digits, B1 =
   3e6 .. 260e6, Dickson(3) gains 1-9 % per B1 level over choose_S, and
   Dickson(6) another 0.8-0.9 % where B2 - B2min is 7.8e11 and 3.2e12
   (B1 = 110e6, 260e6), but not at 2.4e11 (43e6, a tie) or below
   (gpu_dev/PERF_LOG.md, entry E); the ranking followed B2 the same way at
   every input size. */
static int
gpu_choose_S (const mpz_t B2, const mpz_t B2min)
{
  mpz_t t;
  int S;
  mpz_init (t);
  mpz_sub (t, B2, B2min);
  if (mpz_cmp_d (t, 1e9) < 0)
    S = choose_S (t);     /* 1, 2 or -3 */
  else if (mpz_cmp_d (t, 5e11) < 0)
    S = -3;
  else
    S = -6;
  mpz_clear (t);
  return S;
}

/* The default B2 of EDS-BGS on the GPU, as a multiple (in thousandths) of
   GMP-ECM's default B2, for an N of BITS bits: 1 up to 600 bits, rising
   linearly in log(bits) to 3 at 2000 bits and above (1.85 at 1000 bits,
   2.52 at 1500).  GMP-ECM's default B2 is tuned for the CPU, where stage
   2 costs about as much as stage 1.  On the GPU, from 2000 bits, stage 1
   costs 5-10 times EDS-BGS's stage 2 per curve, and EDS-BGS's stage 2
   time grows more slowly than B2 there (2200 bits, B1 43e6, A100: 3 times
   the B2 for 1.6 times the time), so a larger B2 finds more factors per
   hour.  Measured -param 4, expected time per factor at B1's usual
   factor size (B1 1e6-260e6, p35-p60), against the GPU polynomial stage 2
   at its own default B2 (gpu_dev/edw_eds_integration.md,
   "Stage-2 selector: measurements"):
   for B1 3e6-260e6, 3 times the B2 took 2200 bits from 1.00-1.09 of the
   polynomial stage 2's time to 0.92-1.00 on an A100 and from 0.96-1.06
   to 0.87-0.95 on a T4, and 4096 bits from 1.04-1.16 to 0.97-1.06 (A100)
   and from 1.01-1.08 to 0.93-0.99 (T4); 1000 bits was best at 2 times
   for B1 43e6 and 110e6, and at 1 time for 260e6.  The
   ratios were still falling at 3 times for 2200-4096 bits; 3 is a chosen
   cap, not a measured optimum. */
static unsigned long
gpu_eds_b2_mult (size_t bits)
{
  const double lo = 600., hi = 2000., max = 3.;
  if (bits <= lo)
    return 1000;
  if (bits >= hi)
    return (unsigned long) (max * 1000.);
  return (unsigned long) (1000. * (1. + (max - 1.) * log (bits / lo)
                                        / log (hi / lo)) + 0.5);
}

/* -v: say that EDS-BGS on the GPU takes the larger default B2 (called
   where it is taken, so not when stage 2 goes elsewhere) */
static void
gpu_eds_b2_note (mpz_t n)
{
  size_t bits = mpz_sizeinbase (n, 2);
  outputf (OUTPUT_VERBOSE, "GPU: default B2 of EDS-BGS on the GPU: %.2f "
           "times GMP-ECM's for %u bits (GMPECM_GPU_B2=cpu, -k, -maxmem, "
           "-treefile or a given B2 keep GMP-ECM's)\n",
           gpu_eds_b2_mult (bits) / 1000., (unsigned int) bits);
}

/* The GPU's default B2 for the polynomial GPU stage 2 (no B2, no -k given;
   gpu_dev/PERF_LOG.md, entry I, BigNumberGuy's, see gpu_dev/UPSTREAM.md
   for how CAP differs here).  The stage 2 of GMP-ECM's NTT
   parameters can only end at the end of k blocks of a power-of-2 dF level
   (bestD), and each dF level covers about 4 times the B2 of the one below;
   bestD's default (the smallest dF with at most 6 blocks) often lands on 4
   to 6 blocks of a dF level, which the GPU does more slowly than 2 or 3
   blocks of the next one.  Measured on an RTX 3070 (stage-1 cost linear in
   B1, the stage-2 cost of every (dF, k) point, 155-300 digits, -param 4)
   with GMP-ECM's probability model, the best stage 2 for a given B1 is 2
   or 3 blocks of the level whose B2 is nearest to

     T = GPU_B2_T0 * (B1 / 1e7)^GPU_B2_E * (bits (N) / 665)^GPU_B2_G

   (fitted with gpu_dev/bench/b2rule_fit.py, which needs his research
   branch's cost data, gpu_dev/UPSTREAM.md: over B1 = 1e6 .. 1e9 its
   modelled expected time per factor is 0.4 % above the best point for
   that B1 on average, against 1.5 % for GMP-ECM's default B2; T0 and the
   exponent sit at the end of the model's plateau that measured best at
   B1 = 2.6e8, where the model's dF = 2^19 costs are too high; T is
   monotone in B1, and so is the choice).
   So the candidates are the ends of K = 2 and 3 blocks of every dF level
   up to CAP (the largest dF the polynomial GPU stage 2 can take for this
   N, at most 2^23: a function of N, not of the GPU's memory), and at CAP
   itself of any K >= 2; the one
   nearest to T in log (B2) is taken.  B2 and K are returned (*K, B2), to
   be given to set_stage_2_params, which then picks exactly that dF level
   with K blocks (bestD's smallest level that holds B2 in K blocks).
   Returns 0 if no candidate exists (CAP too small). */
#define GPU_B2_T0 3.0e10
#define GPU_B2_E 1.5
#define GPU_B2_G 0.5

static int
gpu_rule_b2 (mpz_t B2, unsigned long *K, double B1, const mpz_t B2min,
             size_t bits, unsigned long cap, mpmod_t modulus)
{
  root_params_t rp;
  unsigned long kk, dF, Kc, k2 = 0;
  double T, lT, best = 0;
  int found = 0, cap_seen = 0;
  mpz_t X, e2, e3, w;

  /* bestD's largest power-of-2 level is dF = 2^23 (d1 = 96996900): with
     a larger CAP the walk below would run off its table, and bestD would
     report that with a spurious "Error: too large step 2 bound" for each
     K (the caller passes at most 2^23; this keeps the function safe) */
  if (cap > (1UL << 23))
    cap = 1UL << 23;
  T = GPU_B2_T0 * pow (B1 / 1e7, GPU_B2_E) * pow ((double) bits / 665.0,
                                                  GPU_B2_G);
  lT = log (T);
  mpz_init (X);
  mpz_init (e2);
  mpz_init (e3);
  mpz_init (w);
  mpz_init (rp.i0);
  /* every level up to CAP, K = 2 and 3: bestD with "-k K" and a B2 just
     past the previous level's end gives the next level's end */
  for (Kc = 2; Kc <= 3; Kc++)
    {
      mpz_add_ui (X, B2min, 1);
      for (;;)
        {
          double l;
          kk = Kc;
          rp.d2 = 0;
          if (bestD (&rp, &kk, &dF, (mpz_ptr) B2min, X, 1, 1, 0.0, 0,
                     modulus) == ECM_ERROR || dF > cap)
            break;
          l = fabs (log (mpz_get_d (X)) - lT);
          if (!found || l < best)
            {
              found = 1;
              best = l;
              mpz_set (B2, X);
              *K = Kc;
            }
          if (dF == cap)
            {
              /* the ends of 2 and 3 blocks at CAP */
              mpz_set (Kc == 2 ? e2 : e3, X);
              cap_seen |= Kc - 1;
              break;
            }
          mpz_add_ui (X, X, 1);
        }
    }
  if (cap_seen == 3 && mpz_get_d (e3) < T)
    {
      /* beyond 3 blocks at CAP: the end of K blocks is about
         e2 + (K - 2) w, w = e3 - e2; the two K around T, each made exact
         by bestD with "-k K" and a B2 half a block below its end (above
         what K blocks of the level below can hold) */
      double ke;
      mpz_sub (w, e3, e2);
      ke = 2.0 + (T - mpz_get_d (e2)) / mpz_get_d (w);
      for (k2 = (unsigned long) ke; k2 <= (unsigned long) ke + 1; k2++)
        {
          double l;
          if (k2 < 4)
            continue;
          mpz_mul_ui (X, w, 2 * k2 - 5);
          mpz_tdiv_q_2exp (X, X, 1);
          mpz_add (X, X, e2);   /* e2 + (K - 2.5) w */
          kk = k2;
          rp.d2 = 0;
          if (bestD (&rp, &kk, &dF, (mpz_ptr) B2min, X, 1, 1, 0.0, 0,
                     modulus) == ECM_ERROR || dF != cap)
            continue;
          l = fabs (log (mpz_get_d (X)) - lT);
          if (l < best)
            {
              best = l;
              mpz_set (B2, X);
              *K = k2;
            }
        }
    }
  mpz_clear (rp.i0);
  mpz_clear (w);
  mpz_clear (e3);
  mpz_clear (e2);
  mpz_clear (X);
  return found;
}

/* -param 4: stage 1 on the GPU in twisted Edwards form (gpu_edw.h) for the
   curves (xE[i], yE[i], d[i]) with the exponent S, recoded once per call
   into the kernel's op stream.  Every curve whose skip[i] is 0 gets
   factors[i] = its Montgomery x = (Z+Y)/(Z-Y) of [S] P (the residue that
   stage 2 and the save files take; one batched inversion for the batch),
   or, with array_found[i] = ECM_FACTOR_FOUND_STEP1, a factor: gcd (Z-Y, N)
   when [S] P is the neutral element mod some p (exactly when the
   Montgomery ladder's Z is 0 mod p), or the kernel's gcd when the
   inversion that makes the curve's table affine fails.  GMPECM_EDW_REF in
   the environment runs the GMP reference of edwards.c instead of the GPU
   (for checks).  Returns ECM_NO_FACTOR_FOUND, ECM_FACTOR_FOUND_STEP1 or
   ECM_ERROR. */
static int
gpu_edw_run_stage1 (mpz_t *factors, int *array_found, const int *skip,
                    const mpz_t N, const mpz_t s, mpz_t *xE, mpz_t *yE,
                    mpz_t *d, unsigned nb_curves, uint32_t sigma0,
                    float *gputime, int verbose, int base2)
{
  size_t bits = mpz_sizeinbase (N, 2), nops;
  uint64_t ndbl = 0, nadd = 0;
  int w, rc, youpi = ECM_NO_FACTOR_FOUND, *found, *skip2;
  int use_ref = getenv ("GMPECM_EDW_REF") != NULL;
  uint32_t *ops;
  float btime = 0;
  long st = cputime ();
  mpz_t *X;
  unsigned i;

  w = gpu_edw_choose_w_sp (bits, use_ref ? 0 : base2, nb_curves, 0);
  ops = gpu_edw_recode (s, w, &nops, &ndbl, &nadd);
  if (ops == NULL)
    {
      outputf (OUTPUT_ERROR, "GPU: Error, cannot recode the stage 1 "
               "exponent (w=%d)\n", w);
      return ECM_ERROR;
    }
  outputf (OUTPUT_VERBOSE, "GPU: Edwards stage 1 (-param 4)%s: window w=%d, "
           "%zu ops (%" PRIu64 " doublings, %" PRIu64 " additions), recoded "
           "in %ldms\n", use_ref ? " on the CPU (GMPECM_EDW_REF)" : "", w,
           nops, ndbl, nadd, elltime (st, cputime ()));
  X = (mpz_t *) malloc (4 * (size_t) nb_curves * sizeof (mpz_t));
  found = (int *) malloc (2 * (size_t) nb_curves * sizeof (int));
  ASSERT_ALWAYS (X != NULL && found != NULL);
  skip2 = found + nb_curves;
  for (i = 0; i < 4 * nb_curves; i++)
    mpz_init (X[i]);
  if (use_ref)
    rc = edw_ref_stage1 (X, X + nb_curves, X + 2 * nb_curves,
                         X + 3 * nb_curves, N, (const mpz_t *) xE,
                         (const mpz_t *) yE, (const mpz_t *) d, nb_curves,
                         ops, nops, w, verbose, gputime, &btime);
  else
    rc = gpu_edw_stage1_sp (X, X + nb_curves, X + 2 * nb_curves,
                            X + 3 * nb_curves, N, (const mpz_t *) xE,
                            (const mpz_t *) yE, (const mpz_t *) d, nb_curves,
                            ops, nops, w, verbose, gputime, &btime, base2);
  free (ops);
  if (rc < 0)
    {
      outputf (OUTPUT_ERROR, "GPU: Error in the Edwards stage 1 (%s)\n",
               rc == GPU_EDW_ERR_NOKERNEL ? "no kernel for this size"
               : rc == GPU_EDW_ERR_TOOBIG ? "input too large"
               : rc == GPU_EDW_ERR_NOMEM ? "not enough GPU memory"
               : "invalid arguments");
      youpi = ECM_ERROR;
      goto end;
    }
  outputf (OUTPUT_VERBOSE, "GPU: Edwards tables (w=%d) took %.0fms of the "
           "GPU time\n", w, btime);
  for (i = 0; i < nb_curves; i++)
    {
      skip2[i] = skip[i];
      if (skip[i])
        continue;
      if (mpz_sgn (X[3 * nb_curves + i]) != 0)
        {
          /* the table inversion of this curve met a factor */
          mpz_set (factors[i], X[3 * nb_curves + i]);
          array_found[i] = ECM_FACTOR_FOUND_STEP1;
          youpi = ECM_FACTOR_FOUND_STEP1;
          skip2[i] = 1;
          outputf (OUTPUT_NORMAL, "GPU: factor %Zd found in Step 1 with "
                   "curve %u (-sigma %d:%u)\n", factors[i], i,
                   ECM_PARAM_EDWARDS_Z6, sigma0 + i);
        }
    }
  edw_to_montgomery (factors, found, X, X + nb_curves, X + 2 * nb_curves,
                     skip2, nb_curves, N);
  for (i = 0; i < nb_curves; i++)
    {
      if (skip2[i])
        continue;
      array_found[i] = ECM_NO_FACTOR_FOUND;
      if (found[i])
        {
          array_found[i] = ECM_FACTOR_FOUND_STEP1;
          youpi = ECM_FACTOR_FOUND_STEP1;
          outputf (OUTPUT_NORMAL, "GPU: factor %Zd found in Step 1 with "
                   "curve %u (-sigma %d:%u)\n", factors[i], i,
                   ECM_PARAM_EDWARDS_Z6, sigma0 + i);
        }
    }
 end:
  for (i = 0; i < 4 * nb_curves; i++)
    mpz_clear (X[i]);
  free (X);
  free (found);
  return youpi;
}

/* Special-form inputs for the Edwards stage 1 (gpu_dev/PERF_LOG.md entry
   H): the base2 exponent of N (as isbase2 and -base2: -nb for N | 2^nb - 1, +nb
   for N | 2^nb + 1) for which gpu_edw_sp_choose has decided to run stage 1
   modulo 2^nb -/+ 1, or 0.  Detection as the CPU's mpmod_init: -nobase2
   (repr ECM_MOD_NOBASE2) turns it off, -base2 n (|repr| >= 16) forces
   F = 2^|n| -/+ 1 (mpmod_init has checked that N divides it), otherwise
   isbase2 with the widest threshold it can decide (2: any F with at most
   twice the bits of N) finds F, and the GPU times the special kernel
   against the generic one (the CPU's BASE2_THRESHOLD of 1.4 is a CPU
   cost rule).  Inputs of F above the solo kernels (nb > 1019) and builds
   without the kernels (-DGPU_NO_EDW_SP) get 0. */
#define GPU_SP_ISBASE2_THRESHOLD 2.0
static int
gpu_edw_special (const mpz_t n, int repr, int verbose)
{
  int base2, force = 0;
  if (repr == ECM_MOD_NOBASE2)
    return 0;
  if (abs (repr) >= 16)
    {
      base2 = repr;
      force = 1;
    }
  else if (repr == ECM_MOD_DEFAULT || repr == ECM_MOD_BASE2)
    base2 = isbase2 (n, GPU_SP_ISBASE2_THRESHOLD);
  else
    return 0;
  if (base2 == 0)
    return 0;
  return gpu_edw_sp_choose (n, base2, force, verbose) ? base2 : 0;
}

/* a factor found by the polynomial GPU stage 2, announced when its
   sub-batch's gcd (or a root) finds it rather than after the whole stage 2
   (gpu_s2_found_hook): the same line that is printed otherwise; the final
   loop skips the curves marked here */
struct gpu_s2_found_ctx
{
  mpz_t *factors;
  int param;
  const uint32_t *sigmas;
  unsigned int firstsigma;
  char *reported;
};

static void
gpu_s2_found_print (void *ctx, uint32_t i)
{
  struct gpu_s2_found_ctx *c = (struct gpu_s2_found_ctx *) ctx;
  if (c->reported[i])
    return;
  c->reported[i] = 1;
  outputf (OUTPUT_NORMAL, "GPU: factor %Zd found in Step 2 with curve %u "
           "(-sigma %d:%u)\n", c->factors[i], i, c->param,
           c->sigmas != NULL ? c->sigmas[i] : i + c->firstsigma);
  fflush (stdout);
}


/* The -gpu default parametrization for N (neither -param nor -sigma i:s
   given): -param 4 where its Edwards kernels can run, else -param 3 (its
   kernels take every size the GPU takes), with a one-line
   "GPU: using -param 3 (why)".  EDW_WHY: a reason found by the caller why
   -param 4 cannot run (NULL: only the checks that need no GPU are made
   here: the build and the size).  An explicit -param 4 never comes here:
   what it cannot run is an error. */
static int
gpu_default_param (const mpz_t n, const char *edw_why)
{
  char why4[192];
  size_t bits = mpz_sizeinbase (n, 2), lim = gpu_edw_max_bits ();

  if (edw_why != NULL)
    snprintf (why4, sizeof why4, "%s", edw_why);
  else if (lim == 0)
    snprintf (why4, sizeof why4, "this build has no -param 4 kernels");
  else if (bits > lim)
    snprintf (why4, sizeof why4, "-param 4 takes inputs of at most %zu "
              "bits; this one has %zu", lim, bits);
  else
    return ECM_PARAM_EDWARDS_Z6;
  outputf (OUTPUT_NORMAL, "GPU: using -param 3 (%s)\n", why4);
  return ECM_PARAM_BATCH_32BITS_D;
}

int
gpu_ecm (mpz_t f, const ecm_params params, ecm_params mutable_params, mpz_t n, double B1)
{
  unsigned int i;
  int youpi = ECM_NO_FACTOR_FOUND;
  int factor_found = ECM_NO_FACTOR_FOUND;
  long st, st2;
  long tottime; /* at the end, total time in ms */
  unsigned int firstsigma_ui;
  float gputime = 0.0;
  mpz_t tmp_A;
  mpz_t *factors = NULL; /* Contains either a factor of n either end-of-stage-1
                         residue (depending of the value of array_found */
  int *array_found = NULL;
  /* Only for stage 2 */
  int base2 = 0;  /* If n is of form 2^n[+-]1, set base to [+-]n */
  int Fermat = 0; /* If base2 > 0 is a power of 2, set Fermat to base2 */
  int po2 = 0;    /* Whether we should use power-of-2 poly degree */
  /* Use only in stage 2 */
  mpmod_t modulus;
  curve P;
  mpz_t B2min, B2; /* Local B2, B2min to avoid changing caller's values */
  unsigned long dF;
  root_params_t root_params;
  unsigned int nb_curves = 0; /* Local copy of number of curves */
  int gpu_config;             /* Kernel configuration from gpu_ecm_stage1_plan */
  int gpu_stage2;             /* Do stage 2 on the GPU too? */
  int gpu_poly;               /* ... with the polynomial continuation? */
  int gpu_eds = 0;            /* ... by EDS-BGS (-eds, or the default)? */
  int param_default;          /* -param chosen here (neither -param nor -sigma i:s)? */
  int eds_auto = 0;           /* EDS-BGS by default, if it fits the GPU? */
  long eds = params->eds > 0 ? params->eds : 0; /* EDS-BGS stage 2: D or 1 */
  mpz_t B2eds;                /* its B2 (as given, or the default) */
  mpz_t B2edsg;               /* its default B2 where the GPU runs it
                                 (B2eds times gpu_eds_b2_mult, below 2^61) */
  int stopped = 0;            /* stop_asap during the GPU EDS stage 2 */
  char *cpu_todo = NULL;      /* curves whose stage 2 runs on the CPU */
  mpz_t B2_parm;              /* B2 as given, or the GPU stage 2 default */
  unsigned long k_parm = params->k;   /* k as given */
  /* the k of this call: set_stage_2_params writes its choice back, and
     params->k must stay as given for the next number (it depends on N
     here, through the GPU memory and the BSGS fallback) */
  unsigned long k = k_parm;
  mpz_t *As = NULL;           /* every curve's Montgomery A (stage 2) */
  mpz_t *a24s = NULL;         /* -param 4: a24 = (A+2)/4 (the Montgomery
                                 ladder's kernels: baby-step giant-step
                                 stage 2, continued residues) */
  int *curve_found = NULL;    /* -param 4: making curve i found a factor */
  int param;                  /* 3 (the default) or 4 */
  int edw;                    /* -param 4: Edwards stage 1 (gpu_edw.h) */
  int edw_base2 = 0;          /* its stage 1 modulo 2^|b| -/+ 1 (b != 0) */
  mpz_t *edw_d = NULL, *edw_x = NULL, *edw_y = NULL; /* its curves */
  /* A resumed batch (B1done set): params->x holds the saved residues and
     params->y their sigmas, packed as main.c's gpu_resume_batch does. */
  int resume = !ECM_IS_DEFAULT_B1_DONE (params->B1done);
  uint32_t *sigmas = NULL;    /* per-curve sigma when resuming, else NULL */

  /* This helps keep track of when params is changed in this function. */
  assert((void*) params == (void*) mutable_params); /* params != mutable params */

  ASSERT((-1 <= params->sigma_is_A) && (params->sigma_is_A <= 1));
  ASSERT((GMP_NUMB_BITS == 32) || (GMP_NUMB_BITS == 64));

  /* Set global VERBOSE to avoid the need to explicitly passing verbose */
  set_verbose (params->verbose);
  ECM_STDOUT = (params->os == NULL) ? stdout : params->os;
  ECM_STDERR = (params->es == NULL) ? stdout : params->es;

  /* Check that N is not too big */
  size_t max_bits = gpu_ecm_stage1_max_bits ();
  if (mpz_sizeinbase (n, 2) > max_bits)
    {
      outputf (OUTPUT_ERROR, "GPU: Error, input number should be at most"
                             " %zu bits\n", max_bits);
      return ECM_ERROR;
    }

  /* The GPU takes ECM_PARAM_EDWARDS_Z6 (4, the default: stage 1 in
     twisted Edwards form, gpu_edw.cu) and ECM_PARAM_BATCH_32BITS_D (3, the
     default where -param 4 cannot run), with 32-bit sigmas.  The choice is
     written back to params->param (save files, the printed sigma=4:..., the
     expected-curves table, the next batch of -c); main.c asks again for
     each new number. */
  param_default = (params->param == ECM_PARAM_DEFAULT);
  if (param_default)
    mutable_params->param = gpu_default_param (n, NULL);

  if (params->param != ECM_PARAM_BATCH_32BITS_D
      && params->param != ECM_PARAM_EDWARDS_Z6)
    {
      outputf (OUTPUT_ERROR, "GPU: Error, only param = 3 or 4 is accepted "
                             "on GPU.\n");
      return ECM_ERROR;
    }
  param = params->param;

  /* -param 4: inputs it cannot take are an error */
  edw = (param == ECM_PARAM_EDWARDS_Z6);
  if (edw)
    {
      size_t lim = gpu_edw_max_bits ();
      if (lim == 0)
        {
          outputf (OUTPUT_ERROR, "GPU: Error, this build has no -param 4 "
                   "(Edwards) kernels\n");
          return ECM_ERROR;
        }
      if (mpz_sizeinbase (n, 2) > lim)
        {
          outputf (OUTPUT_ERROR, "GPU: Error, -param 4 takes inputs of at "
                   "most %zu bits; this one has %zu\n", lim,
                   mpz_sizeinbase (n, 2));
          return ECM_ERROR;
        }
      /* a saved -param 4 residue is a Montgomery x: stage 1 continues on
         the -param 2 ladder (same curve, same exponent) */
      if (resume && params->B1done < B1
          && gpu_ecm_stage1_param_unsupported (n, ECM_PARAM_BATCH_2, &lim))
        {
          outputf (OUTPUT_ERROR, "GPU: Error, continuing -param 4 residues "
                   "from B1=%1.0f needs the -param 2 kernels, which this "
                   "input or build does not have\n", params->B1done);
          return ECM_ERROR;
        }
    }

  if (params->go != NULL && mpz_cmp_ui (params->go, 1) > 0)
    {
      outputf (OUTPUT_ERROR, "GPU: Error, option -go is not allowed\n");
      return ECM_ERROR;
    }

  /* A resumed batch needs its curve count and per-curve sigmas */
  if (resume && (params->gpu_number_of_curves == 0 || mpz_sgn (params->y) <= 0
                 || mpz_sgn (params->x) <= 0))
    {
      outputf (OUTPUT_ERROR, "GPU: Error, resuming needs the residues in x, "
               "their sigmas in y and gpu_number_of_curves set.\n");
      return ECM_ERROR;
    }

  /* Current code works only for sigma_is_A = 0 */
  if (params->sigma_is_A != 0)
    {
      outputf (OUTPUT_ERROR, "GPU: ERROR, sigma_is_A not allowed.\n");
      return ECM_ERROR;
    }

  /* check that repr == ECM_MOD_DEFAULT or ECM_MOD_BASE2 (only for stage 2);
     -nobase2 and -base2 n also choose the arithmetic of the -param 4
     stage 1 (gpu_edw_special) */
  if (params->repr != ECM_MOD_DEFAULT && params->repr != ECM_MOD_BASE2
      && !(edw && (params->repr == ECM_MOD_NOBASE2
                   || abs (params->repr) >= 16)))
      outputf (OUTPUT_ERROR, "GPU: Warning, the value of repr will be ignored "
      "for step 1 on GPU.\n");

  /* It is only for stage 2, it is not taken into account for GPU code */
  if (mpmod_init (modulus, n, params->repr) != 0)
    return ECM_ERROR;

  /* See what kind of number we have as that may influence optimal parameter
     selection. Test for base 2 number. Note: this was already done by
     mpmod_init. */

  if (modulus->repr == ECM_MOD_BASE2)
    base2 = modulus->bits;

  /* For a Fermat number (base2 a positive power of 2) */
  for (Fermat = base2; Fermat > 0 && (Fermat & 1) == 0; Fermat >>= 1);
  if (Fermat == 1)
    {
      Fermat = base2;
      po2 = 1;
    }
  else
      Fermat = 0;

  /* Set parameters for stage 2 */
  mpres_init (P.x, modulus);
  mpres_init (P.y, modulus);
  mpres_init (P.A, modulus);
  mpz_init (tmp_A);
  mpz_init (B2);
  mpz_init (B2min);
  mpz_init (B2eds);
  mpz_init (B2edsg);

  /* params->gpu == 3 (the default with -gpu): the polynomial stage 2 on
     the GPU, with GMP-ECM's own parameters (the power-of-2 dF of its NTT
     stage 2); where it cannot run, the baby-step giant-step one.  1: the
     baby-step giant-step stage 2 on the GPU; it costs time linear in B2,
     so its default B2 is a fixed multiple of B1 rather than the CPU's
     (much larger) default.  2: stage 2 on the CPU. */
  gpu_poly = (params->gpu == 3);
  gpu_stage2 = (params->gpu == 1 || gpu_poly);
  /* -eds: stage 2 by EDS-BGS (eds2.c), on the GPU (gpu_eds.cu) unless
     -cpustage2; curves it cannot finish go to the CPU one */
  if (params->eds > 0)
    {
      gpu_eds = (params->gpu != 2);
      gpu_poly = gpu_stage2 = 0;
    }
  /* With -gpu and no -eds or -noeds (params->eds 0), EDS-BGS is the
     default stage 2 for B1 >= 1e6, or B1 >= 1e5 for N up to 1000 bits
     (gpu_dev/eds_plan.md, E6; against the merged polynomial stage 2, at
     each one's default B2, EDS-BGS was 1-14% faster on a T4 and from 8%
     faster to 6% slower on an A100, 512-4096 bits, B1 1e6-260e6:
     gpu_dev/edw_eds_integration.md, "Stage-2 selector: measurements");
     the kernels' size limit (about 12280 bits) is part of the fit check.
     It needs the GPU to hold it (checked once the GPU is set up); else,
     and with the polynomial stage 2's own options, that one stays
     (use_ntt is no such option: main() clears it for large N, and the GPU
     polynomial stage 2 always takes the NTT parameters). */
  eds_auto = gpu_poly && params->eds == 0 && Fermat == 0
             && params->S == ECM_DEFAULT_S && k_parm == ECM_DEFAULT_K
             && params->TreeFilename == NULL
             && (B1 >= 1e6 || (B1 >= 1e5 && mpz_sizeinbase (n, 2) <= 1000));
  mpz_init_set (B2_parm, params->B2);
  if (gpu_stage2 && !gpu_poly && !ECM_IS_DEFAULT_B2 (B2_parm)
      && mpz_sizeinbase (B2_parm, 2) > 62)
    {
      outputf (OUTPUT_NORMAL, "GPU: stage 2 on the CPU (B2 above 2^62 is too "
               "large for GPU stage 2)\n");
      gpu_stage2 = 0;
    }
  if (gpu_stage2 && !gpu_poly && ECM_IS_DEFAULT_B2 (B2_parm))
    mpz_set_d (B2_parm, GPU_STAGE2_DEFAULT_B2_FACTOR * B1);

  youpi = set_stage_2_params (
          B2, B2_parm,
          B2min, params->B2min,
          &root_params,
          B1, &k, params->S, gpu_poly ? 1 : params->use_ntt,
          &po2, &dF, params->TreeFilename, params->maxmem, Fermat, modulus);
  if (gpu_stage2 && !gpu_poly)
    {
      /* the GPU continuation covers exactly the primes in [B2min, B2], with
         no Brent-Suyama extension */
      mpz_set (B2, B2_parm);
      root_params.S = 1;
    }
  if (youpi == ECM_ERROR)
    {
      mpz_clear (B2_parm);
      goto end_gpu_ecm;
    }
  /* EDS-BGS's B2: as given, else the default (as with -eds).  B2EDSG is
     its default where the GPU runs it: GMP-ECM's times gpu_eds_b2_mult,
     capped below 2^61 (EDS-BGS's limit, eds_check_params), unless k, a
     tree file, a memory limit or GMPECM_GPU_B2=cpu asks for GMP-ECM's own
     (as for the polynomial stage 2's default B2 below).  It is taken only
     once the GPU is known to hold EDS-BGS for these curves (eds_auto's fit
     check, or forced -eds's after the GPU is set up): curves whose stage 2
     runs on the CPU (-cpustage2, or EDS-BGS not fitting the GPU) keep
     GMP-ECM's default, which is tuned for the CPU.  Equal to B2EDS when
     there is no larger default. */
  mpz_set (B2eds, ECM_IS_DEFAULT_B2 (B2_parm) ? B2 : B2_parm);
  mpz_set (B2edsg, B2eds);
  {
    const char *b2env = getenv ("GMPECM_GPU_B2");
    unsigned long mult = gpu_eds_b2_mult (mpz_sizeinbase (n, 2));
    if (ECM_IS_DEFAULT_B2 (params->B2) && k_parm == ECM_DEFAULT_K
        && Fermat == 0 && params->TreeFilename == NULL
        && params->maxmem == 0.
        && !(b2env != NULL && strcmp (b2env, "cpu") == 0)
        && (eds_auto || gpu_eds) && mult > 1000
        && mpz_sizeinbase (B2eds, 2) <= 61)
      {
        mpz_mul_ui (B2edsg, B2eds, mult);
        mpz_tdiv_q_ui (B2edsg, B2edsg, 1000);
        if (mpz_sizeinbase (B2edsg, 2) > 61)
          {
            /* the largest B2 EDS-BGS takes: 2^61 - 1 (>= B2eds here) */
            mpz_set_ui (B2edsg, 1);
            mpz_mul_2exp (B2edsg, B2edsg, 61);
            mpz_sub_ui (B2edsg, B2edsg, 1);
          }
      }
  }
  if (params->eds > 0)
    {
      /* as in ecm(): no Brent-Suyama extension, a given B2 is covered as
         given, and D and B2 are checked before stage 1 */
      root_params.S = 1;
      mpz_set (B2, B2eds);
      if (mpz_cmp (B2, B2min) >= 0
          && eds_check_params (params->eds, B2) != 0)
        {
          youpi = ECM_USER_ERROR; /* bad -edsD or B2 */
          mpz_clear (B2_parm);
          goto end_gpu_ecm;
        }
    }

  /* Initialize the GPU if necessary and determine nb_curves.  The
     initialization rounds a requested curve count up, which must not
     happen to a resumed batch: its count is its number of residues. */
  nb_curves = params->gpu_number_of_curves;
  if (!params->gpu_device_init)
    {
      st = cputime ();
      youpi = select_and_init_GPU (
          params->gpu_device,
          &mutable_params->gpu_number_of_curves,
          test_verbose (OUTPUT_VERBOSE));

      if (youpi != 0)
        {
          youpi = ECM_ERROR;
          goto end_gpu_ecm;
        }

      outputf (OUTPUT_VERBOSE, "GPU: Selection and initialization of the device "
                               "took %ldms\n", elltime (st, cputime ()));
      /* TRICKS: If initialization of the device is too long (few seconds), */
      /* try running 'nvidia-smi -q -l' on the background .                 */
      mutable_params->gpu_device_init = 1;
    }

  /* the default -param 4 needs an Edwards kernel shape for this size
     (planned now that the GPU is set up): GMPECM_EDW_KERNEL may force one
     that does not exist, then the default falls back to -param 3 */
  if (edw && param_default
      && gpu_edw_default_curves (mpz_sizeinbase (n, 2)) == 0)
    {
      char why[128];
      const char *env = getenv ("GMPECM_EDW_KERNEL");
      if (env != NULL)
        snprintf (why, sizeof why, "no -param 4 kernel for "
                  "GMPECM_EDW_KERNEL=%s", env);
      else
        snprintf (why, sizeof why, "no -param 4 kernel for this size");
      param = mutable_params->param = gpu_default_param (n, why);
      edw = 0;
    }

  /* Pick the kernel for this size of n; if the number of curves wasn't
     given, this also chooses it (enough to fill the GPU).  A given count is
     rounded up as select_and_init_GPU does (which only runs once). */
  if (!resume)
    {
      nb_curves = params->gpu_number_of_curves;
      if (nb_curves % ECM_GPU_CURVES_BY_BLOCK != 0)
        nb_curves = (nb_curves / ECM_GPU_CURVES_BY_BLOCK + 1)
                    * ECM_GPU_CURVES_BY_BLOCK;
    }
  if (edw)
    {
      /* the Edwards kernel's own curve count; the Montgomery plan (for a
         baby-step giant-step stage 2 or continued residues) comes later,
         when it is known to be needed.  Special-form inputs (N | 2^n -/+ 1):
         stage 1 modulo 2^n -/+ 1 where that kernel is faster (a fresh
         stage 1 only: continued residues run on the -param 2 ladder) */
      if (!resume && getenv ("GMPECM_EDW_REF") == NULL)
        edw_base2 = gpu_edw_special (n, params->repr, params->verbose);
      if (nb_curves == 0)
        nb_curves = gpu_edw_default_curves_sp (mpz_sizeinbase (n, 2),
                                               edw_base2);
      gpu_config = -1;
      if (nb_curves == 0)
        {
          outputf (OUTPUT_ERROR, "GPU: Error, no -param 4 kernel for this "
                   "size\n");
          youpi = ECM_ERROR;
          goto end_gpu_ecm;
        }
    }
  else
    {
      gpu_config = gpu_ecm_stage1_plan (n, &nb_curves, params->verbose,
                                        param);
      if (gpu_config < 0)
        {
          youpi = ECM_ERROR;
          goto end_gpu_ecm;
        }
    }
  mutable_params->gpu_number_of_curves = nb_curves;

  /* forced -eds on the GPU: the GPU's larger default B2 (B2edsg) only if
     the GPU holds EDS-BGS for these curves with it (gpu_eds_plan as in
     stage 2, plus the fit an explicit -edsD skips there); else stage 2
     runs on the CPU with GMP-ECM's default B2, set above.  (A failure
     later, in gpu_eds_stage2 itself, leaves B2edsg for the CPU rerun:
     correct, only slower.) */
  if (gpu_eds && params->eds > 0 && mpz_cmp (B2edsg, B2) > 0
      && mpz_cmp (B2, B2min) >= 0)
    {
      eds_plan_t pl[1];
      if (gpu_eds_plan (pl, modulus, n, B2min, B2edsg, eds, params->maxmem,
                        nb_curves, 1) == 0
          && gpu_eds_check (n, pl->D, pl->l, nb_curves, 1))
        {
          mpz_set (B2, B2edsg);
          gpu_eds_b2_note (n);
        }
    }

  /* the default EDS-BGS stage 2 if this GPU can run it for these curves
     (phi, N, memory), at the GPU's default B2 (B2edsg) or, where only that
     does not fit, at GMP-ECM's (B2eds); else the polynomial one */
  if (eds_auto && mpz_cmp (B2, B2min) >= 0)
    {
      eds_plan_t pl[1];
      int fit = 0;
      if (mpz_cmp (B2edsg, B2eds) > 0
          && gpu_eds_plan (pl, modulus, n, B2min, B2edsg, 1, params->maxmem,
                           nb_curves, 32) == 0)
        {
          fit = 1;
          mpz_set (B2, B2edsg);
          gpu_eds_b2_note (n);
        }
      else if (mpz_sizeinbase (B2eds, 2) <= 61
               && gpu_eds_plan (pl, modulus, n, B2min, B2eds, 1,
                                params->maxmem, nb_curves, 32) == 0)
        {
          fit = 1;
          mpz_set (B2, B2eds);
        }
      if (fit)
        {
          eds = 1;
          gpu_eds = 1;
          gpu_poly = gpu_stage2 = 0;
          root_params.S = 1;
          outputf (OUTPUT_VERBOSE, "GPU: EDS-BGS stage 2 (-noeds for the "
                   "polynomial one)\n");
        }
      else
        outputf (OUTPUT_VERBOSE, "GPU: polynomial stage 2 (EDS-BGS does "
                 "not fit this GPU here)\n");
    }

  /* GPU stage 2 has kernels for every stage 1 configuration that the
     planner picks; a forced one without them gets stage 2 on the CPU. */
  if (gpu_poly && mpz_cmp (B2, B2min) >= 0)
    {
      unsigned long fit;
      const char *b2env = getenv ("GMPECM_GPU_B2");
      /* No B2 and no -k given: the GPU's own default B2 (gpu_rule_b2),
         a function of B1 and N only (not of the GPU or its free memory,
         so that a run can be repeated on any GPU with the same B2).
         GMPECM_GPU_B2=cpu keeps GMP-ECM's default B2 (the CPU's), as do
         -treefile, -maxmem and Fermat numbers. */
      if (ECM_IS_DEFAULT_B2 (params->B2) && k_parm == ECM_DEFAULT_K
          && Fermat == 0 && params->TreeFilename == NULL
          && params->maxmem == 0.
          && !(b2env != NULL && strcmp (b2env, "cpu") == 0))
        {
          /* the rule's largest dF: bestD's largest power-of-2 level,
             2^23, or below it the largest that has enough NTT primes for
             this N (gpu_rns.cu), which depends on N alone.  Where the GPU
             memory cannot hold the dF the rule picks, the fit below
             lowers dF and keeps this B2 (more blocks of a smaller dF) */
          unsigned long cap = 1UL << 23, kr = 0;
          while (cap > 0 && !gpu_ecm_stage2_poly_supported (n, cap))
            cap /= 2;
          if (cap > 0 && gpu_rule_b2 (B2_parm, &kr, B1, B2min,
                                      mpz_sizeinbase (n, 2), cap, modulus))
            {
              mpz_clear (root_params.i0);
              k = kr;
              youpi = set_stage_2_params (B2, B2_parm, B2min, params->B2min,
                                          &root_params, B1, &k, params->S,
                                          1, &po2, &dF, NULL, 0., Fermat,
                                          modulus);
              if (youpi == ECM_ERROR)
                {
                  mpz_clear (B2_parm);
                  goto end_gpu_ecm;
                }
              outputf (OUTPUT_VERBOSE, "GPU: default B2 of the GPU stage 2: "
                       "%Zd (dF=%lu, k=%lu; largest dF for this N %lu; "
                       "GMPECM_GPU_B2=cpu gives GMP-ECM's default)\n",
                       B2, dF, k, cap);
            }
        }
      /* the largest dF (a power of 2, as GMP-ECM's are with use_ntt) that
         fits the GPU; a smaller one means GMP-ECM's parameters again with
         a memory limit.  The memory model needs the Brent-Suyama degree
         that stage 2 will use (below) */
      int s_fit = root_params.S;
      if (params->S == ECM_DEFAULT_S && Fermat == 0)
        s_fit = gpu_choose_S (B2, B2min);
      fit = gpu_ecm_stage2_poly_fit (n, dF, s_fit);
      if (fit == 0)
        {
          /* the baby-step giant-step stage 2 instead, with its own
             parameters (as for params->gpu == 1 above) */
          outputf (OUTPUT_NORMAL, "GPU: baby-step giant-step stage 2 (no "
                   "polynomial GPU stage 2 for this size)\n");
          gpu_poly = 0;
          mpz_set (B2_parm, params->B2);
          if (!ECM_IS_DEFAULT_B2 (B2_parm) && mpz_sizeinbase (B2_parm, 2) > 62)
            {
              outputf (OUTPUT_NORMAL, "GPU: stage 2 on the CPU (B2 above "
                       "2^62 is too large for GPU stage 2)\n");
              gpu_stage2 = 0;
            }
          if (gpu_stage2 && ECM_IS_DEFAULT_B2 (B2_parm))
            mpz_set_d (B2_parm, GPU_STAGE2_DEFAULT_B2_FACTOR * B1);
          mpz_clear (root_params.i0);
          k = k_parm;
          youpi = set_stage_2_params (B2, B2_parm, B2min, params->B2min,
                                      &root_params, B1, &k,
                                      params->S, params->use_ntt, &po2, &dF,
                                      params->TreeFilename, params->maxmem,
                                      Fermat, modulus);
          if (youpi == ECM_ERROR)
            {
              mpz_clear (B2_parm);
              goto end_gpu_ecm;
            }
          if (gpu_stage2)
            {
              mpz_set (B2, B2_parm);
              root_params.S = 1;
            }
        }
      else if (fit < dF)
        {
          int lg = ceil_log2 (fit);
          /* F's tree levels counted as bestD counts them (none with
             -treefile), so that its dF for this budget is at most FIT */
          double mm = memory_use (fit, (2 * mpz_sizeinbase (n, 2) + lg)
                                       / SP_NUMB_BITS + 4,
                                  params->TreeFilename != NULL ? 0 : lg,
                                  modulus);
          mpz_clear (root_params.i0);
          k = k_parm;
          youpi = set_stage_2_params (B2, B2_parm, B2min, params->B2min,
                                      &root_params, B1, &k,
                                      params->S, 1, &po2, &dF,
                                      params->TreeFilename, mm * 1.000001,
                                      Fermat, modulus);
          if (youpi == ECM_ERROR || dF > fit)
            {
              outputf (OUTPUT_ERROR, "GPU: Error, cannot fit stage 2 in "
                       "the GPU memory\n");
              youpi = ECM_ERROR;
              mpz_clear (B2_parm);
              goto end_gpu_ecm;
            }
          /* what stopped the next larger dF: the device memory, or the
             transform length (not enough NTT primes for products of
             length 4 dF, gpu_rns.cu) */
          if (gpu_ecm_stage2_poly_supported (n, 2 * fit))
            outputf (OUTPUT_VERBOSE, "GPU: dF lowered to %lu to fit the GPU "
                     "memory\n", dF);
          else
            outputf (OUTPUT_VERBOSE, "GPU: dF lowered to %lu: the longest "
                     "polynomial products for this N (too few NTT primes "
                     "for dF = %lu)\n", dF, 2 * fit);
        }
    }
  mpz_clear (B2_parm);

  /* the polynomial GPU stage 2 has its own default Brent-Suyama degree
     (-power / -dickson override it; for Fermat numbers it stays 1) */
  if (gpu_poly && params->S == ECM_DEFAULT_S && Fermat == 0
      && mpz_cmp (B2, B2min) >= 0)
    root_params.S = gpu_choose_S (B2, B2min);

  if (edw && ((gpu_stage2 && !gpu_poly && mpz_cmp (B2, B2min) >= 0)
              || (resume && params->B1done < B1)))
    {
      /* -param 4 on the Montgomery ladder's kernels (-param 2 plan): the
         baby-step giant-step stage 2 takes the shape and every curve's
         a24, a continued stage 1 the Montgomery x */
      gpu_config = gpu_ecm_stage1_plan (n, &nb_curves, params->verbose,
                                        ECM_PARAM_BATCH_2);
      if (gpu_config < 0 && resume && params->B1done < B1)
        {
          youpi = ECM_ERROR;
          goto end_gpu_ecm;
        }
    }
  if (gpu_stage2 && !gpu_poly && (!edw || mpz_cmp (B2, B2min) >= 0)
      && (gpu_config < 0 || !gpu_ecm_stage2_supported (gpu_config)))
    {
      outputf (OUTPUT_NORMAL, "GPU: stage 2 on the CPU (no GPU stage 2 "
               "kernel for this configuration)\n");
      gpu_stage2 = 0;
    }

  ASSERT (params->sigma_is_A == 0);
  if (resume)
    {
      /* the batch's own sigmas, 32 bits each in params->y */
      mpz_t rest;
      mpz_init_set (rest, params->y);
      sigmas = (uint32_t *) malloc (nb_curves * sizeof (uint32_t));
      ASSERT_ALWAYS (sigmas != NULL);
      for (i = 0; i < nb_curves; i++)
        {
          mpz_fdiv_r_2exp (tmp_A, rest, 32);
          sigmas[i] = (uint32_t) mpz_get_ui (tmp_A);
          mpz_fdiv_q_2exp (rest, rest, 32);
          if (sigmas[i] < 2)
            {
              outputf (OUTPUT_ERROR, "GPU: Error, resumed sigma %u of curve "
                       "%u should be in [2,%lu]\n", sigmas[i], i, TWO32 - 1);
              mpz_clear (rest);
              youpi = ECM_ERROR;
              goto end_gpu_ecm;
            }
        }
      mpz_clear (rest);
      mpz_set_ui (mutable_params->sigma, sigmas[0]);
    }
  else if (mpz_sgn (params->sigma) == 0)
    {
      /* generate random value in [2, 2^32 - nb_curves - 1] */
      mpz_set_ui (mutable_params->sigma,
                  (get_random_ul () % (TWO32 - 2 - nb_curves)) + 2);
    }
  else /* sigma should be in [2, 2^32-nb_curves] */
    {
      if (mpz_cmp_ui (params->sigma, 2) < 0 ||
          mpz_cmp_ui (params->sigma, TWO32 - nb_curves) >= 0)
        {
          outputf (OUTPUT_ERROR, "GPU: Error, sigma should be in [2,%lu]\n",
                                 TWO32 - nb_curves - 1);
          youpi = ECM_ERROR;
          goto end_gpu_ecm;
        }
    }
  firstsigma_ui = mpz_get_ui (params->sigma);
#define CURVE_SIGMA(i) (sigmas != NULL ? sigmas[i] : (i) + firstsigma_ui)

  /* the Brent-Suyama polynomial actually used by a polynomial stage 2
     (GPU or CPU), as ecm () prints it; the GPU's baby-step giant-step
     stage 2 and EDS-BGS (eds: GPU or CPU) have none */
  print_B1_B2_poly (OUTPUT_NORMAL, ECM_ECM, B1, params->B1done,  params->B2min, B2min,
                    B2, (gpu_poly || (!gpu_stage2 && !eds))
                        && mpz_cmp (B2, B2min) >= 0
                        ? root_params.S : params->S,
                    params->sigma, params->sigma_is_A, ECM_EC_TYPE_MONTGOMERY,
                    params->go, params->param, nb_curves);
  outputf (OUTPUT_VERBOSE, "dF=%lu, k=%lu, d=%lu, d2=%lu, i0=%Zd\n",
           dF, k, root_params.d1, root_params.d2, root_params.i0);

  if ((mpz_cmp (B2, B2min) < 0) && modulus->repr == ECM_MOD_BASE2 && params->nobase2step2)
    {
      outputf (OUTPUT_ERROR, "GPU: ERROR, -nobase2s2 not supported on GPU.\n");
      youpi = ECM_ERROR;
      goto end_gpu_ecm;
    }

  if (test_verbose (OUTPUT_VERBOSE))
    {
      if (mpz_cmp_d (B2min, B1) != 0)
        {
          outputf (OUTPUT_VERBOSE,
            "Can't compute success probabilities for B1 <> B2min\n");
        }
      else
        {
          rhoinit (256, 10);
          print_expcurves (B1, B2, dF, k, root_params.S, params->param);
        }
    }

  /* Init arrays */
  factors = (mpz_t *) malloc (nb_curves * sizeof (mpz_t));
  ASSERT_ALWAYS (factors != NULL);

  array_found = (int *) malloc (nb_curves * sizeof (int));
  ASSERT_ALWAYS (array_found != NULL);

  for (i = 0; i < nb_curves; i++)
    {
      mpz_init (factors[i]);
      array_found[i] = ECM_NO_FACTOR_FOUND;
    }

  /* every curve's Montgomery A, as the CPU makes it (stage 2, all paths);
     for -param 4 also its Edwards form (stage 1) and a24 */
  As = (mpz_t *) malloc (nb_curves * sizeof (mpz_t));
  ASSERT_ALWAYS (As != NULL);
  for (i = 0; i < nb_curves; i++)
    mpz_init (As[i]);
  if (edw)
    {
      a24s = (mpz_t *) malloc (nb_curves * sizeof (mpz_t));
      curve_found = (int *) malloc (nb_curves * sizeof (int));
      ASSERT_ALWAYS (a24s != NULL && curve_found != NULL);
      for (i = 0; i < nb_curves; i++)
        mpz_init (a24s[i]);
    }
  if (edw)
    {
      /* -param 4: Edwards curves and points for the GPU, Montgomery A for
         stage 2 and a24 for the Montgomery kernels; consecutive sigmas
         cost one addition on the auxiliary curve each (edwards.c) */
      mpz_t *cf = (mpz_t *) malloc (4 * (size_t) nb_curves * sizeof (mpz_t));
      int *rets = (int *) malloc ((size_t) nb_curves * sizeof (int));
      uint32_t *ks = (uint32_t *) malloc ((size_t) nb_curves
                                          * sizeof (uint32_t));
      int bad = 0;
      ASSERT_ALWAYS (cf != NULL && rets != NULL && ks != NULL);
      edw_d = cf + nb_curves;
      edw_x = edw_d + nb_curves;
      edw_y = edw_x + nb_curves;
      for (i = 0; i < 4 * nb_curves; i++)
        mpz_init (cf[i]);
      for (i = 0; i < nb_curves; i++)
        ks[i] = CURVE_SIGMA (i);
      st = cputime ();
      edw_t6_curves (rets, cf, edw_d, edw_x, edw_y, As, ks, nb_curves, n);
      outputf (OUTPUT_VERBOSE, "GPU: making %u -param 4 curves took %ldms\n",
               nb_curves, elltime (st, cputime ()));
      for (i = 0; i < nb_curves; i++)
        {
          curve_found[i] = 0;
          if (rets[i] == ECM_ERROR)
            {
              outputf (OUTPUT_ERROR, "GPU: Error, invalid value of sigma "
                       "(%d:%u).\n", param, CURVE_SIGMA (i));
              bad = 1;
            }
          else if (rets[i] != ECM_NO_FACTOR_FOUND)
            {
              /* as ecm () does: the factor is curve i's result; a stand-in
                 runs in its place (the neutral point of a valid curve) */
              curve_found[i] = 1;
              mpz_set (factors[i], cf[i]);
              mpz_set_ui (a24s[i], 2);
              mpz_set_ui (As[i], 6);
              mpz_set_ui (edw_x[i], 0);
              mpz_set_ui (edw_y[i], 1);
              mpz_set_ui (edw_d[i], 2);
            }
          else
            {
              /* a24 = (A + 2) / 4 mod N, N odd */
              mpz_add_ui (a24s[i], As[i], 2);
              for (int j = 0; j < 2; j++)
                {
                  if (mpz_odd_p (a24s[i]))
                    mpz_add (a24s[i], a24s[i], n);
                  mpz_fdiv_q_2exp (a24s[i], a24s[i], 1);
                }
              mpz_mod (a24s[i], a24s[i], n);
            }
        }
      /* cf[0 .. nb_curves-1] are the factors (copied); keep the rest */
      for (i = 0; i < nb_curves; i++)
        mpz_clear (cf[i]);
      edw_d = (mpz_t *) memmove (cf, edw_d, 3 * (size_t) nb_curves
                                            * sizeof (mpz_t));
      edw_x = edw_d + nb_curves;
      edw_y = edw_x + nb_curves;
      free (rets);
      free (ks);
      if (bad)
        {
          youpi = ECM_ERROR;
          goto end_gpu_ecm_factors;
        }
    }
  else
    for (i = 0; i < nb_curves; i++)
      A_from_sigma (As[i], CURVE_SIGMA (i), modulus->orig_modulus);


  if (resume)
    {
      /* start from the saved residues */
      mpz_t rest;
      size_t bits = mpz_sizeinbase (n, 2);
      mpz_init_set (rest, params->x);
      for (i = 0; i < nb_curves; i++)
        {
          if (curve_found != NULL && curve_found[i])
            {
              /* factors[i] keeps the factor that making the curve found */
              mpz_fdiv_q_2exp (rest, rest, bits);
              continue;
            }
          mpz_fdiv_r_2exp (factors[i], rest, bits);
          mpz_fdiv_q_2exp (rest, rest, bits);
          mpz_mod (factors[i], factors[i], n);
        }
      mpz_clear (rest);
    }

  tottime = 0;
  if (!resume || params->B1done < B1)
    {
      mpz_t s_cont;   /* stage 1 exponent for a resumed batch */
      mpz_init (s_cont);
      st = cputime ();
      if (resume)
        {
          /* Continue from B1done: one more factor p for every prime power
             p^k in (B1done, B1], which brings the point to exactly where a
             run from scratch to B1 would have it. */
          compute_s_range (s_cont, params->B1done, B1);
          outputf (OUTPUT_VERBOSE, "Continuing stage 1 from B1=%1.0f "
                   "(exponent of %" PRIu64 " bits)\n", params->B1done,
                   (uint64_t) mpz_sizeinbase (s_cont, 2));
        }
      else if (B1 != params->batch_last_B1_used
               || mpz_cmp_ui (params->batch_s, 1) <= 0)
        {
          mutable_params->batch_last_B1_used = B1;
          /* construct the batch exponent */
          compute_s (mutable_params->batch_s, B1, NULL);
          outputf (OUTPUT_VERBOSE, "Computing batch product (of %" PRIu64
                   " bits) of primes up to B1=%1.0f took %ldms\n",
                   mpz_sizeinbase (params->batch_s, 2), B1, cputime () - st);
        }

      st = cputime ();
      {
        /* -param 4 curves whose making found a factor run a stand-in from
           x = 2: keep their factors aside */
        mpz_t *cfs = NULL;
        if (curve_found != NULL)
          for (i = 0; i < nb_curves; i++)
            if (curve_found[i])
              {
                if (cfs == NULL)
                  {
                    cfs = (mpz_t *) malloc (nb_curves * sizeof (mpz_t));
                    ASSERT_ALWAYS (cfs != NULL);
                  }
                mpz_init_set (cfs[i], factors[i]);
                mpz_set_ui (factors[i], 2);
              }
        if (edw && !resume)
          youpi = gpu_edw_run_stage1 (factors, array_found, curve_found, n,
                                      params->batch_s, edw_x, edw_y, edw_d,
                                      nb_curves, firstsigma_ui, &gputime,
                                      params->verbose, edw_base2);
        else if (edw)
          {
            /* continued -param 4 residues, on the -param 2 ladder (its
               messages would name the curves -sigma 2:..., so they are
               silenced and the factors reported here) */
            set_verbose (params->verbose < 0 ? params->verbose : 0);
            youpi = gpu_ecm_stage1 (factors, array_found, n, s_cont,
                                    nb_curves, firstsigma_ui, sigmas,
                                    (const mpz_t *) a24s, 1, gpu_config,
                                    &gputime, params->verbose);
            set_verbose (params->verbose);
            for (i = 0; i < nb_curves && youpi != ECM_ERROR; i++)
              if (array_found[i] != ECM_NO_FACTOR_FOUND
                  && (curve_found == NULL || !curve_found[i]))
                outputf (OUTPUT_NORMAL, "GPU: factor %Zd found in Step 1 "
                         "with curve %u (-sigma %d:%u)\n", factors[i], i,
                         param, CURVE_SIGMA (i));
          }
        else
          youpi = gpu_ecm_stage1 (factors, array_found, n,
                                  resume ? s_cont : params->batch_s,
                                  nb_curves, firstsigma_ui, sigmas, NULL,
                                  resume, gpu_config, &gputime,
                                  params->verbose);
        if (cfs != NULL)
          {
            for (i = 0; i < nb_curves; i++)
              if (curve_found[i])
                {
                  mpz_swap (factors[i], cfs[i]);
                  mpz_clear (cfs[i]);
                }
            free (cfs);
          }
      }
      mpz_clear (s_cont);

      outputf (OUTPUT_NORMAL, "Computing %u Step 1 took %ldms of CPU time / "
                              "%.0fms of GPU time\n", nb_curves,
                              elltime (st, cputime ()), gputime);
      outputf (OUTPUT_VERBOSE, "Throughput: %.3f curves per second ",
                               1000 * nb_curves/gputime);
      outputf (OUTPUT_VERBOSE, "(on average %.2fms per Step 1)\n",
                               gputime/nb_curves);
      tottime = (long) gputime;
      mutable_params->B1done = B1;
    }

  /* -param 4 curves whose making found a factor (as ecm () would) */
  if (curve_found != NULL && youpi != ECM_ERROR)
    for (i = 0; i < nb_curves; i++)
      if (curve_found[i])
        {
          array_found[i] = ECM_FACTOR_FOUND_STEP1;
          youpi = ECM_FACTOR_FOUND_STEP1;
          outputf (OUTPUT_NORMAL, "GPU: factor %Zd found in Step 1 with "
                   "curve %u (-sigma %d:%u)\n", factors[i], i, param,
                   CURVE_SIGMA (i));
        }

  /* GMP documentation says mpz_sizeinbase(op, 2) is always the exact value. */
  size_t n_bits = mpz_sizeinbase(n, 2);

  /* Save stage 1 residues as x = x0 + x1 * 2^bits + ... + xk * 2^(bits*k) */
  mpz_set_ui (mutable_params->x, 0);
  /* Equivalent to using mpz_mul_2exp and mpz_add while avoiding O(n*k) limp copies */
  mpz_realloc2(mutable_params->x, nb_curves * n_bits);
  for (i = 0; i < nb_curves; i++)
    for (size_t j = 0; j < n_bits; j++)
      if (mpz_tstbit (factors[i], j))
        mpz_setbit(mutable_params->x, j + n_bits * i);

  /* was a factor found in stage 1 ? */
  if (youpi != ECM_NO_FACTOR_FOUND)
      goto end_gpu_ecm_factors;

  if (mpz_cmp (B2, B2min) < 0)
      goto end_gpu_ecm_factors;

  if (gpu_stage2)
    {
      float gputime2 = 0;
      struct gpu_s2_found_ctx fctx;
      st2 = cputime ();
      fctx.factors = factors;
      fctx.param = param;
      fctx.sigmas = sigmas;
      fctx.firstsigma = firstsigma_ui;
      fctx.reported = (char *) calloc (nb_curves, 1);
      ASSERT_ALWAYS (fctx.reported != NULL);
      if (gpu_poly)
        {
          gpu_s2_found_hook (gpu_s2_found_print, &fctx);
          youpi = gpu_ecm_stage2_poly (factors, array_found, As, n,
                                       root_params.S, root_params.d1,
                                       root_params.d2, root_params.i0, dF,
                                       k, nb_curves, &gputime2,
                                       params->verbose);
          gpu_s2_found_hook (NULL, NULL);
        }
      else
        youpi = gpu_ecm_stage2 (factors, array_found, n, B2min, B2,
                                nb_curves, firstsigma_ui, sigmas,
                                (const mpz_t *) a24s, param, gpu_config,
                                &gputime2, params->verbose);
      if (youpi == ECM_ERROR)
        {
          free (fctx.reported);
          goto end_gpu_ecm_factors;
        }
      for (i = 0; i < nb_curves; i++)
        if (array_found[i] != ECM_NO_FACTOR_FOUND && !fctx.reported[i])
          outputf (OUTPUT_NORMAL, "GPU: factor %Zd found in Step 2 with"
                   " curve %u (-sigma %d:%u)\n", factors[i], i,
                   param, CURVE_SIGMA (i));
      free (fctx.reported);
      outputf (OUTPUT_NORMAL, "Computing %u Step 2 took %ldms of CPU time / "
               "%.0fms of GPU time\n", nb_curves, elltime (st2, cputime ()),
               gputime2);
      outputf (OUTPUT_VERBOSE, "Throughput: %.3f Step 2 per second "
               "(on average %.2fms per Step 2)\n", 1000.0 * nb_curves / gputime2,
               gputime2 / nb_curves);
      tottime += (long) gputime2;
      goto end_gpu_ecm_factors;
    }

  st2 = cputime ();

  P.disc = 0; /* For stage2 this needs to be 0, in order not to use CM stuff */

  cpu_todo = (char *) malloc (nb_curves);
  ASSERT_ALWAYS (cpu_todo != NULL);
  memset (cpu_todo, 1, nb_curves);
  if (gpu_eds)
    {
      /* the Weierstrass forms on the CPU, then every curve's EDS product on
         the GPU; dead curves (an inversion failed) are rerun on the CPU */
      eds_plan_t pl[1];
      mpz_t *xs, *ys, *as, *prods, cf;
      int *dead, r;
      float gputime2 = 0;
      xs = (mpz_t *) malloc (4 * nb_curves * sizeof (mpz_t));
      dead = (int *) malloc (nb_curves * sizeof (int));
      ASSERT_ALWAYS (xs != NULL && dead != NULL);
      ys = xs + nb_curves;
      as = ys + nb_curves;
      prods = as + nb_curves;
      for (i = 0; i < 4 * nb_curves; i++)
        mpz_init (xs[i]);
      mpz_init (cf);
      /* the GPU's plan (curves rerun on the CPU take its own plan, which
         covers the same [B2min, B2]) */
      r = gpu_eds_plan (pl, modulus, n, B2min, B2, eds, params->maxmem,
                        nb_curves, 1);
      for (i = 0; r == 0 && i < nb_curves; i++)
        {
          mpres_set_z (P.x, factors[i], modulus);
          mpres_set_ui (P.y, 1, modulus);
          mpres_set_z (P.A, As[i], modulus);
          /* into CF: factors[i] keeps the residue for the CPU loop */
          youpi = montgomery_to_weierstrass (cf, P.x, P.y, P.A, modulus);
          if (youpi != ECM_NO_FACTOR_FOUND)
            {
              /* the conversion found a factor: the curve is done, as in
                 the CPU loop (the GPU runs a placeholder curve for it) */
              mpz_set (factors[i], cf);
              array_found[i] = youpi;
              outputf (OUTPUT_NORMAL, "GPU: factor %Zd found in Step 2 "
                       "with curve %u (-sigma %d:%u)\n", factors[i], i, param,
                       CURVE_SIGMA (i));
              if (factor_found == ECM_NO_FACTOR_FOUND)
                factor_found = youpi;
              cpu_todo[i] = 0;
              mpz_set_ui (xs[i], 0);
              mpz_set_ui (ys[i], 1);
              mpz_set_ui (as[i], 0);
              continue;
            }
          mpres_get_z (xs[i], P.x, modulus);
          mpres_get_z (ys[i], P.y, modulus);
          mpres_get_z (as[i], P.A, modulus);
          cpu_todo[i] = 0;
        }
      youpi = ECM_NO_FACTOR_FOUND;
      if (r == 0 && params->stop_asap != NULL && params->stop_asap ())
        r = 2;
      if (r == 0)
        r = gpu_eds_stage2 (prods, dead, xs, ys, as, n, nb_curves, pl->D,
                            pl->m0, pl->m1, pl->l, &gputime2,
                            params->verbose > 1, params->stop_asap);
      if (r == 2)
        stopped = 1;
      else if (r != 0)
        {
          outputf (OUTPUT_NORMAL, "GPU: EDS-BGS stage 2 cannot run on the "
                   "GPU here, using the CPU\n");
          /* every curve the conversion did not finish */
          for (i = 0; i < nb_curves; i++)
            cpu_todo[i] = array_found[i] == ECM_NO_FACTOR_FOUND;
        }
      else
        {
          unsigned int ndead = 0;
          for (i = 0; i < nb_curves; i++)
            {
              /* skip curves for the CPU and those the conversion
                 finished (their placeholder curve is dead) */
              if (cpu_todo[i] || array_found[i] != ECM_NO_FACTOR_FOUND)
                continue;
              if (dead[i])
                {
                  cpu_todo[i] = 1;
                  ndead++;
                  continue;
                }
              if (params->verbose > 0)
                set_verbose (params->verbose - 1);
              outputf (OUTPUT_RESVERBOSE, "EDS product (D=%ld, m=%ld..%ld): "
                       "%Zd\n", (long) pl->D, (long) pl->m0, (long) pl->m1,
                       prods[i]);
              set_verbose (params->verbose);
              mpz_gcd (factors[i], prods[i], n);
              if (mpz_cmp_ui (factors[i], 1) > 0)
                {
                  array_found[i] = ECM_FACTOR_FOUND_STEP2;
                  outputf (OUTPUT_NORMAL, "GPU: factor %Zd found in Step 2 "
                           "with curve %u (-sigma %d:%u)\n", factors[i], i,
                           param,
                           CURVE_SIGMA (i));
                  if (factor_found == ECM_NO_FACTOR_FOUND)
                    factor_found = ECM_FACTOR_FOUND_STEP2;
                }
            }
          outputf (OUTPUT_NORMAL, "Computing %u Step 2 (EDS-BGS) on the GPU "
                   "took %.0fms%s\n", nb_curves, gputime2,
                   ndead > 0 ? ", some curves rerun on the CPU" : "");
          outputf (OUTPUT_VERBOSE, "Throughput: %.3f Step 2 per second "
                   "(on average %.2fms per Step 2)\n",
                   1000.0 * nb_curves / gputime2, gputime2 / nb_curves);
          tottime += (long) gputime2;
        }
      for (i = 0; i < 4 * nb_curves; i++)
        mpz_clear (xs[i]);
      mpz_clear (cf);
      free (xs);
      free (dead);
      if (stopped)
        {
          youpi = factor_found;
          goto end_gpu_ecm_factors;
        }
      /* the CPU loop's own time from here */
      st2 = cputime ();
    }

  for (i = 0; i < nb_curves; i++)
    {
      if (!cpu_todo[i])
        continue;
      /* hack to reduce verbose Step 2 */
      if (params->verbose > 0)
        set_verbose (params->verbose-1);

      if (test_verbose (OUTPUT_RESVERBOSE))
        outputf (OUTPUT_RESVERBOSE, "x=%Zd\n", factors[i]);

      if (params->stop_asap != NULL && params->stop_asap())
          goto end_gpu_ecm_rhotable;

      mpres_set_z (P.x, factors[i], modulus);
      mpres_set_ui (P.y, 1, modulus);
      mpres_set_z (P.A, As[i], modulus);

      /* compute stage 2 */
      youpi = montgomery_to_weierstrass (factors[i], P.x, P.y, P.A, modulus);
      if (youpi != ECM_NO_FACTOR_FOUND)
        goto next_curve;

      if (test_verbose (OUTPUT_RESVERBOSE) && youpi == ECM_NO_FACTOR_FOUND
          && mpz_cmp (B2, B2min) >= 0)
        {
          mpz_t t;

          mpz_init (t);
          mpres_get_z (t, P.x, modulus);
          outputf (OUTPUT_RESVERBOSE, "After switch to Weierstrass form, "
                                      "P=(%Zd", t);
          mpres_get_z (t, P.y, modulus);
          outputf (OUTPUT_RESVERBOSE, ", %Zd)\n", t);
          mpres_get_z (t, P.A, modulus);
          outputf (OUTPUT_RESVERBOSE, "on curve Y^2 = X^3 + %Zd * X + b\n",
                       t);
          mpz_clear (t);
        }

      if (eds)
        youpi = eds_stage2 (factors[i], &P, modulus, B2min, B2, eds,
                            params->maxmem);
      else
        youpi = stage2 (factors[i], &P, modulus, dF, k, &root_params,
                        params->use_ntt, params->TreeFilename, i+1,
                        params->stop_asap);

    next_curve:
      set_verbose (params->verbose);

      if (youpi != ECM_NO_FACTOR_FOUND)
        {
          array_found[i] = youpi;
          outputf (OUTPUT_NORMAL, "GPU: factor %Zd found in Step 2 with"
                " curve %u (-sigma %d:%u)\n", factors[i], i,
                param, CURVE_SIGMA (i));
          /* factor_found corresponds to the first factor found */
          if (factor_found == ECM_NO_FACTOR_FOUND)
            factor_found = youpi;
        }
    }

  /* If a factor was found in Step 2, make sure we set
   * our return value "youpi" appropriately
   */
  youpi = factor_found;

  {
    unsigned int ncpu = 0;
    for (i = 0; i < nb_curves; i++)
      ncpu += cpu_todo[i];
    st2 = elltime (st2, cputime ());
    if (ncpu > 0)
      {
        outputf (OUTPUT_NORMAL, "Computing %u Step 2 on CPU took %ldms\n",
                                ncpu, st2);
        outputf (OUTPUT_VERBOSE, "Throughput: %.3f Step 2 per second ",
                                 1000.0 * ncpu / st2);
        outputf (OUTPUT_VERBOSE, "(on average %0.2fms per Step 2)\n",
                                 ((double) st2) / ((double) ncpu));
        tottime += st2;
      }
  }

end_gpu_ecm_factors:

  reducefactors(factors, array_found, nb_curves);

  /* If f0, ,fk are the factors found (in stage 1 or 2)
   * f = f0 + f1*n + .. + fk*n^k
   * The purpose of this construction is to be able to return more than one
   * factor if needed without breaking the lib interface (as gcd(f,n)=gcd(f0,n).
   */
  mpz_set_ui (f, 0);
  for (i = 0; i < nb_curves; i++)
  {
    /* invert order of factors so they are processed in same order found */
    if (array_found[nb_curves-1-i] != ECM_NO_FACTOR_FOUND)
      {
        mpz_mul (f, f, n);
        mpz_add (f, f, factors[nb_curves-1-i]);
      }
  }

  for (i = 0; i < nb_curves; i++)
      mpz_clear (factors[i]);

  free (array_found);
  free (factors);

end_gpu_ecm_rhotable:
  if (test_verbose (OUTPUT_VERBOSE))
    {
      if (mpz_cmp_d (B2min, B1) == 0)
        {
          if (youpi == ECM_NO_FACTOR_FOUND &&
              (params->stop_asap == NULL || !params->stop_asap()))
              print_exptime (B1, B2, dF, k, root_params.S,
                             (double) tottime / nb_curves, params->param);
          rhoinit (1, 0); /* Free memory of rhotable */
        }
    }


end_gpu_ecm:
  if (As != NULL)
    {
      for (i = 0; i < nb_curves; i++)
        mpz_clear (As[i]);
      free (As);
    }
  if (a24s != NULL)
    {
      for (i = 0; i < nb_curves; i++)
        mpz_clear (a24s[i]);
      free (a24s);
    }
  if (edw_d != NULL)
    {
      for (i = 0; i < 3 * nb_curves; i++)
        mpz_clear (edw_d[i]);
      free (edw_d);
    }
  free (curve_found);
  free (sigmas);
  free (cpu_todo);
  mpz_clear (root_params.i0);
  mpres_clear (P.A, modulus);
  mpres_clear (P.y, modulus);
  mpres_clear (P.x, modulus);
  mpmod_clear (modulus);
  mpz_clear (tmp_A);
  mpz_clear (B2);
  mpz_clear (B2min);
  mpz_clear (B2eds);
  mpz_clear (B2edsg);

  return youpi;
}

#endif /* HAVE_GPU */
