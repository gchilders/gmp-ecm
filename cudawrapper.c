#include "ecm-gpu.h"

#ifdef WITH_GPU

#include "cudacommon.h"

#include "gpu_stage1.h"
#include "gpu_stage2.h"
#include "gpu_s2poly.h"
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
  int eds_auto = 0;           /* EDS-BGS by default, if it fits the GPU? */
  long eds = params->eds > 0 ? params->eds : 0; /* EDS-BGS stage 2: D or 1 */
  mpz_t B2eds;                /* its B2 (as given, or the default) */
  int stopped = 0;            /* stop_asap during the GPU EDS stage 2 */
  char *cpu_todo = NULL;      /* curves whose stage 2 runs on the CPU */
  mpz_t B2_parm;              /* B2 as given, or the GPU stage 2 default */
  unsigned long k_parm = params->k;   /* k as given */
  /* the k of this call: set_stage_2_params writes its choice back, and
     params->k must stay as given for the next number (it depends on N
     here, through the GPU memory and the BSGS fallback) */
  unsigned long k = k_parm;
  mpz_t *As = NULL;           /* curve parameters for the polynomial one */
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

  /* Only param = ECM_PARAM_BATCH_32BITS_D is accepted on GPU */
  if (params->param == ECM_PARAM_DEFAULT)
      mutable_params->param = ECM_PARAM_BATCH_32BITS_D;

  if (params->param != ECM_PARAM_BATCH_32BITS_D)
    {
      outputf (OUTPUT_ERROR, "GPU: Error, only param = ECM_PARAM_BATCH_32BITS_D "
                             "is accepted on GPU.\n");
      return ECM_ERROR;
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

  /* check that repr == ECM_MOD_DEFAULT or ECM_MOD_BASE2 (only for stage 2) */
  if (params->repr != ECM_MOD_DEFAULT && params->repr != ECM_MOD_BASE2)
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
     default stage 2 where gpu_dev/eds_plan.md (E6) found it faster than
     the polynomial one: B1 >= 1e6, or B1 >= 1e5 for N up to 1000 bits;
     measured from 512 to 12000 bits; the kernels' size limit (about 12280
     bits) is part of the fit check.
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
  /* EDS-BGS's B2: as given, else the default (as with -eds) */
  mpz_set (B2eds, ECM_IS_DEFAULT_B2 (B2_parm) ? B2 : B2_parm);
  if (params->eds > 0)
    {
      /* as in ecm(): no Brent-Suyama extension, a given B2 is covered as
         given, and D and B2 are checked before stage 1 */
      root_params.S = 1;
      if (!ECM_IS_DEFAULT_B2 (B2_parm))
        mpz_set (B2, B2_parm);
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
  gpu_config = gpu_ecm_stage1_plan (n, &nb_curves, params->verbose);
  if (gpu_config < 0)
    {
      youpi = ECM_ERROR;
      goto end_gpu_ecm;
    }
  mutable_params->gpu_number_of_curves = nb_curves;

  /* the default EDS-BGS stage 2 if this GPU can run it for these curves
     (phi, N, memory), else the polynomial one */
  if (eds_auto && mpz_cmp (B2, B2min) >= 0)
    {
      eds_plan_t pl[1];
      if (mpz_sizeinbase (B2eds, 2) <= 61
          && gpu_eds_plan (pl, modulus, n, B2min, B2eds, 1, params->maxmem,
                           nb_curves, 32) == 0)
        {
          eds = 1;
          gpu_eds = 1;
          gpu_poly = gpu_stage2 = 0;
          mpz_set (B2, B2eds);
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
      /* the largest dF (a power of 2, as GMP-ECM's are with use_ntt) that
         fits the GPU; a smaller one means GMP-ECM's parameters again with
         a memory limit */
      unsigned long fit = gpu_ecm_stage2_poly_fit (n, dF);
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
          outputf (OUTPUT_VERBOSE, "GPU: dF lowered to %lu to fit the GPU "
                   "memory\n", dF);
        }
    }
  mpz_clear (B2_parm);

  if (gpu_stage2 && !gpu_poly && !gpu_ecm_stage2_supported (gpu_config))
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

  print_B1_B2_poly (OUTPUT_NORMAL, ECM_ECM, B1, params->B1done,  params->B2min, B2min,
                    B2, params->S, params->sigma, params->sigma_is_A, ECM_EC_TYPE_MONTGOMERY,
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


  if (resume)
    {
      /* start from the saved residues */
      mpz_t rest;
      size_t bits = mpz_sizeinbase (n, 2);
      mpz_init_set (rest, params->x);
      for (i = 0; i < nb_curves; i++)
        {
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
      youpi = gpu_ecm_stage1 (factors, array_found, n,
                              resume ? s_cont : params->batch_s, nb_curves,
                              firstsigma_ui, sigmas, resume, gpu_config,
                              &gputime, params->verbose);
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
      st2 = cputime ();
      if (gpu_poly)
        {
          As = (mpz_t *) malloc (nb_curves * sizeof (mpz_t));
          ASSERT_ALWAYS (As != NULL);
          for (i = 0; i < nb_curves; i++)
            {
              mpz_init (As[i]);
              A_from_sigma (As[i], CURVE_SIGMA (i), modulus->orig_modulus);
            }
          youpi = gpu_ecm_stage2_poly (factors, array_found, As, n,
                                       root_params.S, root_params.d1,
                                       root_params.d2, root_params.i0, dF,
                                       k, nb_curves, &gputime2,
                                       params->verbose);
          for (i = 0; i < nb_curves; i++)
            mpz_clear (As[i]);
          free (As);
        }
      else
        youpi = gpu_ecm_stage2 (factors, array_found, n, B2min, B2,
                                nb_curves, firstsigma_ui, sigmas, gpu_config,
                                &gputime2, params->verbose);
      if (youpi == ECM_ERROR)
        goto end_gpu_ecm_factors;
      for (i = 0; i < nb_curves; i++)
        if (array_found[i] != ECM_NO_FACTOR_FOUND)
          outputf (OUTPUT_NORMAL, "GPU: factor %Zd found in Step 2 with"
                   " curve %u (-sigma 3:%u)\n", factors[i], i, CURVE_SIGMA (i));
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
          A_from_sigma (tmp_A, CURVE_SIGMA (i), modulus->orig_modulus);
          mpres_set_z (P.A, tmp_A, modulus);
          /* into CF: factors[i] keeps the residue for the CPU loop */
          youpi = montgomery_to_weierstrass (cf, P.x, P.y, P.A, modulus);
          if (youpi != ECM_NO_FACTOR_FOUND)
            {
              /* the conversion found a factor: the curve is done, as in
                 the CPU loop (the GPU runs a placeholder curve for it) */
              mpz_set (factors[i], cf);
              array_found[i] = youpi;
              outputf (OUTPUT_NORMAL, "GPU: factor %Zd found in Step 2 "
                       "with curve %u (-sigma 3:%u)\n", factors[i], i,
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
                           "with curve %u (-sigma 3:%u)\n", factors[i], i,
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
      A_from_sigma (tmp_A, CURVE_SIGMA (i), modulus->orig_modulus);
      mpres_set_z (P.A, tmp_A, modulus);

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
                " curve %u (-sigma 3:%u)\n", factors[i], i, CURVE_SIGMA (i));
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
                             (long) (tottime / nb_curves), params->param);
          rhoinit (1, 0); /* Free memory of rhotable */
        }
    }


end_gpu_ecm:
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

  return youpi;
}

#endif /* HAVE_GPU */
