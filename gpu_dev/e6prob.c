/* E6 helper: success probabilities of one GPU curve (-param 3) for the
   stage-2 choices of gpu_ecm (cudawrapper.c), without running it.

     e6prob N B1 B2 poly|eds

   poly: the polynomial GPU stage 2 (-gpu default): dF, k and S as
   set_stage_2_params picks them in gpu_ecm for B1 and the given B2;
   eds: EDS-BGS (-gpu -eds): S = 1 (no Brent-Suyama extension), B2 as given.
   Prints "S dF k B2" (with eds also eds_plan's D, phi and l) and ecm's
   "Expected number of curves" table (digits 35..80).  Build in the ecm tree (after make):

     gcc -O2 -I. -c -o e6prob.o gpu_dev/e6prob.c
     ./libtool --mode=link gcc -fopenmp -o e6prob e6prob.o libecm.la -lgmp -lm
*/

#include "config.h"
#include <stdio.h>
#include <stdlib.h>
#include "ecm-impl.h"
#include "gpu_eds.h"

int
main (int argc, char *argv[])
{
  mpz_t N, B2, B2parm, B2min, B2minparm;
  mpmod_t modulus;
  root_params_t rp;
  unsigned long dF = 0, k = ECM_DEFAULT_K;
  int po2 = 0, eds, S;
  double B1;

  if (argc != 5)
    {
      fprintf (stderr, "usage: e6prob N B1 B2 poly|eds\n");
      return 1;
    }
  ECM_STDOUT = stdout;  /* set by ecm_init / main, NULL otherwise */
  ECM_STDERR = stderr;
  mpz_inits (N, B2, B2parm, B2min, B2minparm, NULL);
  mpz_set_str (N, argv[1], 10);
  B1 = atof (argv[2]);
  mpz_set_d (B2parm, atof (argv[3]));   /* -1: the default B2 */
  mpz_set_si (B2minparm, -1);
  eds = argv[4][0] == 'e';
  mpmod_init (modulus, N, ECM_MOD_DEFAULT);
  mpz_init (rp.i0);
  /* as gpu_ecm for gpu_poly (use_ntt 1) */
  if (set_stage_2_params (B2, B2parm, B2min, B2minparm, &rp, B1, &k,
                          ECM_DEFAULT_S, 1, &po2, &dF, NULL, 0., 0,
                          modulus) == ECM_ERROR)
    {
      fprintf (stderr, "set_stage_2_params failed\n");
      return 1;
    }
  S = rp.S;
  if (eds)
    {
      /* as gpu_ecm with -eds: a given B2 as given, else the default */
      if (!ECM_IS_DEFAULT_B2 (B2parm))
        mpz_set (B2, B2parm);
      S = 1;
    }
  gmp_printf ("S %d dF %lu k %lu B2 %Zd", S, dF, k, B2);
  if (eds)
    {
      /* the GPU's capped plan (gpu_ecm takes it unless one blocked at
         the longest transform is cheaper: cudawrapper.c, gpu_eds_plan) */
      eds_plan_t pl[1];
      unsigned long lmax = gpu_eds_lmax (N);
      if (lmax >= 8
          && eds_plan (pl, modulus, B2min, B2, 1, 0., lmax, 0, lmax - 2, 0) == 0)
        printf (" D %ld phi %ld l %lu", (long) pl->D, (long) pl->phi,
                pl->l);
    }
  printf ("\n");
  set_verbose (OUTPUT_VERBOSE);
  rhoinit (256, 10);
  print_expcurves (B1, B2, dF, k, S, ECM_PARAM_BATCH_32BITS_D);
  return 0;
}
