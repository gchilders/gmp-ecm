/* model_prob.c: GMP-ECM's success-probability model (rho.c ecmprob) for an
   arbitrary effective size, for gpu_dev/curves.
   Build: cc -O2 -o model_prob model_prob.c ../../.libs/libecm.a -lgmp -lm
   stdin lines "B1 B2 nr S log10N"; prints ecmprob (B1, B2, 10^log10N, nr, S).
   ecmprob itself divides N by exp(ECM_EXTRA_SMOOTHNESS = 3.134) (rho.c:55);
   a family correction c (ecm.c print_expcurves) is applied by the caller as
   log10N -= log10(c). */
#include <stdio.h>
#include <math.h>
void __ecm_rhoinit (int, int);
double __ecm_ecmprob (double, double, double, double, int);
int main (void)
{
  double B1, B2, nr, l;
  int S;
  __ecm_rhoinit (256, 10);
  while (scanf ("%lf %lf %lf %d %lf", &B1, &B2, &nr, &S, &l) == 5)
    {
      printf ("%.10g\n", __ecm_ecmprob (B1, B2, pow (10., l), nr, S));
      fflush (stdout);
    }
  return 0;
}
