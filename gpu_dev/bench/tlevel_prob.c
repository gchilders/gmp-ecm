/* tlevel_prob.c: GMP-ECM's own success probability per curve, as ecm -v
   prints it ("Expected number of curves to find a factor of n digits",
   print_expcurves in ecm.c), for gpu_dev/bench/tlevel.py.

   Build (tlevel.py does it):
     cc -O2 -o work/tlevel_prob tlevel_prob.c ../../.libs/libecm.a -lgmp -lm

   Reads lines "B1 B2 dF k S param digits" on stdin and prints, per line,
   the probability that one curve finds a factor of that many digits:
   ecmprob (B1, B2, 10^(digits - 0.5) / c, dF^2 k, S), with c the
   parametrization's smoothness correction of print_expcurves (1 for param
   0 and 2, EXTRA_SMOOTHNESS_SQUARE for 1, EXTRA_SMOOTHNESS_32BITS_D for 3,
   EXTRA_SMOOTHNESS_EDWARDS_Z6 for 4; ecm.c:46-63).  The value for 4 is our
   own measurement (gpu_dev/curves/REPORT.md table A, family T6), not one
   of GMP-ECM's derived constants. */
#include <stdio.h>
#include <math.h>

void __ecm_rhoinit (int, int);
double __ecm_ecmprob (double, double, double, double, int);

#define EXTRA_SMOOTHNESS_SQUARE 0.416384512396064
#define EXTRA_SMOOTHNESS_32BITS_D 0.330484606500389
#define EXTRA_SMOOTHNESS_EDWARDS_Z6 1.268

int
main (void)
{
  double B1, B2, dF, k;
  int S, param, digits;
  __ecm_rhoinit (256, 10);   /* as print_expcurves' callers */
  while (scanf ("%lf %lf %lf %lf %d %d %d", &B1, &B2, &dF, &k, &S, &param,
                &digits) == 7)
    {
      double c = param == 1 ? EXTRA_SMOOTHNESS_SQUARE
                 : param == 3 ? EXTRA_SMOOTHNESS_32BITS_D
                 : param == 4 ? EXTRA_SMOOTHNESS_EDWARDS_Z6 : 1.0;
      printf ("%.10g\n", __ecm_ecmprob (B1, B2, pow (10., digits - .5) / c,
                                        dF * dF * k, S));
      fflush (stdout);
    }
  return 0;
}
