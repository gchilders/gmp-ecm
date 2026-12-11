/* model stage-1 probability: ecmprob (B1, B1, p / corr, 1, 0) for each
   "B1 p" line on stdin, corr = 0.330484606500389 (param 3), 1.268 (param 4) */
#include <stdio.h>
#include "ecm-impl.h"
int main (void)
{
  double B1, p;
  rhoinit (256, 10);
  while (scanf ("%lf %lf", &B1, &p) == 2)
    printf ("%.6g %.6g\n", ecmprob (B1, B1, p / 0.330484606500389, 1., 0),
            ecmprob (B1, B1, p / 1.268, 1., 0));
  return 0;
}
