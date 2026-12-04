/* rns_twist_bench.cu: time a product of polynomials (gpu_rns_conv: from_z,
   two forward transforms, the pointwise product with the inverse, to_z)
   of B pairs of 2^(LG-1) coefficients at length 2^LG, and its parts (a
   forward transform, the pointwise product, an inverse), with the
   ordinary transforms or twisted ones (gpu_rns.cu, "Long products with too
   few primes").

   nvcc -O2 -arch=sm_86 -I.. -o rns_twist_bench rns_twist_bench.cu -lgmp
   ./rns_twist_bench BITS LG B [TWIST]

   TWIST (GMPECM_RNS_TWIST): t > 0 primes of order 2^(LG - t) and twisted
   transforms above that; 0 none (the context then has K < LG when there
   are too few primes, and the run stops); -1 or absent the default. */

#include "../gpu_rns.cu"
#include <gmp.h>

static float
timeit (cudaEvent_t a, cudaEvent_t b)
{
  float ms;
  cudaEventSynchronize (b);
  cudaEventElapsedTime (&ms, a, b);
  return ms;
}

int
main (int argc, char **argv)
{
  if (argc < 4)
    {
      fprintf (stderr, "usage: rns_twist_bench BITS LG B [TWIST]\n");
      return 1;
    }
  const int bits = atoi (argv[1]), lg = atoi (argv[2]), B = atoi (argv[3]);
  if (argc > 4 && atoi (argv[4]) >= 0)
    setenv ("GMPECM_RNS_TWIST", argv[4], 1);
  mpz_t N;
  mpz_init (N);
  mpz_ui_pow_ui (N, 2, bits);
  mpz_sub_ui (N, N, 1);
  gpu_rns *R = gpu_rns_create (N, lg, 1);   /* as gpu_s2poly.cu */
  const int P = gpu_rns_primes (R), nl = gpu_rns_limbs (R);
  if (gpu_rns_lg (R) < lg)
    {
      printf ("%d bits: no transforms of length 2^%d (K = %d)\n", bits, lg,
              gpu_rns_lg (R));
      return 0;
    }
  const size_t len = (size_t) 1 << lg, C = len / 2;
  uint32_t *za, *zb, *zc;
  CUDA_CHECK (cudaMalloc (&za, (size_t) B * C * nl * 4));
  CUDA_CHECK (cudaMalloc (&zb, (size_t) B * C * nl * 4));
  CUDA_CHECK (cudaMalloc (&zc, (size_t) B * len * nl * 4));
  std::vector<uint32_t> h ((size_t) B * C * nl);
  uint32_t s = 12345;
  for (size_t k = 0; k < h.size (); k++)
    {
      s = s * 1664525u + 1013904223u;
      h[k] = k % nl == (size_t) nl - 1 ? 0 : s;
    }
  CUDA_CHECK (cudaMemcpy (za, h.data (), h.size () * 4,
                          cudaMemcpyHostToDevice));
  CUDA_CHECK (cudaMemcpy (zb, h.data (), h.size () * 4,
                          cudaMemcpyHostToDevice));
  cudaEvent_t a, b;
  cudaEventCreate (&a);
  cudaEventCreate (&b);
  const int reps = 5;
  /* the whole product (warm up once) */
  gpu_rns_conv (R, zc, len, 0, len - 1, za, C, C, zb, C, C, NULL, lg, B);
  cudaEventRecord (a);
  for (int i = 0; i < reps; i++)
    gpu_rns_conv (R, zc, len, 0, len - 1, za, C, C, zb, C, C, NULL, lg, B);
  cudaEventRecord (b);
  const float conv = timeit (a, b) / reps;
  /* its parts, on rows of the scratch */
  uint32_t *X, *Y;
  CUDA_CHECK (cudaMalloc (&X, (size_t) B * P * len * 4));
  CUDA_CHECK (cudaMalloc (&Y, (size_t) B * P * len * 4));
  CUDA_CHECK (cudaMemset (X, 0, (size_t) B * P * len * 4));
  CUDA_CHECK (cudaMemset (Y, 0, (size_t) B * P * len * 4));
  cudaEventRecord (a);
  for (int i = 0; i < reps; i++)
    gpu_rns_ntt (R, X, len, B * P, lg, 0, 0);
  cudaEventRecord (b);
  const float fwd = timeit (a, b) / reps;
  cudaEventRecord (a);
  for (int i = 0; i < reps; i++)
    gpu_rns_mul (R, X, X, Y, len, B * P, len, 0);
  cudaEventRecord (b);
  const float mul = timeit (a, b) / reps;
  cudaEventRecord (a);
  for (int i = 0; i < reps; i++)
    gpu_rns_ntt (R, X, len, B * P, lg, 1, 1);
  cudaEventRecord (b);
  const float inv = timeit (a, b) / reps;
  printf ("%d bits, 2^%d x %d (P = %d, primes' K = %d): product %.2f ms "
          "(%.2f ns per coefficient of a product); forward %.2f, pointwise "
          "%.2f, inverse %.2f ms\n", bits, lg, B, P, gpu_rns_native_lg (R),
          conv, conv * 1e6 / ((double) B * len), fwd, mul, inv);
  return 0;
}
