# Empirical check of the -param 4 smoothness constant: stage-1 hits (B2 = 0)
# of ecm -param 3/4 -sigma k on N = p*(2^127-1) for random primes p, against
# GMP-ECM's model (p4_prob: ecmprob with 0.3305 for param 3, 1.268 for 4).
import random, re, subprocess, sys
from multiprocessing import Pool
ECM = "./ecm"
def isprime(n):
    if n < 2: return False
    for q in (2,3,5,7,11,13,17,19,23,29,31,37):
        if n % q == 0: return n == q
    d, s = n - 1, 0
    while d % 2 == 0: d //= 2; s += 1
    for a in (2,3,5,7,11,13,17,19,23,29,31,37):
        x = pow(a, d, n)
        if x in (1, n - 1): continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1: break
        else: return False
    return True
def prime(rng, b):
    while True:
        p = rng.getrandbits(b) | (1 << (b - 1)) | 1
        if isprime(p): return p
def job(a):
    P, s, N, B1 = a
    out = subprocess.run([ECM, "-q", "-param", str(P), "-sigma", "%d:%d" % (P, s), str(B1), "0"],
                         input=N + "\n", stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         universal_newlines=True).stdout
    # -q prints the factors found (a line with p and the cofactor), nothing otherwise
    return 1 if len(out.split()) >= 2 else 0
if __name__ == "__main__":
    tiers = [(40, 2000, 8000), (56, 20000, 30000)]
    rng = random.Random(20261210)
    pool = Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 8)
    M127 = 2**127 - 1
    for bits, B1, ns in tiers:
        ps = [prime(rng, bits) for _ in range(8)]
        mp = subprocess.run(["./p4_prob"], input="".join("%d %d\n" % (B1, p) for p in ps),
                            stdout=subprocess.PIPE, universal_newlines=True).stdout.split()
        e3 = sum(float(x) for x in mp[0::2]) * ns; e4 = sum(float(x) for x in mp[1::2]) * ns
        h = {}
        for P in (3, 4):
            args = [(P, s, str(p * M127), B1) for p in ps for s in range(1000, 1000 + ns)]
            h[P] = sum(pool.map(job, args, chunksize=64))
        n = len(ps) * ns
        r = h[4] / h[3]; err = r * (1. / h[4] + 1. / h[3]) ** .5
        print("p %d bits, B1 %d, %d curves per param: hits param 3 %d (model %.0f), param 4 %d (model %.0f); "
              "ratio 4/3 %.3f +- %.3f (model %.3f)" % (bits, B1, n, h[3], e3, h[4], e4, r, err, e4 / e3))
        sys.stdout.flush()
