#!/usr/bin/env python3
"""Generate the fixed benchmark composites (run once; outputs are committed).

c<D>: product of two random primes of D/2 digits each (seeded, so the
output is reproducible: python3 gen_inputs.py gives the same files), with
exactly D decimal digits, so no small factors.  c155 and c270 are the
repository's ./c155 and ./c270 and are copied, not generated.
Needs gmpy2.  Usage: gen_inputs.py OUTDIR
"""
import random, sys, os
import gmpy2

def semiprime(digits, rng):
    h = digits // 2
    while True:
        p = gmpy2.next_prime(rng.randrange(10**(h-1), 10**h))
        q = gmpy2.next_prime(rng.randrange(10**(digits-h-1), 10**(digits-h)))
        n = p * q
        if len(str(n)) == digits and p != q:
            return n, p, q

out = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
rng = random.Random(20261129)
for d in (60, 100, 200, 250, 300):
    n, p, q = semiprime(d, rng)
    with open(os.path.join(out, "c%d" % d), "w") as f:
        f.write("%d\n" % n)
    with open(os.path.join(out, "c%d.factors" % d), "w") as f:
        f.write("%d\n%d\n" % (p, q))
