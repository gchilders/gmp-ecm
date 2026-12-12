#!/usr/bin/env python3
# gpu_dev/edw_bounds.py: value bounds (multiples of N) of the twisted
# Edwards stage-1 prototype (gpu_dev/edw_bench.cu), in the lazy
# representation of gpu_mont.cuh: R = 2^(32L) >= 16N, nothing is ever
# reduced below N.  Run it; an assert fails if a constraint can break.
# The production kernels (gpu_edw_kernel.cuh) compute the same products
# and sums in every layout (the rolled loops only reorder them and swap
# the two factors of some products, which the bounds do not depend on);
# their normalised table entries are reduced below N (edw_norm_kernel),
# as the "affine" case below assumes, and the normalisation's own products
# (X Q, Y Q, Z Q with Q < 2N, then x y and k x y with x, y, k < N) stay
# far inside the product rule.
#
# Rules (as for gpu_dev/ladder_bounds.py):
#   product  x*y/R + N  ->  x*y/16 + 1      (multiplicand x < R - N = 15N:
#                                           gm_mul_eo's partial sums < x + N)
#   square   x^2/16 + 1, input x < R/4 = 4N (gm_sqr_eo/eox double the input)
#   add      a + b < R = 16N (no carry out of L limbs)
#   gm_sub (a, b, m2): needs b <= m2 (a - b >= -m2); result < max(a, m2).
#   The kernels use m2 = 2N everywhere except the a = 1 doubling's
#   F = G - C, which uses m2 = 4N.
#   gm_dbl 2a < 16N.
import itertools
R = 16.0
def mul(x, y):
    assert x < R - 1 and y < R - 1, (x, y)
    return x * y / 16 + 1
def sqr(x):
    assert x < R / 4, x
    return x * x / 16 + 1
def add(a, b):
    assert a + b < R, (a, b)
    return a + b
def sub(a, b, m2=2.0):
    assert b <= m2, (a, b, m2)
    return max(a, m2)
def dbl(a):
    assert 2 * a < R
    return 2 * a

def edw_dbl(X, Y, Z, A):
    """dbl-2008-hwcd (3M+4S, +1M for T); returns X3, Y3, Z3, T3."""
    AA = sqr(X); BB = sqr(Y); S = sqr(add(X, Y)); ZZ = sqr(Z)
    E = sub(sub(S, AA), BB)
    if A == -1:                     # H' = A + B = -H, F' = C - G = -F
        H = add(AA, BB); G = sub(BB, AA); C = dbl(ZZ); F = sub(C, G)
    else:                           # H = A - B, G = A + B, F = G - C
        H = sub(AA, BB); G = add(AA, BB); C = dbl(ZZ); F = sub(G, C, 4.0)
    return mul(E, F), mul(G, H), mul(F, G), mul(E, H)

def edw_add(X, Y, Z, T, e, A, aff):
    """X3, Y3, Z3, T3 of Q + (table entry e), either sign of the digit."""
    if A == -1:                     # add-2008-hwcd-3, e = (Y-X, Y+X, 2dT, 2Z)
        em = max(e[0], e[1])        # a negative digit swaps e0, e1
        u = sub(Y, X); v = add(Y, X)
        AA = mul(u, em); BB = mul(v, em); C = mul(T, e[2])
        D = dbl(Z) if aff else mul(Z, e[3])
        E = sub(BB, AA); H = add(BB, AA)
        FG = max(sub(D, C), add(D, C))     # F, G = D -/+ C (swapped if neg)
        return mul(E, FG), mul(FG, H), mul(FG, FG), mul(E, H)
    else:                           # add-2008-hwcd, e = (X, Y, dT, Z)
        AA = mul(X, e[0]); s1 = add(X, Y); BB = mul(Y, e[1])
        s2 = max(add(e[1], e[0]), sub(e[1], e[0]))  # Y2 +/- X2
        P = mul(s1, s2); C = mul(T, e[2])
        D = Z if aff else mul(Z, e[3])
        e1 = sub(P, BB)
        E = max(sub(e1, AA), add(e1, AA))  # P - B -/+ A
        H = max(sub(BB, AA), add(BB, AA))  # B -/+ A
        FG = max(sub(D, C), add(D, C))
        return mul(E, FG), mul(FG, H), mul(FG, FG), mul(E, H)

def entry(X, Y, Z, T, A):
    """precomputed table entry made by the GPU table build, k = 2d or d < N"""
    if A == -1:
        return (sub(Y, X), add(Y, X), mul(T, 1.0), dbl(Z))
    return (X, Y, mul(T, 1.0), Z)

def run(A, aff):
    # table build: P = (x, y, 1, xy), x, y, 1 < N; 2P with T; P_(i+1) = P_i + 2P
    x = y = 1.0
    P = (x, y, 1.0, mul(x, y))
    D2 = edw_dbl(P[0], P[1], P[2], A)
    e2p = entry(*D2, A)
    Q = P; ent = entry(*Q, A)
    for _ in range(100):
        nQ = edw_add(*Q, e2p, A, False)
        nQ = tuple(max(a, b) for a, b in zip(Q, nQ))
        ent = tuple(max(a, b) for a, b in zip(ent, entry(*nQ, A)))
        if nQ == Q:
            break
        Q = nQ
    build = (Q, ent)
    if aff:                         # host-normalised entries, all < N
        ent = (1.0, 1.0, 1.0, 1.0)
    # main loop: start = some table point (X, Y, Z of Q); any sequence of
    # doublings (T only before an addition) and additions
    s = Q[:3]
    for it in range(200):
        d = edw_dbl(*s, A)
        a = edw_add(*d, ent, A, aff)
        ns = tuple(max(p, q, r) for p, q, r in zip(s, d[:3], a[:3]))
        if ns == s:
            break
        s = ns
    d = edw_dbl(*s, A)
    return build, ent, s, d, edw_add(*d, ent, A, aff)

for A in (-1, 1):
    for aff in (False, True):
        (Q, ent), ent2, s, d, a = run(A, aff)
        print("a=%+d %s: build Q < %s N, entries < %s N; loop state X,Y,Z < %s N,"
              " doubling T < %.2f N, addition out < %s N"
              % (A, "affine table  " if aff else "extended table",
                 ", ".join("%.2f" % v for v in Q),
                 ", ".join("%.2f" % v for v in ent2),
                 ", ".join("%.2f" % v for v in s), d[3],
                 ", ".join("%.2f" % v for v in a[:3])))
print("all constraints hold (subtrahends <= m2, squares < 4N, sums < 16N)")
