#!/usr/bin/env python3
# gpu_dev/ladder_bounds.py: re-derives the value bounds of the comment at
# the top of gpu_stage1.cu for -param 3, 1 and 2 (run it; asserts fail if a
# subtrahend could reach 2N or a sum R).
# Worst-case value bounds (multiples of N) of the GPU stage-1 ladder,
# R >= 16N: a Montgomery product of x and y is below x*y/16 + 1.
# gm_sub (a - b, +2N if negative) needs b < 2N and gives < max(a, 2N).
# Input bounds of a step = max of the previous output and its swap.
import sys
def mul(x, y): return x * y / 16 + 1
def sub(a, b, what, P):
    assert b < 2, (P, what, b)
    return max(a, 2)
def step(aX, aZ, bX, bZ, P, x0=False):
    t1 = bZ + bX
    v = sub(bZ, bX, 'bX', P)
    w = aZ + aX
    u = sub(aZ, aX, 'aX', P)
    CB = mul(t1, u); DA = mul(v, w)
    AA = mul(w, w); BB = mul(u, u)
    K = sub(AA, BB, 'BB', P)
    nX = mul(AA, BB)
    if P == 3: dK = K + 1
    elif P == 1: dK = K + 2
    else: dK = mul(K, 1)            # d < N
    nZ = mul(K, BB + dK)
    s = DA + CB
    dm = sub(DA, CB, 'CB', P)
    nbX = mul(s, s)
    sq = mul(dm, dm)
    nbZ = mul(sq, 1) if x0 else 2 * sq
    sums = max(t1, w, BB + dK, s)
    return (nX, nZ, nbX, nbZ), max(CB, DA, AA, BB, K, nX, nZ, nbX, sq), sums
for P in (3, 1, 2):
    for x0 in (False, True):
        b = (1, 1, 1, 1)
        for it in range(200):
            o, prod, sums = step(*b, P, x0)
            sw = (o[2], o[3], o[0], o[1])
            nb = tuple(max(a, c, d) for a, c, d in zip(b, o, sw))
            if nb == b: break
            b = nb
        assert sums < 16
        print("P=%d %s: inputs settle at aX,aZ,bX,bZ < %s N; largest sum %.2f N"
              " (R >= 16N); products < %.2f N" % (P, "resumed" if x0 else "x0=2",
              ", ".join("%.2f" % v for v in b), sums, prod))
