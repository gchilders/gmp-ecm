#!/usr/bin/env python3
"""sp_e2e.py -- end-to-end time per curve (stage 1 + default stage 2) of
the -gpu defaults on special-form inputs, with the special stage 1 (the
default's choice) and with the generic one (-nobase2); PERF_LOG.md entry
H.  Method as bench.py's: stage 1 measured at B1 = S1B1 (a full default
batch, "ms of GPU time" / curves) and scaled to each B1 by the bit count
of s(B1) (the stage-1 time is linear in it); stage 2 (the same for both:
it works modulo N) from a save file rebased to B1 and resumed with C and
2C curves, s2 = slope + fixed / (default curves).

Inputs: rows of gpu_dev/check/special.tsv.
Usage: sp_e2e.py   (env ECM, GPU_LOCK, CASES="499:-1 1019:1",
B1S="3e6 43e6", S1B1=3e6, C=1024)
"""
import math, os, re, subprocess, sys, tempfile
import gmpy2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sp_measure as spm
import rebase_save

CASES = [(int(x.split(":")[0]), int(x.split(":")[1])) for x in
         os.environ.get("CASES", "499:-1 1019:1").split()]


def special_input(n, sg):
    """N of gpu_dev/check/special.tsv (inputs without the factors the
    check's curves find, so that a save file has every curve)"""
    with open(os.path.join(HERE, "..", "check", "special.tsv")) as f:
        for line in f:
            r = line.split()
            if not line.startswith("#") and int(r[0]) == n and int(r[1]) == sg:
                return gmpy2.mpz(r[6])
    raise KeyError((n, sg))
B1S = [float(x) for x in os.environ.get("B1S", "3e6 43e6").split()]
S1B1 = float(os.environ.get("S1B1", "3e6"))
C = int(os.environ.get("C", "1024"))


def s_bits(b1):
    """bits of s(B1) = prod p^floor(log_p B1)"""
    b1 = int(b1)
    t = 0.0
    sieve = bytearray([1]) * (b1 + 1)
    for i in range(2, int(b1 ** 0.5) + 1):
        if sieve[i]:
            sieve[i * i::i] = bytearray(len(sieve[i * i::i]))
    lb = math.log2(b1)
    for p in range(2, b1 + 1):
        if sieve[p]:
            t += math.floor(lb / math.log2(p) + 1e-12) * math.log2(p)
    return t


def stage1(N, extra):
    out = spm.run(["-gpu", "-v", "-sigma", "4:1000"] + extra
                  + ["%d" % S1B1, "0"], N)
    ms, curves = spm.s1_ms(out)
    return ms, curves, out


def stage2(N, b1, tmp, src, c):
    f = os.path.join(tmp, "s2_%d.save" % c)
    with open(src) as fi, open(f, "w") as fo:
        for i, line in enumerate(fi):
            if i >= c:
                break
            fo.write(rebase_save.rebase(line, int(b1)))
    out = spm.run(["-gpu", "-v", "-resume", f, "%d" % b1], N)
    m = re.search(r"Computing (\d+) Step 2 took \d+ms of CPU time / "
                  r"(\d+)ms of GPU time", out)
    if not m:
        raise RuntimeError(out[-2000:])
    return float(m.group(2))


def main():
    print("input\tbits\tB1\tcurves\ts1_sp_ms\ts1_gen_ms\ts2_ms\tsp_total\t"
          "gen_total\tspeedup")
    bits0 = s_bits(S1B1)
    for n, sg in CASES:
        N = special_input(n, sg)
        sp, curves, o1 = stage1(N, [])
        assert "special-form arithmetic" in o1, o1[-1500:]
        ge, gcurves, _ = stage1(N, ["-nobase2"])
        with tempfile.TemporaryDirectory(dir=os.path.join(HERE, "work")) as tmp:
            src = os.path.join(tmp, "s1.save")
            spm.run(["-gpu", "-sigma", "4:1000", "-save", src, "10000", "0"],
                    N)
            for b1 in B1S:
                k = s_bits(b1) / bits0
                t1 = stage2(N, b1, tmp, src, C)
                t2 = stage2(N, b1, tmp, src, 2 * C)
                slope = (t2 - t1) / C
                fixed = t1 - C * slope
                s2 = slope + fixed / curves
                a, b = sp * k, ge * k
                print("2^%d%s1\t%d\t%g\t%d\t%.2f\t%.2f\t%.2f\t%.2f\t%.2f\t%.3f"
                      % (n, "-" if sg < 0 else "+", N.bit_length(), b1,
                         curves, a, b, s2, a + s2, b + s2,
                         (b + s2) / (a + s2)), flush=True)


if __name__ == "__main__":
    main()
