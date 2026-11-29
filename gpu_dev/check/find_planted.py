#!/usr/bin/env python3
"""find_planted.py -- one-off generator of the planted-factor cases of
check_suite.sh (its output, planted.tsv, is committed; rerunning it gives
the same composites and sigmas).

For each size: N = p * q with p a 25-digit prime and q a prime making N
the given size (fixed seed).  With B1 = 5e4:
  step1: the first sigma >= 1000 whose curve finds p in stage 1 (found with
         a GPU batch, then confirmed with the CPU: ecm -param 3 B1 0);
  step2: a sigma that finds p in stage 2 with the default (polynomial) GPU
         stage 2, inside a window of 32 consecutive sigmas none of which
         finds p in stage 1 (else the GPU skips stage 2); confirmed with
         the CPU (ecm -param 3 -ntt B1: the same B2 as the GPU);
  bsgs:  the same with -gpubsgs (B2 = 100 B1); confirmed with the CPU at
         B2 = 100 B1 and -power 1 (no Brent-Suyama extension, as the GPU).
Usage: find_planted.py [ECM]   (writes planted.tsv next to this file)
"""
import os, random, re, subprocess, sys
import gmpy2

HERE = os.path.dirname(os.path.abspath(__file__))
ECM = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "..",
                                                          "ecm")
B1 = 50000
W = 32


def ecm(args, n):
    p = subprocess.run([ECM] + args, input="%d\n" % n, text=True,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    return p.stdout


def gpu_finds(out, step):
    return [(int(f), int(s)) for f, s in re.findall(
        r"GPU: factor (\d+) found in Step %d with curve \d+ \(-sigma 3:(\d+)\)"
        % step, out)]


def main():
    rng = random.Random(4242)
    rows = []
    for d, bsgs in ((60, False), (155, True), (200, False), (270, False),
                    (300, True)):
        p = int(gmpy2.next_prime(rng.randrange(10**24, 10**25)))
        while True:
            q = int(gmpy2.next_prime(rng.randrange(10**(d - 26),
                                                   10**(d - 25))))
            n = p * q
            if len(str(n)) == d:
                break
        # stage-1 finders in one full default batch from sigma 1000
        # (more batches until there is one; ncur = sigmas covered)
        s1, ncur = [], 0
        while not s1 and ncur < 200000:
            out = ecm(["-gpu", "-sigma", "3:%d" % (1000 + ncur), str(B1),
                       "0"], n)
            s1 = sorted(s for f, s in gpu_finds(out, 1) if f == p)
            ncur += int(re.search(r"Computing (\d+) Step 1", out).group(1))
        print("c%d: %d stage-1 finders in sigma 1000..%d" % (d, len(s1),
              999 + ncur), file=sys.stderr)
        assert s1, "no stage-1 finder"
        cpu = ecm(["-param", "3", "-sigma", "3:%d" % s1[0], str(B1), "0"], n)
        assert re.search(r"Factor found in step 1: %d" % p, cpu), cpu
        rows.append((d, n, p, B1, s1[0], s1[0], 1, "step1"))

        def window_search(extra, verify, tag):
            for w0 in range(1000, 1000 + ncur - W, W):
                if any(w0 <= s < w0 + W for s in s1):
                    continue
                o = ecm(["-gpu", "-gpucurves", str(W)] + extra
                        + ["-sigma", "3:%d" % w0, str(B1)], n)
                f2 = [s for f, s in gpu_finds(o, 2) if f == p]
                for s in f2:
                    c = ecm(["-param", "3", "-sigma", "3:%d" % s] + verify, n)
                    if re.search(r"Factor found in step 2: %d" % p, c):
                        print("c%d %s: sigma %d (window %d)" % (d, tag, s, w0),
                              file=sys.stderr)
                        return w0, s
            raise RuntimeError("no %s finder for c%d" % (tag, d))

        w0, s = window_search([], ["-ntt", str(B1)], "step2")
        rows.append((d, n, p, B1, w0, s, 2, "poly"))
        if bsgs:
            w0, s = window_search(["-gpubsgs"],
                                  ["-power", "1", str(B1), str(100 * B1)],
                                  "bsgs")
            rows.append((d, n, p, B1, w0, s, 2, "bsgs"))
    with open(os.path.join(HERE, "planted.tsv"), "w") as f:
        f.write("# size\tN\tp\tB1\twindow_start\tsigma\tstep\tpath\n")
        for r in rows:
            f.write("\t".join(str(x) for x in r) + "\n")


if __name__ == "__main__":
    main()
