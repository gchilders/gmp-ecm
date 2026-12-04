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
Environment: PARAM=1 or 2 does the same for -param 1 / 2 (same composites,
sigmas of that parametrization; writes planted_pPARAM.tsv; SIZES, e.g.
"60:0 155:1 300:1", picks sizes and whether to find a bsgs case);
GPU_LOCK=FILE holds flock FILE around every GPU run.
PARAM=4 (-param 4, Edwards curves) finds the sigmas with the CPU reference
instead of GPU batches: planted_p4.gp computes the order of each curve's
starting point mod p (PARI point counting on the curves of edwards.c), so
a stage-1 finder is a curve whose order divides s(B1) and a stage-2 finder
one whose order is such a number times one prime q <= 100 B1 (found by the
polynomial and the BSGS stage 2 alike); each is then confirmed with the
CPU's ecm -param 4 as above.  The windows of 32 sigmas hold no stage-1
finder.
"""
import os, random, re, subprocess, sys
import gmpy2

HERE = os.path.dirname(os.path.abspath(__file__))
ECM = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "..",
                                                          "ecm")
B1 = 50000
W = 32
PARAM = int(os.environ.get("PARAM", "3"))
LOCK = (["flock", os.environ["GPU_LOCK"]] if os.environ.get("GPU_LOCK")
        else [])


def ecm(args, n):
    pre = LOCK if "-gpu" in args else []
    p = subprocess.run(pre + [ECM] + args, input="%d\n" % n, text=True,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    return p.stdout


def gpu_finds(out, step):
    return [(int(f), int(s)) for f, s in re.findall(
        r"GPU: factor (\d+) found in Step %d with curve \d+ \(-sigma %d:(\d+)\)"
        % (step, PARAM), out)]


def p4_scan(p, k0, n):
    """(stage-1 finders, {sigma: q} stage-2 finders with q <= 100 B1) among
    k0 .. k0+n-1, from planted_p4.gp"""
    g = subprocess.run(["gp", "-q", "-D", "parisizemax=1000000000",
                        os.path.join(HERE, "planted_p4.gp")],
                       input="p4scan(%d, %d, %d, %d, %d)\n"
                       % (p, B1, 100 * B1, k0, n), text=True,
                       stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    s1, s2 = [], {}
    for line in g.stdout.split("\n"):
        f = line.split()
        if len(f) >= 2 and f[1] == "1":
            s1.append(int(f[0]))
        elif len(f) == 3 and f[1] == "2":
            s2[int(f[0])] = int(f[2])
    return s1, s2


def p4_rows(d, n, p, bsgs):
    """the rows of one size for PARAM=4 (CPU reference search)"""
    s1, s2, k0 = [], {}, 1000
    while True:
        a, b = p4_scan(p, k0, 2000)
        s1 += a
        s2.update(b)
        k0 += 2000
        win = None
        for w0 in range(1000, k0 - W, W):
            if any(w0 <= s < w0 + W for s in s1):
                continue
            c = [s for s in sorted(s2) if w0 <= s < w0 + W]
            if c:
                win = (w0, c[0])
                break
        if s1 and win:
            break
        assert k0 < 100000, "no finders for c%d" % d
    print("c%d: stage-1 finders %s, stage-2 window %d sigma %d (q = %d)"
          % (d, s1[:5], win[0], win[1], s2[win[1]]), file=sys.stderr)
    cpu = ecm(["-param", "4", "-sigma", "4:%d" % s1[0], str(B1), "0"], n)
    assert re.search(r"Factor found in step 1: %d" % p, cpu), cpu
    rows = [(d, n, p, B1, s1[0], s1[0], 1, "step1")]
    w0, s = win
    c = ecm(["-param", "4", "-sigma", "4:%d" % s, "-ntt", str(B1)], n)
    assert re.search(r"Factor found in step 2: %d" % p, c), c
    rows.append((d, n, p, B1, w0, s, 2, "poly"))
    if bsgs:
        c = ecm(["-param", "4", "-sigma", "4:%d" % s, "-power", "1", str(B1),
                 str(100 * B1)], n)
        assert re.search(r"Factor found in step 2: %d" % p, c), c
        rows.append((d, n, p, B1, w0, s, 2, "bsgs"))
    return rows


def main():
    rng = random.Random(4242)
    rows = []
    plan = ((60, False), (155, True), (200, False), (270, False),
            (300, True))
    want = dict((int(x.split(":")[0]), x.split(":")[1] == "1")
                for x in os.environ.get("SIZES", "").split())
    for d, bsgs in plan:
        p = int(gmpy2.next_prime(rng.randrange(10**24, 10**25)))
        while True:
            q = int(gmpy2.next_prime(rng.randrange(10**(d - 26),
                                                   10**(d - 25))))
            n = p * q
            if len(str(n)) == d:
                break
        # (after drawing p and q, so that the composites stay the same)
        if want and d not in want:
            continue
        bsgs = want.get(d, bsgs)
        if PARAM == 4:
            rows += p4_rows(d, n, p, bsgs)
            continue
        # stage-1 finders in one full default batch from sigma 1000
        # (more batches until there is one; ncur = sigmas covered)
        s1, ncur = [], 0
        while not s1 and ncur < 200000:
            out = ecm(["-gpu", "-sigma", "%d:%d" % (PARAM, 1000 + ncur), str(B1),
                       "0"], n)
            s1 = sorted(s for f, s in gpu_finds(out, 1) if f == p)
            ncur += int(re.search(r"Computing (\d+) Step 1", out).group(1))
        print("c%d: %d stage-1 finders in sigma 1000..%d" % (d, len(s1),
              999 + ncur), file=sys.stderr)
        assert s1, "no stage-1 finder"
        cpu = ecm(["-param", str(PARAM), "-sigma", "%d:%d" % (PARAM, s1[0]),
                   str(B1), "0"], n)
        assert re.search(r"Factor found in step 1: %d" % p, cpu), cpu
        rows.append((d, n, p, B1, s1[0], s1[0], 1, "step1"))

        def window_search(extra, verify, tag):
            for w0 in range(1000, 1000 + ncur - W, W):
                if any(w0 <= s < w0 + W for s in s1):
                    continue
                o = ecm(["-gpu", "-gpucurves", str(W)] + extra
                        + ["-sigma", "%d:%d" % (PARAM, w0), str(B1)], n)
                f2 = [s for f, s in gpu_finds(o, 2) if f == p]
                for s in f2:
                    c = ecm(["-param", str(PARAM), "-sigma",
                             "%d:%d" % (PARAM, s)] + verify, n)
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
    name = "planted.tsv" if PARAM == 3 else "planted_p%d.tsv" % PARAM
    with open(os.path.join(HERE, name), "w") as f:
        f.write("# size\tN\tp\tB1\twindow_start\tsigma\tstep\tpath\n")
        for r in rows:
            f.write("\t".join(str(x) for x in r) + "\n")


if __name__ == "__main__":
    main()
