#!/usr/bin/env python3
"""GPU-ECM correctness gate (driver for gpu_dev/check_suite.sh).

 (a) stage-1 residues: for inputs of 60-300 digits (the bench inputs),
     "ecm -gpu -sigma 3:1000 -gpucurves 32 -save" at B1 = 20000 against the
     CPU "ecm -param 3 -sigma 3:S -save" for S = 1000, 1001, 1031 (first,
     second and last curve of the batch): the saved x must be equal mod N.
     Also with forced kernel shapes (GMPECM_GPU_KERNEL) for some sizes.
 (b) planted factors (planted.tsv, from find_planted.py): a GPU batch of 32
     curves from the window start must report p found in the given step
     by the given sigma; "bsgs" rows run with -gpubsgs.
Exit status 1 on any failure.  Environment: ECM (default ./ecm).
"""
import os, re, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
ECM = os.environ.get("ECM", os.path.join(ROOT, "ecm"))
BENCH = os.path.join(ROOT, "gpu_dev", "bench")
B1 = 20000
fails = []


def ecm(args, stdin_text, env=None):
    e = dict(os.environ)
    if env:
        e.update(env)
    p = subprocess.run([ECM] + args, input=stdin_text, text=True, env=e,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    return p.stdout


def saved_x(path):
    """sigma -> x from a save file"""
    res = {}
    with open(path) as f:
        for line in f:
            kv = dict(x.strip().split("=", 1) for x in line.split(";")
                      if "=" in x)
            if "SIGMA" in kv and "X" in kv:
                res[int(kv["SIGMA"], 0)] = int(kv["X"], 0)
    return res


def check_residues(tmp):
    sizes = (60, 100, 155, 200, 250, 270, 300)
    # default batch (the production shapes), 32 curves (other shapes win
    # the autotuning then), and forced shapes
    cases = [(d, None, None) for d in sizes]
    cases += [(d, None, 32) for d in sizes]
    cases += [(d, sh, 32) for d, sh in ((200, "4"), (200, "8:3"), (300, "4"),
                                        (300, "32:2"), (300, "64:2"),
                                        (300, "ntt"), (155, "1:20"),
                                        (100, "1:13"))]
    cpu_cache = {}
    for d, shape, curves in cases:
        n_txt = open(os.path.join(BENCH, "c%d" % d)).read()
        n = int(n_txt)
        g = os.path.join(tmp, "g%d.save" % d)
        if os.path.exists(g):
            os.unlink(g)
        out = ecm(["-gpu", "-v"] + (["-gpucurves", str(curves)] if curves
                                    else [])
                  + ["-sigma", "3:1000", "-save", g, str(B1), "0"], n_txt,
                  {"GMPECM_GPU_KERNEL": shape} if shape else None)
        m = re.search(r"GPU: (\d+-bit arithmetic \(TPI=\d+, L=\d+\)|NTT "
                      r"multiplication, transform length 2\^\d+)", out)
        used = m.group(1) if m else "?"
        if not os.path.exists(g):
            fails.append("residues c%d %s: no GPU save file\n%s"
                         % (d, shape, out[-1500:]))
            print("FAIL residues c%d shape=%s: GPU run failed" % (d, shape))
            continue
        gx = saved_x(g)
        ok = True
        last = 999 + (curves or len(gx))
        for s in (1000, 1001, last):
            if (d, s) not in cpu_cache:
                c = os.path.join(tmp, "c%d_%d.save" % (d, s))
                if os.path.exists(c):
                    os.unlink(c)
                ecm(["-param", "3", "-sigma", "3:%d" % s, "-save", c,
                     str(B1), "0"], n_txt)
                cx = saved_x(c)
                cpu_cache[(d, s)] = cx.get(s)
            cx = cpu_cache[(d, s)]
            if cx is None or s not in gx or (gx[s] - cx) % n != 0:
                ok = False
        print("%s residues c%d %s curves (%s)%s" % (
            "ok  " if ok else "FAIL", d, curves or "default", used,
            " forced " + shape if shape else ""))
        if not ok:
            fails.append("residues c%d shape=%s curves=%s" % (d, shape,
                                                               curves))


def check_planted():
    with open(os.path.join(HERE, "planted.tsv")) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            d, n, p, b1, w0, sigma, step, path = line.split()
            args = ["-gpu", "-gpucurves", "32", "-sigma", "3:%s" % w0]
            if path == "bsgs":
                args.append("-gpubsgs")
            args.append(b1)
            if step == "1":
                args.append("0")
            out = ecm(args, n + "\n")
            pat = (r"GPU: factor %s found in Step %s with curve \d+ "
                   r"\(-sigma 3:%s\)" % (p, step, sigma))
            ok = re.search(pat, out) is not None
            print("%s planted c%s p=%s.. step %s %s sigma %s" % (
                "ok  " if ok else "FAIL", d, p[:6], step, path, sigma))
            if not ok:
                fails.append("planted c%s step %s %s sigma %s\n%s"
                             % (d, step, path, sigma, out[-1500:]))


def main():
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(dir=os.path.join(BENCH, "work")) as tmp:
        what = sys.argv[1:] or ["residues", "planted"]
        if "residues" in what:
            check_residues(tmp)
        if "planted" in what:
            check_planted()
    print("check: %d failure(s), %.0f s" % (len(fails), time.monotonic() - t0))
    for f in fails:
        print("----\n" + f)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
