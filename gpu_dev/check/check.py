#!/usr/bin/env python3
"""GPU-ECM correctness gate (driver for gpu_dev/check_suite.sh).

 (a) stage-1 residues: for inputs of 60-300 digits (the bench inputs),
     "ecm -gpu -sigma 3:1000 -gpucurves 32 -save" at B1 = 20000 against the
     CPU "ecm -param 3 -sigma 3:S -save" for S = 1000, 1001, 1031 (first,
     second and last curve of the batch): the saved x must be equal mod N.
     Also with forced kernel shapes (GMPECM_GPU_KERNEL) for some sizes.
 (a') the same for -gpu -param 2 and -param 1 (sigma 2:1000, 1:1000) against
     the CPU's ecm -param 2 / -param 1, at sizes and forced kernel shapes
     covering solo odd and even L and distributed TPI; and a -param 2 / 1
     batch resumed from a GPU save file at B1/2 (stage 1 continued from
     B1done, sigmas from the file) against the CPU run from scratch.
 (a'') the -gpu default (no -param, no sigma): the curves must be -param 2
     ones (PARAM=2 in the save file, "sigma=2:" printed) whose residues equal
     the CPU's ecm -param 2 at the save file's sigmas.
 (b) planted factors (planted.tsv, from find_planted.py): a GPU batch of 32
     curves from the window start must report p found in the given step
     by the given sigma; "bsgs" rows run with -gpubsgs.  planted_p2.tsv /
     planted_p1.tsv: the same with -param 2 / 1 (PARAM=2 find_planted.py).
Exit status 1 on any failure.  Environment: ECM (default ./ecm), GPU_LOCK
(a lock file: every GPU run holds flock on it).
"""
import fcntl, os, re, subprocess, sys, tempfile, time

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
    lock = os.environ.get("GPU_LOCK") if "-gpu" in args else None
    lf = open(lock, "a") if lock else None
    try:
        if lf:
            fcntl.flock(lf, fcntl.LOCK_EX)
        p = subprocess.run([ECM] + args, input=stdin_text, text=True, env=e,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    finally:
        if lf:
            lf.close()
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


def check_residues_param(tmp, param):
    """-param 1 / 2: GPU residues against the CPU's, as check_residues"""
    if param == 2:
        cases = [(60, None, None), (155, None, None), (300, None, None),
                 (60, None, 32), (200, None, 32), (270, None, 32),
                 (155, "1:18", 32), (200, "1:22", 32), (100, "1:13", 32),
                 (200, "4", 32), (300, "8:4", 32), (300, "32:2", 32),
                 (60, "2:4", 32)]
    else:
        cases = [(155, None, None), (100, None, 32), (250, None, 32),
                 (200, "1:22", 32), (300, "4", 32)]
    cpu_cache = {}
    for d, shape, curves in cases:
        n_txt = open(os.path.join(BENCH, "c%d" % d)).read()
        n = int(n_txt)
        g = os.path.join(tmp, "g%d_p%d.save" % (d, param))
        if os.path.exists(g):
            os.unlink(g)
        out = ecm(["-gpu", "-v"] + (["-gpucurves", str(curves)] if curves
                                    else [])
                  + ["-sigma", "%d:1000" % param, "-save", g, str(B1), "0"],
                  n_txt, {"GMPECM_GPU_KERNEL": shape} if shape else None)
        m = re.search(r"GPU: (\d+-bit arithmetic \(TPI=\d+, L=\d+\))", out)
        used = m.group(1) if m else "?"
        if not os.path.exists(g):
            fails.append("residues -param %d c%d %s: no GPU save file\n%s"
                         % (param, d, shape, out[-1500:]))
            print("FAIL residues -param %d c%d shape=%s: GPU run failed"
                  % (param, d, shape))
            continue
        gx, gp = saved_x(g), saved_param(g)
        ok = gp == {param}
        last = 999 + (curves or len(gx))
        for s in (1000, 1001, last):
            if (d, s) not in cpu_cache:
                cpu_cache[(d, s)] = cpu_x(tmp, d, s, param, B1, n_txt)
            cx = cpu_cache[(d, s)]
            if cx is None or s not in gx or (gx[s] - cx) % n != 0:
                ok = False
        print("%s residues -param %d c%d %s curves (%s)%s" % (
            "ok  " if ok else "FAIL", param, d, curves or "default", used,
            " forced " + shape if shape else ""))
        if not ok:
            fails.append("residues -param %d c%d shape=%s curves=%s"
                         % (param, d, shape, curves))
    # resumed: GPU save at B1/2, GPU -resume to B1, against the CPU at B1
    for d in ((155, 300) if param == 2 else (200,)):
        n_txt = open(os.path.join(BENCH, "c%d" % d)).read()
        n = int(n_txt)
        g0 = os.path.join(tmp, "r%d_p%d.save" % (d, param))
        g1 = os.path.join(tmp, "r%d_p%d_b.save" % (d, param))
        for x in (g0, g1):
            if os.path.exists(x):
                os.unlink(x)
        ecm(["-gpu", "-gpucurves", "32", "-sigma", "%d:2000" % param, "-save",
             g0, str(B1 // 2), "0"], n_txt)
        out = ecm(["-gpu", "-resume", g0, "-save", g1, str(B1), "0"], "")
        gx = saved_x(g1) if os.path.exists(g1) else {}
        ok = len(gx) == 32 and saved_param(g1) == {param}
        for s in (2000, 2031):
            cx = cpu_x(tmp, d, s, param, B1, n_txt)
            if cx is None or s not in gx or (gx[s] - cx) % n != 0:
                ok = False
        print("%s residues -param %d c%d resumed from B1=%d to %d" % (
            "ok  " if ok else "FAIL", param, d, B1 // 2, B1))
        if not ok:
            fails.append("resumed -param %d c%d\n%s" % (param, d, out[-1500:]))


def check_residues_default(tmp):
    """-gpu without -param or sigma: -param 2 curves (random sigma)"""
    for d, curves in ((60, 32), (200, 32), (300, None)):
        n_txt = open(os.path.join(BENCH, "c%d" % d)).read()
        n = int(n_txt)
        g = os.path.join(tmp, "g%d_def.save" % d)
        if os.path.exists(g):
            os.unlink(g)
        out = ecm(["-gpu"] + (["-gpucurves", str(curves)] if curves else [])
                  + ["-save", g, str(B1), "0"], n_txt)
        gx = saved_x(g) if os.path.exists(g) else {}
        ok = (len(gx) > 0 and saved_param(g) == {2}
              and re.search(r"sigma=2:\d+-\d+", out) is not None)
        if ok:
            for s in (min(gx), max(gx)):
                cx = cpu_x(tmp, d, s, 2, B1, n_txt)
                if cx is None or (gx[s] - cx) % n != 0:
                    ok = False
        print("%s residues default param c%d %s curves (-param 2, sigma "
              "%s..%s)" % ("ok  " if ok else "FAIL", d, curves or "default",
                           min(gx) if gx else "?", max(gx) if gx else "?"))
        if not ok:
            fails.append("residues default param c%d\n%s" % (d, out[-1500:]))


def saved_param(path):
    with open(path) as f:
        return set(int(m.group(1)) for m in
                   (re.search(r"PARAM=(\d+)", l) for l in f) if m)


def cpu_x(tmp, d, s, param, b1, n_txt):
    c = os.path.join(tmp, "c%d_%d_p%d.save" % (d, s, param))
    if os.path.exists(c):
        os.unlink(c)
    ecm(["-param", str(param), "-sigma", "%d:%d" % (param, s), "-save", c,
         str(b1), "0"], n_txt)
    return saved_x(c).get(s)


def check_planted():
    for name, param in (("planted.tsv", 3), ("planted_p2.tsv", 2),
                        ("planted_p1.tsv", 1)):
        if os.path.exists(os.path.join(HERE, name)):
            check_planted_file(name, param)


def check_planted_file(name, param):
    with open(os.path.join(HERE, name)) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            d, n, p, b1, w0, sigma, step, path = line.split()
            args = ["-gpu", "-gpucurves", "32", "-sigma",
                    "%d:%s" % (param, w0)]
            if path == "bsgs":
                args.append("-gpubsgs")
            args.append(b1)
            if step == "1":
                args.append("0")
            out = ecm(args, n + "\n")
            pat = (r"GPU: factor %s found in Step %s with curve \d+ "
                   r"\(-sigma %d:%s\)" % (p, step, param, sigma))
            ok = re.search(pat, out) is not None
            print("%s planted c%s p=%s.. step %s %s sigma %d:%s" % (
                "ok  " if ok else "FAIL", d, p[:6], step, path, param,
                sigma))
            if not ok:
                fails.append("planted c%s step %s %s sigma %s\n%s"
                             % (d, step, path, sigma, out[-1500:]))


def main():
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(dir=os.path.join(BENCH, "work")) as tmp:
        what = sys.argv[1:] or ["residues", "planted"]
        if "residues" in what:
            check_residues(tmp)
            check_residues_param(tmp, 2)
            check_residues_param(tmp, 1)
            check_residues_default(tmp)
        if "planted" in what:
            check_planted()
    print("check: %d failure(s), %.0f s" % (len(fails), time.monotonic() - t0))
    for f in fails:
        print("----\n" + f)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
