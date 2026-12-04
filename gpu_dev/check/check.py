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
 (a'') the -gpu default (no -param, no sigma): the curves must be -param 4
     ones (PARAM=4 in the save file, "sigma=4:" printed) whose residues equal
     the CPU's ecm -param 4 at the save file's sigmas; with a forced kernel
     shape that -param 4 has no kernel for (GMPECM_GPU_KERNEL, or a
     GMPECM_EDW_KERNEL shape that does not exist), -param 2 ones and a
     "GPU: using -param 2" message.
 (a4) -param 4 (Edwards stage 1, the -gpu default): GPU residues (the Montgomery x
     of the Edwards result) against the CPU's ecm -param 4 (Montgomery
     stage 1) at 60-300 digits, default and 32-curve batches (and forced
     shapes where the build has them, EDW_SHAPES below); a batch resumed
     from B1/2 (continued on the -param 2 ladder); curve making that meets
     a factor (N = 1000003 * c60, the multiples of Q pass through the
     point at infinity mod 1000003) and a tiny factor found by every curve
     in stage 1 (N = 1009 * c60): the GPU's finders = the CPU's, sigma by
     sigma.
 (b) planted factors (planted.tsv, from find_planted.py): a GPU batch of 32
     curves from the window start must report p found in the given step
     by the given sigma; "bsgs" rows run with -gpubsgs.  planted_p2.tsv /
     planted_p1.tsv / planted_p4.tsv: the same with -param 2 / 1 / 4
     (PARAM=2 find_planted.py; PARAM=4 finds them with the CPU reference).
 (s) special-form inputs (N | 2^n -/+ 1, special.tsv from make_special.py;
     PERF_LOG.md entry H): the -param 4 stage 1 modulo 2^n -/+ 1 (forced
     with -base2, so that it runs whatever the timing says) against the
     generic one (-nobase2) and the CPU: every saved residue equal, at
     L_F 4..32, odd and even, both signs, fold limb L-1 and L-2; the
     default path's detection and decision message; an input above the
     solo kernels (generic, no message); a batch resumed from B1/2; and
     planted factors (planted_sp.tsv) through stage 1, the polynomial and
     the BSGS stage 2 with the special arithmetic.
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
    if param == 4:
        cases = [(d, None, None) for d in (60, 100, 155, 200, 250, 270, 300)]
        cases += [(d, None, 32) for d in (60, 155, 200, 300)]
        cases += [(d, None, 32, sh) for d, sh in EDW_SHAPES]
    elif param == 2:
        cases = [(60, None, None), (155, None, None), (300, None, None),
                 (60, None, 32), (200, None, 32), (270, None, 32),
                 (155, "1:18", 32), (200, "1:22", 32), (100, "1:13", 32),
                 (200, "4", 32), (300, "8:4", 32), (300, "32:2", 32),
                 (60, "2:4", 32)]
    else:
        cases = [(155, None, None), (100, None, 32), (250, None, 32),
                 (200, "1:22", 32), (300, "4", 32)]
    cpu_cache = {}
    for case in cases:
        d, shape, curves = case[:3]
        env = {"GMPECM_GPU_KERNEL": shape} if shape else None
        if len(case) > 3:
            shape = case[3]
            env = {EDW_SHAPE_ENV: shape}
        n_txt = open(os.path.join(BENCH, "c%d" % d)).read()
        n = int(n_txt)
        g = os.path.join(tmp, "g%d_p%d.save" % (d, param))
        if os.path.exists(g):
            os.unlink(g)
        out = ecm(["-gpu", "-v"] + (["-gpucurves", str(curves)] if curves
                                    else [])
                  + ["-sigma", "%d:1000" % param, "-save", g, str(B1), "0"],
                  n_txt, env)
        m = re.search(r"GPU: (\d+-bit arithmetic \(TPI=\d+, L=\d+\))", out)
        if param == 4:
            m = re.search(EDW_SHAPE_RE, out)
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
    for d in ((155, 300) if param in (2, 4) else (200,)):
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


# forced Edwards kernel shapes (size, GMPECM_EDW_KERNEL=TPI[:L]): solo odd
# and even L, distributed TPI 2..32 (gpu_edw.cu edw_plan), and how the -v
# output names the shape used
EDW_SHAPES = [(155, "1:18"), (200, "1:22"), (100, "1:13"), (300, "1:32"),
              (200, "4"), (300, "8:4"), (300, "32:2"), (60, "2:4")]
EDW_SHAPE_ENV = "GMPECM_EDW_KERNEL"
EDW_SHAPE_RE = (r"GPU: Edwards stage 1, (\d+-bit arithmetic \(TPI=\d+, "
                r"L=\d+\))")


def gpu_finders(out, step, param):
    return sorted((int(f), int(s)) for f, s in re.findall(
        r"GPU: factor (\d+) found in Step %d with curve \d+ "
        r"\(-sigma %d:(\d+)\)" % (step, param), out))


def check_setup_p4(tmp):
    """-param 4: factors met while making the curves, and a tiny factor
    found by every curve in stage 1: GPU finders = CPU finders"""
    c60 = int(open(os.path.join(BENCH, "c60")).read())
    for p, k0, b1, what in ((1000003, 250236, 10, "curve making"),
                            (1009, 5000, 10000, "tiny factor, stage 1")):
        n = p * c60
        out = ecm(["-gpu", "-gpucurves", "32", "-sigma", "4:%d" % k0, str(b1),
                   "0"], "%d\n" % n)
        g = [s for f, s in gpu_finders(out, 1, 4) if f == p]
        c = []
        for k in range(k0, k0 + 32):
            o = ecm(["-param", "4", "-sigma", "4:%d" % k, str(b1), "0"],
                    "%d\n" % n)
            if re.search(r"Factor found in step 1: %d\b" % p, o):
                c.append(k)
        ok = g == c and len(c) > 0
        print("%s -param 4 %s: N = %d * c60, sigma 4:%d.., B1=%d: GPU %d "
              "finders, CPU %d" % ("ok  " if ok else "FAIL", what, p, k0, b1,
                                   len(g), len(c)))
        if not ok:
            fails.append("-param 4 %s: GPU %s CPU %s\n%s"
                         % (what, g, c, out[-1500:]))


def check_residues_default(tmp):
    """-gpu without -param or sigma: -param 4 curves (random sigma); where
    a forced kernel shape leaves -param 4 out, -param 2 with a message"""
    for d, curves, env, param in (
            (60, 32, None, 4), (200, 32, None, 4), (300, None, None, 4),
            # a Montgomery ladder shape forced: the default is -param 2
            (200, 32, {"GMPECM_GPU_KERNEL": "1:21"}, 2),
            # an Edwards shape that does not exist forced: -param 2
            (60, 32, {"GMPECM_EDW_KERNEL": "1:3"}, 2)):
        n_txt = open(os.path.join(BENCH, "c%d" % d)).read()
        n = int(n_txt)
        g = os.path.join(tmp, "g%d_def.save" % d)
        if os.path.exists(g):
            os.unlink(g)
        out = ecm(["-gpu"] + (["-gpucurves", str(curves)] if curves else [])
                  + ["-save", g, str(B1), "0"], n_txt, env)
        gx = saved_x(g) if os.path.exists(g) else {}
        ok = (len(gx) > 0 and saved_param(g) == {param}
              and re.search(r"sigma=%d:\d+-\d+" % param, out) is not None
              and (param == 4) == ("GPU: using -param" not in out))
        if ok:
            for s in (min(gx), max(gx)):
                cx = cpu_x(tmp, d, s, param, B1, n_txt)
                if cx is None or (gx[s] - cx) % n != 0:
                    ok = False
        what = " ".join("%s=%s" % kv for kv in env.items()) if env else ""
        print("%s residues default param c%d %s curves %s(-param %d, sigma "
              "%s..%s)" % ("ok  " if ok else "FAIL", d, curves or "default",
                           what + " " if what else "", param,
                           min(gx) if gx else "?", max(gx) if gx else "?"))
        if not ok:
            fails.append("residues default param c%d %s\n%s"
                         % (d, what, out[-1500:]))


def saved_param(path):
    with open(path) as f:
        return set(int(m.group(1)) for m in
                   (re.search(r"PARAM=(\d+)", l) for l in f) if m)


def cpu_x(tmp, d, s, param, b1, n_txt):
    c = os.path.join(tmp, "c%s_%d_p%d.save" % (d, s, param))
    if os.path.exists(c):
        os.unlink(c)
    ecm(["-param", str(param), "-sigma", "%d:%d" % (param, s), "-save", c,
         str(b1), "0"], n_txt)
    return saved_x(c).get(s)


def check_planted():
    for name, param in (("planted.tsv", 3), ("planted_p2.tsv", 2),
                        ("planted_p1.tsv", 1), ("planted_p4.tsv", 4)):
        if os.path.exists(os.path.join(HERE, name)):
            check_planted_file(name, param)
    check_planted_immediate()


def check_planted_immediate():
    """a factor found by the polynomial stage 2 is printed when its
    sub-batch finds it: the first poly row of planted_p4.tsv in sub-batches
    of 4 curves (GMPECM_S2POLY_BATCH), its line before the "Product of
    G(f_i)" of a later sub-batch's curve and before the "Step 2 took"
    line, and only once"""
    name = os.path.join(HERE, "planted_p4.tsv")
    if not os.path.exists(name):
        return
    with open(name) as f:
        rows = [l.split() for l in f if not l.startswith("#") and l.strip()]
    rows = [r for r in rows if r[6] == "2" and r[7] == "poly"]
    if not rows:
        return
    d, n, p, b1, w0, sigma, step, path = rows[0]
    out = ecm(["-gpu", "-v", "-v", "-v", "-gpucurves", "32", "-sigma",
               "4:%s" % w0, b1], n + "\n",
              env={"GMPECM_GPU_B2": "cpu", "GMPECM_S2POLY_BATCH": "4"})
    lines = out.splitlines()
    fl = [i for i, l in enumerate(lines)
          if re.search(r"GPU: factor %s found in Step 2 with curve \d+ "
                       r"\(-sigma 4:%s\)" % (p, sigma), l)]
    pg = [i for i, l in enumerate(lines) if l.startswith("Product of G")]
    done = [i for i, l in enumerate(lines) if "Step 2 took" in l]
    first = int(sigma) - int(w0) < 28    # not in the last sub-batch
    ok = (len(fl) == 1 and done and fl[0] < done[0] and pg
          and (not first or fl[0] < pg[-1]))
    print("%s planted c%s p=%s.. step 2 poly sigma 4:%s printed at once "
          "(sub-batches of 4)" % ("ok  " if ok else "FAIL", d, p[:6], sigma))
    if not ok:
        fails.append("planted immediate c%s\n%s" % (d, out[-2500:]))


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
            # the factors were planted for GMP-ECM's default B2 (find_planted
            # .py), which GMPECM_GPU_B2=cpu keeps (the GPU's own default B2,
            # PERF_LOG.md entry I, can be smaller)
            out = ecm(args, n + "\n", env={"GMPECM_GPU_B2": "cpu"})
            pat = (r"GPU: factor %s found in Step %s with curve \d+ "
                   r"\(-sigma %d:%s\)" % (p, step, param, sigma))
            ok = re.search(pat, out) is not None
            print("%s planted c%s p=%s.. step %s %s sigma %d:%s" % (
                "ok  " if ok else "FAIL", d, p[:6], step, path, param,
                sigma))
            if not ok:
                fails.append("planted c%s step %s %s sigma %s\n%s"
                             % (d, step, path, sigma, out[-1500:]))


SP_RE = r"GPU: Edwards stage 1, \d+-bit arithmetic modulo 2\^(\d+)([-+])1"


def special_rows():
    rows = []
    with open(os.path.join(HERE, "special.tsv")) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            n, sg, L, sp, bits, note, N = line.split()
            rows.append((int(n), int(sg), int(L), int(sp), note, N))
    return rows


def sp_run(tmp, tag, N, args, b1=B1, curves=32, sigma=1000):
    g = os.path.join(tmp, "sp_%s.save" % tag)
    if os.path.exists(g):
        os.unlink(g)
    out = ecm(["-gpu", "-v", "-gpucurves", str(curves), "-sigma",
               "4:%d" % sigma, "-save", g] + args + [str(b1), "0"], N + "\n")
    gx = saved_x(g) if os.path.exists(g) else {}
    return out, gx


def check_special(tmp):
    """special-form inputs: special vs generic vs CPU residues"""
    for n, sg, L, sp, note, N in special_rows():
        nn = int(N)
        b2 = n if sg > 0 else -n
        tag = "%d%s" % (n, "m" if sg < 0 else "p")
        what = "2^%d%s1 (%d bits, L_F %s, s %d, %s)" % (
            n, "-" if sg < 0 else "+", nn.bit_length(), L or "-", sp, note)
        # generic reference
        og, gg = sp_run(tmp, tag + "_gen", N, ["-nobase2"])
        ok = len(gg) == 32 and re.search(SP_RE, og) is None
        if L == 0:
            # no solo kernel for F: the default is the generic path, silently
            od, gd = sp_run(tmp, tag + "_def", N, [])
            ok = ok and re.search(SP_RE, od) is None and gd == gg
            print("%s special %s: no kernel, generic path" % (
                "ok  " if ok else "FAIL", what))
            if not ok:
                fails.append("special %s\n%s" % (what, od[-1500:]))
            continue
        if note == "full":
            of, gf = sp_run(tmp, tag + "_sp", N, ["-base2", str(b2)])
            m = re.search(SP_RE, of)
            ok = ok and m is not None and int(m.group(1)) == n and gf == gg
        else:
            # default path: the timing decides; either way the same results
            of, gf = sp_run(tmp, tag + "_def", N, [])
            ok = ok and gf == gg and re.search(
                r"GPU: stage 1 (modulo 2\^%d|with generic arithmetic)" % n,
                of) is not None
            m = re.search(SP_RE, of)
            what += " default: %s" % ("special" if m else "generic")
        # the CPU at the first and last sigma whose curve found no factor
        # (small inputs have small factors; those curves' GPU and CPU
        # results are other numbers' residues)
        quiet = [sg_ for sg_ in sorted(gf) if not re.search(
            r"GPU: factor \d+ found in Step 1 with curve \d+ \(-sigma "
            r"4:%d\)" % sg_, of)]
        if len(quiet) < 2:
            ok = False
        for sig in quiet[:1] + quiet[-1:]:
            cx = cpu_x(tmp, "sp%s" % tag, sig, 4, B1, N + "\n")
            if cx is None or sig not in gf or (gf[sig] - cx) % nn != 0:
                ok = False
        print("%s special %s: special = generic = CPU (sigmas %s)" % (
            "ok  " if ok else "FAIL", what,
            ",".join(str(x) for x in quiet[:1] + quiet[-1:])))
        if not ok:
            fails.append("special %s\n%s" % (what, of[-1500:]))
    # the default path (isbase2) on two full inputs: special arithmetic
    for n, sg, L, sp, note, N in special_rows():
        if (n, sg) not in ((499, -1), (1019, 1)):
            continue
        od, gd = sp_run(tmp, "def%d" % n, N, [])
        m = re.search(SP_RE, od)
        ok = m is not None and re.search(
            r"GPU: stage 1 modulo 2\^%d%s1 \(special-form arithmetic, "
            r"[\d.]+x the generic" % (n, "-" if sg < 0 else "\\+"),
            od) is not None
        og, gg = sp_run(tmp, "def%d_gen" % n, N, ["-nobase2"])
        ok = ok and gd == gg and len(gd) == 32
        print("%s special 2^%d%s1 default: detected, special arithmetic, "
              "= -nobase2" % ("ok  " if ok else "FAIL", n,
                              "-" if sg < 0 else "+"))
        if not ok:
            fails.append("special default 2^%d\n%s" % (n, od[-1500:]))
    # resumed: a special-path save at B1/2 continued to B1 = the CPU
    for n, sg, L, sp, note, N in special_rows():
        if (n, sg) != (703, 1):
            continue
        nn = int(N)
        g0 = os.path.join(tmp, "spr0.save")
        g1 = os.path.join(tmp, "spr1.save")
        for x in (g0, g1):
            if os.path.exists(x):
                os.unlink(x)
        o0 = ecm(["-gpu", "-v", "-gpucurves", "32", "-sigma", "4:2000",
                  "-save", g0, str(B1 // 2), "0"], N + "\n")
        o1 = ecm(["-gpu", "-resume", g0, "-save", g1, str(B1), "0"], "")
        gx = saved_x(g1) if os.path.exists(g1) else {}
        ok = len(gx) == 32 and re.search(SP_RE, o0) is not None
        quiet = [sg_ for sg_ in sorted(gx) if not re.search(
            r"\(-sigma 4:%d\)" % sg_, o0 + o1)]
        if len(quiet) < 2:
            ok = False
        for sig in quiet[:1] + quiet[-1:]:
            cx = cpu_x(tmp, "spr", sig, 4, B1, N + "\n")
            if cx is None or sig not in gx or (gx[sig] - cx) % nn != 0:
                ok = False
        print("%s special 2^%d+1 resumed from B1=%d to %d" % (
            "ok  " if ok else "FAIL", n, B1 // 2, B1))
        if not ok:
            fails.append("special resumed 2^%d+1\n%s" % (n, o0[-1500:]))


def check_special_planted():
    """planted_sp.tsv: the finders of planted_p4-style rows, with the
    special arithmetic in stage 1 (its message checked)"""
    name = os.path.join(HERE, "planted_sp.tsv")
    if not os.path.exists(name):
        return
    with open(name) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            d, n, p, b1, w0, sigma, step, path = line.split()
            args = ["-gpu", "-v", "-gpucurves", "32", "-sigma", "4:%s" % w0]
            if path == "bsgs":
                args.append("-gpubsgs")
            args.append(b1)
            if step == "1":
                args.append("0")
            # planted for GMP-ECM's default B2, as check_planted_file
            out = ecm(args, n + "\n", env={"GMPECM_GPU_B2": "cpu"})
            pat = (r"GPU: factor %s found in Step %s with curve \d+ "
                   r"\(-sigma 4:%s\)" % (p, step, sigma))
            ok = (re.search(pat, out) is not None
                  and re.search(SP_RE, out) is not None)
            print("%s planted special 2^%s1 p=%s.. step %s %s sigma 4:%s" % (
                "ok  " if ok else "FAIL", d.lstrip("-") + (
                    "-" if d.startswith("-") else "+"), p[:6], step, path,
                sigma))
            if not ok:
                fails.append("planted special %s step %s %s\n%s"
                             % (d, step, path, out[-1500:]))


def main():
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(dir=os.path.join(BENCH, "work")) as tmp:
        what = sys.argv[1:] or ["residues", "planted", "special"]
        if "residues" in what:
            check_residues(tmp)
            check_residues_param(tmp, 2)
            check_residues_param(tmp, 1)
            check_residues_default(tmp)
            check_residues_param(tmp, 4)
            check_setup_p4(tmp)
        if "planted" in what:
            check_planted()
        if "special" in what:
            check_special(tmp)
            check_special_planted()
    print("check: %d failure(s), %.0f s" % (len(fails), time.monotonic() - t0))
    for f in fails:
        print("----\n" + f)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
