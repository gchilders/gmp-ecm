"""Item C(3): end-to-end tests of ecm -eds for every curve family GMP-ECM
offers that reaches stage 2 by a different conversion: -torsion Z5, Z7, Z9,
Z10 (Weierstrass), Z2xZ8, Z4xZ4 (Montgomery), Z3xZ3, Z3xZ6 (Hessian form,
hessian_to_weierstrass + mult_by_3), -param 6 (Hessian, user point),
-param 7 (twisted Hessian, user point), and as controls -param 0..4.

usage: fam_e2e.py ECM family ncurves out.jsonl [seed]

N = p1 * p2 * c (p1 ~ 1e10..1e11, p2 ~ 1e11..1e12, c a 40-digit prime), so
every curve tests two primes (two-factor cases arise whenever both orders
are in range).  For each curve the same stage 1 (B1 = 1000, deterministic
for the given sigma / point) is followed by stage 2 by -eds and by
-power 1 (B2 = 5e6), each run printing (-v -v) the Weierstrass point that
stage 2 receives.  Truth: PARI computes, for every prime of N, the order of
exactly that printed point on y^2 = x^3 + A x + b mod p.  Checks:
  BAD   a reported factor does not divide N, or the run crashed/erred
  MISS  ord(Q mod p) divides a unit u in [B2min, B2] coprime to D (so psi_u
        = 0 mod p), and -eds did not report p
  CMP   -power 1 found p, ord(Q mod p) <= B2, and -eds did not
Every command under ulimit -v and timeout."""
import sys, os, re, json, random, subprocess, math

ECM, fam, ncurves, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
seed = int(sys.argv[5]) if len(sys.argv) > 5 else 1
B1, B2 = 1000, 5000000
rng = random.Random(sum(map(ord, fam)) * 1000 + seed)   # deterministic


def sh(args, inp, tl=600):
    cmd = "ulimit -v 16000000; exec timeout %d %s" % (tl, " ".join(args))
    p = subprocess.run(["bash", "-c", cmd], input=inp, capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


def gp(script, tl=3000):
    p = subprocess.run(["bash", "-c", "ulimit -v 4000000; exec timeout %d gp -q -f" % tl],
                       input=script, capture_output=True, text=True)
    return [l for l in p.stdout.split("\n") if l.strip() and "Warning" not in l]


# primes
pr = gp("setrand(%d); for(i=1,%d, print(randomprime([10^10,10^11]),\" \",randomprime([10^11,10^12]),\" \",randomprime([10^39,10^40])));"
        % (seed * 7919 + len(fam), ncurves))
cases = []
for i, l in enumerate(pr[:ncurves]):
    p1, p2, c = (int(t) for t in l.split())
    N = p1 * p2 * c
    cases.append(dict(i=i, N=N, ps=[p1, p2, c]))


def curve_opts(i, N):
    if fam.startswith("param"):
        par = int(fam[5:])
        if par <= 4:
            return ["-param", str(par), "-sigma", str(rng.randrange(10, 2 ** 31))]
        x, y = rng.randrange(2, N), rng.randrange(2, N)
        if par == 6:      # x^3 + y^3 + 1 = 3 A x y
            A = (x ** 3 + y ** 3 + 1) * pow(3 * x * y, -1, N) % N
            return ["-param", "6", "-A", str(A), "-x0", str(x), "-y0", str(y)]
        if par == 7:      # GMP-ECM's convention (ecm.c, main.c): -A num/d with
            # num a perfect cube c^3; the curve is num x^3 + y^3 + 1 = d x y
            a = rng.choice([2, 3, 5, 7])
            d = (a ** 3 * x ** 3 + y ** 3 + 1) * pow(x * y, -1, N) % N
            return ["-param", "7", "-A", "%d/%d" % (a ** 3, d), "-x0", str(x), "-y0", str(y)]
    return ["-torsion", fam, "-sigma", str(2 + i + rng.randrange(0, 1000) * 50)]


rows = []
fo = open(out, "w")
for cs in cases:
    N = cs["N"]
    opts = curve_opts(cs["i"], N)
    rec = dict(family=fam, i=cs["i"], N=str(N), ps=[str(p) for p in cs["ps"]], opts=opts)
    for var, s2 in (("eds", ["-eds"]), ("p1", ["-power", "1"])):
        rc, o = sh([ECM, "-v", "-v"] + s2 + opts + [str(B1), str(B2)], "%d\n" % N)
        r = dict(rc=rc)
        m = re.search(r"After switch to Weierstrass form, P=\((\d+), (\d+)\)", o)
        if m:
            r["x"], r["y"] = m.group(1), m.group(2)
        m = re.search(r"on curve Y\^2 = X\^3 \+ (\d+) \* X \+ b", o)
        if m:
            r["a"] = m.group(1)
        m = re.search(r"EDS stage 2: D=(\d+), .*covers units in \[(-?\d+), (-?\d+)\]", o)
        if m:
            r["D"], r["cov"] = int(m.group(1)), [int(m.group(2)), int(m.group(3))]
        r["found1"] = [int(x) for x in re.findall(r"Factor found in step 1: (\d+)", o)]
        r["found2"] = [int(x) for x in re.findall(r"Factor found in step 2: (\d+)", o)]
        r["found_input"] = "Found input number" in o
        if re.search(r"rror|ssert|egmentation|core dumped|not a cube", o) or rc not in (0, 2, 6, 8, 10, 14):
            r["err"] = "\n".join(l for l in o.split("\n") if re.search(r"rror|ssert|egment|dump|cube", l))[:400] or ("rc=%d" % rc)
        rec[var] = r
    rows.append(rec)
    fo.write(json.dumps(rec) + "\n")
    fo.flush()
fo.close()

# truth by PARI from the printed point (eds run's point; the -power 1 run
# prints the same point since stage 1 is identical -- checked)
keys = []
for rec in rows:
    e = rec["eds"]
    if "x" in e and "a" in e:
        for p in rec["ps"][:2]:
            keys.append((e["x"], e["y"], e["a"], p))
script = ["default(parisizemax, 10^9);"]
for (x, y, a, p) in keys:
    script.append("my(p=%s,x=Mod(%s,p),y=Mod(%s,p),a=Mod(%s,p),b=y^2-x^3-a*x,E=ellinit([a,b],p)); "
                  "print(if(E==[],-1,ellorder(E,[x,y])));" % (p, x, y, a))
outs = gp("\n".join(script)) if keys else []
assert len(outs) == len(keys), (len(outs), len(keys))
order = dict(zip(keys, (int(t) for t in outs)))


def covered(o, lo, hi, D):
    if o <= 0 or math.gcd(o, D) != 1:
        return False
    k = max(1, -(-lo // o))
    for kk in range(k, k + 2 * D + 2):
        if kk * o > hi:
            return False
        if math.gcd(kk, D) == 1:
            return True
    return False


cnt = dict(curves=len(rows), stage2_runs=0, stage1_found=0, BAD=0, MISS=0, CMP=0, same_point=0,
           eds_found=0, p1_found=0, in_range=0, two_in_range=0, small_order=0)
viol = []
for rec in rows:
    e, q = rec["eds"], rec["p1"]
    N = int(rec["N"])
    for r, name in ((e, "eds"), (q, "p1")):
        if "err" in r:
            cnt["BAD"] += 1
            viol.append(("ERR", name, rec["i"], r["err"]))
        for f in r["found1"] + r["found2"]:
            if f <= 1 or N % f:
                cnt["BAD"] += 1
                viol.append(("BADFACTOR", name, rec["i"], f))
    if e["found1"] or "x" not in e:
        cnt["stage1_found"] += 1
        continue
    cnt["stage2_runs"] += 1
    cnt["same_point"] += (q.get("x") == e.get("x") and q.get("a") == e.get("a"))
    fe = e["found2"][-1] if e["found2"] else 1
    fp = q["found2"][-1] if q["found2"] else 1
    nin = 0
    for p in rec["ps"][:2]:
        o = order[(e["x"], e["y"], e["a"], p)]
        pi = int(p)
        if 0 < o <= 12:
            cnt["small_order"] += 1
        inr = "D" in e and covered(o, B1, B2, e["D"])
        nin += inr
        cnt["in_range"] += inr
        got = fe % pi == 0
        cnt["eds_found"] += got
        cnt["p1_found"] += (fp % pi == 0)
        if inr and not got:
            cnt["MISS"] += 1
            viol.append(("MISS", rec["i"], p, o, e.get("D")))
        if fp % pi == 0 and o <= B2 and not got:
            cnt["CMP"] += 1
            viol.append(("CMP", rec["i"], p, o, e.get("D")))
    cnt["two_in_range"] += (nin == 2)
print(fam, json.dumps(cnt))
for v in viol[:20]:
    print("  ", v)
open(out.replace(".jsonl", ".summary"), "w").write(fam + " " + json.dumps(cnt) + "\n" + "\n".join(map(str, viol)) + "\n")
