"""End-to-end check of `ecm -eds` against GMP-ECM's own stage 2 on identical
stage-1 residues (derived from r2_elliptic_chirp_review/e2e_gmpecm.py).

1. N = p * r (or p * p2 * r with two small factors), p of `pdig` digits.  For
   sigma = s0, s0+1, ... (-param 0) PARI computes ord(P) on the Suyama curve
   mod p and from it ord(Q) of the stage-1 residue Q = (prod_{l^e <= B1} l^e) P.
   We keep every sigma with B1 < ord(Q) < 3*B2 (hits inside [B1, B2] and near
   misses on both sides).
2. For each kept sigma:  ecm -param 0 -sigma s -save f B1 0   (stage 1), then
   ecm -v -power 1 -resume f B1 B2   and   ecm -v -eds[D] -resume f B1 B2.
3. Checks: (a) whenever `-power 1` finds p in step 2 and ord(Q) (the order
   of the stage-1 residue mod p) is in [B2min, B2], -eds finds p; (b) whenever ord(Q) is a prime in
   [B2min, B2] (or any unit <= B2 with all prime factors > the primes of D),
   -eds finds p; (c) -eds reports nothing that is not a divisor of N.
Every ecm run is under a 4 GB address-space cap and a time limit.
Usage: e2e_eds.py pdig B1 B2 nscan s0 [twofactors=0] [Dlist=auto]
       (Dlist: comma-separated D values for -edsD, 'auto' for -eds; one is
        picked per curve in turn)"""
import sys, subprocess, re, os, random, math
from gmpy2 import mpz, next_prime, is_prime, gcd

here = os.path.dirname(os.path.abspath(__file__))
ECM = os.environ.get("ECM", os.path.join(here, "..", "ecm"))
pdig, B1, B2, nscan, s0 = (int(float(t)) for t in sys.argv[1:6])
two = int(sys.argv[6]) if len(sys.argv) > 6 else 0
Dlist = (sys.argv[7] if len(sys.argv) > 7 else "auto").split(",")
work = os.environ.get("WORK", "e2e_work")
os.makedirs(work, exist_ok=True)
rng = random.Random(pdig * 7 + B1 + 1000 * two)
p = next_prime(mpz(10) ** (pdig - 1) + rng.randrange(10 ** (pdig - 1)))
r = next_prime(mpz(10) ** 39 + rng.randrange(10 ** 39))
N = p * r
p2 = None
if two:
    p2 = next_prime(mpz(10) ** (pdig - 1) + rng.randrange(10 ** (pdig - 1)))
    N = p * p2 * r
if os.environ.get("NGIVEN"):      # e.g. a divisor of 2^n +- 1 (base-2 path)
    N, p = mpz(os.environ["NGIVEN"]), mpz(os.environ["PGIVEN"])
    assert N % p == 0


def run(args, inp=""):
    cmd = "ulimit -v 4000000; exec timeout 600 " + " ".join(args)
    return subprocess.run(["bash", "-c", cmd], input=inp, capture_output=True,
                          text=True).stdout


def s1_order(ordP):
    o = 1
    for (l, e) in ordP:
        emax = 0
        while l ** (emax + 1) <= B1:
            emax += 1
        o *= l ** max(0, e - emax)
    return o


def factor_small(m):
    f, q = [], 2
    while q * q <= m:
        while m % q == 0:
            f.append(q)
            m //= q
        q += 1
    if m > 1:
        f.append(m)
    return f


gp = ("default(parisizemax, 2^30)\np=%d; for(s=%d,%d, u=Mod(s^2-5,p); v=Mod(4*s,p); x0=u^3/v^3; "
      "A=(v-u)^3*(3*u+v)/(4*u^3*v)-2; f=x0^3+A*x0^2+x0; if(f==0,next); "
      "E=ellinit([0,A/f,0,1/f^2,0]); if(#E==0,next); P=[x0/f,1/f]; c=ellcard(E); o=ellorder(E,P,c); F=factor(o); "
      "print(s,\" \",o,\" \",F[,1]~,\" \",F[,2]~))") % (p, s0, s0 + nscan - 1)
cache = os.path.join(work, "gp_p%d_s%d_n%d.txt" % (p, s0, nscan))
if os.path.exists(cache):
    out = open(cache).read()
else:
    out = subprocess.run(["bash", "-c", "ulimit -v 4000000; exec timeout 3000 gp -q -f"],
                         input=gp, capture_output=True, text=True).stdout
    open(cache, "w").write(out)
cands = []
for ln in out.strip().split("\n"):
    m = re.match(r"(\d+) (\d+) \[(.*)\] \[(.*)\]", ln)
    if not m:
        continue
    s = int(m.group(1))
    ls = [int(t) for t in m.group(3).split(",")]
    es = [int(t) for t in m.group(4).split(",")]
    oQ = s1_order(list(zip(ls, es)))
    if B1 < oQ < 3 * B2:
        cands.append((s, oQ))
print("p = %d (%d digits)%s, N = %d digits, B1 = %d, B2 = %d; scanned %d sigmas, kept %d"
      % (p, pdig, (", p2 = %d" % p2) if p2 else "", len(str(N)), B1, B2, nscan, len(cands)))
sys.stdout.flush()

st = dict(n=0, viol=0, ecm2=0, eds2=0, inrange_prime=0, eds_extra=0, bad=0)
for idx, (s, q) in enumerate(cands):
    f = os.path.join(work, "p%d_s%d.save" % (pdig, s))
    if os.path.exists(f):
        os.remove(f)
    o1 = run([ECM, "-q", "-param", "0", "-sigma", str(s), "-save", f, str(B1), "0"], str(N))
    if o1.split() != [str(N)]:   # -q prints N alone, or the factors found
        print("sigma=%d: stage 1 found a factor; skipped" % s)
        if os.path.exists(f):
            os.remove(f)
        continue
    if not os.path.exists(f):
        print("sigma=%d: stage 1 found %s" % (s, o1.strip()))
        continue
    res = run([ECM, "-v", "-power", "1", "-resume", f, str(B1), str(B2)])
    D = Dlist[idx % len(Dlist)]
    eopt = ["-eds"] if D == "auto" else ["-edsD", D]
    rese = run([ECM, "-v"] + eopt + ["-resume", f, str(B1), str(B2)])
    if idx == 0:
        print("modular arithmetic:", " ".join(l for l in rese.split("\n") if l.startswith("Using") and "B1" not in l))
    ecm_found = re.search(r"Factor found in step 2: (\d+)", res)
    eds_found = re.search(r"Factor found in step 2: (\d+)", rese)
    mD = re.search(r"EDS stage 2: D=(\d+), .*covers units in \[(-?\d+), (\d+)\]", rese)
    if mD is None:
        print("sigma=%d: no EDS line; output:\n%s" % (s, rese[-2000:]))
        st["bad"] += 1
        continue
    Dv, lo, hi = int(mD.group(1)), int(mD.group(2)), int(mD.group(3))
    fq = factor_small(q)
    big = max(fq)
    Dprimes = set(factor_small(Dv))
    # EDS must find p if ord(Q) divides a covered unit; the smallest multiple
    # coprime to D is ord(Q) itself when gcd(ord(Q), D) = 1
    eds_must = (math.gcd(q, Dv) == 1 and max(B1, lo) <= q <= B2) or \
               (math.gcd(q, Dv) == 1 and q <= hi and q >= B1)
    ecm_ok = bool(ecm_found) and int(ecm_found.group(1)) % p == 0
    eds_ok = bool(eds_found) and int(eds_found.group(1)) % p == 0
    if eds_found and N % int(eds_found.group(1)) != 0:
        st["bad"] += 1
    viol = (ecm_ok and B1 <= q <= B2 and math.gcd(q, Dv) == 1 and not eds_ok) or (eds_must and not eds_ok)
    st["n"] += 1
    st["ecm2"] += ecm_ok
    st["eds2"] += eds_ok
    st["inrange_prime"] += (is_prime(q) and B1 <= q <= B2)
    st["eds_extra"] += (eds_ok and not ecm_ok)
    st["viol"] += viol
    print("sigma=%d ord(Q)=%d%s  ecm(-power 1)=%s  eds(%s, D=%d, covers [%d,%d])=%s%s"
          % (s, q, "" if is_prime(q) else " = " + "*".join(map(str, fq)),
             "found" if ecm_ok else "-", D, Dv, lo, hi, "found" if eds_ok else "-",
             "  VIOLATION" if viol else ""))
    sys.stdout.flush()
    os.remove(f)
print("SUMMARY", st)
