"""Item C(2): constructed inputs where the stage-2 point Q has a tiny order
modulo a prime p (o = 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 30, 210, 2310 and
2 * 2310), optionally with a second prime p2 whose order is a prime in
[B2min, B2].  The point is given directly in Weierstrass form (-param 5,
B1 = 1, so stage 2 sees exactly Q).  Expected for -eds: no crash and no
error; every reported factor divides N; p is reported whenever some index
EDS uses is a multiple of o (it always is: o | jD, or o | a covered unit),
and p2 is always reported in the two-factor case.
usage: small_order.py ECM out.jsonl"""
import sys, subprocess, json, re

ECM, out = sys.argv[1], sys.argv[2]
gp = r"""
default(parisizemax, 10^9); setrand(4711);
\\ random curve mod p with a point of order exactly o; returns [a, x, y]
pt(p, o) = {
  my(a, b, E, n, P, Q);
  while (1,
    a = random(p); b = random(p); E = ellinit([a, b], p); if (E == [], next);
    n = ellcard(E); if (n % o, next);
    P = random(E); Q = ellmul(E, P, n / o);
    if (Q != [0] && ellorder(E, Q) == o, return([a, Q[1], Q[2]])));
}
\\ point of prime order q in [lo, hi] mod p2
ptq(p, lo, hi) = {
  my(a, b, E, n, P, Q, f, q);
  while (1,
    a = random(p); b = random(p); E = ellinit([a, b], p); if (E == [], next);
    n = ellcard(E); f = factor(n)[, 1]; q = f[#f];
    if (q < lo || q > hi, next);
    P = random(E); Q = ellmul(E, P, n / q);
    if (Q != [0], return([a, Q[1], Q[2], q])));
}
{for (k = 1, 15, o = [2,3,4,5,6,7,8,9,10,12,15,30,210,2310,4620][k];
  p = randomprime([10^14, 10^15]); c = randomprime([10^39, 10^40]); p2 = randomprime([10^14, 10^15]);
  u = pt(p, o); v = [random(c), random(c), random(c)]; w = ptq(p2, 10^5, 10^6);
  \\ one prime of tiny order, cofactor c
  N = p * c; A = lift(chinese(Mod(u[1], p), Mod(v[1], c)));
  X = lift(chinese(Mod(lift(u[2]), p), Mod(v[2], c))); Y = lift(chinese(Mod(lift(u[3]), p), Mod(v[3], c)));
  print("one ", o, " ", N, " ", A, " ", X, " ", Y, " ", p, " 0 0");
  \\ plus a second prime with order a prime q in [1e5, 1e6]
  N = p * p2 * c;
  A = lift(chinese([Mod(u[1], p), Mod(lift(w[1]), p2), Mod(v[1], c)]));
  X = lift(chinese([Mod(lift(u[2]), p), Mod(lift(w[2]), p2), Mod(v[2], c)]));
  Y = lift(chinese([Mod(lift(u[3]), p), Mod(lift(w[3]), p2), Mod(v[3], c)]));
  print("two ", o, " ", N, " ", A, " ", X, " ", Y, " ", p, " ", p2, " ", w[4]))}
"""
p = subprocess.run(["bash", "-c", "ulimit -v 4000000; exec timeout 3000 gp -q -f"], input=gp,
                   capture_output=True, text=True)
lines = [l.split() for l in p.stdout.split("\n") if l.startswith(("one", "two"))]
fo = open(out, "w")
tot = dict(runs=0, bad=0, err=0, p_found=0, p_missed=0, p2_found=0, p2_missed=0)
for kind, o, N, A, X, Y, pp, p2, q in lines:
    N, pp, p2, q = int(N), int(pp), int(p2), int(q)
    for opt in (["-eds"], ["-edsD", "30"], ["-edsD", "2310"], ["-edsD", "510510"], ["-power", "1"]):
        for b2 in ("1000-1000000", "100000-30000000"):
            cmd = "ulimit -v 16000000; exec timeout 600 %s %s -param 5 -A %s -x0 %s -y0 %s 1 %s" % (
                ECM, " ".join(opt), A, X, Y, b2)
            r = subprocess.run(["bash", "-c", cmd], input="%d\n" % N, capture_output=True, text=True)
            o_ = r.stdout + r.stderr
            fs = [int(x) for x in re.findall(r"Factor found in step \d: (\d+)", o_)]
            if "Found input number" in o_:
                fs.append(N)
            f = fs[-1] if fs else 1
            rec = dict(kind=kind, o=int(o), opt=opt, B2=b2, rc=r.returncode, f=str(f), p=str(pp), p2=str(p2), q=q)
            bad = (f != 1 and N % f != 0)
            err = bool(re.search(r"rror|ssert|egmentation|dump", o_)) or r.returncode not in (0, 2, 6, 8, 10, 14)
            rec.update(bad=bad, err=err, p_found=(f % pp == 0), p2_found=(p2 > 0 and f % p2 == 0))
            if opt[0] != "-power":
                tot["runs"] += 1
                tot["bad"] += bad
                tot["err"] += err
                tot["p_found"] += rec["p_found"]
                tot["p_missed"] += not rec["p_found"]
                if kind == "two":
                    lo, hi = (int(t) for t in b2.split("-"))
                    if lo <= q <= hi:
                        tot["p2_found"] += rec["p2_found"]
                        tot["p2_missed"] += not rec["p2_found"]
            fo.write(json.dumps(rec) + "\n")
print(json.dumps(tot))
