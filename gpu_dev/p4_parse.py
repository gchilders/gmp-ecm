# Summarize ~/data/edsgpu/bench4/p{P}_{bits}_{B1}.out: per-curve stage 1/2
# times and expected time to find a factor (param 4 vs 3, ratio 3/4).
import glob, os, re, sys
D = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~/data/edsgpu/bench4")
U = {"ms": 1e-3, "s": 1, "m": 60, "h": 3600, "d": 86400, "y": 31536000}
def parse(fn):
    t = open(fn).read()
    r = {}
    m = re.search(r"Computing (\d+) Step 1 took \d+ms of CPU time / (\d+)ms of GPU", t)
    if not m: return None
    r["nc"] = int(m.group(1)); r["s1"] = int(m.group(2)) / 1e3 / r["nc"] * 1e3
    m = re.search(r"Computing \d+ Step 2 \(EDS-BGS\) on the GPU took (\d+)ms", t)
    r["s2"] = int(m.group(1)) / r["nc"] if m else float("nan")
    m = re.search(r"B2=(\d+)", t); r["B2"] = int(m.group(1)) if m else 0
    m = re.search(r"Expected time to find a factor of n digits:\n(.*)\n(.*)\n", t)
    if m:
        dig = m.group(1).split(); val = m.group(2).split()
        e = {}
        for d, v in zip(dig, val):
            mm = re.match(r"([\d.e+]+)(ms|s|m|h|d|y)$", v)
            if mm: e[int(d)] = float(mm.group(1)) * U[mm.group(2)]
        r["et"] = e
    return r
rows = {}
for fn in glob.glob(D + "/p*_*_*.out"):
    P, bits, B1 = os.path.basename(fn)[1:-4].split("_")
    r = parse(fn)
    if r: rows[(int(bits), float(B1), int(P))] = r
def fmt(s):
    for u, k in (("y", 31536000), ("d", 86400), ("h", 3600), ("m", 60)):
        if s >= k: return "%.2f%s" % (s / k, u)
    return "%.1fs" % s
print("bits  B1     P  curves  S1 ms/c  S2 ms/c  B2           exp.time(35/40/45/50 digits)")
for key in sorted(rows):
    r = rows[key]; e = r.get("et", {})
    print("%4d %5.0e %2d %7d %8.2f %8.2f  %-12d %s" % (key[0], key[1], key[2], r["nc"], r["s1"], r["s2"], r["B2"],
          " ".join(fmt(e[d]) if d in e else "-" for d in (35, 40, 45, 50))))
print("\nparam 3 / param 4 (>1: param 4 better): per-curve total time, expected time")
for (bits, B1, P) in sorted(rows):
    if P != 4 or (bits, B1, 3) not in rows: continue
    a, b = rows[(bits, B1, 4)], rows[(bits, B1, 3)]
    t4, t3 = a["s1"] + a["s2"], b["s1"] + b["s2"]
    e4, e3 = a.get("et", {}), b.get("et", {})
    print("%4d %5.0e  time/curve %.3f  S1 %.3f  exp.time %s" % (bits, B1, t3 / t4, b["s1"] / a["s1"],
          " ".join("%d:%.3f" % (d, e3[d] / e4[d]) for d in (35, 40, 45, 50, 55) if d in e3 and d in e4)))
