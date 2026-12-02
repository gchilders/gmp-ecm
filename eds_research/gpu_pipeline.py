"""GPU stage 1 feeding CPU EDS stage 2: curves/s and factors/hour vs B2.

usage: gpu_pipeline.py TLEVEL_PROB throughput.jsonl single.jsonl[,...]

Inputs (MEASURED unless stated):
  * GPU reference (RTX 3070, -param 4, B1 = 850e6, GPU stage 1 + its own
    default stage 2): t_gpu = 3.55 s (c200), 7.93 s (c300) per curve
    (given by the coordinator; not re-measured here).  ASSUMED: stage 2 is
    20-35% of it, so GPU stage 1 alone costs f * t_gpu, f in {0.80, 0.725,
    0.65}; the GPU-only pipeline covers GMP-ECM's default B2 for B1 = 850e6
    (1.589e13) with degree 1 (no Brent-Suyama).
  * CPU: 6 single-thread EDS processes, one per P-core (throughput.py):
    measured aggregate curves/s at some B2; other B2 ESTIMATED as
    6 / (single-thread EDS time at that B2 * parallel slowdown), the
    slowdown (6-in-parallel per-process wall / single-process wall)
    interpolated in log B2 between the measured points (held constant
    outside them).
  * Probability: GMP-ECM's ecmprob via tlevel_prob, param 4 (smoothness
    factor 1.268, the project's measurement), S = 1, digits 60/65/70.
Pipelined: the GPU does stage 1 of curve i+1 while the CPUs do stage 2 of
curve i, so curves/s = min(GPU stage-1 rate, CPU stage-2 rate)."""
import sys, json, subprocess, math, collections

prob_bin, thr_file = sys.argv[1], sys.argv[2]
single_files = sys.argv[3].split(",")
B1 = 850e6
t_gpu = {"c200": 3.55, "c300": 7.93}
B2_gpu = 1.589e13
NCPU = 6


def prob(B2, d):
    o = subprocess.run([prob_bin], input="%.17g %.17g 1 1 1 4 %d\n" % (B1, B2, d),
                       capture_output=True, text=True).stdout
    return float(o.split()[0])


# single-thread EDS stage-2 time vs covered B2 (medians), per input
single = collections.defaultdict(dict)
for f in single_files:
    for l in open(f):
        r = json.loads(l)
        if "cov_hi" not in r or "wall" not in r:
            continue
        single[r["input"]].setdefault(float(r["B2run"]), []).append(r["wall"])
single = {k: {b: sorted(v)[len(v) // 2] for b, v in d.items()} for k, d in single.items()}
# parallel measurements
par = collections.defaultdict(dict)
for l in open(thr_file):
    r = json.loads(l)
    inp = r["save"].split("_")[0]
    w = [p["wall"] for p in r["procs"] if p["wall"]]
    par[inp].setdefault(float(r["B2"]), []).append((sum(w) / len(w), r["curves_per_s"],
                                                     max(p["rss_MB"] or 0 for p in r["procs"])))


def slowdown(inp, B2):
    pts = []
    for b, v in sorted(par[inp].items()):
        st = single[inp].get(b)
        if st:
            pts.append((math.log10(b), sum(x[0] for x in v) / len(v) / st))
    if not pts:
        return 1.0
    x = math.log10(B2)
    if x <= pts[0][0]:
        return pts[0][1]
    if x >= pts[-1][0]:
        return pts[-1][1]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x0 <= x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)


print("### CPU stage-2 throughput, 6 single-thread EDS processes (one per P-core)\n")
print("| N | B2 | per-process wall (s) | single-process wall (s) | slowdown | curves/s (MEASURED) | peak RSS/process (MB) |")
print("|---|---|---|---|---|---|---|")
for inp in sorted(par):
    for b, v in sorted(par[inp].items()):
        w = sum(x[0] for x in v) / len(v)
        c = sum(x[1] for x in v) / len(v)
        st = single[inp].get(b)
        print("| %s | %g | %.2f | %s | %s | %.4f | %.0f |" % (inp, b, w, "%.2f" % st if st else "-",
              "%.3f" % (w / st) if st else "-", c, max(x[2] for x in v)))

for inp in sorted(t_gpu):
    if inp not in single:
        continue
    for d in (60, 65, 70):
        P0 = prob(B2_gpu, d)
        base = 3600.0 / t_gpu[inp] * P0
        print("\n### %s, B1 = 850e6, %d digits: GPU-only (stage 1 + GPU stage 2 to B2 = %.3g): %.4g curves/s, P = %.3g, %.4g factors/h\n"
              % (inp, d, B2_gpu, 1 / t_gpu[inp], P0, base))
        print("| B2 (CPU EDS) | CPU curves/s | P(curve) | f=0.80: curves/s, factors/h, vs GPU-only | f=0.725 | f=0.65 | source |")
        print("|---|---|---|---|---|---|---|")
        best = {}
        pts = sorted(single[inp].items())

        def t_single(b):
            """log-log interpolation of the measured single-thread times"""
            for (b0, t0), (b1, t1) in zip(pts, pts[1:]):
                if b0 <= b <= b1:
                    x = math.log(b / b0) / math.log(b1 / b0)
                    return math.exp(math.log(t0) + x * math.log(t1 / t0))
            return None
        grid = sorted(set([b for b, _ in pts] + [10 ** (11 + i / 10.0) for i in range(41)]))
        for b in grid:
            ts = t_single(b)
            if ts is None:
                continue
            meas = b in par[inp]
            cpu = (sum(x[1] for x in par[inp][b]) / len(par[inp][b])) if meas else NCPU / (ts * slowdown(inp, b))
            p = prob(b, d)
            cells = []
            for f in (0.80, 0.725, 0.65):
                g = 1.0 / (f * t_gpu[inp])
                rate = min(g, cpu)
                fh = 3600.0 * rate * p
                cells.append("%.3f, %.4g, %.2fx" % (rate, fh, fh / base))
                if f not in best or fh > best[f][0]:
                    best[f] = (fh, b, rate, g, cpu)
            if meas or b in single[inp] or abs(math.log10(b) * 2 - round(math.log10(b) * 2)) < 1e-9:
                print("| %.3g | %.3f | %.3g | %s | %s | %s | %s |" % (b, cpu, p, cells[0], cells[1], cells[2],
                      "measured" if meas else "estimated (single-thread time x slowdown)"))
        for f in (0.80, 0.725, 0.65):
            fh, b, rate, g, cpu = best[f]
            print("\nf = %.3f: best B2 = %.3g, %.3f curves/s (GPU stage-1 rate %.3f, CPU %.3f), %.4g factors/h = %.2fx GPU-only"
                  % (f, b, rate, g, cpu, fh, fh / base))
