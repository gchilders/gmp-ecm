# Stage-2 check of gpu-param4: for -param 4 (and 3), the curves of a 32-curve
# window that find p in stage 2 on each GPU stage-2 path, against the CPU's
# own -eds runs (exact coverage of [B1, B2]).  Run from ~/data/edsgpu/p4.
import re, subprocess, sys
N = "1000000000000037*(2^127-1)"
B1, B2 = 1000, 10000000
NSCAN = int(sys.argv[1]) if len(sys.argv) > 1 else 640
def run(args):
    r = subprocess.run(args, input=N + "\n", stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, universal_newlines=True)
    return r.returncode, r.stdout
ok = True
for param in (4, 3):
    s1, s2 = set(), set()
    for s in range(1000, 1000 + NSCAN):
        rc, out = run(["./ecm", "-param", str(param), "-sigma", "%d:%d" % (param, s),
                       "-eds", str(B1), str(B2)])
        if "Factor found in step 1" in out: s1.add(s)
        elif "Factor found in step 2" in out: s2.add(s)
        elif rc not in (0,):
            print("CPU run param %d sigma %d rc %d" % (param, s, rc)); print(out[-500:])
    best, bw = -1, None
    for w in range(1000, 1000 + NSCAN - 31):
        win = set(range(w, w + 32))
        if win & s1: continue
        c = len(win & s2)
        if c > best: best, bw = c, w
    print("param %d: CPU scan %d sigmas: %d step-1, %d step-2 hits; window %s with %d step-2 hits"
          % (param, NSCAN, len(s1), len(s2), bw, best))
    if bw is None or best < 1:
        print("  no usable window"); ok = False; continue
    ref = sorted(set(range(bw, bw + 32)) & s2)
    print("  CPU -eds reference: %s" % ref)
    modes = [("gpu-eds", ["-eds"], "eq"), ("gpu-poly", ["-noeds"], "sup"),
             ("gpu-bsgs", ["-gpubsgs"], "sup"), ("cpu-eds", ["-cpustage2", "-eds"], "eq"),
             ("cpu-std", ["-cpustage2"], "sup")]
    for name, extra, rule in modes:
        rc, out = run(["./ecm", "-gpu", "-gpucurves", "32", "-sigma", "%d:%d" % (param, bw)]
                      + extra + [str(B1), str(B2)])
        got = sorted(int(x) for x in re.findall(r"found in Step 2 with curve \d+ \(-sigma %d:(\d+)\)" % param, out))
        s1g = re.findall(r"found in Step 1", out)
        good = (set(got) == set(ref)) if rule == "eq" else set(ref) <= set(got)
        if s1g: good = False
        ok &= good
        print("  %-9s rc %d %s %s%s" % (name, rc, "OK  " if good else "FAIL", got,
              "  (step-1 hits!)" if s1g else ""))
        if not good:
            print("\n".join(l for l in out.splitlines() if "GPU" in l or "Error" in l)[-1500:])
print("ALL OK" if ok else "SOME FAILED")
