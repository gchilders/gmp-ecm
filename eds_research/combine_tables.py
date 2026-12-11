"""Item F: merge the 12 GB and 36 GB results of optimal_params.py into
eds_params_table.txt (rows 55-70 twice).  usage: combine_tables.py hdr opt12 opt36 out"""
import sys, re
hdr, f12, f36, out = sys.argv[1:5]


def blocks(fn):
    """{input: {"head": [lines], "rows": {dig: (l1, l2)}, "flat": {dig: line}}, "models": [...]}"""
    res, cur, models = {}, None, []
    lines = open(fn).read().split("\n")
    i = 0
    while i < len(lines):
        l = lines[i]
        m = re.match(r"(c\d+) = ", l)
        if m:
            cur = res.setdefault(m.group(1), dict(head=[l, lines[i + 1], lines[i + 2]], rows={}, flat={}))
            i += 3
            continue
        m = re.match(r"(\d\d) \|", l)
        if m and cur is not None:
            cur["rows"][int(m.group(1))] = (l, lines[i + 1])
            i += 2
            continue
        m = re.match(r"  (\d\d)  GMP", l)
        if m and cur is not None:
            cur["flat"][int(m.group(1))] = l
        if l.startswith("Stage-2 models"):
            models = lines[i:]
            break
        i += 1
    return res, models


a, ma = blocks(f12)
b, mb = blocks(f36)
o = [open(hdr).read().rstrip("\n"), ""]
for inp in ("c200", "c300"):
    o += a[inp]["head"]
    for d in sorted(a[inp]["rows"]):
        if d < 55:
            o += list(a[inp]["rows"][d])
        else:
            l1, l2 = a[inp]["rows"][d]
            o += [l1, l2.replace("   | ", "12G| ", 1)]
            l1, l2 = b[inp]["rows"][d]
            o += [re.sub(r"^\d\d ", "   ", l1).replace("   |", "36G|", 1), l2.replace("   | ", "36G| ", 1)]
    o.append("flatness: ranges of B1 and B2 with E within 1% of the optimum (12 GB / 36 GB)")
    for d in sorted(a[inp]["flat"]):
        o.append(a[inp]["flat"][d])
        if d >= 55:
            o.append(b[inp]["flat"][d].replace("  %d  " % d, "  36G "))
    o.append("")
o.append("Stage-2 models, 36 GB data (lower envelope of measured runs, log-log):")
o += [l for l in mb[1:] if l.strip()]
open(out, "w").write("\n".join(o) + "\n")
