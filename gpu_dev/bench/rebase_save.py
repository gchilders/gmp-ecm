#!/usr/bin/env python3
"""rebase_save.py IN OUT B1 -- rewrite the B1= field of a GMP-ECM save file
(and its CHECKSUM, see resume.c) so that "ecm -gpu -resume OUT B1" skips
stage 1 and runs only stage 2, with exactly the stage-2 parameters (default
B2, dF, k, ...) that a real run with this B1 would use.

The residues are those of a much smaller B1, so the factor-finding
behaviour is not that of a real run, but the stage-2 work (and time) is:
GPU stage 2 does the same operations whatever the residues are.  Used by
bench_suite.sh to time stage 2 alone.
"""
import re, sys

M = 4294967291  # S_FILE_CHECKSUM_MODULUS / CHKSUMMOD in resume.c


def rebase(line, b1):
    f = dict(kv.split("=", 1) for kv in
             (x.strip() for x in line.strip().split(";")) if "=" in kv)
    if f.get("METHOD") != "ECM":
        return line
    n = int(f["N"], 0)
    x = int(f["X"], 0)
    c = b1
    if "SIGMA" in f:
        c = c * (int(f["SIGMA"], 0) % M)
    if "A" in f:
        c = c * (int(f["A"], 0) % M)
    c = c * (n % M) * (x % M)
    if "Z" in f:
        c = c * (int(f["Z"], 0) % M)
    c = c * ((int(f.get("PARAM", "0")) + 1) % M)
    line = re.sub(r"B1=[^;]*;", "B1=%d;" % b1, line, count=1)
    line = re.sub(r"CHECKSUM=[^;]*;", "CHECKSUM=%d;" % (c % M), line, count=1)
    return line


def main():
    src, dst, b1 = sys.argv[1], sys.argv[2], int(float(sys.argv[3]))
    with open(src) as fi, open(dst, "w") as fo:
        for line in fi:
            fo.write(rebase(line, b1))


if __name__ == "__main__":
    main()
