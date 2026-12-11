#!/bin/bash
# Timings after the review (fixed binary), one process at a time, with the
# reviewer's time_s2.py (records GMP-ECM's effective B2' and EDS's covered
# range).  GMP-ECM c200 runs are the reviewer's (same machine, same GMP-ECM
# code); here: EDS for c200 again (fixed binary), and the full c300 grid.
cd "$(dirname "$0")/../r3_eds_cpu_review"
E=../ecm
O=../r3_eds_cpu/review_fix/timing2.jsonl
T="python3 time_s2.py $E $O"
# c200: EDS only (GMP-ECM from timing.jsonl / grid.jsonl / probe.jsonl)
$T c200 43000000 100000000000 1 eds,eds_eq
$T c200 43000000 300000000000 1 eds
$T c200 110000000 1000000000000 1 eds,eds_eq
$T c200 110000000 3000000000000 1 eds
$T c200 850000000 10000000000000 1 eds,eds_eq,p1k1
$T c200 850000000 30000000000000 1 eds
$T c200 850000000 100000000000000 1 eds
$T c200 850000000 300000000000000 1 edsmm
$T c200 850000000 1000000000000000 1 edsmm
# c300: GMP-ECM and EDS
$T c300 43000000 100000000000 1 def,p1,p1k1,p1k2,eds,eds_eq
$T c300 43000000 300000000000 1 def,p1,eds
$T c300 110000000 1000000000000 1 def,p1,p1k1,p1k2,k1,eds,eds_eq
$T c300 110000000 3000000000000 1 def,p1,eds
$T c300 850000000 10000000000000 1 def,p1,p1k1,eds,eds_eq
$T c300 850000000 30000000000000 1 def,p1,eds
$T c300 850000000 100000000000000 1 defmm,p1mm,eds
$T c300 850000000 300000000000000 1 defmm,p1mm,edsmm
$T c300 850000000 1000000000000000 1 edsmm
