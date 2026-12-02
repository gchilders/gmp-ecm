#!/bin/bash
# grid extension so that no optimum sits at the grid edge (one run each)
cd "$(dirname "$0")/../r3_eds_cpu_review"
E=../ecm
O=../r3_eds_cpu/review_fix/timing2.jsonl
python3 time_s2.py $E $O c200 850000000 300000000000000 1 p1mm
python3 time_s2.py $E $O c200 850000000 3000000000000000 1 edsmm
python3 time_s2.py $E $O c300 850000000 3000000000000000 1 edsmm
