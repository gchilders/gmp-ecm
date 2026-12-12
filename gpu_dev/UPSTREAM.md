# Files from BigNumberGuy's branch

These files are copied unchanged from BigNumberGuy's GMP-ECM fork,
github.com/MakerOfDopamine/gmp-ecm, branch `eds-stage2`, commit 7217f7e.
The source code merged from that branch cites them (the -param 4 Edwards
stage 1, the polynomial GPU stage 2, the GPU's default B2 and Brent-Suyama
degree), so they are kept here for checking those claims. They describe his
branch: where his text and this tree differ, the code here is what runs.

| File | What it is | Cited by |
|------|------------|----------|
| `PERF_LOG.md` | His measurement log, entries by letter (E: GPU Brent-Suyama degree; F-H, F-K: Edwards stage 1; H: special-form inputs; I: default B2 rule; J: transform-length limit lifted, the twisted RNS transforms) | cudawrapper.c, gpu_rns.cu, gpu_sp.cuh, gpu_edw_kernel.cuh, test.gpuecm, README.gpu |
| `curves/` | The study of curve families behind -param 4 and its smoothness constant 1.268 (`REPORT.md`, table A) | ecm.c (EXTRA_SMOOTHNESS_EDWARDS_Z6) |
| `edw_bench.cu`, `s1_bench.cu`, `sp_bench.cu` | Stage-1 kernel benchmarks | gpu_edw_kernel.cuh, gpu_sp.cuh, gpu_stage1.cu, gpu_stage1_kernel.cuh |
| `edw_bounds.py`, `ladder_bounds.py` | Bound checks for the Edwards and ladder arithmetic | gpu_edw_kernel.cuh, gpu_sp.cuh, gpu_stage1.cu |
| `bench/b2rule_fit.py`, `bench/tlevel.py`, `bench/tlevel_prob.c` | The fit of the default B2 rule (PERF_LOG entry I) and its probability helper | cudawrapper.c (gpu_rule_b2), eds_research/tlevel_prob.c |

Differences to keep in mind:

- `bench/b2rule_fit.py` does not run from this tree alone: it reads the
  cost measurements of his `research` branch (commit 6e08a28, directory
  `gpu_dev/research/t4_b1b2`: model.py, bestd.py, s1cost.jsonl,
  s2grid*.jsonl), which are not copied. Point the `T4` variable at a
  checkout of that directory.
- The rule's largest dF (CAP) differs here. His CAP is the largest dF that
  fits the GPU's free memory. Here it is the largest dF, at most 2^23, that
  has enough NTT primes for N, so the default B2 depends only on B1 and N
  and the same command gives the same B2 on any GPU. Where the memory cannot
  hold the chosen dF, stage 2 uses more blocks of a smaller dF with the same
  B2. His fit was made on an 8 GB RTX 3070.
- `PERF_LOG.md` also covers work not merged here (-param 1 and 2 on the
  GPU, his benchmark harness under `bench/`, other branches).
