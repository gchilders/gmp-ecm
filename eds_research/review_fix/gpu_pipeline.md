### CPU stage-2 throughput, 6 single-thread EDS processes (one per P-core)

| N | B2 | per-process wall (s) | single-process wall (s) | slowdown | curves/s (MEASURED) | peak RSS/process (MB) |
|---|---|---|---|---|---|---|
| c200 | 1e+12 | 5.81 | 5.35 | 1.087 | 1.0233 | 578 |
| c200 | 1e+13 | 19.81 | 17.80 | 1.113 | 0.3009 | 2138 |
| c200 | 1e+14 | 65.31 | 58.77 | 1.111 | 0.0913 | 4445 |
| c300 | 1e+12 | 10.06 | 9.50 | 1.059 | 0.5940 | 772 |
| c300 | 1e+13 | 33.44 | 31.16 | 1.073 | 0.1788 | 2842 |
| c300 | 1e+14 | 155.50 | 99.05 | 1.570 | 0.0384 | 3039 |

### c200, B1 = 850e6, 60 digits: GPU-only (stage 1 + GPU stage 2 to B2 = 1.59e+13): 0.2817 curves/s, P = 6.82e-05, 0.06911 factors/h

| B2 (CPU EDS) | CPU curves/s | P(curve) | f=0.80: curves/s, factors/h, vs GPU-only | f=0.725 | f=0.65 | source |
|---|---|---|---|---|---|---|
| 1e+11 | 2.876 | 2.74e-05 | 0.352, 0.03468, 0.50x | 0.389, 0.03827, 0.55x | 0.433, 0.04269, 0.62x | estimated (single-thread time x slowdown) |
| 1.44e+11 | 2.521 | 2.97e-05 | 0.352, 0.0376, 0.54x | 0.389, 0.04149, 0.60x | 0.433, 0.04628, 0.67x | estimated (single-thread time x slowdown) |
| 3e+11 | 1.742 | 3.45e-05 | 0.352, 0.04375, 0.63x | 0.389, 0.04828, 0.70x | 0.433, 0.05385, 0.78x | estimated (single-thread time x slowdown) |
| 3.16e+11 | 1.702 | 3.49e-05 | 0.352, 0.04422, 0.64x | 0.389, 0.04879, 0.71x | 0.433, 0.05442, 0.79x | estimated (single-thread time x slowdown) |
| 1e+12 | 1.023 | 4.33e-05 | 0.352, 0.05492, 0.79x | 0.389, 0.0606, 0.88x | 0.433, 0.06759, 0.98x | measured |
| 1.16e+12 | 0.895 | 4.45e-05 | 0.352, 0.05643, 0.82x | 0.389, 0.06226, 0.90x | 0.433, 0.06945, 1.00x | estimated (single-thread time x slowdown) |
| 3e+12 | 0.549 | 5.24e-05 | 0.352, 0.06637, 0.96x | 0.389, 0.07323, 1.06x | 0.433, 0.08168, 1.18x | estimated (single-thread time x slowdown) |
| 3.16e+12 | 0.535 | 5.28e-05 | 0.352, 0.06695, 0.97x | 0.389, 0.07387, 1.07x | 0.433, 0.0824, 1.19x | estimated (single-thread time x slowdown) |
| 1e+13 | 0.301 | 6.35e-05 | 0.301, 0.06877, 1.00x | 0.301, 0.06877, 1.00x | 0.301, 0.06877, 1.00x | measured |
| 1.27e+13 | 0.257 | 6.59e-05 | 0.257, 0.06097, 0.88x | 0.257, 0.06097, 0.88x | 0.257, 0.06097, 0.88x | estimated (single-thread time x slowdown) |
| 3e+13 | 0.164 | 7.49e-05 | 0.164, 0.04412, 0.64x | 0.164, 0.04412, 0.64x | 0.164, 0.04412, 0.64x | estimated (single-thread time x slowdown) |
| 3.16e+13 | 0.159 | 7.55e-05 | 0.159, 0.04335, 0.63x | 0.159, 0.04335, 0.63x | 0.159, 0.04335, 0.63x | estimated (single-thread time x slowdown) |
| 1e+14 | 0.091 | 8.9e-05 | 0.091, 0.02926, 0.42x | 0.091, 0.02926, 0.42x | 0.091, 0.02926, 0.42x | measured |
| 3e+14 | 0.052 | 0.000104 | 0.052, 0.01943, 0.28x | 0.052, 0.01943, 0.28x | 0.052, 0.01943, 0.28x | estimated (single-thread time x slowdown) |
| 3.16e+14 | 0.050 | 0.000104 | 0.050, 0.01894, 0.27x | 0.050, 0.01894, 0.27x | 0.050, 0.01894, 0.27x | estimated (single-thread time x slowdown) |
| 1e+15 | 0.025 | 0.000121 | 0.025, 0.0108, 0.16x | 0.025, 0.0108, 0.16x | 0.025, 0.0108, 0.16x | estimated (single-thread time x slowdown) |
| 3e+15 | 0.010 | 0.00014 | 0.010, 0.005205, 0.08x | 0.010, 0.005205, 0.08x | 0.010, 0.005205, 0.08x | estimated (single-thread time x slowdown) |

f = 0.800: best B2 = 6.31e+12, 0.352 curves/s (GPU stage-1 rate 0.352, CPU 0.380), 0.07487 factors/h = 1.08x GPU-only

f = 0.725: best B2 = 6.31e+12, 0.380 curves/s (GPU stage-1 rate 0.389, CPU 0.380), 0.08085 factors/h = 1.17x GPU-only

f = 0.650: best B2 = 5.01e+12, 0.426 curves/s (GPU stage-1 rate 0.433, CPU 0.426), 0.08732 factors/h = 1.26x GPU-only

### c200, B1 = 850e6, 65 digits: GPU-only (stage 1 + GPU stage 2 to B2 = 1.59e+13): 0.2817 curves/s, P = 1.33e-05, 0.01348 factors/h

| B2 (CPU EDS) | CPU curves/s | P(curve) | f=0.80: curves/s, factors/h, vs GPU-only | f=0.725 | f=0.65 | source |
|---|---|---|---|---|---|---|
| 1e+11 | 2.876 | 5.18e-06 | 0.352, 0.006568, 0.49x | 0.389, 0.007248, 0.54x | 0.433, 0.008084, 0.60x | estimated (single-thread time x slowdown) |
| 1.44e+11 | 2.521 | 5.63e-06 | 0.352, 0.007139, 0.53x | 0.389, 0.007878, 0.58x | 0.433, 0.008787, 0.65x | estimated (single-thread time x slowdown) |
| 3e+11 | 1.742 | 6.58e-06 | 0.352, 0.008347, 0.62x | 0.389, 0.009211, 0.68x | 0.433, 0.01027, 0.76x | estimated (single-thread time x slowdown) |
| 3.16e+11 | 1.702 | 6.66e-06 | 0.352, 0.008438, 0.63x | 0.389, 0.009311, 0.69x | 0.433, 0.01038, 0.77x | estimated (single-thread time x slowdown) |
| 1e+12 | 1.023 | 8.32e-06 | 0.352, 0.01055, 0.78x | 0.389, 0.01164, 0.86x | 0.433, 0.01299, 0.96x | measured |
| 1.16e+12 | 0.895 | 8.56e-06 | 0.352, 0.01085, 0.80x | 0.389, 0.01197, 0.89x | 0.433, 0.01336, 0.99x | estimated (single-thread time x slowdown) |
| 3e+12 | 0.549 | 1.01e-05 | 0.352, 0.01283, 0.95x | 0.389, 0.01416, 1.05x | 0.433, 0.01579, 1.17x | estimated (single-thread time x slowdown) |
| 3.16e+12 | 0.535 | 1.02e-05 | 0.352, 0.01295, 0.96x | 0.389, 0.01429, 1.06x | 0.433, 0.01594, 1.18x | estimated (single-thread time x slowdown) |
| 1e+13 | 0.301 | 1.24e-05 | 0.301, 0.01338, 0.99x | 0.301, 0.01338, 0.99x | 0.301, 0.01338, 0.99x | measured |
| 1.27e+13 | 0.257 | 1.28e-05 | 0.257, 0.01188, 0.88x | 0.257, 0.01188, 0.88x | 0.257, 0.01188, 0.88x | estimated (single-thread time x slowdown) |
| 3e+13 | 0.164 | 1.47e-05 | 0.164, 0.008637, 0.64x | 0.164, 0.008637, 0.64x | 0.164, 0.008637, 0.64x | estimated (single-thread time x slowdown) |
| 3.16e+13 | 0.159 | 1.48e-05 | 0.159, 0.00849, 0.63x | 0.159, 0.00849, 0.63x | 0.159, 0.00849, 0.63x | estimated (single-thread time x slowdown) |
| 1e+14 | 0.091 | 1.75e-05 | 0.091, 0.005766, 0.43x | 0.091, 0.005766, 0.43x | 0.091, 0.005766, 0.43x | measured |
| 3e+14 | 0.052 | 2.05e-05 | 0.052, 0.003852, 0.29x | 0.052, 0.003852, 0.29x | 0.052, 0.003852, 0.29x | estimated (single-thread time x slowdown) |
| 3.16e+14 | 0.050 | 2.07e-05 | 0.050, 0.003755, 0.28x | 0.050, 0.003755, 0.28x | 0.050, 0.003755, 0.28x | estimated (single-thread time x slowdown) |
| 1e+15 | 0.025 | 2.42e-05 | 0.025, 0.002155, 0.16x | 0.025, 0.002155, 0.16x | 0.025, 0.002155, 0.16x | estimated (single-thread time x slowdown) |
| 3e+15 | 0.010 | 2.81e-05 | 0.010, 0.001045, 0.08x | 0.010, 0.001045, 0.08x | 0.010, 0.001045, 0.08x | estimated (single-thread time x slowdown) |

f = 0.800: best B2 = 7.94e+12, 0.339 curves/s (GPU stage-1 rate 0.352, CPU 0.339), 0.01454 factors/h = 1.08x GPU-only

f = 0.725: best B2 = 6.31e+12, 0.380 curves/s (GPU stage-1 rate 0.389, CPU 0.380), 0.0157 factors/h = 1.16x GPU-only

f = 0.650: best B2 = 5.01e+12, 0.426 curves/s (GPU stage-1 rate 0.433, CPU 0.426), 0.01693 factors/h = 1.26x GPU-only

### c200, B1 = 850e6, 70 digits: GPU-only (stage 1 + GPU stage 2 to B2 = 1.59e+13): 0.2817 curves/s, P = 2.42e-06, 0.002456 factors/h

| B2 (CPU EDS) | CPU curves/s | P(curve) | f=0.80: curves/s, factors/h, vs GPU-only | f=0.725 | f=0.65 | source |
|---|---|---|---|---|---|---|
| 1e+11 | 2.876 | 9.19e-07 | 0.352, 0.001165, 0.47x | 0.389, 0.001286, 0.52x | 0.433, 0.001434, 0.58x | estimated (single-thread time x slowdown) |
| 1.44e+11 | 2.521 | 1e-06 | 0.352, 0.001269, 0.52x | 0.389, 0.0014, 0.57x | 0.433, 0.001562, 0.64x | estimated (single-thread time x slowdown) |
| 3e+11 | 1.742 | 1.18e-06 | 0.352, 0.00149, 0.61x | 0.389, 0.001644, 0.67x | 0.433, 0.001834, 0.75x | estimated (single-thread time x slowdown) |
| 3.16e+11 | 1.702 | 1.19e-06 | 0.352, 0.001507, 0.61x | 0.389, 0.001663, 0.68x | 0.433, 0.001855, 0.76x | estimated (single-thread time x slowdown) |
| 1e+12 | 1.023 | 1.5e-06 | 0.352, 0.001896, 0.77x | 0.389, 0.002092, 0.85x | 0.433, 0.002334, 0.95x | measured |
| 1.16e+12 | 0.895 | 1.54e-06 | 0.352, 0.001952, 0.79x | 0.389, 0.002153, 0.88x | 0.433, 0.002402, 0.98x | estimated (single-thread time x slowdown) |
| 3e+12 | 0.549 | 1.83e-06 | 0.352, 0.002318, 0.94x | 0.389, 0.002558, 1.04x | 0.433, 0.002853, 1.16x | estimated (single-thread time x slowdown) |
| 3.16e+12 | 0.535 | 1.85e-06 | 0.352, 0.00234, 0.95x | 0.389, 0.002582, 1.05x | 0.433, 0.00288, 1.17x | estimated (single-thread time x slowdown) |
| 1e+13 | 0.301 | 2.25e-06 | 0.301, 0.002433, 0.99x | 0.301, 0.002433, 0.99x | 0.301, 0.002433, 0.99x | measured |
| 1.27e+13 | 0.257 | 2.34e-06 | 0.257, 0.002162, 0.88x | 0.257, 0.002162, 0.88x | 0.257, 0.002162, 0.88x | estimated (single-thread time x slowdown) |
| 3e+13 | 0.164 | 2.68e-06 | 0.164, 0.001578, 0.64x | 0.164, 0.001578, 0.64x | 0.164, 0.001578, 0.64x | estimated (single-thread time x slowdown) |
| 3.16e+13 | 0.159 | 2.7e-06 | 0.159, 0.001552, 0.63x | 0.159, 0.001552, 0.63x | 0.159, 0.001552, 0.63x | estimated (single-thread time x slowdown) |
| 1e+14 | 0.091 | 3.22e-06 | 0.091, 0.00106, 0.43x | 0.091, 0.00106, 0.43x | 0.091, 0.00106, 0.43x | measured |
| 3e+14 | 0.052 | 3.79e-06 | 0.052, 0.0007117, 0.29x | 0.052, 0.0007117, 0.29x | 0.052, 0.0007117, 0.29x | estimated (single-thread time x slowdown) |
| 3.16e+14 | 0.050 | 3.82e-06 | 0.050, 0.0006941, 0.28x | 0.050, 0.0006941, 0.28x | 0.050, 0.0006941, 0.28x | estimated (single-thread time x slowdown) |
| 1e+15 | 0.025 | 4.51e-06 | 0.025, 0.0004005, 0.16x | 0.025, 0.0004005, 0.16x | 0.025, 0.0004005, 0.16x | estimated (single-thread time x slowdown) |
| 3e+15 | 0.010 | 5.25e-06 | 0.010, 0.0001953, 0.08x | 0.010, 0.0001953, 0.08x | 0.010, 0.0001953, 0.08x | estimated (single-thread time x slowdown) |

f = 0.800: best B2 = 7.94e+12, 0.339 curves/s (GPU stage-1 rate 0.352, CPU 0.339), 0.00264 factors/h = 1.07x GPU-only

f = 0.725: best B2 = 6.31e+12, 0.380 curves/s (GPU stage-1 rate 0.389, CPU 0.380), 0.002846 factors/h = 1.16x GPU-only

f = 0.650: best B2 = 5.01e+12, 0.426 curves/s (GPU stage-1 rate 0.433, CPU 0.426), 0.003067 factors/h = 1.25x GPU-only

### c300, B1 = 850e6, 60 digits: GPU-only (stage 1 + GPU stage 2 to B2 = 1.59e+13): 0.1261 curves/s, P = 6.82e-05, 0.03094 factors/h

| B2 (CPU EDS) | CPU curves/s | P(curve) | f=0.80: curves/s, factors/h, vs GPU-only | f=0.725 | f=0.65 | source |
|---|---|---|---|---|---|---|
| 1e+11 | 1.666 | 2.74e-05 | 0.158, 0.01553, 0.50x | 0.174, 0.01713, 0.55x | 0.194, 0.01911, 0.62x | estimated (single-thread time x slowdown) |
| 1.44e+11 | 1.491 | 2.97e-05 | 0.158, 0.01683, 0.54x | 0.174, 0.01857, 0.60x | 0.194, 0.02072, 0.67x | estimated (single-thread time x slowdown) |
| 3e+11 | 1.005 | 3.45e-05 | 0.158, 0.01959, 0.63x | 0.174, 0.02161, 0.70x | 0.194, 0.02411, 0.78x | estimated (single-thread time x slowdown) |
| 3.16e+11 | 0.982 | 3.49e-05 | 0.158, 0.01979, 0.64x | 0.174, 0.02184, 0.71x | 0.194, 0.02436, 0.79x | estimated (single-thread time x slowdown) |
| 1e+12 | 0.594 | 4.33e-05 | 0.158, 0.02458, 0.79x | 0.174, 0.02713, 0.88x | 0.194, 0.03026, 0.98x | measured |
| 1.16e+12 | 0.519 | 4.45e-05 | 0.158, 0.02526, 0.82x | 0.174, 0.02787, 0.90x | 0.194, 0.03109, 1.00x | estimated (single-thread time x slowdown) |
| 3e+12 | 0.321 | 5.24e-05 | 0.158, 0.02971, 0.96x | 0.174, 0.03278, 1.06x | 0.194, 0.03657, 1.18x | estimated (single-thread time x slowdown) |
| 3.16e+12 | 0.313 | 5.28e-05 | 0.158, 0.02997, 0.97x | 0.174, 0.03307, 1.07x | 0.194, 0.03689, 1.19x | estimated (single-thread time x slowdown) |
| 1e+13 | 0.179 | 6.35e-05 | 0.158, 0.03603, 1.16x | 0.174, 0.03975, 1.28x | 0.179, 0.04088, 1.32x | measured |
| 1.27e+13 | 0.146 | 6.59e-05 | 0.146, 0.03467, 1.12x | 0.146, 0.03467, 1.12x | 0.146, 0.03467, 1.12x | estimated (single-thread time x slowdown) |
| 3e+13 | 0.081 | 7.49e-05 | 0.081, 0.02174, 0.70x | 0.081, 0.02174, 0.70x | 0.081, 0.02174, 0.70x | estimated (single-thread time x slowdown) |
| 3.16e+13 | 0.078 | 7.55e-05 | 0.078, 0.02119, 0.69x | 0.078, 0.02119, 0.69x | 0.078, 0.02119, 0.69x | estimated (single-thread time x slowdown) |
| 1e+14 | 0.038 | 8.9e-05 | 0.038, 0.01232, 0.40x | 0.038, 0.01232, 0.40x | 0.038, 0.01232, 0.40x | measured |
| 3e+14 | 0.022 | 0.000104 | 0.022, 0.008069, 0.26x | 0.022, 0.008069, 0.26x | 0.022, 0.008069, 0.26x | estimated (single-thread time x slowdown) |
| 3.16e+14 | 0.021 | 0.000104 | 0.021, 0.007847, 0.25x | 0.021, 0.007847, 0.25x | 0.021, 0.007847, 0.25x | estimated (single-thread time x slowdown) |
| 1e+15 | 0.010 | 0.000121 | 0.010, 0.004247, 0.14x | 0.010, 0.004247, 0.14x | 0.010, 0.004247, 0.14x | estimated (single-thread time x slowdown) |
| 3e+15 | 0.004 | 0.00014 | 0.004, 0.001873, 0.06x | 0.004, 0.001873, 0.06x | 0.004, 0.001873, 0.06x | estimated (single-thread time x slowdown) |

f = 0.800: best B2 = 1e+13, 0.158 curves/s (GPU stage-1 rate 0.158, CPU 0.179), 0.03603 factors/h = 1.16x GPU-only

f = 0.725: best B2 = 1e+13, 0.174 curves/s (GPU stage-1 rate 0.174, CPU 0.179), 0.03975 factors/h = 1.28x GPU-only

f = 0.650: best B2 = 7.94e+12, 0.194 curves/s (GPU stage-1 rate 0.194, CPU 0.201), 0.04278 factors/h = 1.38x GPU-only

### c300, B1 = 850e6, 65 digits: GPU-only (stage 1 + GPU stage 2 to B2 = 1.59e+13): 0.1261 curves/s, P = 1.33e-05, 0.006036 factors/h

| B2 (CPU EDS) | CPU curves/s | P(curve) | f=0.80: curves/s, factors/h, vs GPU-only | f=0.725 | f=0.65 | source |
|---|---|---|---|---|---|---|
| 1e+11 | 1.666 | 5.18e-06 | 0.158, 0.00294, 0.49x | 0.174, 0.003245, 0.54x | 0.194, 0.003619, 0.60x | estimated (single-thread time x slowdown) |
| 1.44e+11 | 1.491 | 5.63e-06 | 0.158, 0.003196, 0.53x | 0.174, 0.003527, 0.58x | 0.194, 0.003933, 0.65x | estimated (single-thread time x slowdown) |
| 3e+11 | 1.005 | 6.58e-06 | 0.158, 0.003737, 0.62x | 0.174, 0.004123, 0.68x | 0.194, 0.004599, 0.76x | estimated (single-thread time x slowdown) |
| 3.16e+11 | 0.982 | 6.66e-06 | 0.158, 0.003777, 0.63x | 0.174, 0.004168, 0.69x | 0.194, 0.004649, 0.77x | estimated (single-thread time x slowdown) |
| 1e+12 | 0.594 | 8.32e-06 | 0.158, 0.004724, 0.78x | 0.174, 0.005213, 0.86x | 0.194, 0.005814, 0.96x | measured |
| 1.16e+12 | 0.519 | 8.56e-06 | 0.158, 0.004858, 0.80x | 0.174, 0.005361, 0.89x | 0.194, 0.005979, 0.99x | estimated (single-thread time x slowdown) |
| 3e+12 | 0.321 | 1.01e-05 | 0.158, 0.005744, 0.95x | 0.174, 0.006338, 1.05x | 0.194, 0.00707, 1.17x | estimated (single-thread time x slowdown) |
| 3.16e+12 | 0.313 | 1.02e-05 | 0.158, 0.005796, 0.96x | 0.174, 0.006396, 1.06x | 0.194, 0.007134, 1.18x | estimated (single-thread time x slowdown) |
| 1e+13 | 0.179 | 1.24e-05 | 0.158, 0.007012, 1.16x | 0.174, 0.007737, 1.28x | 0.179, 0.007955, 1.32x | measured |
| 1.27e+13 | 0.146 | 1.28e-05 | 0.146, 0.006757, 1.12x | 0.146, 0.006757, 1.12x | 0.146, 0.006757, 1.12x | estimated (single-thread time x slowdown) |
| 3e+13 | 0.081 | 1.47e-05 | 0.081, 0.004255, 0.70x | 0.081, 0.004255, 0.70x | 0.081, 0.004255, 0.70x | estimated (single-thread time x slowdown) |
| 3.16e+13 | 0.078 | 1.48e-05 | 0.078, 0.00415, 0.69x | 0.078, 0.00415, 0.69x | 0.078, 0.00415, 0.69x | estimated (single-thread time x slowdown) |
| 1e+14 | 0.038 | 1.75e-05 | 0.038, 0.002428, 0.40x | 0.038, 0.002428, 0.40x | 0.038, 0.002428, 0.40x | measured |
| 3e+14 | 0.022 | 2.05e-05 | 0.022, 0.001599, 0.26x | 0.022, 0.001599, 0.26x | 0.022, 0.001599, 0.26x | estimated (single-thread time x slowdown) |
| 3.16e+14 | 0.021 | 2.07e-05 | 0.021, 0.001556, 0.26x | 0.021, 0.001556, 0.26x | 0.021, 0.001556, 0.26x | estimated (single-thread time x slowdown) |
| 1e+15 | 0.010 | 2.42e-05 | 0.010, 0.0008474, 0.14x | 0.010, 0.0008474, 0.14x | 0.010, 0.0008474, 0.14x | estimated (single-thread time x slowdown) |
| 3e+15 | 0.004 | 2.81e-05 | 0.004, 0.0003761, 0.06x | 0.004, 0.0003761, 0.06x | 0.004, 0.0003761, 0.06x | estimated (single-thread time x slowdown) |

f = 0.800: best B2 = 1e+13, 0.158 curves/s (GPU stage-1 rate 0.158, CPU 0.179), 0.007012 factors/h = 1.16x GPU-only

f = 0.725: best B2 = 1e+13, 0.174 curves/s (GPU stage-1 rate 0.174, CPU 0.179), 0.007737 factors/h = 1.28x GPU-only

f = 0.650: best B2 = 7.94e+12, 0.194 curves/s (GPU stage-1 rate 0.194, CPU 0.201), 0.008315 factors/h = 1.38x GPU-only

### c300, B1 = 850e6, 70 digits: GPU-only (stage 1 + GPU stage 2 to B2 = 1.59e+13): 0.1261 curves/s, P = 2.42e-06, 0.0011 factors/h

| B2 (CPU EDS) | CPU curves/s | P(curve) | f=0.80: curves/s, factors/h, vs GPU-only | f=0.725 | f=0.65 | source |
|---|---|---|---|---|---|---|
| 1e+11 | 1.666 | 9.19e-07 | 0.158, 0.0005216, 0.47x | 0.174, 0.0005755, 0.52x | 0.194, 0.0006419, 0.58x | estimated (single-thread time x slowdown) |
| 1.44e+11 | 1.491 | 1e-06 | 0.158, 0.0005682, 0.52x | 0.174, 0.0006269, 0.57x | 0.194, 0.0006993, 0.64x | estimated (single-thread time x slowdown) |
| 3e+11 | 1.005 | 1.18e-06 | 0.158, 0.0006671, 0.61x | 0.174, 0.0007361, 0.67x | 0.194, 0.0008211, 0.75x | estimated (single-thread time x slowdown) |
| 3.16e+11 | 0.982 | 1.19e-06 | 0.158, 0.0006746, 0.61x | 0.174, 0.0007443, 0.68x | 0.194, 0.0008302, 0.76x | estimated (single-thread time x slowdown) |
| 1e+12 | 0.594 | 1.5e-06 | 0.158, 0.0008488, 0.77x | 0.174, 0.0009366, 0.85x | 0.194, 0.001045, 0.95x | measured |
| 1.16e+12 | 0.519 | 1.54e-06 | 0.158, 0.0008736, 0.79x | 0.174, 0.000964, 0.88x | 0.194, 0.001075, 0.98x | estimated (single-thread time x slowdown) |
| 3e+12 | 0.321 | 1.83e-06 | 0.158, 0.001038, 0.94x | 0.174, 0.001145, 1.04x | 0.194, 0.001277, 1.16x | estimated (single-thread time x slowdown) |
| 3.16e+12 | 0.313 | 1.85e-06 | 0.158, 0.001048, 0.95x | 0.174, 0.001156, 1.05x | 0.194, 0.001289, 1.17x | estimated (single-thread time x slowdown) |
| 1e+13 | 0.179 | 2.25e-06 | 0.158, 0.001274, 1.16x | 0.174, 0.001406, 1.28x | 0.179, 0.001446, 1.31x | measured |
| 1.27e+13 | 0.146 | 2.34e-06 | 0.146, 0.001229, 1.12x | 0.146, 0.001229, 1.12x | 0.146, 0.001229, 1.12x | estimated (single-thread time x slowdown) |
| 3e+13 | 0.081 | 2.68e-06 | 0.081, 0.0007775, 0.71x | 0.081, 0.0007775, 0.71x | 0.081, 0.0007775, 0.71x | estimated (single-thread time x slowdown) |
| 3.16e+13 | 0.078 | 2.7e-06 | 0.078, 0.0007585, 0.69x | 0.078, 0.0007585, 0.69x | 0.078, 0.0007585, 0.69x | estimated (single-thread time x slowdown) |
| 1e+14 | 0.038 | 3.22e-06 | 0.038, 0.0004462, 0.41x | 0.038, 0.0004462, 0.41x | 0.038, 0.0004462, 0.41x | measured |
| 3e+14 | 0.022 | 3.79e-06 | 0.022, 0.0002955, 0.27x | 0.022, 0.0002955, 0.27x | 0.022, 0.0002955, 0.27x | estimated (single-thread time x slowdown) |
| 3.16e+14 | 0.021 | 3.82e-06 | 0.021, 0.0002875, 0.26x | 0.021, 0.0002875, 0.26x | 0.021, 0.0002875, 0.26x | estimated (single-thread time x slowdown) |
| 1e+15 | 0.010 | 4.51e-06 | 0.010, 0.0001575, 0.14x | 0.010, 0.0001575, 0.14x | 0.010, 0.0001575, 0.14x | estimated (single-thread time x slowdown) |
| 3e+15 | 0.004 | 5.25e-06 | 0.004, 7.027e-05, 0.06x | 0.004, 7.027e-05, 0.06x | 0.004, 7.027e-05, 0.06x | estimated (single-thread time x slowdown) |

f = 0.800: best B2 = 1e+13, 0.158 curves/s (GPU stage-1 rate 0.158, CPU 0.179), 0.001274 factors/h = 1.16x GPU-only

f = 0.725: best B2 = 1e+13, 0.174 curves/s (GPU stage-1 rate 0.174, CPU 0.179), 0.001406 factors/h = 1.28x GPU-only

f = 0.650: best B2 = 7.94e+12, 0.194 curves/s (GPU stage-1 rate 0.194, CPU 0.201), 0.00151 factors/h = 1.37x GPU-only
