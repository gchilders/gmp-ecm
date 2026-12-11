### Stage 2, single thread, MEASURED (mprime: init + stage 2 [stage 2 alone]; GMP-ECM/EDS: process wall)

| N | B2 target | program / config | B2 covered | t2 (s) | memory (MB: own report / RSS) | EDS t2 at the same B2 (s) | EDS speed-up |
|---|---|---|---|---|---|---|---|
| 2^683-1 cof. | 1e+11 | mprime 30.19 Memory=12000 (D: 450450, degree-43200 polynomials) | 1.034e+11 | 3.89 [3.24] | 453 / 502 | 1.82 | 2.14x |
| 2^683-1 cof. | 1e+11 | mprime 30.19 Memory=305 (D: 330330, degree-31680 polynomials) | 1.001e+11 | 4.37 [3.93] | 298 / 334 | - | - |
| 2^683-1 cof. | 1e+12 | mprime 30.19 Memory=12000 (D: 930930, degree-86400 polynomials) | 1.026e+12 | 18.06 [16.61] | 952 / 1001 | 5.09 | 3.55x |
| 2^683-1 cof. | 1e+12 | mprime 30.19 Memory=588 (D: 930930, degree-86400 polynomials) | 1.026e+12 | 18.20 [16.85] | 572 / 616 | 5.09 | 3.58x |
| 2^683-1 cof. | 1e+13 | mprime 30.19 Memory=12000 (D: 4594590, degree-414720 polynomials) | 1.006e+13 | 50.62 [42.56] | 5020 / 5218 | 16.76 | 3.02x |
| 2^683-1 cof. | 1e+13 | mprime 30.19 Memory=2173 (D: 4594590, degree-414720 polynomials) | 1.006e+13 | 53.94 [46.35] | 2058 / 2215 | 16.76 | 3.22x |
| 2^1013-1 cof. | 1e+11 | mprime 30.19 Memory=12000 (D: 450450, degree-43200 polynomials) | 1.034e+11 | 3.85 [3.18] | 453 / 501 | 2.83 | 1.36x |
| 2^1013-1 cof. | 1e+11 | mprime 30.19 Memory=403 (D: 450450, degree-43200 polynomials) | 1.034e+11 | 3.90 [3.25] | 382 / 429 | 2.83 | 1.38x |
| 2^1013-1 cof. | 1e+12 | mprime 30.19 Memory=12000 (D: 930930, degree-86400 polynomials) | 1.026e+12 | 18.34 [16.87] | 952 / 1001 | 8.17 | 2.25x |
| 2^1013-1 cof. | 1e+12 | mprime 30.19 Memory=772 (D: 930930, degree-86400 polynomials) | 1.026e+12 | 17.12 [15.77] | 762 / 808 | 8.17 | 2.10x |
| 2^1013-1 cof. | 1e+13 | mprime 30.19 Memory=12000 (D: 4594590, degree-414720 polynomials) | 1.006e+13 | 49.70 [41.52] | 5020 / 5218 | 26.47 | 1.88x |
| 2^1013-1 cof. | 1e+13 | mprime 30.19 Memory=2843 (D: 4594590, degree-414720 polynomials) | 1.006e+13 | 51.28 [43.53] | 2742 / 2909 | 26.47 | 1.94x |
| 2^683-1 cof. | 1e+11 | GMP-ECM -power 1 | 1.443e+11 | 6.67 | - / 379 | 2.03 | 3.29x |
| 2^683-1 cof. | 1e+12 | GMP-ECM -power 1 | 1.164e+12 | 23.33 | - / 720 | 5.81 | 4.02x |
| 2^683-1 cof. | 1e+13 | GMP-ECM -power 1 | 1.271e+13 | 81.49 | - / 2850 | 19.65 | 4.15x |
| 2^683-1 cof. | 1e+11 | GMP-ECM -power 1 -k 1 | 1.94e+11 | 8.78 | - / 670 | 2.28 | 3.85x |
| 2^683-1 cof. | 1e+12 | GMP-ECM -power 1 -k 1 | 3.178e+12 | 41.59 | - / 2649 | 9.54 | 4.36x |
| 2^683-1 cof. | 1e+13 | GMP-ECM -power 1 -k 1 | 1.3e+13 | 89.80 | - / 5374 | 19.56 | 4.59x |
| 2^683-1 cof. | 1e+11 | GMP-ECM -power 1 -k 2 | 3.881e+11 | 11.70 | - / 720 | 3.24 | 3.61x |
| 2^683-1 cof. | 1e+12 | GMP-ECM -power 1 -k 2 | 1.589e+12 | 25.52 | - / 1419 | 6.71 | 3.80x |
| 2^683-1 cof. | 1e+13 | GMP-ECM -power 1 -k 2 | 2.599e+13 | 119.30 | - / 5773 | 29.33 | 4.07x |
| 2^1013-1 cof. | 1e+11 | GMP-ECM -power 1 | 1.443e+11 | 10.73 | - / 510 | 3.24 | 3.31x |
| 2^1013-1 cof. | 1e+12 | GMP-ECM -power 1 | 1.164e+12 | 37.80 | - / 968 | 9.47 | 3.99x |
| 2^1013-1 cof. | 1e+13 | GMP-ECM -power 1 | 1.271e+13 | 131.17 | - / 3830 | 31.03 | 4.23x |
| 2^1013-1 cof. | 1e+11 | GMP-ECM -power 1 -k 1 | 1.94e+11 | 13.90 | - / 899 | 3.69 | 3.77x |
| 2^1013-1 cof. | 1e+12 | GMP-ECM -power 1 -k 1 | 3.178e+12 | 66.44 | - / 3550 | 15.49 | 4.29x |
| 2^1013-1 cof. | 1e+13 | GMP-ECM -power 1 -k 1 | 1.3e+13 | 143.51 | - / 7204 | 31.04 | 4.62x |
| 2^1013-1 cof. | 1e+11 | GMP-ECM -power 1 -k 2 | 3.881e+11 | 18.78 | - / 968 | 5.28 | 3.56x |
| 2^1013-1 cof. | 1e+12 | GMP-ECM -power 1 -k 2 | 1.589e+12 | 40.46 | - / 1907 | 10.96 | 3.69x |
| 2^1013-1 cof. | 1e+13 | GMP-ECM -power 1 -k 2 | 2.599e+13 | 188.56 | - / 7763 | 46.91 | 4.02x |

### Expected time per factor (stage 1 ESTIMATED = each program's measured rate at B1 = 1e6 x B1; P = ecmprob, param-0 smoothness for all three, S = 1)

| N | B1 / digits | best mprime: B2, E[t] | best GMP-ECM (-power 1, k): B2', E[t] | best EDS: B2, E[t] | EDS/mprime | EDS/GMP-ECM |
|---|---|---|---|---|---|---|
| 2^683-1 cof. | 4.3e+07 / 50 | 1.034e+11, 6.19e+05 s | 3.881e+11, 4.059e+05 s | 1.94e+11, 3.761e+05 s | 0.608 | 0.927 |
| 2^683-1 cof. | 1.1e+08 / 55 | 1.026e+12, 3.33e+06 s | 1.589e+12, 2.36e+06 s | 1.589e+12, 2.022e+06 s | 0.607 | 0.857 |
| 2^683-1 cof. | 8.5e+08 / 65 | 1.006e+13, 1.043e+08 s | 2.599e+13, 6.77e+07 s | 2.599e+13, 6.121e+07 s | 0.587 | 0.904 |
| 2^1013-1 cof. | 4.3e+07 / 50 | 1.034e+11, 6.861e+05 s | 3.881e+11, 6.1e+05 s | 1.94e+11, 5.572e+05 s | 0.812 | 0.914 |
| 2^1013-1 cof. | 1.1e+08 / 55 | 1.026e+12, 3.658e+06 s | 1.589e+12, 3.529e+06 s | 1.589e+12, 3e+06 s | 0.820 | 0.850 |
| 2^1013-1 cof. | 8.5e+08 / 65 | 1.006e+13, 1.158e+08 s | 2.599e+13, 1.007e+08 s | 2.599e+13, 9.05e+07 s | 0.782 | 0.899 |

stage-1 rates (us per unit of B1, MEASURED at B1 = 1e6): GMP-ECM -param 0 (base-2 repr.) {683: 0.964, 1013: 1.421}; mprime {683: 1.406, 1013: 1.569}
