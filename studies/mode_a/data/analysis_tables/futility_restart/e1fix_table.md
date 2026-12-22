| fixture | arm | earlier: stop, iterations | rerun: stop, iterations | Mode A steps tried / accepted, earlier / rerun | PDE solves, earlier / rerun | exact bound / tol, earlier / rerun | J/J*−1 or distance, earlier / rerun |
|---|---|---|---|---|---|---|---|
| A_c2ood_norefine_s2 | off | certification_futile, 8 | certification_futile, 8 | 0/0 / 0/0 | 7 / 7 | 1.74e+03 / 1.74e+03 | 1.26 / 1.26 |
| C_e1_c4w_s0 | off | max_iters, 20 | max_iters, 20 | 0/0 / 0/0 | 29 / 29 | 4.09 / 4.09 | 0.0174 / 0.0174 |
| R_c4w_w1_s0 | on | certification_futile, 12 | certification_futile, 15 | 2/1 / 3/2 | 29 / 29 | 41.1 / 41.1 | 0.327 / 0.327 |
| S_c4w_w0_s0 | off | certification_futile, 6 | certification_futile, 8 | 0/0 / 0/0 | 26 / 26 | 57.4 / 57.4 | 1.49 / 1.49 |
| S_c4w_w0_s2 | on | certification_futile, 2 | certification_futile, 14 | 0/0 / 4/3 | 14 / 41 | 55 / 42.7 | 2.69 / 0.574 |
| S_c4w_w0_s2 | off | certification_futile, 9 | certification_futile, 11 | 0/0 / 0/0 | 41 / 41 | 55 / 55 | 2.69 / 2.69 |
| S_c4w_w0_s3 | on | certification_futile, 2 | certification_futile, 15 | 0/0 / 5/4 | 14 / 53 | 55 / 19.6 | 2.69 / 0.302 |
| S_c4w_w0_s3 | off | certification_futile, 4 | certification_futile, 11 | 0/0 / 0/0 | 28 / 41 | 55 / 55 | 2.69 / 2.69 |
| fork1_bad_c5_s1 | off | certification_futile, 18 | max_iters, 20 | 0/0 / 0/0 | 53 / 53 | 49.4 / 49.4 | 0.0861 / 0.0861 |

| fixture | case | rerun arms | on vs off before the fix | on vs off with the fix |
|---|---|---|---|---|
| A_c2ood_norefine_s2 | case2 | off | same control | same control |
| C_e1_c4w_s0 | case4 | off | same control | same control |
| R_c4w_w1_s0 | case4 | on | on worse | on worse |
| S_c4w_w0_s0 | case4 | off | on better | on better |
| S_c4w_w0_s2 | case4 | on;off | same control | on better |
| S_c4w_w0_s3 | case4 | on;off | same control | on better |
| fork1_bad_c5_s1 | case5 | off | same control | same control |
