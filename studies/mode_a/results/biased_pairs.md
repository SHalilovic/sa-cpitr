| fixture | regime realized | on: stop, iterations | off: stop, iterations | Mode A steps tried / accepted | J/J*−1 (C4) or distance (C2), on / off | exact bound / tol, on / off | PDE solves, on / off | without the restart | with the restart |
|---|---|---|---|---|---|---|---|---|---|
| S_c2w_w0_s0 | yes | max_iters, 20 | certification_futile, 15 | 13/0 | 0.0148 / 0.00523 | 13.6 / 5.63 | 5 / 9 | on worse | on worse |
| S_c2w_w0_s1 | no | max_iters, 20 | certified_critical, 12 | 13/0 | 0.00744 / 0.000643 | 12.3 / 0.707 | 5 / 10 | on worse | on worse |
| S_c2w_w0_s2 | no | max_iters, 20 | certification_futile, 13 | 12/0 | 0.00346 / 0.00346 | 5.83 / 5.83 | 5 / 8 | same control | same control |
| S_c2w_w0_s3 | yes | max_iters, 20 | certification_futile, 12 | 13/0 | 0.0102 / 0.00473 | 14.2 / 4.84 | 5 / 7 | on worse | on worse |
| S_c2w_w0_s4 | yes | certification_futile, 17 | certification_futile, 14 | 1/1 | 0.00474 / 0.00632 | 5.69 / 8.16 | 7 / 7 | on better | on better |
| S_c4w_w0_s0 | yes | certification_futile, 19 | certification_futile, 8† | 3/3 | 0.424 / 1.49 | 21.3 / 57.4 | 41 / 26 | on better | on better |
| S_c4w_w0_s1 | yes | max_iters, 20 | certification_futile, 9 | 6/4 | 0.252 / 0.694 | 16.3 / 31.7 | 65 / 26 | on better | on better |
| S_c4w_w0_s2 | yes | certification_futile, 14† | certification_futile, 11† | 4/3 | 0.574 / 2.69 | 42.7 / 55 | 41 / 41 | same control | on better |
| S_c4w_w0_s3 | yes | certification_futile, 15† | certification_futile, 11† | 5/4 | 0.302 / 2.69 | 19.6 / 55 | 53 / 41 | same control | on better |
| S_c4w_w0_s4 | yes | max_iters, 20 | certification_futile, 11 | 13/2 | 0.474 / 2.69 | 25 / 55 | 40 / 40 | on better | on better |
| R_c2w_w1_s0 | no | certified_critical_anchored, 6 | certified_critical_anchored, 6 | 0/0 | 0.000139 / 0.000139 | 0.231 / 0.231 | 3 / 3 | no Mode A entry | no Mode A entry |
| R_c2w_w1_s1 | no | certified_critical_anchored, 5 | certified_critical_anchored, 5 | 0/0 | 0.000149 / 0.000149 | 0.136 / 0.136 | 3 / 3 | no Mode A entry | no Mode A entry |
| R_c2w_w1_s2 | no | certified_critical_anchored, 5 | certified_critical_anchored, 5 | 0/0 | 0.000192 / 0.000192 | 0.166 / 0.166 | 3 / 3 | no Mode A entry | no Mode A entry |
| R_c4w_w1_s0 | no | certification_futile, 15† | certification_futile, 17 | 3/2 | 0.327 / 0.026 | 41.1 / 8.28 | 29 / 17 | on worse | on worse |
| R_c4w_w1_s1 | no | certification_futile, 14 | certification_futile, 14 | 2/2 | 0.201 / 0.114 | 23.1 / 8.81 | 29 / 41 | on worse | on worse |
| R_c4w_w1_s2 | no | max_iters, 20 | certification_futile, 17 | 7/1 | 0.0124 / 0.0121 | 3.03 / 3.14 | 29 / 29 | mixed | mixed |

† run with the futility count restarted after a Mode A entry (data/futility_restart/). The restart leaves the other arms unchanged.
