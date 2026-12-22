| fixture | tol | entry | regime | certified on / off | stop on / off | PDE solves on / off | exact bound / tol at return, on / off | Mode A steps tried / accepted | outcome |
|---|---|---|---|---|---|---|---|---|---|
| A_c2ood_norefine_s0 | 0.0001 | k=4, futility | no | no / no | value dead zone / futile | 3 / 7 | 1.75e+03 / 1.75e+03 | 1 / 0 | same iterates, different stop |
| A_c2ood_norefine_s1 | 0.0001 | k=4, futility | no | no / no | value dead zone / futile | 3 / 7 | 1.74e+03 / 1.74e+03 | 1 / 0 | same iterates, different stop |
| A_c2ood_norefine_s2 | 0.0001 | k=4, futility | no | no / no | value dead zone / futile | 3 / 7 | 1.74e+03 / 1.74e+03 | 1 / 0 | same iterates, different stop |
| A_c2ood_weak_s0 | 0.0001 | none | no | stat. / stat. | certified (anchored) / certified (anchored) | 3 / 3 | 0.435 / 0.435 | 0 / 0 | no Mode A entry |
| A_c2ood_weak_s1 | 0.0001 | none | no | stat. / stat. | certified (anchored) / certified (anchored) | 3 / 3 | 0.0961 / 0.0961 | 0 / 0 | no Mode A entry |
| A_c2ood_weak_s2 | 0.0001 | none | no | stat. / stat. | certified (anchored) / certified (anchored) | 4 / 4 | 0.0631 / 0.0631 | 0 / 0 | no Mode A entry |
| A_c2w_tol2e-5_s0 | 2e-05 | k=7, dead zone | no | gap / gap | gap target / gap target | 3 / 3 | 1.15 / 1.15 | 0 / 0 | same iterates and stop |
| A_c2w_tol2e-5_s1 | 2e-05 | k=6, dead zone | no | gap / gap | gap target / gap target | 3 / 3 | 0.678 / 0.678 | 0 / 0 | same iterates and stop |
| A_c2w_tol2e-5_s2 | 2e-05 | none | no | stat. / stat. | certified (anchored) / certified (anchored) | 3 / 3 | 0.828 / 0.828 | 0 / 0 | no Mode A entry |
| B_c5_s1_tol6.5e-5 | 6.5e-05 | k=5, futility | yes | stat. / no | certified (anchored) / cap | 18 / 35 | 0.978 / 0.978 | 1 / 0 | certification differs |
| B_c5_s3_tol5.65e-5 | 5.65e-05 | k=5, futility | yes | stat. / no | certified (anchored) / cap | 18 / 35 | 0.98 / 0.98 | 1 / 0 | certification differs |
| C_e1_c4w_s0 | 0.0001 | k=14, E1 | yes | no / no | cap / cap | 16 / 29 | 4.09 / 4.09 | 6 / 0 | same iterates and stop |
| C_e1_c4w_s1 | 0.0001 | k=7, futility | no | no / no | cap / cap | 17 / 17 | 6.48 / 7.42 | 1 / 1 | returned control differs |
| C_e1_c4w_s2 | 0.0001 | k=9, E1 | yes | no / no | cap / cap | 29 / 29 | 3.03 / 3.14 | 8 / 1 | returned control differs |
| D_e3_c4w_s0 | 0.0001 | k=12, E3 | yes | no / no | radius collapse / cap | 14 / 15 | 4.09 / 4.09 | 4 / 0 | same iterates, different stop |
| D_e3_c4w_s1 | 0.0001 | k=14, E3 | yes | no / no | cap / cap | 17 / 17 | 11 / 11 | 4 / 1 | iterates differ, same return |
| D_e3_c4w_s2 | 0.0001 | k=14, E3 | yes | no / no | cap / cap | 16 / 16 | 3.14 / 3.14 | 5 / 0 | same iterates and stop |
