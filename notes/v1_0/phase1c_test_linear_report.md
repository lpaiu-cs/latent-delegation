# v1.0 latent channel, test split (1000 examples)

Maps evaluated: `outputs\v1_0\phase1c\maps.pt` (ctx `ctx@10,20,linear-lr0.0001-n20000`, noctx `noctx@10,20,linear-lr0.0001-n10000`)

| arm | n | acc | NLL | R_acc | sender tokens | median s |
|---|---|---|---|---|---|---|
| floor | 1000 | 0.507 | 1.119 | 0.000 | 0.00 | 0.1204 |
| ceiling | 1000 | 0.858 | 0.434 | 1.000 | 0.00 | 0.1438 |
| sender_alone | 1000 | 0.615 | 1.000 | 0.308 | 1.00 | 0.0760 |
| oracle | 1000 | 0.847 | 0.458 | 0.969 | 0.00 | 0.0618 |
| latent_ridge | 1000 | 0.768 | 0.609 | 0.744 | 0.00 | 0.1390 |
| latent_ridge_noctx | 1000 | 0.573 | 0.991 | 0.188 | 0.00 | 0.1372 |
| latent_ridge_shuffled | 1000 | 0.393 | 1.560 | -0.325 | 0.00 | 0.0623 |
| text_answer | 1000 | 0.572 | 1.062 | 0.185 | 1.00 | 0.2012 |
| text_note | 300 | 0.630 | 0.941 | 0.256 | 20.01 | 1.7847 |

## Paired bootstrap (correct)

- latent_ridge_minus_floor (n=1000): +0.261 [+0.227, +0.294]
- latent_ridge_minus_latent_ridge_noctx (n=1000): +0.195 [+0.162, +0.230]
- latent_ridge_shuffled_minus_floor (n=1000): -0.114 [-0.154, -0.075]
- latent_ridge_minus_sender_alone (n=1000): +0.153 [+0.123, +0.186]
- latent_ridge_minus_text_answer (n=1000): +0.196 [+0.165, +0.232]
- latent_ridge_minus_text_note (n=300): +0.107 [+0.043, +0.170]
- oracle_minus_latent_ridge (n=1000): +0.079 [+0.053, +0.105]
- ceiling_minus_floor (n=1000): +0.351 [+0.317, +0.385]

## Criteria (reported, not enforced)

- latent_ridge_minus_floor_ci_above_zero: True
- latent_ridge_minus_noctx_ci_above_zero: True
- shuffled_minus_floor_ci_not_above_zero: True

Timings: median wall-clock seconds per example for each arm's own extra work, measured under whatever GPU load existed during the run (device: cuda:0)
