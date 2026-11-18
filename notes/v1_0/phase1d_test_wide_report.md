# v1.0 latent channel, test split (1000 examples)

Maps evaluated: `outputs\v1_0\phase1d\maps.pt` (ctx `wide@8,8,1d-lr0.0001-n4000`, noctx `control@8,8,1d-lr0.0001-n6000`)

| arm | n | acc | NLL | R_acc | sender tokens | median s |
|---|---|---|---|---|---|---|
| floor | 1000 | 0.507 | 1.119 | 0.000 | 0.00 | 0.1150 |
| ceiling | 1000 | 0.858 | 0.434 | 1.000 | 0.00 | 0.1137 |
| wide_floor | 1000 | 0.501 | 1.150 | -0.017 | 0.00 | 0.1139 |
| oracle_wide | 1000 | 0.823 | 0.500 | 0.900 | 0.00 | 0.0884 |
| latent_ridge | 1000 | 0.894 | 0.309 | 1.103 | 0.00 | 0.1148 |
| latent_ridge_noctx | 1000 | 0.607 | 0.952 | 0.285 | 0.00 | 0.1145 |

## Paired bootstrap (correct)

- latent_ridge_minus_latent_ridge_noctx (n=1000): +0.287 [+0.255, +0.317]
- latent_ridge_minus_floor (n=1000): +0.387 [+0.354, +0.421]
- latent_ridge_minus_wide_floor (n=1000): +0.393 [+0.360, +0.427]
- latent_ridge_noctx_minus_floor (n=1000): +0.100 [+0.069, +0.131]
- wide_floor_minus_floor (n=1000): -0.006 [-0.027, +0.017]
- oracle_wide_minus_latent_ridge (n=1000): -0.071 [-0.091, -0.053]
- ceiling_minus_latent_ridge (n=1000): -0.036 [-0.055, -0.018]

## Criteria (reported, not enforced)

- latent_ridge_minus_floor_ci_above_zero: True
- latent_ridge_minus_noctx_ci_above_zero: True

Timings: median wall-clock seconds per example for each arm's own extra work, measured under whatever GPU load existed during the run (device: cuda:0)
