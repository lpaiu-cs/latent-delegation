# v1.0 latent channel, fresh split (922 examples)

Maps evaluated: `outputs\v1_0\phase1d\maps.pt` (ctx `wide@8,8,1d-lr0.0001-n4000`, noctx `control@8,8,1d-lr0.0001-n6000`)

| arm | n | acc | NLL | R_acc | sender tokens | median s |
|---|---|---|---|---|---|---|
| floor | 922 | 0.520 | 1.097 | 0.000 | 0.00 | 0.1038 |
| ceiling | 922 | 0.859 | 0.437 | 1.000 | 0.00 | 0.1036 |
| wide_floor | 922 | 0.516 | 1.137 | -0.010 | 0.00 | 0.1034 |
| oracle_wide | 922 | 0.839 | 0.486 | 0.942 | 0.00 | 0.0806 |
| latent_ridge | 922 | 0.897 | 0.313 | 1.112 | 0.00 | 0.1041 |
| latent_ridge_noctx | 922 | 0.601 | 0.965 | 0.240 | 0.00 | 0.1037 |

## Paired bootstrap (correct)

- latent_ridge_minus_latent_ridge_noctx (n=922): +0.296 [+0.262, +0.329]
- latent_ridge_minus_floor (n=922): +0.377 [+0.342, +0.412]
- latent_ridge_minus_wide_floor (n=922): +0.381 [+0.345, +0.416]
- latent_ridge_noctx_minus_floor (n=922): +0.081 [+0.048, +0.112]
- wide_floor_minus_floor (n=922): -0.003 [-0.028, +0.017]
- oracle_wide_minus_latent_ridge (n=922): -0.057 [-0.079, -0.036]
- ceiling_minus_latent_ridge (n=922): -0.038 [-0.059, -0.018]
- latent_ridge_minus_reference_latent_ridge (n=922): +0.126 [+0.102, +0.153]
- latent_ridge_noctx_minus_reference_latent_ridge_noctx (n=922): +0.012 [-0.018, +0.039]
- latent_minus_noctx_minus_reference (n=922): +0.114 [+0.079, +0.154]

## Criteria (reported, not enforced)

- latent_ridge_minus_floor_ci_above_zero: True
- latent_ridge_minus_noctx_ci_above_zero: True

Timings: median wall-clock seconds per example for each arm's own extra work, measured under whatever GPU load existed during the run (device: cuda:0)
