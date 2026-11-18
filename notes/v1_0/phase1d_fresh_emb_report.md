# v1.0 latent channel, fresh split (922 examples)

Maps evaluated: `outputs\v1_0\phase1d\maps.pt` (ctx `emb@-1,8,1d-lr0.0001-n6000`, noctx `control@8,8,1d-lr0.0001-n6000`)

| arm | n | acc | NLL | R_acc | sender tokens | median s |
|---|---|---|---|---|---|---|
| floor | 922 | 0.520 | 1.097 | 0.000 | 0.00 | 0.1013 |
| ceiling | 922 | 0.859 | 0.437 | 1.000 | 0.00 | 0.1019 |
| wide_floor | 922 | 0.516 | 1.137 | -0.010 | 0.00 | 0.1014 |
| oracle_wide | 922 | 0.839 | 0.486 | 0.942 | 0.00 | 0.0794 |
| latent_ridge | 922 | 0.869 | 0.391 | 1.029 | 0.00 | 0.0804 |
| latent_ridge_noctx | 922 | 0.601 | 0.965 | 0.240 | 0.00 | 0.1023 |

## Paired bootstrap (correct)

- latent_ridge_minus_latent_ridge_noctx (n=922): +0.268 [+0.233, +0.302]
- latent_ridge_minus_floor (n=922): +0.349 [+0.311, +0.384]
- latent_ridge_minus_wide_floor (n=922): +0.352 [+0.317, +0.388]
- latent_ridge_noctx_minus_floor (n=922): +0.081 [+0.048, +0.112]
- wide_floor_minus_floor (n=922): -0.003 [-0.028, +0.017]
- oracle_wide_minus_latent_ridge (n=922): -0.029 [-0.052, -0.005]
- ceiling_minus_latent_ridge (n=922): -0.010 [-0.030, +0.013]
- latent_ridge_minus_reference_latent_ridge (n=922): -0.028 [-0.044, -0.013]
- latent_ridge_noctx_minus_reference_latent_ridge_noctx (n=922): +0.000 [+0.000, +0.000]
- latent_minus_noctx_minus_reference (n=922): -0.028 [-0.044, -0.013]

## Criteria (reported, not enforced)

- latent_ridge_minus_floor_ci_above_zero: True
- latent_ridge_minus_noctx_ci_above_zero: True

Timings: median wall-clock seconds per example for each arm's own extra work, measured under whatever GPU load existed during the run (device: cuda:0)
