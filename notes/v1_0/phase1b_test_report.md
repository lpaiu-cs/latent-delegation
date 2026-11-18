# v1.0 Phase 1a test (1000 examples)

Maps evaluated: `outputs\v1_0\phase1b\maps.pt` (ctx `ctx@10,20,ft-lr0.0001-n6000`, noctx `noctx@8,20,ft-lr0.0001-n6000`)

| arm | n | acc | NLL | R_acc | sender tokens | median s |
|---|---|---|---|---|---|---|
| floor | 1000 | 0.507 | 1.119 | 0.000 | 0.00 | 0.0762 |
| ceiling | 1000 | 0.858 | 0.434 | 1.000 | 0.00 | 0.0973 |
| sender_alone | 1000 | 0.615 | 1.000 | 0.308 | 1.00 | 0.0483 |
| oracle | 1000 | 0.847 | 0.458 | 0.969 | 0.00 | 0.0392 |
| latent_ridge | 1000 | 0.745 | 0.654 | 0.678 | 0.00 | 0.0875 |
| latent_ridge_noctx | 1000 | 0.584 | 0.982 | 0.219 | 0.00 | 0.0876 |
| latent_ridge_shuffled | 1000 | 0.447 | 1.332 | -0.171 | 0.00 | 0.0386 |
| text_answer | 1000 | 0.572 | 1.062 | 0.185 | 1.00 | 0.1270 |
| text_note | 300 | 0.630 | 0.941 | 0.256 | 20.01 | 1.1184 |

## Paired bootstrap (correct)

- latent_ridge_minus_floor (n=1000): +0.238 [+0.203, +0.272]
- latent_ridge_minus_latent_ridge_noctx (n=1000): +0.161 [+0.128, +0.193]
- latent_ridge_shuffled_minus_floor (n=1000): -0.060 [-0.095, -0.026]
- latent_ridge_minus_sender_alone (n=1000): +0.130 [+0.098, +0.162]
- latent_ridge_minus_text_answer (n=1000): +0.173 [+0.142, +0.207]
- latent_ridge_minus_text_note (n=300): +0.103 [+0.040, +0.163]
- oracle_minus_latent_ridge (n=1000): +0.102 [+0.077, +0.128]
- ceiling_minus_floor (n=1000): +0.351 [+0.317, +0.385]
- latent_ridge_minus_reference_latent_ridge (n=1000): +0.092 [+0.063, +0.119]

## Criteria (reported, not enforced)

- latent_ridge_minus_floor_ci_above_zero: True
- latent_ridge_minus_noctx_ci_above_zero: True
- shuffled_minus_floor_ci_not_above_zero: True

Timings: median wall-clock seconds per example for each arm's own extra work, measured under whatever GPU load existed during the run (device: cuda:0)
