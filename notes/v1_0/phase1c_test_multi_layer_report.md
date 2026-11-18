# v1.0 latent channel, test split (1000 examples)

Maps evaluated: `outputs\v1_0\phase1c\maps.pt` (ctx `ctx@10+16+22,20,multi_layer-lr3.333e-05-n20000`, noctx `noctx@10+16+22,20,multi_layer-lr3.333e-05-n14000`)

| arm | n | acc | NLL | R_acc | sender tokens | median s |
|---|---|---|---|---|---|---|
| floor | 1000 | 0.507 | 1.119 | 0.000 | 0.00 | 0.1188 |
| ceiling | 1000 | 0.858 | 0.434 | 1.000 | 0.00 | 0.1424 |
| sender_alone | 1000 | 0.615 | 1.000 | 0.308 | 1.00 | 0.0758 |
| oracle | 1000 | 0.847 | 0.458 | 0.969 | 0.00 | 0.0613 |
| latent_ridge | 1000 | 0.800 | 0.546 | 0.835 | 0.00 | 0.1388 |
| latent_ridge_noctx | 1000 | 0.599 | 0.967 | 0.262 | 0.00 | 0.1354 |
| latent_ridge_shuffled | 1000 | 0.389 | 1.683 | -0.336 | 0.00 | 0.0611 |
| text_answer | 1000 | 0.572 | 1.062 | 0.185 | 1.00 | 0.1980 |
| text_note | 300 | 0.630 | 0.941 | 0.256 | 20.01 | 1.7393 |

## Paired bootstrap (correct)

- latent_ridge_minus_floor (n=1000): +0.293 [+0.257, +0.326]
- latent_ridge_minus_latent_ridge_noctx (n=1000): +0.201 [+0.170, +0.234]
- latent_ridge_shuffled_minus_floor (n=1000): -0.118 [-0.158, -0.079]
- latent_ridge_minus_sender_alone (n=1000): +0.185 [+0.155, +0.217]
- latent_ridge_minus_text_answer (n=1000): +0.228 [+0.194, +0.263]
- latent_ridge_minus_text_note (n=300): +0.143 [+0.083, +0.207]
- oracle_minus_latent_ridge (n=1000): +0.047 [+0.022, +0.074]
- ceiling_minus_floor (n=1000): +0.351 [+0.317, +0.385]
- latent_ridge_minus_reference_latent_ridge (n=1000): +0.032 [+0.011, +0.050]
- latent_ridge_noctx_minus_reference_latent_ridge_noctx (n=1000): +0.026 [+0.001, +0.050]
- latent_minus_noctx_minus_reference (n=1000): +0.006 [-0.027, +0.036]

## Criteria (reported, not enforced)

- latent_ridge_minus_floor_ci_above_zero: True
- latent_ridge_minus_noctx_ci_above_zero: True
- shuffled_minus_floor_ci_not_above_zero: True

Timings: median wall-clock seconds per example for each arm's own extra work, measured under whatever GPU load existed during the run (device: cuda:0)
