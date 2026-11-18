# v1.0 latent channel, fresh split (922 examples)

Maps evaluated: `outputs\v1_0\phase1c\maps.pt` (ctx `ctx@10+16+22,20,multi_layer-lr3.333e-05-n20000`, noctx `noctx@10+16+22,20,multi_layer-lr3.333e-05-n14000`)

| arm | n | acc | NLL | R_acc | sender tokens | median s |
|---|---|---|---|---|---|---|
| floor | 922 | 0.520 | 1.097 | 0.000 | 0.00 | 0.1213 |
| ceiling | 922 | 0.859 | 0.437 | 1.000 | 0.00 | 0.1435 |
| sender_alone | 922 | 0.610 | 0.987 | 0.265 | 1.00 | 0.0730 |
| oracle | 922 | 0.860 | 0.456 | 1.003 | 0.00 | 0.0600 |
| latent_ridge | 922 | 0.791 | 0.551 | 0.799 | 0.00 | 0.1330 |
| latent_ridge_noctx | 922 | 0.586 | 0.982 | 0.195 | 0.00 | 0.1312 |
| latent_ridge_shuffled | 922 | 0.398 | 1.610 | -0.358 | 0.00 | 0.0595 |
| text_answer | 922 | 0.576 | 1.058 | 0.166 | 1.00 | 0.1924 |
| text_note | 300 | 0.657 | 0.892 | 0.407 | 20.52 | 1.5970 |

## Paired bootstrap (correct)

- latent_ridge_minus_floor (n=922): +0.271 [+0.233, +0.307]
- latent_ridge_minus_latent_ridge_noctx (n=922): +0.205 [+0.172, +0.235]
- latent_ridge_shuffled_minus_floor (n=922): -0.121 [-0.163, -0.082]
- latent_ridge_minus_sender_alone (n=922): +0.181 [+0.148, +0.210]
- latent_ridge_minus_text_answer (n=922): +0.215 [+0.180, +0.246]
- latent_ridge_minus_text_note (n=300): +0.150 [+0.093, +0.210]
- oracle_minus_latent_ridge (n=922): +0.069 [+0.046, +0.097]
- ceiling_minus_floor (n=922): +0.339 [+0.304, +0.374]
- latent_ridge_minus_reference_latent_ridge (n=922): +0.020 [+0.000, +0.039]
- latent_ridge_noctx_minus_reference_latent_ridge_noctx (n=922): -0.003 [-0.026, +0.021]
- latent_minus_noctx_minus_reference (n=922): +0.023 [-0.007, +0.054]

## Criteria (reported, not enforced)

- latent_ridge_minus_floor_ci_above_zero: True
- latent_ridge_minus_noctx_ci_above_zero: True
- shuffled_minus_floor_ci_not_above_zero: True

Timings: median wall-clock seconds per example for each arm's own extra work, measured under whatever GPU load existed during the run (device: cuda:0)
