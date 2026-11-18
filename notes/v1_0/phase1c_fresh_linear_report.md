# v1.0 latent channel, fresh split (922 examples)

Maps evaluated: `outputs\v1_0\phase1c\maps.pt` (ctx `ctx@10,20,linear-lr0.0001-n20000`, noctx `noctx@10,20,linear-lr0.0001-n10000`)

| arm | n | acc | NLL | R_acc | sender tokens | median s |
|---|---|---|---|---|---|---|
| floor | 922 | 0.520 | 1.097 | 0.000 | 0.00 | 0.1266 |
| ceiling | 922 | 0.859 | 0.437 | 1.000 | 0.00 | 0.1464 |
| sender_alone | 922 | 0.610 | 0.987 | 0.265 | 1.00 | 0.0761 |
| oracle | 922 | 0.860 | 0.456 | 1.003 | 0.00 | 0.0620 |
| latent_ridge | 922 | 0.771 | 0.620 | 0.741 | 0.00 | 0.1385 |
| latent_ridge_noctx | 922 | 0.589 | 0.968 | 0.204 | 0.00 | 0.1389 |
| latent_ridge_shuffled | 922 | 0.409 | 1.448 | -0.326 | 0.00 | 0.0619 |
| text_answer | 922 | 0.576 | 1.058 | 0.166 | 1.00 | 0.1968 |
| text_note | 300 | 0.657 | 0.892 | 0.407 | 20.52 | 1.7137 |

## Paired bootstrap (correct)

- latent_ridge_minus_floor (n=922): +0.252 [+0.214, +0.286]
- latent_ridge_minus_latent_ridge_noctx (n=922): +0.182 [+0.150, +0.214]
- latent_ridge_shuffled_minus_floor (n=922): -0.111 [-0.154, -0.074]
- latent_ridge_minus_sender_alone (n=922): +0.162 [+0.128, +0.193]
- latent_ridge_minus_text_answer (n=922): +0.195 [+0.159, +0.230]
- latent_ridge_minus_text_note (n=300): +0.143 [+0.087, +0.207]
- oracle_minus_latent_ridge (n=922): +0.089 [+0.062, +0.117]
- ceiling_minus_floor (n=922): +0.339 [+0.304, +0.374]

## Criteria (reported, not enforced)

- latent_ridge_minus_floor_ci_above_zero: True
- latent_ridge_minus_noctx_ci_above_zero: True
- shuffled_minus_floor_ci_not_above_zero: True

Timings: median wall-clock seconds per example for each arm's own extra work, measured under whatever GPU load existed during the run (device: cuda:0)
