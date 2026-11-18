# v1.0 latent channel, fresh split (922 examples)

Maps evaluated: `outputs\v1_0\phase1c\maps.pt` (ctx `ctx@10,20,mlp-lr0.0001-n18000`, noctx `noctx@10,20,mlp-lr0.0001-n20000`)

| arm | n | acc | NLL | R_acc | sender tokens | median s |
|---|---|---|---|---|---|---|
| floor | 922 | 0.520 | 1.097 | 0.000 | 0.00 | 0.1169 |
| ceiling | 922 | 0.859 | 0.437 | 1.000 | 0.00 | 0.1389 |
| sender_alone | 922 | 0.610 | 0.987 | 0.265 | 1.00 | 0.0745 |
| oracle | 922 | 0.860 | 0.456 | 1.003 | 0.00 | 0.0597 |
| latent_ridge | 922 | 0.768 | 0.617 | 0.732 | 0.00 | 0.1352 |
| latent_ridge_noctx | 922 | 0.587 | 0.965 | 0.198 | 0.00 | 0.1306 |
| latent_ridge_shuffled | 922 | 0.396 | 1.442 | -0.364 | 0.00 | 0.0606 |
| text_answer | 922 | 0.576 | 1.058 | 0.166 | 1.00 | 0.1978 |
| text_note | 300 | 0.657 | 0.892 | 0.407 | 20.52 | 1.6436 |

## Paired bootstrap (correct)

- latent_ridge_minus_floor (n=922): +0.248 [+0.209, +0.284]
- latent_ridge_minus_latent_ridge_noctx (n=922): +0.181 [+0.146, +0.213]
- latent_ridge_shuffled_minus_floor (n=922): -0.124 [-0.169, -0.085]
- latent_ridge_minus_sender_alone (n=922): +0.158 [+0.124, +0.189]
- latent_ridge_minus_text_answer (n=922): +0.192 [+0.156, +0.225]
- latent_ridge_minus_text_note (n=300): +0.143 [+0.087, +0.203]
- oracle_minus_latent_ridge (n=922): +0.092 [+0.065, +0.121]
- ceiling_minus_floor (n=922): +0.339 [+0.304, +0.374]
- latent_ridge_minus_reference_latent_ridge (n=922): -0.003 [-0.022, +0.014]
- latent_ridge_noctx_minus_reference_latent_ridge_noctx (n=922): -0.002 [-0.029, +0.024]
- latent_minus_noctx_minus_reference (n=922): -0.001 [-0.036, +0.031]

## Criteria (reported, not enforced)

- latent_ridge_minus_floor_ci_above_zero: True
- latent_ridge_minus_noctx_ci_above_zero: True
- shuffled_minus_floor_ci_not_above_zero: True

Timings: median wall-clock seconds per example for each arm's own extra work, measured under whatever GPU load existed during the run (device: cuda:0)
