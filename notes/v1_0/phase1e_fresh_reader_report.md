# v1.0 latent channel, fresh split (922 examples)

Maps evaluated: `outputs\v1_0\phase1e\maps.pt` (ctx `reader@10,20,1e-lr0.0001-n20000`, noctx `control@10,20,1e-lr0.0001-n18000`)

| arm | n | acc | NLL | R_acc | sender tokens | median s |
|---|---|---|---|---|---|---|
| floor | 922 | 0.520 | 1.097 | 0.000 | 0.00 | 0.0577 |
| ceiling | 922 | 0.859 | 0.437 | 1.000 | 0.00 | 0.0770 |
| sender_alone | 922 | 0.610 | 0.987 | 0.265 | 1.00 | 0.0362 |
| oracle | 922 | 0.860 | 0.456 | 1.003 | 0.00 | 0.0293 |
| latent_ridge | 922 | 0.766 | 0.627 | 0.725 | 0.00 | 0.0800 |
| latent_ridge_noctx | 922 | 0.592 | 0.968 | 0.214 | 0.00 | 0.0785 |
| latent_ridge_shuffled | 922 | 0.432 | 1.483 | -0.259 | 0.00 | 0.0297 |
| text_answer | 922 | 0.576 | 1.058 | 0.166 | 1.00 | 0.0954 |
| text_note | 300 | 0.657 | 0.892 | 0.407 | 20.52 | 0.8677 |

## Paired bootstrap (correct)

- latent_ridge_minus_floor (n=922): +0.246 [+0.208, +0.282]
- latent_ridge_minus_latent_ridge_noctx (n=922): +0.174 [+0.141, +0.207]
- latent_ridge_shuffled_minus_floor (n=922): -0.088 [-0.131, -0.048]
- latent_ridge_minus_sender_alone (n=922): +0.156 [+0.121, +0.187]
- latent_ridge_minus_text_answer (n=922): +0.190 [+0.156, +0.223]
- latent_ridge_minus_text_note (n=300): +0.150 [+0.090, +0.213]
- oracle_minus_latent_ridge (n=922): +0.094 [+0.066, +0.123]
- ceiling_minus_floor (n=922): +0.339 [+0.304, +0.374]
- latent_ridge_minus_reference_latent_ridge (n=922): -0.005 [-0.018, +0.009]
- latent_ridge_noctx_minus_reference_latent_ridge_noctx (n=922): +0.003 [-0.023, +0.029]
- latent_minus_noctx_minus_reference (n=922): -0.009 [-0.036, +0.020]

## Criteria (reported, not enforced)

- latent_ridge_minus_floor_ci_above_zero: True
- latent_ridge_minus_noctx_ci_above_zero: True
- shuffled_minus_floor_ci_not_above_zero: True

Timings: median wall-clock seconds per example for each arm's own extra work, measured under whatever GPU load existed during the run (device: cuda:0)
