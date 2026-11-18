# v1.0 latent channel, fresh split (922 examples)

Maps evaluated: `outputs\v1_0\phase1f\maps.pt` (ctx `linear@10,20,1f-lr0.0001-n20000`, noctx `linear_control@10,20,1f-lr0.0001-n20000`)

| arm | n | acc | NLL | R_acc | sender tokens | median s |
|---|---|---|---|---|---|---|
| floor | 922 | 0.520 | 1.097 | 0.000 | 0.00 | 0.0579 |
| ceiling | 922 | 0.859 | 0.437 | 1.000 | 0.00 | 0.0759 |
| sender_alone | 922 | 0.610 | 0.987 | 0.265 | 1.00 | 0.0361 |
| oracle | 922 | 0.860 | 0.456 | 1.003 | 0.00 | 0.0296 |
| latent_ridge | 922 | 0.765 | 0.626 | 0.722 | 0.00 | 0.0662 |
| latent_ridge_noctx | 922 | 0.591 | 0.944 | 0.211 | 0.00 | 0.0649 |
| latent_ridge_shuffled | 922 | 0.423 | 1.455 | -0.284 | 0.00 | 0.0294 |
| text_answer | 922 | 0.576 | 1.058 | 0.166 | 1.00 | 0.0958 |
| text_note | 300 | 0.657 | 0.892 | 0.407 | 20.52 | 0.8615 |

## Paired bootstrap (correct)

- latent_ridge_minus_floor (n=922): +0.245 [+0.207, +0.283]
- latent_ridge_minus_latent_ridge_noctx (n=922): +0.174 [+0.144, +0.205]
- latent_ridge_shuffled_minus_floor (n=922): -0.097 [-0.138, -0.056]
- latent_ridge_minus_sender_alone (n=922): +0.155 [+0.120, +0.188]
- latent_ridge_minus_text_answer (n=922): +0.189 [+0.153, +0.223]
- latent_ridge_minus_text_note (n=300): +0.140 [+0.083, +0.203]
- oracle_minus_latent_ridge (n=922): +0.095 [+0.069, +0.124]
- ceiling_minus_floor (n=922): +0.339 [+0.304, +0.374]
- latent_ridge_minus_reference_latent_ridge (n=922): -0.007 [-0.018, +0.005]
- latent_ridge_noctx_minus_reference_latent_ridge_noctx (n=922): +0.002 [-0.025, +0.026]
- latent_minus_noctx_minus_reference (n=922): -0.009 [-0.036, +0.021]

## Criteria (reported, not enforced)

- latent_ridge_minus_floor_ci_above_zero: True
- latent_ridge_minus_noctx_ci_above_zero: True
- shuffled_minus_floor_ci_not_above_zero: True

Timings: median wall-clock seconds per example for each arm's own extra work, measured under whatever GPU load existed during the run (device: cuda:0)
