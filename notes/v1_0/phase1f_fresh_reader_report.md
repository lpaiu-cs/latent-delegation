# v1.0 latent channel, fresh split (922 examples)

Maps evaluated: `outputs\v1_0\phase1f\maps.pt` (ctx `reader@10,20,1f-lr0.0001-n20000`, noctx `reader_control@10,20,1f-lr0.0001-n18000`)

| arm | n | acc | NLL | R_acc | sender tokens | median s |
|---|---|---|---|---|---|---|
| floor | 922 | 0.520 | 1.097 | 0.000 | 0.00 | 0.0581 |
| ceiling | 922 | 0.859 | 0.437 | 1.000 | 0.00 | 0.0759 |
| sender_alone | 922 | 0.610 | 0.987 | 0.265 | 1.00 | 0.0363 |
| oracle | 922 | 0.860 | 0.456 | 1.003 | 0.00 | 0.0294 |
| latent_ridge | 922 | 0.769 | 0.615 | 0.735 | 0.00 | 0.0821 |
| latent_ridge_noctx | 922 | 0.606 | 0.961 | 0.256 | 0.00 | 0.0800 |
| latent_ridge_shuffled | 922 | 0.420 | 1.457 | -0.294 | 0.00 | 0.0299 |
| text_answer | 922 | 0.576 | 1.058 | 0.166 | 1.00 | 0.0964 |
| text_note | 300 | 0.657 | 0.892 | 0.407 | 20.52 | 0.8476 |

## Paired bootstrap (correct)

- latent_ridge_minus_floor (n=922): +0.249 [+0.210, +0.286]
- latent_ridge_minus_latent_ridge_noctx (n=922): +0.163 [+0.129, +0.196]
- latent_ridge_shuffled_minus_floor (n=922): -0.100 [-0.141, -0.062]
- latent_ridge_minus_sender_alone (n=922): +0.159 [+0.126, +0.192]
- latent_ridge_minus_text_answer (n=922): +0.193 [+0.159, +0.226]
- latent_ridge_minus_text_note (n=300): +0.150 [+0.097, +0.213]
- oracle_minus_latent_ridge (n=922): +0.091 [+0.065, +0.118]
- ceiling_minus_floor (n=922): +0.339 [+0.304, +0.374]
- latent_ridge_minus_reference_latent_ridge (n=922): +0.004 [-0.008, +0.016]
- latent_ridge_noctx_minus_reference_latent_ridge_noctx (n=922): +0.015 [-0.009, +0.041]
- latent_minus_noctx_minus_reference (n=922): -0.011 [-0.041, +0.015]

## Criteria (reported, not enforced)

- latent_ridge_minus_floor_ci_above_zero: True
- latent_ridge_minus_noctx_ci_above_zero: True
- shuffled_minus_floor_ci_not_above_zero: True

Timings: median wall-clock seconds per example for each arm's own extra work, measured under whatever GPU load existed during the run (device: cuda:0)
