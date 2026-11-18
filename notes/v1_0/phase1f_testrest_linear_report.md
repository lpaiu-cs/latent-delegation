# v1.0 latent channel, test_rest split (403 examples)

Maps evaluated: `outputs\v1_0\phase1f\maps.pt` (ctx `linear@10,20,1f-lr0.0001-n20000`, noctx `linear_control@10,20,1f-lr0.0001-n20000`)

| arm | n | acc | NLL | R_acc | sender tokens | median s |
|---|---|---|---|---|---|---|
| floor | 403 | 0.531 | 1.092 | 0.000 | 0.00 | 0.0593 |
| ceiling | 403 | 0.871 | 0.414 | 1.000 | 0.00 | 0.0768 |
| sender_alone | 403 | 0.578 | 1.038 | 0.139 | 1.00 | 0.0366 |
| oracle | 403 | 0.871 | 0.445 | 1.000 | 0.00 | 0.0306 |
| latent_ridge | 403 | 0.744 | 0.653 | 0.628 | 0.00 | 0.0692 |
| latent_ridge_noctx | 403 | 0.571 | 0.991 | 0.117 | 0.00 | 0.0675 |
| latent_ridge_shuffled | 403 | 0.417 | 1.481 | -0.336 | 0.00 | 0.0301 |
| text_answer | 403 | 0.578 | 1.045 | 0.139 | 1.00 | 0.0992 |
| text_note | 300 | 0.613 | 0.905 | 0.219 | 20.45 | 0.8721 |

## Paired bootstrap (correct)

- latent_ridge_minus_floor (n=403): +0.213 [+0.156, +0.263]
- latent_ridge_minus_latent_ridge_noctx (n=403): +0.174 [+0.124, +0.221]
- latent_ridge_shuffled_minus_floor (n=403): -0.114 [-0.171, -0.060]
- latent_ridge_minus_sender_alone (n=403): +0.166 [+0.112, +0.218]
- latent_ridge_minus_text_answer (n=403): +0.166 [+0.114, +0.218]
- latent_ridge_minus_text_note (n=300): +0.127 [+0.063, +0.193]
- oracle_minus_latent_ridge (n=403): +0.127 [+0.087, +0.166]
- ceiling_minus_floor (n=403): +0.340 [+0.293, +0.387]

## Criteria (reported, not enforced)

- latent_ridge_minus_floor_ci_above_zero: True
- latent_ridge_minus_noctx_ci_above_zero: True
- shuffled_minus_floor_ci_not_above_zero: True

Timings: median wall-clock seconds per example for each arm's own extra work, measured under whatever GPU load existed during the run (device: cuda:0)
