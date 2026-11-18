# v1.0 latent channel, test_rest split (403 examples)

Maps evaluated: `outputs\v1_0\phase1f\maps.pt` (ctx `reader@10,20,1f-lr0.0001-n20000`, noctx `reader_control@10,20,1f-lr0.0001-n18000`)

| arm | n | acc | NLL | R_acc | sender tokens | median s |
|---|---|---|---|---|---|---|
| floor | 403 | 0.531 | 1.092 | 0.000 | 0.00 | 0.0631 |
| ceiling | 403 | 0.871 | 0.414 | 1.000 | 0.00 | 0.0783 |
| sender_alone | 403 | 0.578 | 1.038 | 0.139 | 1.00 | 0.0395 |
| oracle | 403 | 0.871 | 0.445 | 1.000 | 0.00 | 0.0316 |
| latent_ridge | 403 | 0.744 | 0.643 | 0.628 | 0.00 | 0.0910 |
| latent_ridge_noctx | 403 | 0.568 | 0.999 | 0.109 | 0.00 | 0.0894 |
| latent_ridge_shuffled | 403 | 0.419 | 1.494 | -0.328 | 0.00 | 0.0320 |
| text_answer | 403 | 0.578 | 1.045 | 0.139 | 1.00 | 0.1075 |
| text_note | 300 | 0.613 | 0.905 | 0.219 | 20.45 | 0.9573 |

## Paired bootstrap (correct)

- latent_ridge_minus_floor (n=403): +0.213 [+0.156, +0.263]
- latent_ridge_minus_latent_ridge_noctx (n=403): +0.176 [+0.119, +0.228]
- latent_ridge_shuffled_minus_floor (n=403): -0.112 [-0.169, -0.057]
- latent_ridge_minus_sender_alone (n=403): +0.166 [+0.112, +0.216]
- latent_ridge_minus_text_answer (n=403): +0.166 [+0.112, +0.221]
- latent_ridge_minus_text_note (n=300): +0.130 [+0.067, +0.197]
- oracle_minus_latent_ridge (n=403): +0.127 [+0.084, +0.171]
- ceiling_minus_floor (n=403): +0.340 [+0.293, +0.387]
- latent_ridge_minus_reference_latent_ridge (n=403): +0.000 [-0.025, +0.022]
- latent_ridge_noctx_minus_reference_latent_ridge_noctx (n=403): -0.002 [-0.040, +0.037]
- latent_minus_noctx_minus_reference (n=403): +0.002 [-0.045, +0.045]

## Criteria (reported, not enforced)

- latent_ridge_minus_floor_ci_above_zero: True
- latent_ridge_minus_noctx_ci_above_zero: True
- shuffled_minus_floor_ci_not_above_zero: True

Timings: median wall-clock seconds per example for each arm's own extra work, measured under whatever GPU load existed during the run (device: cuda:0)
