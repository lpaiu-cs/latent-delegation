# v1.0 latent channel, test split (1000 examples)

Maps evaluated: `outputs\v1_0\phase1c\maps.pt` (ctx `ctx@10,20,mlp-lr0.0001-n18000`, noctx `noctx@10,20,mlp-lr0.0001-n20000`)

| arm | n | acc | NLL | R_acc | sender tokens | median s |
|---|---|---|---|---|---|---|
| floor | 1000 | 0.507 | 1.119 | 0.000 | 0.00 | 0.1194 |
| ceiling | 1000 | 0.858 | 0.434 | 1.000 | 0.00 | 0.1360 |
| sender_alone | 1000 | 0.615 | 1.000 | 0.308 | 1.00 | 0.0715 |
| oracle | 1000 | 0.847 | 0.458 | 0.969 | 0.00 | 0.0584 |
| latent_ridge | 1000 | 0.769 | 0.601 | 0.746 | 0.00 | 0.1313 |
| latent_ridge_noctx | 1000 | 0.586 | 0.970 | 0.225 | 0.00 | 0.1282 |
| latent_ridge_shuffled | 1000 | 0.380 | 1.535 | -0.362 | 0.00 | 0.0576 |
| text_answer | 1000 | 0.572 | 1.062 | 0.185 | 1.00 | 0.1876 |
| text_note | 300 | 0.630 | 0.941 | 0.256 | 20.01 | 1.6386 |

## Paired bootstrap (correct)

- latent_ridge_minus_floor (n=1000): +0.262 [+0.230, +0.296]
- latent_ridge_minus_latent_ridge_noctx (n=1000): +0.183 [+0.150, +0.215]
- latent_ridge_shuffled_minus_floor (n=1000): -0.127 [-0.167, -0.091]
- latent_ridge_minus_sender_alone (n=1000): +0.154 [+0.123, +0.189]
- latent_ridge_minus_text_answer (n=1000): +0.197 [+0.164, +0.230]
- latent_ridge_minus_text_note (n=300): +0.103 [+0.047, +0.163]
- oracle_minus_latent_ridge (n=1000): +0.078 [+0.051, +0.106]
- ceiling_minus_floor (n=1000): +0.351 [+0.317, +0.385]
- latent_ridge_minus_reference_latent_ridge (n=1000): +0.001 [-0.020, +0.022]
- latent_ridge_noctx_minus_reference_latent_ridge_noctx (n=1000): +0.013 [-0.011, +0.038]
- latent_minus_noctx_minus_reference (n=1000): -0.012 [-0.044, +0.020]

## Criteria (reported, not enforced)

- latent_ridge_minus_floor_ci_above_zero: True
- latent_ridge_minus_noctx_ci_above_zero: True
- shuffled_minus_floor_ci_not_above_zero: True

Timings: median wall-clock seconds per example for each arm's own extra work, measured under whatever GPU load existed during the run (device: cuda:0)
