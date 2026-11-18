# v1.0 Phase 1a test (1000 examples)

Maps evaluated: `outputs\v1_0\phase1b_ext\maps.pt` (ctx `ctx@10,20,ft-lr0.0001-n20000`, noctx `noctx@8,20,ft-lr0.0001-n20000`)

| arm | n | acc | NLL | R_acc | sender tokens | median s |
|---|---|---|---|---|---|---|
| floor | 1000 | 0.507 | 1.119 | 0.000 | 0.00 | 0.0733 |
| ceiling | 1000 | 0.858 | 0.434 | 1.000 | 0.00 | 0.0875 |
| sender_alone | 1000 | 0.615 | 1.000 | 0.308 | 1.00 | 0.0460 |
| oracle | 1000 | 0.847 | 0.458 | 0.969 | 0.00 | 0.0371 |
| latent_ridge | 1000 | 0.772 | 0.604 | 0.755 | 0.00 | 0.0832 |
| latent_ridge_noctx | 1000 | 0.596 | 0.968 | 0.254 | 0.00 | 0.0825 |
| latent_ridge_shuffled | 1000 | 0.399 | 1.557 | -0.308 | 0.00 | 0.0369 |
| text_answer | 1000 | 0.572 | 1.062 | 0.185 | 1.00 | 0.1200 |
| text_note | 300 | 0.630 | 0.941 | 0.256 | 20.01 | 1.0571 |

## Paired bootstrap (correct)

- latent_ridge_minus_floor (n=1000): +0.265 [+0.232, +0.299]
- latent_ridge_minus_latent_ridge_noctx (n=1000): +0.176 [+0.142, +0.209]
- latent_ridge_shuffled_minus_floor (n=1000): -0.108 [-0.147, -0.070]
- latent_ridge_minus_sender_alone (n=1000): +0.157 [+0.125, +0.190]
- latent_ridge_minus_text_answer (n=1000): +0.200 [+0.167, +0.233]
- latent_ridge_minus_text_note (n=300): +0.110 [+0.050, +0.173]
- oracle_minus_latent_ridge (n=1000): +0.075 [+0.049, +0.103]
- ceiling_minus_floor (n=1000): +0.351 [+0.317, +0.385]
- latent_ridge_minus_reference_latent_ridge (n=1000): +0.027 [+0.004, +0.051]
- latent_ridge_noctx_minus_reference_latent_ridge_noctx (n=1000): +0.012 [-0.014, +0.038]
- latent_minus_noctx_minus_reference (n=1000): +0.015 [-0.016, +0.047]

## Criteria (reported, not enforced)

- latent_ridge_minus_floor_ci_above_zero: True
- latent_ridge_minus_noctx_ci_above_zero: True
- shuffled_minus_floor_ci_not_above_zero: True

Timings: median wall-clock seconds per example for each arm's own extra work, measured under whatever GPU load existed during the run (device: cuda:0)
