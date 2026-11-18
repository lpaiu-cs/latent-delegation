# v1.0 latent channel, test split (1000 examples)

Maps evaluated: `outputs\v1_0\phase1e\maps.pt` (ctx `reader@10,20,1e-lr0.0001-n20000`, noctx `control@10,20,1e-lr0.0001-n18000`)

| arm | n | acc | NLL | R_acc | sender tokens | median s |
|---|---|---|---|---|---|---|
| floor | 1000 | 0.507 | 1.119 | 0.000 | 0.00 | 0.0580 |
| ceiling | 1000 | 0.858 | 0.434 | 1.000 | 0.00 | 0.0773 |
| sender_alone | 1000 | 0.615 | 1.000 | 0.308 | 1.00 | 0.0364 |
| oracle | 1000 | 0.847 | 0.458 | 0.969 | 0.00 | 0.0294 |
| latent_ridge | 1000 | 0.773 | 0.601 | 0.758 | 0.00 | 0.0805 |
| latent_ridge_noctx | 1000 | 0.590 | 0.965 | 0.236 | 0.00 | 0.0788 |
| latent_ridge_shuffled | 1000 | 0.388 | 1.591 | -0.339 | 0.00 | 0.0299 |
| text_answer | 1000 | 0.572 | 1.062 | 0.185 | 1.00 | 0.0957 |
| text_note | 300 | 0.630 | 0.941 | 0.256 | 20.01 | 0.8550 |

## Paired bootstrap (correct)

- latent_ridge_minus_floor (n=1000): +0.266 [+0.232, +0.301]
- latent_ridge_minus_latent_ridge_noctx (n=1000): +0.183 [+0.152, +0.215]
- latent_ridge_shuffled_minus_floor (n=1000): -0.119 [-0.157, -0.081]
- latent_ridge_minus_sender_alone (n=1000): +0.158 [+0.127, +0.191]
- latent_ridge_minus_text_answer (n=1000): +0.201 [+0.170, +0.235]
- latent_ridge_minus_text_note (n=300): +0.107 [+0.043, +0.170]
- oracle_minus_latent_ridge (n=1000): +0.074 [+0.047, +0.100]
- ceiling_minus_floor (n=1000): +0.351 [+0.317, +0.385]
- latent_ridge_minus_reference_latent_ridge (n=1000): +0.005 [-0.007, +0.018]
- latent_ridge_noctx_minus_reference_latent_ridge_noctx (n=1000): +0.017 [-0.010, +0.044]
- latent_minus_noctx_minus_reference (n=1000): -0.012 [-0.040, +0.016]

## Criteria (reported, not enforced)

- latent_ridge_minus_floor_ci_above_zero: True
- latent_ridge_minus_noctx_ci_above_zero: True
- shuffled_minus_floor_ci_not_above_zero: True

Timings: median wall-clock seconds per example for each arm's own extra work, measured under whatever GPU load existed during the run (device: cuda:0)
