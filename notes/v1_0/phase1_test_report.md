# v1.0 Phase 1a test (1000 examples)

| arm | n | acc | NLL | R_acc | sender tokens | median s |
|---|---|---|---|---|---|---|
| floor | 1000 | 0.507 | 1.119 | 0.000 | 0.00 | 0.2237 |
| ceiling | 1000 | 0.858 | 0.434 | 1.000 | 0.00 | 0.2351 |
| sender_alone | 1000 | 0.615 | 1.000 | 0.308 | 1.00 | 0.1060 |
| oracle | 1000 | 0.847 | 0.458 | 0.969 | 0.00 | 0.0819 |
| latent_ridge | 1000 | 0.653 | 0.901 | 0.416 | 0.00 | 0.2548 |
| latent_ridge_noctx | 1000 | 0.525 | 1.134 | 0.051 | 0.00 | 0.2520 |
| latent_ridge_shuffled | 1000 | 0.477 | 1.203 | -0.085 | 0.00 | 0.0841 |
| text_answer | 1000 | 0.572 | 1.062 | 0.185 | 1.00 | 0.3692 |
| text_note | 300 | 0.630 | 0.941 | 0.256 | 20.01 | 3.8650 |

## Paired bootstrap (correct)

- latent_ridge_minus_floor (n=1000): +0.146 [+0.119, +0.177]
- latent_ridge_minus_latent_ridge_noctx (n=1000): +0.128 [+0.103, +0.154]
- latent_ridge_shuffled_minus_floor (n=1000): -0.030 [-0.054, -0.004]
- latent_ridge_minus_sender_alone (n=1000): +0.038 [+0.007, +0.072]
- latent_ridge_minus_text_answer (n=1000): +0.081 [+0.056, +0.110]
- latent_ridge_minus_text_note (n=300): +0.050 [-0.010, +0.103]
- oracle_minus_latent_ridge (n=1000): +0.194 [+0.166, +0.222]
- ceiling_minus_floor (n=1000): +0.351 [+0.317, +0.385]

## Criteria (reported, not enforced)

- latent_ridge_minus_floor_ci_above_zero: True
- latent_ridge_minus_noctx_ci_above_zero: True
- shuffled_minus_floor_ci_not_above_zero: True

Timings: median wall-clock seconds per example for each arm's own extra work, measured under whatever GPU load existed during the run (device: cuda:0)
