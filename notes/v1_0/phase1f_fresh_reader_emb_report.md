# v1.0 latent channel, fresh split (922 examples)

Maps evaluated: `outputs\v1_0\phase1f\maps.pt` (ctx `reader_emb@10,20,1f-lr0.0001-n20000`, noctx `reader_control@10,20,1f-lr0.0001-n18000`)

| arm | n | acc | NLL | R_acc | sender tokens | median s |
|---|---|---|---|---|---|---|
| floor | 922 | 0.520 | 1.097 | 0.000 | 0.00 | 0.0580 |
| ceiling | 922 | 0.859 | 0.437 | 1.000 | 0.00 | 0.0757 |
| sender_alone | 922 | 0.610 | 0.987 | 0.265 | 1.00 | 0.0363 |
| oracle | 922 | 0.860 | 0.456 | 1.003 | 0.00 | 0.0295 |
| latent_ridge | 922 | 0.759 | 0.622 | 0.706 | 0.00 | 0.0674 |
| latent_ridge_noctx | 922 | 0.606 | 0.961 | 0.256 | 0.00 | 0.0796 |
| latent_ridge_shuffled | 922 | 0.427 | 1.461 | -0.272 | 0.00 | 0.0299 |
| text_answer | 922 | 0.576 | 1.058 | 0.166 | 1.00 | 0.0958 |
| text_note | 300 | 0.657 | 0.892 | 0.407 | 20.52 | 0.8505 |

## Paired bootstrap (correct)

- latent_ridge_minus_floor (n=922): +0.240 [+0.201, +0.274]
- latent_ridge_minus_latent_ridge_noctx (n=922): +0.153 [+0.121, +0.188]
- latent_ridge_shuffled_minus_floor (n=922): -0.092 [-0.134, -0.054]
- latent_ridge_minus_sender_alone (n=922): +0.150 [+0.117, +0.181]
- latent_ridge_minus_text_answer (n=922): +0.183 [+0.150, +0.217]
- latent_ridge_minus_text_note (n=300): +0.137 [+0.080, +0.197]
- oracle_minus_latent_ridge (n=922): +0.101 [+0.074, +0.129]
- ceiling_minus_floor (n=922): +0.339 [+0.304, +0.374]
- latent_ridge_minus_reference_latent_ridge (n=922): -0.010 [-0.024, +0.004]
- latent_ridge_noctx_minus_reference_latent_ridge_noctx (n=922): +0.000 [+0.000, +0.000]
- latent_minus_noctx_minus_reference (n=922): -0.010 [-0.024, +0.004]

## Criteria (reported, not enforced)

- latent_ridge_minus_floor_ci_above_zero: True
- latent_ridge_minus_noctx_ci_above_zero: True
- shuffled_minus_floor_ci_not_above_zero: True

Timings: median wall-clock seconds per example for each arm's own extra work, measured under whatever GPU load existed during the run (device: cuda:0)
