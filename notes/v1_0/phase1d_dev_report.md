# v1.0 Phase 1d dev (6000 train, 500 dev examples)

| examples seen | form | arm | lr | dev acc | dev NLL | train NLL | ‖W−W0‖/‖W0‖ |
|---|---|---|---|---|---|---|---|
| 0 | wide | ctx | 0.0001 | 0.840 | 0.5059 | n/a | 0.0000 |
| 0 | wide | noctx | 0.0001 | 0.530 | 1.1165 | n/a | 0.0000 |
| 0 | emb | ctx | 0.0001 | 0.722 | 0.7771 | n/a | 0.0000 |
| 2000 | wide | ctx | 0.0001 | 0.906 | 0.3175 | 0.3581 | 0.0943 |
| 2000 | wide | noctx | 0.0001 | 0.560 | 1.0128 | 1.0046 | 0.4216 |
| 2000 | emb | ctx | 0.0001 | 0.848 | 0.3913 | 0.4368 | 0.0684 |
| 4000 | wide | ctx | 0.0001 | 0.900 | 0.2971 | 0.3534 | 0.1287 |
| 4000 | wide | noctx | 0.0001 | 0.578 | 0.9984 | 1.0188 | 0.5435 |
| 4000 | emb | ctx | 0.0001 | 0.884 | 0.3722 | 0.4157 | 0.0946 |
| 6000 | wide | ctx | 0.0001 | 0.896 | 0.3072 | 0.3045 | 0.1602 |
| 6000 | wide | noctx | 0.0001 | 0.590 | 0.9370 | 0.9944 | 0.6442 |
| 6000 | emb | ctx | 0.0001 | 0.882 | 0.3678 | 0.3928 | 0.1134 |

Rule: per (form, arm): lowest mean dev gold NLL over (learning_rate, examples_seen), examples_seen=0 being the init; ties -> fewer examples_seen -> smaller learning_rate.

- wide ctx: `wide@8,8,1d-lr0.0001-n4000` from `wide@8,8,0.01` (lr 0.0001, 4000 examples), dev acc 0.900, NLL 0.2971
- wide noctx: `control@8,8,1d-lr0.0001-n6000` from `control@8,8,0.1` (lr 0.0001, 6000 examples), dev acc 0.590, NLL 0.9370
- emb ctx: `emb@-1,8,1d-lr0.0001-n6000` from `emb@-1,8,0.001` (lr 0.0001, 6000 examples), dev acc 0.882, NLL 0.3678
