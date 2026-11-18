# v1.0 Phase 0 (dev)

- Model: `large` (42 layers), examples: 200, skipped for length: 1
- floor acc 0.525 / NLL 1.041; ceiling acc 0.870 / NLL 0.403
- Selected layer (dev rule): 20

| k | span acc | span R_acc | last acc | shuffled acc |
|---|---|---|---|---|
| 8 | 0.565 | 0.116 | 0.525 | 0.280 |
| 12 | 0.635 | 0.319 | 0.540 | 0.250 |
| 16 | 0.780 | 0.739 | 0.570 | 0.255 |
| 20 | 0.865 | 0.986 | 0.575 | 0.220 |
| 24 | 0.855 | 0.957 | 0.730 | 0.225 |
| 28 | 0.855 | 0.957 | 0.860 | 0.225 |

## Gates (reported, not enforced)

- k=20: gap_ok=True, recovery_ok=True, shuffled_not_above_floor=True
