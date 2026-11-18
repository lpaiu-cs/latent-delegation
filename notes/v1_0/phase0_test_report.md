# v1.0 Phase 0 (test)

- Model: `small` (26 layers), examples: 1000, skipped for length: 22
- floor acc 0.321 / NLL 1.357; ceiling acc 0.615 / NLL 1.000
- Selected layer (dev rule): None

| k | span acc | span R_acc | last acc | shuffled acc |
|---|---|---|---|---|
| 8 | 0.533 | 0.721 | 0.309 | 0.235 |
| 10 | 0.577 | 0.871 | 0.312 | 0.244 |
| 12 | 0.604 | 0.963 | 0.316 | 0.233 |
| 22 | 0.615 | 1.000 | 0.611 | 0.235 |

## Gates (reported, not enforced)

- k=8: gap_ok=True, recovery_ok=True, shuffled_not_above_floor=True
- k=10: gap_ok=True, recovery_ok=True, shuffled_not_above_floor=True
- k=12: gap_ok=True, recovery_ok=True, shuffled_not_above_floor=True
- k=22: gap_ok=True, recovery_ok=True, shuffled_not_above_floor=True
