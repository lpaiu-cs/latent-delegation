# v1.0 Phase 1d oracle curve, dev (500 examples)

| arm | n | acc | NLL | R_acc |
|---|---|---|---|---|
| floor | 500 | 0.536 | 1.0750 | 0.000 |
| ceiling | 500 | 0.864 | 0.4277 | 1.000 |
| wide_floor | 500 | 0.522 | 1.0991 | -0.043 |
| oracle_wide@4 | 500 | 0.858 | 0.4325 | 0.982 |
| oracle_wide@8 | 500 | 0.842 | 0.4908 | 0.933 |
| oracle_wide@12 | 500 | 0.784 | 0.5951 | 0.756 |
| oracle_wide@16 | 500 | 0.658 | 0.8718 | 0.372 |

- R(j): 4: 0.982, 8: 0.933, 12: 0.756, 16: 0.372
- chosen j = 8 (deepest j with R >= 0.9; else the j with the largest R)
