# v1.0 Phase 1f stage 2 (task loss) dev (20000 train, 500 dev examples)

| examples seen | form | arm | lr | dev acc | dev NLL | train loss | ‖W−W0‖/‖W0‖ | dev MSE | dev R² |
|---|---|---|---|---|---|---|---|---|---|
| 0 | linear | ctx | 0.0001 | 0.646 | 0.8890 | n/a | 0.0000 | n/a | n/a |
| 0 | linear | noctx | 0.0001 | 0.544 | 1.0975 | n/a | 0.0000 | n/a | n/a |
| 0 | reader | ctx | 0.0001 | 0.658 | 0.8813 | n/a | 0.0000 | n/a | n/a |
| 0 | reader_emb | ctx | 0.0001 | 0.650 | 0.8890 | n/a | 0.0000 | n/a | n/a |
| 0 | reader | noctx | 0.0001 | 0.548 | 1.0936 | n/a | 0.0000 | n/a | n/a |
| 2000 | linear | ctx | 0.0001 | 0.736 | 0.7351 | 0.7550 | 0.0552 | n/a | n/a |
| 2000 | linear | noctx | 0.0001 | 0.576 | 1.0503 | 1.0248 | 0.1035 | n/a | n/a |
| 2000 | reader | ctx | 0.0001 | 0.722 | 0.7409 | 0.7652 | 0.0575 | n/a | n/a |
| 2000 | reader_emb | ctx | 0.0001 | 0.722 | 0.7237 | 0.7687 | 0.0567 | n/a | n/a |
| 2000 | reader | noctx | 0.0001 | 0.572 | 1.0355 | 1.0327 | 0.1043 | n/a | n/a |
| 4000 | linear | ctx | 0.0001 | 0.744 | 0.7014 | 0.7454 | 0.0766 | n/a | n/a |
| 4000 | linear | noctx | 0.0001 | 0.530 | 1.0295 | 1.0596 | 0.1361 | n/a | n/a |
| 4000 | reader | ctx | 0.0001 | 0.734 | 0.7011 | 0.7456 | 0.0789 | n/a | n/a |
| 4000 | reader_emb | ctx | 0.0001 | 0.742 | 0.7200 | 0.7415 | 0.0788 | n/a | n/a |
| 4000 | reader | noctx | 0.0001 | 0.542 | 1.0301 | 1.0684 | 0.1395 | n/a | n/a |
| 6000 | linear | ctx | 0.0001 | 0.744 | 0.6697 | 0.6989 | 0.0908 | n/a | n/a |
| 6000 | linear | noctx | 0.0001 | 0.570 | 0.9962 | 1.0193 | 0.1658 | n/a | n/a |
| 6000 | reader | ctx | 0.0001 | 0.746 | 0.6781 | 0.7035 | 0.0949 | n/a | n/a |
| 6000 | reader_emb | ctx | 0.0001 | 0.742 | 0.6732 | 0.7109 | 0.0942 | n/a | n/a |
| 6000 | reader | noctx | 0.0001 | 0.552 | 1.0000 | 1.0262 | 0.1699 | n/a | n/a |
| 8000 | linear | ctx | 0.0001 | 0.744 | 0.6718 | 0.6464 | 0.1059 | n/a | n/a |
| 8000 | linear | noctx | 0.0001 | 0.562 | 1.0029 | 0.9837 | 0.1896 | n/a | n/a |
| 8000 | reader | ctx | 0.0001 | 0.740 | 0.6656 | 0.6444 | 0.1093 | n/a | n/a |
| 8000 | reader_emb | ctx | 0.0001 | 0.738 | 0.6837 | 0.6455 | 0.1091 | n/a | n/a |
| 8000 | reader | noctx | 0.0001 | 0.562 | 0.9944 | 0.9872 | 0.1954 | n/a | n/a |
| 10000 | linear | ctx | 0.0001 | 0.756 | 0.6629 | 0.6473 | 0.1174 | n/a | n/a |
| 10000 | linear | noctx | 0.0001 | 0.586 | 0.9681 | 0.9952 | 0.2107 | n/a | n/a |
| 10000 | reader | ctx | 0.0001 | 0.758 | 0.6524 | 0.6516 | 0.1209 | n/a | n/a |
| 10000 | reader_emb | ctx | 0.0001 | 0.746 | 0.6684 | 0.6560 | 0.1220 | n/a | n/a |
| 10000 | reader | noctx | 0.0001 | 0.580 | 0.9721 | 1.0043 | 0.2164 | n/a | n/a |
| 12000 | linear | ctx | 0.0001 | 0.760 | 0.6281 | 0.6425 | 0.1287 | n/a | n/a |
| 12000 | linear | noctx | 0.0001 | 0.576 | 0.9856 | 0.9678 | 0.2351 | n/a | n/a |
| 12000 | reader | ctx | 0.0001 | 0.774 | 0.6305 | 0.6337 | 0.1325 | n/a | n/a |
| 12000 | reader_emb | ctx | 0.0001 | 0.770 | 0.6267 | 0.6404 | 0.1344 | n/a | n/a |
| 12000 | reader | noctx | 0.0001 | 0.570 | 1.0020 | 0.9741 | 0.2395 | n/a | n/a |
| 14000 | linear | ctx | 0.0001 | 0.756 | 0.6618 | 0.6295 | 0.1400 | n/a | n/a |
| 14000 | linear | noctx | 0.0001 | 0.588 | 0.9754 | 0.9829 | 0.2543 | n/a | n/a |
| 14000 | reader | ctx | 0.0001 | 0.762 | 0.6542 | 0.6403 | 0.1442 | n/a | n/a |
| 14000 | reader_emb | ctx | 0.0001 | 0.746 | 0.6510 | 0.6369 | 0.1444 | n/a | n/a |
| 14000 | reader | noctx | 0.0001 | 0.582 | 0.9819 | 0.9879 | 0.2589 | n/a | n/a |
| 16000 | linear | ctx | 0.0001 | 0.736 | 0.6400 | 0.6158 | 0.1494 | n/a | n/a |
| 16000 | linear | noctx | 0.0001 | 0.556 | 1.0025 | 0.9453 | 0.2733 | n/a | n/a |
| 16000 | reader | ctx | 0.0001 | 0.746 | 0.6259 | 0.6203 | 0.1541 | n/a | n/a |
| 16000 | reader_emb | ctx | 0.0001 | 0.740 | 0.6457 | 0.6305 | 0.1542 | n/a | n/a |
| 16000 | reader | noctx | 0.0001 | 0.562 | 1.0004 | 0.9528 | 0.2782 | n/a | n/a |
| 18000 | linear | ctx | 0.0001 | 0.770 | 0.6103 | 0.6271 | 0.1585 | n/a | n/a |
| 18000 | linear | noctx | 0.0001 | 0.580 | 0.9693 | 0.9764 | 0.2871 | n/a | n/a |
| 18000 | reader | ctx | 0.0001 | 0.768 | 0.6082 | 0.6258 | 0.1637 | n/a | n/a |
| 18000 | reader_emb | ctx | 0.0001 | 0.762 | 0.6139 | 0.6259 | 0.1636 | n/a | n/a |
| 18000 | reader | noctx | 0.0001 | 0.576 | 0.9717 | 0.9812 | 0.2923 | n/a | n/a |
| 20000 | linear | ctx | 0.0001 | 0.774 | 0.6039 | 0.5977 | 0.1673 | n/a | n/a |
| 20000 | linear | noctx | 0.0001 | 0.572 | 0.9664 | 0.9542 | 0.3032 | n/a | n/a |
| 20000 | reader | ctx | 0.0001 | 0.758 | 0.5884 | 0.6000 | 0.1733 | n/a | n/a |
| 20000 | reader_emb | ctx | 0.0001 | 0.772 | 0.6025 | 0.6016 | 0.1732 | n/a | n/a |
| 20000 | reader | noctx | 0.0001 | 0.568 | 0.9798 | 0.9619 | 0.3092 | n/a | n/a |

Reader share (median over dev Q-span positions of |Reader| / |x·W + b|):

- 0 reader ctx: 0.2879
- 0 reader_emb ctx: 0.2472
- 0 reader noctx: 0.1366
- 2000 reader ctx: 0.2040
- 2000 reader_emb ctx: 0.1825
- 2000 reader noctx: 0.1735
- 4000 reader ctx: 0.2381
- 4000 reader_emb ctx: 0.1896
- 4000 reader noctx: 0.1867
- 6000 reader ctx: 0.1854
- 6000 reader_emb ctx: 0.1739
- 6000 reader noctx: 0.2345
- 8000 reader ctx: 0.1862
- 8000 reader_emb ctx: 0.1693
- 8000 reader noctx: 0.2013
- 10000 reader ctx: 0.1460
- 10000 reader_emb ctx: 0.1557
- 10000 reader noctx: 0.1615
- 12000 reader ctx: 0.1572
- 12000 reader_emb ctx: 0.1737
- 12000 reader noctx: 0.2140
- 14000 reader ctx: 0.1639
- 14000 reader_emb ctx: 0.1746
- 14000 reader noctx: 0.1990
- 16000 reader ctx: 0.1587
- 16000 reader_emb ctx: 0.1720
- 16000 reader noctx: 0.1969
- 18000 reader ctx: 0.1459
- 18000 reader_emb ctx: 0.1717
- 18000 reader noctx: 0.1488
- 20000 reader ctx: 0.1520
- 20000 reader_emb ctx: 0.1778
- 20000 reader noctx: 0.1765

Rule: per (form, arm): lowest mean dev gold NLL over (learning_rate, examples_seen), examples_seen=0 being the init; ties -> fewer examples_seen -> smaller learning_rate.

- linear ctx: `linear@10,20,1f-lr0.0001-n20000` from `linear@10,20,1f-fit-lr0.0001-n20000` (lr 0.0001, 20000 examples), dev acc 0.774, NLL 0.6039
- linear noctx: `linear_control@10,20,1f-lr0.0001-n20000` from `linear_control@10,20,1f-fit-lr0.0001-n20000` (lr 0.0001, 20000 examples), dev acc 0.572, NLL 0.9664
- reader ctx: `reader@10,20,1f-lr0.0001-n20000` from `reader@10,20,1f-fit-lr0.0001-n20000` (lr 0.0001, 20000 examples), dev acc 0.758, NLL 0.5884
- reader_emb ctx: `reader_emb@10,20,1f-lr0.0001-n20000` from `reader_emb@10,20,1f-fit-lr0.0001-n20000` (lr 0.0001, 20000 examples), dev acc 0.772, NLL 0.6025
- reader noctx: `reader_control@10,20,1f-lr0.0001-n18000` from `reader_control@10,20,1f-fit-lr0.0001-n20000` (lr 0.0001, 18000 examples), dev acc 0.576, NLL 0.9717
