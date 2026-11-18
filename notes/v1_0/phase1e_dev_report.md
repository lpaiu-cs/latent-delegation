# v1.0 Phase 1e dev (20000 train, 500 dev examples)

| examples seen | form | arm | lr | dev acc | dev NLL | train NLL | ‖W−W0‖/‖W0‖ |
|---|---|---|---|---|---|---|---|
| 0 | reader | ctx | 0.0001 | 0.632 | 0.9061 | n/a | 0.0000 |
| 0 | reader_emb | ctx | 0.0001 | 0.632 | 0.9061 | n/a | 0.0000 |
| 0 | reader | noctx | 0.0001 | 0.536 | 1.1104 | n/a | 0.0000 |
| 2000 | reader | ctx | 0.0001 | 0.734 | 0.7120 | 0.7398 | 0.0540 |
| 2000 | reader_emb | ctx | 0.0001 | 0.720 | 0.7363 | 0.7330 | 0.0541 |
| 2000 | reader | noctx | 0.0001 | 0.558 | 1.0448 | 1.0110 | 0.1214 |
| 4000 | reader | ctx | 0.0001 | 0.744 | 0.6979 | 0.7527 | 0.0716 |
| 4000 | reader_emb | ctx | 0.0001 | 0.742 | 0.7108 | 0.7505 | 0.0720 |
| 4000 | reader | noctx | 0.0001 | 0.538 | 1.0342 | 1.0661 | 0.1601 |
| 6000 | reader | ctx | 0.0001 | 0.742 | 0.6684 | 0.7030 | 0.0854 |
| 6000 | reader_emb | ctx | 0.0001 | 0.744 | 0.6843 | 0.6992 | 0.0858 |
| 6000 | reader | noctx | 0.0001 | 0.558 | 1.0107 | 1.0203 | 0.1952 |
| 8000 | reader | ctx | 0.0001 | 0.740 | 0.6796 | 0.6523 | 0.1003 |
| 8000 | reader_emb | ctx | 0.0001 | 0.740 | 0.6743 | 0.6521 | 0.1000 |
| 8000 | reader | noctx | 0.0001 | 0.562 | 0.9977 | 0.9918 | 0.2234 |
| 10000 | reader | ctx | 0.0001 | 0.756 | 0.6716 | 0.6509 | 0.1120 |
| 10000 | reader_emb | ctx | 0.0001 | 0.770 | 0.6590 | 0.6503 | 0.1109 |
| 10000 | reader | noctx | 0.0001 | 0.566 | 0.9745 | 1.0035 | 0.2498 |
| 12000 | reader | ctx | 0.0001 | 0.740 | 0.6702 | 0.6374 | 0.1246 |
| 12000 | reader_emb | ctx | 0.0001 | 0.748 | 0.6417 | 0.6462 | 0.1230 |
| 12000 | reader | noctx | 0.0001 | 0.566 | 1.0012 | 0.9930 | 0.2811 |
| 14000 | reader | ctx | 0.0001 | 0.748 | 0.6581 | 0.6380 | 0.1343 |
| 14000 | reader_emb | ctx | 0.0001 | 0.746 | 0.6614 | 0.6473 | 0.1333 |
| 14000 | reader | noctx | 0.0001 | 0.572 | 0.9905 | 0.9927 | 0.3049 |
| 16000 | reader | ctx | 0.0001 | 0.742 | 0.6416 | 0.6362 | 0.1428 |
| 16000 | reader_emb | ctx | 0.0001 | 0.752 | 0.6389 | 0.6238 | 0.1413 |
| 16000 | reader | noctx | 0.0001 | 0.570 | 1.0012 | 0.9590 | 0.3259 |
| 18000 | reader | ctx | 0.0001 | 0.762 | 0.5982 | 0.6293 | 0.1512 |
| 18000 | reader_emb | ctx | 0.0001 | 0.768 | 0.6084 | 0.6403 | 0.1506 |
| 18000 | reader | noctx | 0.0001 | 0.590 | 0.9635 | 0.9890 | 0.3414 |
| 20000 | reader | ctx | 0.0001 | 0.768 | 0.5977 | 0.6011 | 0.1600 |
| 20000 | reader_emb | ctx | 0.0001 | 0.778 | 0.5921 | 0.6090 | 0.1587 |
| 20000 | reader | noctx | 0.0001 | 0.580 | 0.9665 | 0.9594 | 0.3593 |

Reader share (median over dev Q-span positions of |Reader| / |x·W + b|):

- 0 reader ctx: 0.0000
- 0 reader_emb ctx: 0.0000
- 0 reader noctx: 0.0000
- 2000 reader ctx: 0.0320
- 2000 reader_emb ctx: 0.0187
- 2000 reader noctx: 0.0672
- 4000 reader ctx: 0.0335
- 4000 reader_emb ctx: 0.0144
- 4000 reader noctx: 0.0473
- 6000 reader ctx: 0.0318
- 6000 reader_emb ctx: 0.0178
- 6000 reader noctx: 0.1563
- 8000 reader ctx: 0.0647
- 8000 reader_emb ctx: 0.0254
- 8000 reader noctx: 0.1058
- 10000 reader ctx: 0.0493
- 10000 reader_emb ctx: 0.0358
- 10000 reader noctx: 0.1444
- 12000 reader ctx: 0.0537
- 12000 reader_emb ctx: 0.0649
- 12000 reader noctx: 0.1443
- 14000 reader ctx: 0.0585
- 14000 reader_emb ctx: 0.0448
- 14000 reader noctx: 0.2420
- 16000 reader ctx: 0.0519
- 16000 reader_emb ctx: 0.1353
- 16000 reader noctx: 0.1926
- 18000 reader ctx: 0.0508
- 18000 reader_emb ctx: 0.0481
- 18000 reader noctx: 0.1571
- 20000 reader ctx: 0.0549
- 20000 reader_emb ctx: 0.0339
- 20000 reader noctx: 0.1113

Rule: per (form, arm): lowest mean dev gold NLL over (learning_rate, examples_seen), examples_seen=0 being the init; ties -> fewer examples_seen -> smaller learning_rate.

- reader ctx: `reader@10,20,1e-lr0.0001-n20000` from `ctx@10,20,0.001` (lr 0.0001, 20000 examples), dev acc 0.768, NLL 0.5977
- reader_emb ctx: `reader_emb@10,20,1e-lr0.0001-n20000` from `ctx@10,20,0.001` (lr 0.0001, 20000 examples), dev acc 0.778, NLL 0.5921
- reader noctx: `control@10,20,1e-lr0.0001-n18000` from `noctx@10,20,0.1` (lr 0.0001, 18000 examples), dev acc 0.590, NLL 0.9635
