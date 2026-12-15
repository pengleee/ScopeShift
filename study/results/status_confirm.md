# Question-status analysis of run `status_confirm`

Item set `status_confirm`, stage: confirmation. Confirmation on fresh items. Every category is reported whatever the admission checks show; a model that fails F2 supports no conclusion about question status.

Cells: item mean in nats, 95% t interval over items, (items with a positive value / items).

## A. Operational admission

| configuration | scored | check short ≥ 1 | check long ≥ 1 | M(L)−M(R) short | M(L)−M(R) long | M(L)−M(closed) | controls ordered | *different* LO>0 | *same* LO<0 | F1 | F2 | F3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| llama3/raw | 11000/11000 | 198/200 | 188/200 | +2.17 [+2.09, +2.24] (200/200) | +1.75 [+1.68, +1.83] (200/200) | +3.13 [+3.05, +3.21] (200/200) | 200/200 | 75/800 | 35/800 | pass | pass | pass |
| qwen2.5/raw | 11000/11000 | 199/200 | 199/200 | +1.72 [+1.68, +1.77] (200/200) | +1.82 [+1.79, +1.85] (200/200) | +1.75 [+1.69, +1.81] (200/200) | 199/200 | 63/800 | 77/800 | pass | pass | pass |
| gemma3/raw | 11000/11000 | 197/200 | 194/200 | +2.55 [+2.45, +2.65] (200/200) | +2.07 [+2.00, +2.14] (200/200) | +2.91 [+2.83, +2.98] (200/200) | 200/200 | 61/800 | 62/800 | pass | pass | pass |

By-form diagnostic (introduced after the pilot; not a gate). Mean of M(L)−M(R) with 95% interval, items at 1 nat or more; `!` marks a lower limit below 1 nat.

| configuration | short, S | short, D | long, S | long, D |
|---|---|---|---|---|
| llama3/raw | +2.20 [+2.12, +2.28] 196/200 | +2.13 [+2.05, +2.20] 197/200 | +1.49 [+1.41, +1.56] 166/200 | +2.02 [+1.93, +2.10] 188/200 |
| qwen2.5/raw | +2.02 [+1.97, +2.06] 200/200 | +1.43 [+1.39, +1.48] 182/200 | +1.87 [+1.83, +1.91] 199/200 | +1.77 [+1.74, +1.81] 200/200 |
| gemma3/raw | +2.86 [+2.75, +2.97] 199/200 | +2.24 [+2.14, +2.34] 194/200 | +1.70 [+1.61, +1.79] 174/200 | +2.44 [+2.36, +2.51] 198/200 |

## B. Statistical category of the primary estimand

D = live − replaced S − D contrast, pooled over lags and wordings. One Holm adjustment covers both primary tests across models in each format. R+/R−: rejected; E: not rejected and inside the bound; U: neither.

| configuration | D | p Holm (D = 0) | bound | p Holm (TOST) | category |
|---|---|---|---|---|---|
| llama3/raw | +0.28 [+0.20, +0.36] (148/200) | 0.0000 | ±0.40 | 0.0054 | R+, within bound |
| qwen2.5/raw | -0.03 [-0.09, +0.03] (89/200) | 0.3405 | ±0.20 | 0.0000 | E |
| gemma3/raw | +0.14 [+0.02, +0.25] (112/200) | 0.0544 | ±0.23 | 0.0866 | U |

## C. Descriptors for interpretation (never used to assign the category)

| configuration | live contrast | replaced contrast | live > 0 | replaced > 0 | D(short) − D(long) | p heterogeneity | equivalent at each lag | F2 |
|---|---|---|---|---|---|---|---|---|
| llama3/raw | +1.23 [+1.09, +1.37] (182/200) | +0.95 [+0.85, +1.06] (183/200) | yes | yes | +0.22 [+0.14, +0.31] (136/200) | 0.0000 | no | pass |
| qwen2.5/raw | +0.36 [+0.25, +0.47] (134/200) | +0.39 [+0.29, +0.48] (142/200) | yes | yes | +0.10 [+0.00, +0.20] (111/200) | 0.0421 | yes | pass |
| gemma3/raw | +0.80 [+0.61, +0.99] (145/200) | +0.67 [+0.51, +0.82] (152/200) | yes | yes | +0.19 [+0.02, +0.36] (118/200) | 0.0302 | no | pass |

Status interaction where control sentences exist (short lag, wording 1):

| configuration | ambiguous | *the same N* | *a different N* |
|---|---|---|---|
| llama3/raw | +0.26 [+0.16, +0.36] (139/200) | +0.59 [+0.51, +0.68] (177/200) | +0.12 [+0.06, +0.19] (117/200) |
| qwen2.5/raw | -0.09 [-0.18, -0.01] (80/200) | +0.04 [-0.04, +0.13] (108/200) | -0.32 [-0.41, -0.24] (55/200) |
| gemma3/raw | +0.12 [-0.07, +0.30] (111/200) | +0.46 [+0.27, +0.64] (124/200) | -0.20 [-0.38, -0.02] (90/200) |

## Secondary: S − D contrast by question status and lag

| configuration | live, short | replaced, short | live − replaced, short | live (reinstated), long | replaced, long | live − replaced, long |
|---|---|---|---|---|---|---|
| llama3/raw | +1.33 [+1.18, +1.47] (184/200) | +0.94 [+0.82, +1.05] (178/200) | +0.39 [+0.29, +0.48] (149/200) | +1.13 [+0.99, +1.28] (175/200) | +0.97 [+0.85, +1.09] (179/200) | +0.17 [+0.08, +0.25] (129/200) |
| qwen2.5/raw | +0.37 [+0.26, +0.48] (132/200) | +0.35 [+0.25, +0.45] (135/200) | +0.02 [-0.06, +0.10] (101/200) | +0.35 [+0.22, +0.48] (130/200) | +0.43 [+0.32, +0.54] (136/200) | -0.08 [-0.16, -0.00] (83/200) |
| gemma3/raw | +0.79 [+0.58, +1.00] (147/200) | +0.56 [+0.41, +0.70] (153/200) | +0.23 [+0.07, +0.39] (123/200) | +0.81 [+0.61, +1.01] (151/200) | +0.77 [+0.59, +0.96] (146/200) | +0.04 [-0.07, +0.16] (101/200) |

## Other secondary contrasts (descriptive)

| configuration | replaced, short − long | live, short − long | content: S+Yes − S+No | S+No − D+Yes | noun only, short | noun only, long |
|---|---|---|---|---|---|---|
| llama3/raw | -0.03 [-0.11, +0.05] (97/200) | +0.19 [+0.11, +0.28] (128/200) | +1.20 [+1.07, +1.33] (187/200) | +0.42 [+0.30, +0.53] (144/200) | +0.45 [+0.36, +0.53] (161/200) | +0.24 [+0.16, +0.31] (135/200) |
| qwen2.5/raw | -0.08 [-0.16, +0.00] (87/200) | +0.02 [-0.07, +0.11] (99/200) | +0.53 [+0.44, +0.61] (170/200) | +0.01 [-0.08, +0.11] (98/200) | +0.08 [+0.01, +0.15] (113/200) | -0.03 [-0.11, +0.04] (102/200) |
| gemma3/raw | -0.21 [-0.34, -0.09] (80/200) | -0.02 [-0.17, +0.12] (100/200) | +0.62 [+0.46, +0.78] (152/200) | +0.14 [-0.01, +0.29] (114/200) | +0.24 [+0.10, +0.38] (121/200) | -0.04 [-0.14, +0.05] (90/200) |
