# Question-status analysis of run `status_dev120`

Item set `conf`, stage: exploratory. Study 1 items are development data for Study 2. This run checks scoring, manipulation and control ordering and supplies item SDs for planning. No primary category is assigned.

Cells: item mean in nats, 95% t interval over items, (items with a positive value / items).

## A. Operational admission

| configuration | scored | check short ≥ 1 | check long ≥ 1 | M(L)−M(R) short | M(L)−M(R) long | M(L)−M(closed) | controls ordered | *different* LO>0 | *same* LO<0 | F1 | F2 | F3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| llama3/raw | 6600/6600 | 118/120 | 113/120 | +2.12 [+2.04, +2.20] (120/120) | +1.79 [+1.70, +1.89] (120/120) | +3.31 [+3.19, +3.42] (120/120) | 120/120 | 17/480 | 28/480 | pass | pass | pass |
| qwen2.5/raw | 6600/6600 | 120/120 | 120/120 | +1.70 [+1.65, +1.74] (120/120) | +1.85 [+1.80, +1.90] (120/120) | +1.74 [+1.67, +1.81] (120/120) | 120/120 | 14/480 | 36/480 | pass | pass | pass |
| gemma3/raw | 6600/6600 | 120/120 | 110/120 | +2.73 [+2.63, +2.82] (120/120) | +1.88 [+1.78, +1.99] (120/120) | +3.01 [+2.92, +3.11] (120/120) | 120/120 | 10/480 | 29/480 | pass | pass | pass |

By-form diagnostic (introduced after the pilot; not a gate). Mean of M(L)−M(R) with 95% interval, items at 1 nat or more; `!` marks a lower limit below 1 nat.

| configuration | short, S | short, D | long, S | long, D |
|---|---|---|---|---|
| llama3/raw | +2.20 [+2.11, +2.29] 119/120 | +2.04 [+1.96, +2.13] 118/120 | +1.54 [+1.44, +1.64] 101/120 | +2.05 [+1.94, +2.15] 115/120 |
| qwen2.5/raw | +1.94 [+1.89, +2.00] 120/120 | +1.45 [+1.40, +1.50] 110/120 | +1.89 [+1.83, +1.95] 118/120 | +1.81 [+1.76, +1.86] 120/120 |
| gemma3/raw | +3.06 [+2.95, +3.17] 120/120 | +2.39 [+2.28, +2.50] 119/120 | +1.48 [+1.34, +1.62] 87/120 | +2.29 [+2.19, +2.38] 119/120 |

## Pooled item-level variability for planning

| configuration | items with all 16 core cells | SD (nats) |
|---|---|---|
| llama3/raw | 120 | 0.521 |
| qwen2.5/raw | 120 | 0.560 |
| gemma3/raw | 120 | 0.781 |
