# Does the sampler still run when the budget grows?

**With eight historical slots, four recorded PushT trajectories and 16 sampled paths each, the sampler evaluated 2,833 distinct memories.** An exhaustive cost table over the same decision clocks would contain 21,271,745,036 rows. The latter is a combinatorial count. We never materialized that table.

[Generic implementation](../../src/bounded_memory/methods/sampled_risk.py) · [PushT verification](../../scripts/aggregate_results/acquisition_sparse_budget.py) · [Numbers, input IDs and hashes](budget.json)

| Slots | Decisions per history | All possible forecast rows | Sampled rows | Actual distinct rows |
|---:|---:|---:|---:|---:|
| 1 | 52 | 5,720 | 3,328 | 876 |
| 2 | 51 | 99,212 | 3,264 | 1,858 |
| 4 | 49 | 12,650,036 | 3,136 | 2,894 |
| 8 | 45 | 21,271,745,036 | 2,880 | 2,833 |

The first four clean training records ending at clock 56 have 53 eligible observations after reserving four recent frames. The first decision occurs when observation B+1 enters the historical buffer. This leaves 53−B decisions with the same final physical query. With four trajectories the number of rows in a complete table is

$$
4\sum_{j=B+1}^{53}\binom{j}{B}
=4\left[\binom{54}{B+1}-1\right].
$$

Each sampled path scores all B+1 deletion logits at a visited decision. Only the resulting memory goes into the frozen world model. The number of sampled transitions is linear in the horizon at fixed budget and path count. Representation size, grouping and model evaluations still have costs. The generic implementation keys duplicate visits by tuples of indices. It can operate without grouping when each call must be evaluated separately.

For each slot count, the measured gradients were finite, nonzero and identical with and without duplicate sharing. At two slots, gradients and greedy final memories also matched the specialized PushT implementation. This is **one forward and backward check per configuration**, with a random selector and the frozen world model from seed 17. No model update or development comparison was made here. There is no claim about downstream performance at the larger budgets.

## Interface

```python
from bounded_memory.methods.sampled_risk import sampled_risk, greedy_memory

result = sampled_risk(logits, cost, rows, weights, budget=8, paths=16)
optimizer.zero_grad(set_to_none=True)
result.loss.mean().backward()
optimizer.step()
final_indices = greedy_memory(logits, rows, budget=8, steps=len(weights))
```

The policy callback receives only episode IDs, decision clocks and candidate indices. It must use causal features. The frozen cost callback takes the selected indices and can consult observed futures. The example assumes a fixed common history length. The specialized [two-slot trainer](../../scripts/train_scorer/acquisition_sparse.py) handles different stop times within the same batch. Both implementations store sampled paths during training. Greedy selection only maintains the current slots.

Reproduce with the packages in the [training audit](audit.md), from the repository root.

```sh
PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 ~/miniconda3/envs/pretrain/bin/python -B scripts/aggregate_results/acquisition_sparse_budget.py
```
