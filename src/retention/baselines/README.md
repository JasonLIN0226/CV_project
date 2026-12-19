# Portable baselines

Construct a new selector per episode. Call `write(time, value, **context)` as each observation leaves the recent window. Supply strictly increasing integer frame times and optional feature vectors of shape `[D]`. Each call returns the retained timestamps in chronological order. `selector.records` contains at most `budget` records. Each record holds a timestamp, a detached copy of its feature if supplied, and an optional scalar score. A tie evicts the oldest tied item. Context belongs to the current write. The caller must supply only information available at that time.

```python
from retention.baselines import stream

memory = stream.reservoir(budget=2, seed=17)
for t in range(10):
    kept = memory.write(t)
```

| Selector | Extra inputs and behavior |
|---|---|
| `stream.fifo(budget)` | Evict oldest |
| `stream.reservoir(budget, seed=...)` | Uniform reservoir over eligible arrivals |
| `stream.weaver(budget, stride=5, phase=0)` | WEAVER-style sparse FIFO on absolute timestamps. Slots can stay empty during warmup |
| `stream.temporal_buckets(budget, recent_width=...)` | Pass `clock=` for log-age bucket coverage |
| `stream.diversity(budget)` | Pass `anchor=` for pairwise distances among survivors and the current feature |
| `stream.write_once(budget, score)` | Compute one score per item, e.g. surprise measured when the observation arrived |
| `stream.rescore(budget, scores)` | Compute a vector of keep scores on overflow, e.g. causal attention over the current pool |

**PaFu-KV adaptation.** Convert a frozen model's offline attention matrix `[queries, keys]` to labels with `pafu.teacher_salience`. Supply timestamps when key and query times differ from consecutive zero-based indices. Construct each causal input with `pafu.write_features(frame, recent)`, then call `pafu.fit(inputs, labels, seed=...)`. Use `pafu.online(model, budget)` and pass `recent=[R,D]` at every write. The learned scalar is stored once per admitted record.

**Compress to Remember adaptation.** `pacc.Compressor(d, slots=budget, action_dim=A)` provides differentiable full-history `compress(features, action_summaries, ages, valid)` for shapes `[N,T,D]`, `[N,T,A]`, and `[N,T]` for the last two arguments. The project's streaming extension uses `memory = model.fold(memory, frame, last_action)`, starting with `None`. Use `model.items(memory)` to decode features, action summaries and ages. Account for the actual hidden-state width when comparing bytes. The caller provides the frozen forecasting model and training target.

**FrameMorrow.** The [upstream MIT implementation](https://github.com/YinBo0927/FrameMorrow/tree/23de5e59226a37262f3bee9f71ed8a800c598da0/framemorrow) by Bo Yin (2026) is preserved in `framemorrow/model.py` and `framemorrow/losses.py`. See the [license](framemorrow/LICENSE). `framemorrow.FrameMorrow(config).select` ranks a complete history. Use `teacher_scores` and `ranking_loss` for training. The project's `framemorrow.online(model, budget)` adaptation ranks only the current pool. Pass `recent=[R,D]` and `condition=[C,condition_dim]` with observed or otherwise known conditions. Future features are training-only.

**SPACE-style control.** `space.rollout_costs(pool, continuation, cost, seen=..., paths=..., seed=...)` tries every initial deletion and shares subsequent reservoir choices across candidates. Return one cost per path and deletion from `cost(time, kept)`. The output has shape `[horizon,budget+1]`. Choose the aggregation over time before fitting `space.RetrievalBank(features, costs)` with shapes `[N,budget+1,D]` and `[N,budget+1]`. `space.online(bank, budget, features)` takes a causal feature callback returning one vector per deletion. This standalone control centers costs per state and uses two cosine searches. It omits the released SPACE predictor basis, controller, uncertainty gates and intervention logic. Its training bank consumes additional static storage.

For comparable evaluations, keep the stream, frozen world model, candidate actions and scoring protocol fixed. Report archive access, persistent bytes, auxiliary state, forecast calls and retrieval storage separately.
