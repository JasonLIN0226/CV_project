# Can planning ahead improve a physical commitment?

**The two-byte planning policy improved success by 3.21 percentage points over the rule selected on development.** A different rule came within one point on the primary order. The evidence supports a gain over the prespecified competitor and shorter planning horizons. Superiority over every rule remains unresolved.

In this modified FetchSlide-v4 task the robot probes parts. It must remember two sensor records and choose one pair of pucks from 64 possible loads. A fixed arm stroke must put both pucks within 30 mm of their respective target travel at 1.04 s. Each method's command is scored on a physically simulated branch from the same reset. Loading is external. The decision is made once, without subsequent replanning.

| Frozen controller | Primary 280/170 mm | Secondary 320/170 mm |
|---|---:|---:|
| Full record (unbounded) | 94.09% | 89.12% |
| Fitted full-horizon planner | 78.60% | 77.03% |
| Coverage threshold (primary comparator) | 75.39% | 71.12% |
| Peak threshold | 77.64% | 73.49% |
| One-event lookahead | 68.08% | 66.52% |
| Compact recurrent control, three fits | 11.30% | 9.09% |

The planner won 6,439 of 8,192 primary decisions. Coverage won 6,176. Only the planner succeeded on 1,342 and only coverage succeeded on 1,079. The 95% paired interval for the difference was +0.87 to +5.54 points, resampling the 64 independent physical setups. Against peak the difference was +0.96 [−0.42, +2.34]. Against one-event lookahead it was +10.52 [+8.06, +13.09]. The secondary request shares the same physical setups.

The planner uses a fitted success table and a backward recursion with an approximate independent arrival model. It can anticipate that retaining something now changes which options will be available later. It is a model-based reference. The separate [neural comparison](../fetch_learned_20261219/protocol.md) tests learned eviction under matched resources. Neither result is an official FetchSlide score.

At one inventory per request the compiled planner took 2.12 μs against 2.68 μs for the compact compiled recurrent control on the primary request. A large precomputed recurrent table reversed the timing order. Simple rules are also fast. This measures command selection, excluding simulation and physical motion.

![Physical decisions and travel](comparison.png)

[Protocol](protocol.md) · [Sealed inputs](lock.json) · [16,384 joint simulations, 2,048 probes and 128 repeat checks](physical_receipt.json) · [All results](results.json) · [Timing](gru_speed.md) · [Reproduction](reproduction.md)
