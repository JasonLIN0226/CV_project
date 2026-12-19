# How many marked frames can the reader use?

Exploratory post-fit analysis on 32 reused development families. For each trajectory, uniformly average eligible pairs conditional on the number of marked frames. Both readers get exactly two slots. The numbers below are terminal standardized MSE averaged over +6 and +12. Lower is better. The cue count requires evaluation labels and cannot serve as a deployment rule.

| Rendering | Reader | No marked frames | One | Two | Gain from first | Gain from second |
|---|---|---:|---:|---:|---:|---:|
| v5b | A4 | 0.614141 | 0.614057 | 0.614056 | +0.000084 [-0.000051, +0.000221] | +0.000001 [-0.000145, +0.000150] |
| v5b | A6 | 0.678708 | 0.453630 | 0.562494 | +0.225079 [+0.186315, +0.263797] | -0.108865 [-0.129898, -0.086502] |
| v5c | A4 | 0.561479 | 0.561421 | 0.561405 | +0.000058 [-0.000017, +0.000134] | +0.000016 [-0.000059, +0.000092] |
| v5c | A6 | 0.643848 | 0.478945 | 0.500250 | +0.164903 [+0.137001, +0.193376] | -0.021305 [-0.031500, -0.011313] |

Positive benefit means a drop in MSE after adding a marked frame and replacing an unmarked one. Pairs can differ in age and companion frame. The following intervention instead fixes both timestamps and changes only the marked image embeddings to the next sibling's at the same times. Positive swap penalty means the correct content helped. The zero-mark check must remain unchanged.

| Rendering | Reader | Swap penalty, one | Swap penalty, two | A4 choices with one | A4 choices with two | Selector improvement bound |
|---|---|---:|---:|---:|---:|---:|
| v5b | A4 | +0.000239 [+0.000123, +0.000351] | +0.000422 [+0.000216, +0.000621] | +0.416667 [+0.368056, +0.465278] | +0.243056 [+0.194444, +0.291667] | +0.002379 [+0.002200, +0.002574] |
| v5b | A6 | +0.463172 [+0.406104, +0.520721] | +0.218778 [+0.186533, +0.252135] | +0.416667 [+0.368056, +0.465278] | +0.243056 [+0.194444, +0.291667] | +0.163027 [+0.144461, +0.181571] |
| v5c | A4 | +0.000104 [+0.000041, +0.000167] | +0.000184 [+0.000066, +0.000303] | +0.006944 [+0.000000, +0.017361] | +0.000000 [+0.000000, +0.000000] | +0.002732 [+0.002552, +0.002920] |
| v5c | A6 | +0.310781 [+0.266381, +0.359442] | +0.272666 [+0.229730, +0.317463] | +0.006944 [+0.000000, +0.017361] | +0.000000 [+0.000000, +0.000000] | +0.305965 [+0.275715, +0.336650] |

The bound is the original selector’s MSE minus the episode-wise hindsight minimum with that reader. Intervals use 20,000 paired family resamples conditional on the three fitted seeds. The paired contrasts are descriptive. [Seed and family estimates](cue_count.json) · [Code](../../scripts/evaluate/acquisition_pusht_cue_count.py)
