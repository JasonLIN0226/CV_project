# Does the timing advantage survive compiling the recurrent controller?

**Yes against the compact C GRU. The answer changes for a fully precomputed GRU.** On the pickup request, the original rank-table DP controller took 2.12 microseconds per single inventory versus 2.68 for a compact compiled GRU. A GRU with a 32 MiB transition table took 2.06 microseconds on that repeated input. With a stream of different inventories, the large lookup lost its speed advantage. All four implementations reproduced their archived development decisions and two-byte states exactly.

This is a secondary engineering check of the [timing comparison](protocol.md), using historical inputs only. It evaluates no physical outcomes and does not change any controller's test scores. [Raw block measurements, hashes and checks](gru_speed.json) · [C implementation](../../scripts/evaluate/fetch_gru_cost.c) · [Driver](../../scripts/evaluate/fetch_gru_cost.py)

## Fixed policy costs

All implementations start with 16 address and measurement bytes. One invocation processes the 16 arrivals in order and returns the chosen command and final memory. Per-episode persistent state is two bytes throughout. Commands are specific to one known order.

| Implementation | Static policy bytes per order and fit | Representation |
|---|---:|---|
| Original DP | 30,984 | 14 × 32 × 32 two-byte ranks and 17 × 17 double-precision estimates. Scan 64 candidate commands at delivery. |
| DP with action lookup | 94,208 | Same ranks and a 65,536-byte table for choosing the final command. |
| Compact C GRU | 71,752 | Precompute the six input gate terms for all 256 tokens. Keep 18 recurrent coefficients and biases. Compute the two-state GRU in float32. Use a 65,536-byte action table. |
| Full GRU lookup | 33,619,968 | Precompute every byte input and 16-bit hidden-state transition, plus the same 65,536-byte action table. |

The [original GRU](../../scripts/evaluate/physical_fetch_gru.py) contains 43,616 parameter bytes per fit. The table forms replace these parameters at deployment. They require no calibration examples or outcome labels to compile. Tables were built from the frozen models before timing. DP ranks took about 1 ms to construct and compiling the extra action lookup took about 7 ms. Computing the GRU input terms took 0.1–1.1 ms and its action lookup took roughly 15–18 ms. The full recurrent transition table added 0.66–0.72 seconds per model. These are single-run setup observations, excluding initial training, weight loading, compiler and library startup. Byte counts describe arrays used by deployed kernels, excluding common code, input and output buffers and temporary arithmetic.

## Timings on one Apple Silicon CPU

Medians in microseconds per inventory. Repeated rows process a common batch 100 times within each timing block. Cached pointers remove repeated NumPy address extraction equally for each method. In the streaming row, 64 consecutive batches of 128 cover all 8,192 old development inventories once per block in random order. Static tables remain resident. The streaming workload is a sensitivity check, not a cold-start time.

| Request and workload | Original DP | DP with action lookup | Compact C GRU | Full GRU lookup |
|---|---:|---:|---:|---:|
| Pickup, 1 repeated | 2.1212 | 2.0933 | 2.6837 | 2.0567 |
| Pickup, 128 repeated | 0.0913 | 0.0566 | 0.6411 | 0.0372 |
| Pickup, 1 repeated, cached pointers | 0.3063 | 0.2683 | 0.8533 | 0.2304 |
| Pickup, 128 repeated, cached pointers | 0.0766 | 0.0420 | 0.6203 | 0.0199 |
| Pickup, 128 streaming, cached pointers | 0.0769 | 0.0421 | 0.7285 | 0.1187 |
| Offset, 1 repeated | 2.0567 | 2.0383 | 2.6292 | 1.9892 |
| Offset, 128 repeated | 0.0916 | 0.0570 | 0.6561 | 0.0365 |
| Offset, 1 repeated, cached pointers | 0.2979 | 0.2608 | 0.8483 | 0.2225 |
| Offset, 128 repeated, cached pointers | 0.0761 | 0.0418 | 0.6314 | 0.0189 |
| Offset, 128 streaming, cached pointers | 0.0767 | 0.0422 | 0.7121 | 0.1010 |

Using the original wrapper, the ratio of original DP median to compact GRU median was 0.790 [0.788, 0.795] on single pickup orders and 0.782 [0.780, 0.787] on single offset orders. The ratios against the full lookup were 1.031 [1.027, 1.037] and 1.034 [1.024, 1.039]. At 128 repeated pickup orders, the full lookup remained faster than the DP with its own compiled action table. For 128 streaming orders with cached pointers, original DP divided by full lookup was 0.648 [0.594, 0.833] on pickup and 0.760 [0.701, 0.828] on offset.

The single-order wrapper spends appreciable time passing arrays between Python and C. Table locality is a plausible explanation for the workload dependence. No hardware cache counters were used. These timings establish a deployment tradeoff for the tested controllers on this CPU. The compact C implementation need not be the fastest possible GRU. There is no claim about overall robot cycle time, training speed or a general advantage over learned neural eviction.

## Checks and reproducibility

- Compare the physical model's stored pickup and offset action IDs and two memory bytes for 8,192 histories each. Both DP implementations agreed in 16,384 of 16,384 cases.
- Both GRU implementations and the PyTorch source agreed with the three frozen checkpoints' archived outputs on 49,152 of 49,152 cases, covering both orders, three seeds and 8,192 histories. Maximum difference in final quantized state was zero bytes. Intermediate real-valued gates, unvisited states and other hardware need not agree bitwise.
- Apple clang 21.0.0 compiled all methods in the same library with C11 and `-O3`. All calls use the same six-argument ctypes signature, preallocated input and output arrays and one CPU thread. No model construction, I/O or calibration was timed. The host used macOS 26.7.3 arm64, PyTorch 2.7.1 and NumPy 1.26.4.
- Each workload uses 42 paired randomized blocks, discarding the first three. Each of seeds 17, 29 and 43 contributed 13 retained blocks. Paired bootstrap ratios resample the remaining blocks 10,000 times. Intervals measure within-session timing variation. They cannot establish cross-device or independent-session reproducibility.

Run in a clean output directory from the project root. The saved JSON is protected against overwriting.

~~~sh
export PYTHONPATH="$PWD/build/physics_runtime/packages:$PWD:$PWD/src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
~/miniconda3/envs/pretrain/bin/python -B scripts/evaluate/fetch_gru_cost.py
~~~
