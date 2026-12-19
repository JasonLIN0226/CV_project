# Full-rate LeWM study · resources and checks

[Report](README.md) · [Prospective protocol](protocol.md) · [Configuration](config.json) · [Supplementary diagnostic](sibling_plan.md) · [Original model interface](../independent_lewm_20261212/interface.md)

## Inputs and accounting

Each 96 × 96 RGB observation uses the pinned LeWM image pipeline. The original token normalization was fit on native-rate observations from the 720 training families only. We reused those statistics and preserved the exact original native tokens, plans, action conversion and base forecasts. Each new shard checks the v5b index, observation digests, frozen weights, pack hash and episode order, with forbidden access to the previous task models and privileged assets. The fit runs on anonymous tensors and blocks access to raw PushT files, the native validation pack and privileged paths. Evaluation uses 32 public development families including all three siblings. Family membership is used for grouping and evaluation. No cue times or contact labels informed sampling, fitting or checkpoint choice.

| Phase | Episodes | Native observations | Additional full-rate images | Native q+5 targets | Cached base forecasts |
|---|---:|---:|---:|---:|---:|
| Adapter training | 2,160 | 24,417 | 92,340 | 2,160 | 4,320 |
| Development | 96 | 1,077 | 4,071 | 96 | 192 |

The ordinary target at q is included in the native count. Native q+5 target tokens are supervision only. The full-rate development stream therefore processes 5,148 observations through q, about 4.78 times the native stream. The equal-access controls also incur this observation cost. Each projection is computed once in preprocessing, with no new base forecasts or simulator interactions. The additional encoding used 2,934 training and 129 validation forward batches of at most 32 images, 572.64 and 21.34 seconds summed across their CPU workers respectively. The validation throughput corresponds to 5.24 ms per extra observation in batches, excluding input loading. This is separate from single-episode latency.

| Write stream | Query | Offers across 96 episodes | Overflows | Records at read | Uniform pair forecasts per seed |
|---|---|---:|---:|---:|---:|
| Native | q−5 | 693 | 501 | 7–8 | 2,163 |
| Full rate | q−5 | 4,380 | 4,188 | 43–49 | 97,911 |
| Native | q | 789 | 597 | 8–9 | 2,856 |
| Full rate | q | 4,860 | 4,668 | 48–54 | 120,771 |

The earlier query is a prefix, so one deployment pass through q makes the terminal number of offers with two reads. Independent replay evaluates each prefix separately. Full archive counts are the number available, and bounded rules retain just two. Uniform reservoir evaluation averages all unordered final pairs exactly. This is an evaluation expense. Deployment of a reservoir would need one adapter forecast at each query.

The native image ring keeps 3 × 192 float32 values, with 32 bytes of shared actuator state. The clock is public. A bounded slot stores a 192-dimensional float32 projection with an int64 clock, 776 bytes each and 1,552 bytes for the pair. The larger native archive would need 6,208–6,984 bytes at q and the full-rate archive 37,248–41,904 bytes if stored as such records. The offline feature tensors and archived probabilities are analysis artifacts. The fixed rules make irreversible decisions using only the current offer and two survivors. At a native tick the offer is the departing observation, with its original timestamp. In particular, the last two full-rate writes at q are the arriving observation from q−1 and the native expiry from q−15.

## Fits and measured latency

The native, full-rate and empty heads use the [same residual architecture](../../scripts/train_scorer/independent_lewm.py), 271,008 parameters each. The three master initialization hashes exactly match the earlier study. The matched CPU fit controls share each seed's batch permutation, random scores, history modes, dropouts, common maximum slot width and 4,080 optimizer updates. Sampling takes 40% uniform pairs, 25% FIFO, 15% endpoints and 20% full archive, with 15% memory and 5% token dropout. Each empty input is a padded zero tensor with all validity flags false. The four native-rate controls share their respective final native adapter. The full-rate controls share their own final adapter.

| Seed | Native archive MSE | Full-rate archive MSE | Full-rate masked | A-empty | Time for three fits |
|---|---:|---:|---:|---:|---:|
| [17](fit_17.json) | 0.018351 | 0.018124 | 0.018168 | 0.019405 | 72.93 s |
| [29](fit_29.json) | 0.018349 | 0.018100 | 0.018057 | 0.019015 | 76.45 s |
| [43](fit_43.json) | 0.018071 | 0.018656 | 0.018344 | 0.018072 | 66.02 s |

The nine new fits used 2,332,800 residual examples. Both [archived](archived.json) and [matched](matched.json) evaluations used 679,743 adapter forecasts each, plus 660 timing examples per evaluation. The [same-family intervention](sibling.json) used 11,520 adapter examples for each set of checkpoints. Each timing uses five warmups and the median of 50 repeats at the first development episode, excluding the base and encoder. Median across fitted seeds for the matched native and full-rate streams respectively was 0.147 and 0.191 ms for full archive evaluation, 0.132 and 0.132 ms with a pair, and 0.254 and 1.883 ms for the largest-distance rule over the episode. The timing episode had eight native and 50 full-rate offers. No learned selector calls, teacher calls, policy updates or extra base optimization occurred.

## Torch CPU allocations

All 12 Slurm tasks completed with exit code zero. The table lists elapsed time including launch overhead. Arrays ran concurrently where eligible.

| Job | Stage | CPUs per task | Elapsed |
|---|---|---:|---:|
| 26557415, tasks 0–3 | [Training off-grid encodings](../../scripts/prepare_data/lewm_rate.py) | 8 | 195–231 s |
| 26557415, task 4 | [Validation encoding](part_4.json) | 8 | 86 s |
| 26557776 | [Synthetic checks](../../tests/pusht/test_lewm_rate.py) | 2 | 27 s |
| 26557779 | [Original heads at both rates](archived.npz) | 4 | 23 s |
| 26557780, tasks 0–2 | [Matched CPU fits](../../scripts/train_scorer/lewm_rate.py) | 4 | 85–96 s |
| 26557781 | [Matched evaluation](matched.npz) | 4 | 24 s |
| 26558229 | [Sibling control](sibling.npz) | 2 | 18 s |

The first supplemental submission command stopped at a file-readiness check while Mutagen was syncing. After flushing the same project sync, the supplemental job submitted successfully. No failed fit or dropped family was hidden.

## Reproduction

The [native scratch tree and archived assets](../independent_lewm_20261212/acquisition_jobs.md) are prerequisites. New weights and feature shards live in the project's Torch scratch under `reproduction/lewm_rate_20261214/`. Keep this output and its matching result folder intact. For a fresh reproduction use a clean checkout containing the original scripts, reports, and the new protocol, configuration and sibling plan, with a new scratch root containing the existing parent data and pinned model paths. The jobs refuse to overwrite evidence.

From the Torch project root, submit the following Slurm stages. Specify available storage for the logs. Queue the final diagnostic only after both evaluated releases are present.

```bash
source torch/cluster.sh
out="$BM_REPO/runs/lewm_rate_20261214"
enc=$(sbatch -A "$BM_ACCOUNT" --parsable --array=0-4%5 --cpus-per-task=8 --mem=12G --time=00:20:00 --output="$out/encode_%A_%a.log" torch/lewm_rate.sbatch encode)
check=$(sbatch -A "$BM_ACCOUNT" --parsable --cpus-per-task=2 --mem=6G --time=00:05:00 --output="$out/test_%j.log" torch/lewm_rate.sbatch check)
a=$(sbatch -A "$BM_ACCOUNT" --parsable --dependency=afterok:$check:$enc --cpus-per-task=4 --mem=8G --time=00:10:00 --output="$out/archived_%j.log" torch/lewm_rate.sbatch archived)
fit=$(sbatch -A "$BM_ACCOUNT" --parsable --dependency=afterok:$a --array=0-2%3 --cpus-per-task=4 --mem=12G --time=00:20:00 --output="$out/fit_%A_%a.log" torch/lewm_rate.sbatch fit)
m=$(sbatch -A "$BM_ACCOUNT" --parsable --dependency=afterok:$fit --cpus-per-task=4 --mem=8G --time=00:10:00 --output="$out/matched_%j.log" torch/lewm_rate.sbatch matched)
sbatch -A "$BM_ACCOUNT" --dependency=afterok:$m --cpus-per-task=2 --mem=6G --time=00:05:00 --output="$out/sibling_%j.log" torch/lewm_rate_sibling.sbatch
```

The seven synthetic tests passed locally and on Torch. The [scoring script](../../scripts/evaluate/lewm_rate.py) checks the original episode-level A0 and native baseline scores. The [sibling intervention](../../scripts/evaluate/lewm_rate_sibling.py) reconstructs each forecast before swapping contents. Original per-episode losses reproduced within 1.6 × 10⁻⁸. Maximum numerical difference across siblings in the normalized current model-facing inputs was 1.67 × 10⁻⁶, and action blocks matched exactly. The [independent audit](../../scripts/aggregate_results/lewm_rate_check.py) reconstructed 504 primary score and effect intervals plus 80 supplementary intervals, write timing, donor availability, forecast counts and error decompositions from the saved arrays. The [plot script](../../scripts/aggregate_results/lewm_rate_plot.py) gives the component-level intervals. Run those two aggregation scripts locally on a fresh copy after the receipts and arrays have synced.
