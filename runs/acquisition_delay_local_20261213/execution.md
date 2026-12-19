# Mac B6 · Preparation record

The [protocol](protocol.md) covers PushT v5c, frozen A6 world-model seed 43 and selector seed 127. The [H200 reference](../acquisition_delay_20261213/execution.md) uses the same data. Keep the Mac seed pair separate.

Torch CPU job 26502461 [packed](../../scripts/train_scorer/acquisition_delay_local_pack.py) the four altered training inputs and three post-fit files. The Mac received [verified assets](assets.json) through the project sync. Each training edit reproduces all three projected tensors bit for bit. The original native inputs came from [job 26446438](../acquisition_crossover_local_20261212/assets.json).

On December 13, the Mac spent 1,895.4 seconds computing and storing five [exhaustive cost tables](tables.json) with the frozen world model. Each table covers 138,393 queries and 60,455,316 pair forecasts across 2,880 training trajectories. The four shifted tables each required another 3,541,392 final pair forecasts as references. The maximum absolute discrepancy against the corresponding final reference was 0.00000170. The launcher printed a shell error when recording its exit status after preparation. The independent verification reran the source, count and SHA-256 checks on all five files successfully.

The [launcher](../../scripts/train_scorer/acquisition_delay_local.sh) uses a shared GPU lock for separate parity and fit stages. CPU scoring is a separate process after the six fits. Only the completed scores can establish a forecast result.

On the Mac at 4:24 p.m. Eastern, [all ten checks](parity.json) passed for both feedback schedules and every delay. Across three training trajectories the largest absolute loss and gradient differences were 2.38e-07 and 1.13e-07. The largest RMS deviation after one optimizer step was 2.98e-06. The [local queue](../../scripts/train_scorer/acquisition_delay_local_queue.sh) runs the six fits after the priority distractor target comparisons have released the GPU. The ten checks establish numerical agreement on those examples only.

### Compute allocation rule · 4:29 p.m. Eastern

Torch started the missing H200 task at 4:28:47 p.m., before any local B6 optimization. The Mac queue exists as a fallback. If the nine-pair H200 panel and its matching receipts pass verification before local B6 training starts, release the waiting Mac B6 worker. This condition is independent of the direction or size of any effect. Preserve the five CPU tables, ten parity checks and the full hardware-specific comparison. If the H200 work fails, retain the planned local block in full. Continue the already-started matched target study separately.

At 4:41 p.m. the [complete H200 grid](../acquisition_delay_20261213/verified.md) passed the independent check. The Mac waiting worker was released before it started fitting. No B6 selector was trained locally. The Mac continued with the separate matched target training.
