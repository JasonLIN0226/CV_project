# December 19 packet · Reproduction and integrity

This is an index of the **development evidence** for the world-model context-retention project. It separates the historical experiments from their current source tree. Claims about learning should use the paired estimates in the cited reports. A checksum can verify a file, but it cannot certify the scientific conclusion.

## December 13 · Matched PushT checks

The [three-start comparison](../acquisition_mixed_start_20261213/README.md) extends the original learned-policy panel. The [clock comparison](../acquisition_clock_controls_20261213/README.md) scores nine controls and six trained selectors under matched evaluation weights. The [Mac training ledger](local_reports/README.md) records platform-specific runs separately. The older inventory below predates this work. [Mac checksums for the December 13 evidence](integrity/mac-20261213/SHA256SUMS) cover the selected local development files and code. Run `shasum -a 256 -c runs/roadmap_20261212/integrity/mac-20261213/SHA256SUMS` from the repository root to recheck that snapshot. This local check does not refresh historical Slurm accounting.

With existing development JSON receipts, run the first three checks from the repository root. The fourth check needs the staged validation tensors, bases and frozen weights in the original local build directory. It replays the sampled policies' final selections and verifies paired intervals via direct resampling. The fifth regenerates the weighting sensitivity figure.

```bash
python3 -B scripts/aggregate_results/check_pusht_panels_20261213.py
python3 -B scripts/aggregate_results/check_acquisition_sampled.py
python3 -B scripts/aggregate_results/acquisition_clock_controls.py
PYTHONPATH=src:. ~/miniconda3/envs/pretrain/bin/python -B scripts/aggregate_results/check_acquisition_clock_controls.py
~/miniconda3/bin/python -B scripts/aggregate_results/acquisition_clock_weights.py
```

To reproduce from the frozen inputs in a separate output tree, run [the six mixed-start fits](../../torch/acquisition_mixed_start.sbatch) with array indices 0–5 on H200 using the original cluster environment. Run [the mixed-start report](../../scripts/aggregate_results/acquisition_mixed_start.py) after all receipts are present. The [CPU replay](../../scripts/evaluate/acquisition_clock_controls.py) takes `--version v5b` or `--version v5c` and each of `--seed 17`, `--seed 29` and `--seed 43`. These producers preserve existing outputs. Both studies use development families only. The [verification record](../acquisition_clock_controls_20261213/verification.json) identifies the aggregate files by hash.

## First inventory · December 12, 18:36 Eastern

[Inventory 26432027](integrity/26432027/inventory.md) recorded 1,665 files, including 269 source files. All 593 referenced Slurm IDs had an accounting match. The [647 accounting rows](integrity/26432027/jobs.tsv) include 545 completed, 37 pending, 32 cancelled, 31 failed and two timed-out entries. These include array tasks, diagnostic checks and superseded efforts.

Ten expected summaries were absent at this snapshot. They cover the two full neutral transfer analyses, seven H200 comparisons and G1. The H200 continuation directory was absent and one older physical qualification log was empty. See the [manifest](integrity/26432027/manifest.json) for exact paths and coverage by study. These counts describe the snapshot and will not change when a later job completes.

The SHA-256 digest of [the checksum list](integrity/26432027/SHA256SUMS) was `b539020044b3a9a11c72524a8d145db0d3e2f6c87744de82d18d2c49ca94bf78`. **This first snapshot is superseded as a candidate for release.** [Verification job 26432047](integrity/26432047/verification.json) checked 1,668 entries including the inventory, manifest and scheduler table. It correctly exited with a failure after three changes during active work. The other 1,665 entries matched. The changed files were `physical.md`, `scripts/evaluate/room_vlm_mps.py` and `scripts/evaluate/room_vlm_replay.py`.

## Recheck the packet

The [audit launcher](../../torch/roadmap_integrity.sbatch) runs on a Torch CPU node and never trains or scores a model. Wait until summaries have landed, the relevant jobs have stopped writing, and the project sync has completed. On the Mac use `mutagen sync flush cv-project-torch`. Then, from the synchronized repository root on Torch, submit a new inventory and a separate verification job. Leave the covered files unchanged until both jobs finish.

```bash
audit=$(sbatch --parsable torch/roadmap_integrity.sbatch) &&
check=$(sbatch --parsable --dependency="afterok:$audit" --kill-on-invalid-dep=yes torch/roadmap_integrity.sbatch --verify "$audit") &&
printf 'Inventory %s, verification %s\n' "$audit" "$check"
sacct -X -j "$audit,$check" --format=JobID,State,Elapsed,ExitCode
```

Each job writes a new `integrity/<job>/` directory. The inventory includes a machine-readable manifest mapping file paths to SHA-256, byte counts, evidence type and study, plus references from job IDs back to the files that mention them. The scheduler table preserves unsuccessful and incomplete runs. The independent check hashes every indexed file again and reports any differences in `verification.json`. The digest of `SHA256SUMS` is printed in the inventory job log and repeated by verification. If a file changed, compare its current report with the dated snapshot. A newly arriving result requires a new inventory to be counted.

Before citing a snapshot, require both jobs to show `COMPLETED` and exit code `0:0`. Check `inventory.md` for coverage, review any missing or unverified items and ensure `verification.json` lists no failures. Verification covers the indexed files and can pass with uncollected reports. Record the two IDs, the checksum-list digest and any retained exclusions here. The index and the integrity output directories are excluded from collection to avoid circular references.

The [inventory code](../../scripts/aggregate_results/roadmap_integrity.py) selects development report directories explicitly. It includes launchers, relevant implementations and tests, the research protocol and theory sources, configuration, derived outcome arrays, summaries and job records. Current Git provenance for the local checkout was branch `clean` at `d43cd7a7c6dfecf9ee4c9074ea48e4102413fab9`, with additional uncommitted work. The recorded file digests describe that working tree as synchronized to Torch. The Git revision alone cannot recreate these edits or establish which source bytes each historical job executed.

## Reproduce by study

Use [the research protocol](../../docs/context-retention-for-pretrained-world-models.md) for decision rules and [cluster configuration](../../torch/cluster.sh) for artifact roots. The launchers below use existing private resources on Torch. Running them can create or replace outputs. Use a separate output location for a fresh reproduction and keep the original receipts. The audit itself needs only the checked-out evidence.

| Study | Procedure and inputs | Protocol or execution record |
|---|---|---|
| A · Motion | Use the frozen Motion assets and neutral inputs. [Prepare, train and score](../../torch/acquisition_motion.sbatch) on the same scene splits. Check content interventions and [extensions](../../torch/acquisition_motion_extensions.sbatch) separately. | [Motion A](../acquisition_motion_20261212/protocol.md) |
| A · PushT | Build the neutral feature packs and train the recent-only baseline plus memory adapters using the [PushT launcher](../../torch/acquisition_pusht.sbatch). Retain reader and selector seed pairing. | [Commands and split audit](../acquisition_pusht_20261212/reproduce.md) |
| A · Independent world model | Check [the native interface](../../torch/independent_lewm_interface.sbatch) before acquisition. Use only the rendering that passed ordinary dynamics checks. | [Native fits, scoring and receipts](../independent_lewm_20261212/acquisition_jobs.md) |
| Neutral-input transfer | Freeze the full-history adapter. Test [two slots](../../torch/acquisition_pusht_transfer.sbatch), [matched imitation](../../torch/acquisition_pusht_imitation.sbatch), [warm fits](../../torch/acquisition_pusht_warm.sbatch) and [the neutral crossover](../../torch/acquisition_pusht_crossover.sbatch). Keep this grid separate from historical cue-supervised PushT. | [Stages and limits](acquisition.md) · [Crossover](../acquisition_crossover_20261212/protocol.md) |
| B · Historical PushT | Reuse the same frozen world model and cost tables. Follow [warm, DP, diagnostics and compute](../../torch/optimization_pusht.sbatch), then [H200 comparison stages](../../torch/roadmap_b.sbatch). Use the paired [SPACE adaptation](../../torch/space_pusht.sbatch) alongside other trained baselines. | [Protocol](../optimization_pusht_20261212/protocol.md) · [Scheduler history](../optimization_pusht_20261212/jobs.json) |
| B · Supervised continuation | Compare [continued supervision](../../torch/optimization_pusht_continue.sbatch) with the same starting selector under DP. Cross objective and start with [the crossover launcher](../../torch/optimization_pusht_crossover.sbatch). Preserve the primary omitted-cell analysis and rebuilt-cell sensitivity. | [Replay exception](../optimization_continue_20261212/README.md) · [Paired results](../optimization_crossover_20261212/README.md) |
| B · Household | Reuse the frozen RGB world model and [measured commands](../room_feedback_20261211/deployment.json). Run [exact DP](../../torch/room_exact_dp.sbatch), [the supervised comparison](../../torch/room_supervised_continue.sbatch) and [learned controls](../../torch/room_learned_comparison.sbatch). Keep the calibrated diagnostic separate. | [Learned controls](../room_learned_comparison_20261212/protocol.md) · [Matched compute](../room_supervised_continue_20261212/protocol.md) |
| C · Coadaptation | Run [Motion C](../../torch/acquisition_motion_c.sbatch) and [PushT rounds](../../torch/acquisition_pusht_rounds.sbatch) using their own training records. Compare on common memories. | [Motion C](../acquisition_motion_20261212/protocol_c.md) · [PushT C](../acquisition_pusht_20261212/coadaptation.md) |
| D · Query supervision | [CPU launcher](../../torch/room_feedback_density.sbatch) stages `check`, `fit` with indices 0–5, then `report`. | [Protocol and paired results](feedback.md) |
| E/F · Physical qualification | Use the [qualification study](../../torch/physical_qualification.sbatch) and [F1 audit](../../torch/physical_roadmap.sbatch) before interpreting any physical action comparison. [E4](../../torch/physical_roadmap_e4.sbatch) varies difficulty on development cases. | [Eligibility and stop decisions](physical.md) |
| G1 · Representations | [CPU launcher](../../torch/roadmap_g.sbatch) stages `test`, `representation` with indices 0–5, then `aggregate` and `audit`. | [Representation design](representations.md) · [Packed-state replay](g1_audit.json) |
| Pretrained vision selector | Run `export` on Torch. Make stateless local decisions with and without last-write request access. Run `report` on Torch. | [MPS environment, commands and costs](vlm/README.md) |
| G2 · Credit estimation | [CPU launcher](../../torch/room_credit_estimators.sbatch) stages `check`, `fit` with indices 0–5, then `report`. | [Cost and survival diagnostics](scalability.md) |
| H · Online adaptation | Use the existing GLX cache and [online launcher](../../torch/room_online_roadmap.sbatch) with `run`, then `report` with the array job ID. Keep each chosen command and reward in stream order. | [Policy and evaluation protocol](online_protocol.md) · [Status](online.md) |

Use [the figure script](../../scripts/aggregate_results/roadmap_figures.py) with Python and Matplotlib to render the paired summaries directly from the A6 transfer, B2b and H reports. The [manuscript](manuscript.md) cites the original tables for every comparison.

## Limits

- Original raw data, reserved splits, archived model weights, simulator binaries, external models, credentials and local environment packages are outside this packet. Retain them at their existing authorized locations. Per-study checks of their digests are documented in the corresponding studies.
- Scheduler IDs are recovered from report names, notes and structured job fields. Array IDs can map to multiple rows. A missing scheduler match may reflect a reference to a superseded job or unavailable records. A successful scheduler state alone does not establish a complete analysis.
- The inventory reports absent expected summaries, invalid JSON, empty files and changes during collection. It does not rerun the experimental statistics, audit every third-party dependency, grant access to unseen families, or establish that F2, F3 or confirmation passed their prerequisites.
