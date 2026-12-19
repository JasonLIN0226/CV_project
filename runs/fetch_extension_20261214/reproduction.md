# Reproduction and resource accounting

[Results](README.md). This is a development follow-up to the [original FetchSlide bank](../physical_fetch_20261213/reproduction.md) and [tap controller](../physical_fetch_20261213/servo_reproduction.md). Reproduce those load and servo banks first, or use their validated original binaries. Use a clean copy without the generated output files. Preserve the archived receipts. Generated JSON and bank writers use exclusive creation.

Runs used local CPU, Python 3.11, NumPy 1.26.4, Gymnasium Robotics 1.4.2 and MuJoCo 3.3.7 from the original simulation environment. The plot used Matplotlib 3.10.6 separately. The physical bank used two workers. Other code ran with one BLAS thread.

```bash
set -eu
export PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p build/fetch_extension_20261214
export MPLCONFIGDIR="$PWD/build/fetch_extension_20261214/mpl"
sim=scripts/evaluate/fetch_extension
score=scripts/aggregate_results/fetch_extension
python "${sim}.py"
python "${score}.py" calibrate
python "${score}.py" evaluate
python "${sim}_replay.py"
python "${score}_audit.py"
python "${score}_bounds.py"
python "${score}_swap.py"
python "${score}_transfer.py"
python "${score}_transfer_audit.py"
python "${score}_figure.py"
python -m unittest discover -s tests/pusht -p 'test_fetch_extension.py'
```

The original [bank](bank.json) requires matched traces for the unchanged track and independent repeats. Its data are in the generated local file `build/fetch_extension_20261214/matched.npz`. The 48 setups, nine siblings, 16 delivery branches, eight prior probes and one repeated branch required 280,800 control ticks in 218 seconds. The [replay](replay.md) used another 101,088 ticks and 10,800 calls in 201 seconds. These timing measurements are machine-specific. No computation ran on a cluster login node.

The training-only search used 30 parameter combinations and six grouped folds, taking 2.74 seconds. A first evaluation stopped before scoring when the derived bank contained probe IDs but omitted the original command permutation. The evaluator now joins by verified reset seeds and asserts the resulting eight probe IDs are identical to those saved by the generator. The repeated calibration selected the same parameters. The [selected rule](calibration.json) uses axial disagreement and tap motion weights of 0.5 each.

Each projected pair makes four empirical forecast calls per overflow and one at decision time, 25 per eight-trial history. A call returns all 16 actions and 15 goals. Full and fixed controls make one such call. The belief control uses eight codebook projections and one final forecast. Its shared arrays for projection use 84,934,656 bytes for the frozen model or 113,246,208 bytes in the marginal model. Only one two-byte address persists between probes. Two-record rules store two bytes, full calibration eight. At execution the chosen suffix ID fits in four bits after discarding the memory. Recent tap observations and the public clock are common across methods. The goal-informed variant computes a separate write trajectory per possible goal.

The main evaluation took 18.75 seconds across both track conditions. On the matched bank of 432 histories, batched projection, middle and belief took 0.328, 0.017 and 1.829 seconds for the timed methods, respectively. These estimates exclude preparing common inputs, computing the tap distance matrix and generating fixed-rule indices. They do not measure robot latency. The replacement study used 18.96 seconds across both models. All results are conditional on the empirical training bank. No pretrained vision model or selector training was involved.

[Independent scoring](../../scripts/aggregate_results/fetch_extension_audit.py) · [Transfer check](../../scripts/aggregate_results/fetch_extension_transfer_audit.py) · [Tests](../../tests/pusht/test_fetch_extension.py). Eleven tests passed. From the project root, run `shasum -a 256 -c runs/fetch_extension_20261214/SHA256SUMS` on the archived files. Times and binary hashes may change after reproduction.
