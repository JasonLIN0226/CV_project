# Reproducing the physical controller audit

Use a clean local copy and a single-threaded Python 3.11 CPU environment with NumPy 1.26.4, SciPy 1.17.1, scikit-learn 1.9.1, Gymnasium 1.4.0, Gymnasium Robotics 1.4.2, MuJoCo 3.3.7 and PyTorch 2.7.1. A C compiler must be available on PATH. Preserve the original [training data and frozen checkpoints](../fetch_pairing_20261214/README.md) under build/fetch_pairing/rack and the catalog receipt files in runs/fetch_pairing_20261214. The lock records their expected hashes. Local build artifacts are ignored by Git.

Run on an empty output path in the clean copy, retaining the protocol and source files. The collector refuses to overwrite an existing bank. The evaluation reads its lock before opening the fresh physical data. The action outputs record every decision plus the matching 64 measured outcomes and the mapping from available inventory to physical branches. Each of the two tasks shares the same loaded physical bank. A sampled inventory is never an independent physical fixture.

```sh
export PYTHONPATH="$PWD:$PWD/src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
python -B scripts/evaluate/fetch_catalog_replay.py --smoke
python -B scripts/evaluate/fetch_catalog_cost.py dry
python -B scripts/evaluate/fetch_catalog_cost.py lock
python -B scripts/evaluate/fetch_catalog_replay.py --protocol runs/fetch_deploy_cost_20261219/protocol.md
python -B scripts/evaluate/fetch_catalog_cost.py replay
python -B runs/fetch_deploy_cost_20261219/verify.py
```

Timing is measured on development inputs. The original lock was written while three separate local workers were generating the physical branches. No controller had access to those new branches until the replay. The lock excludes compilation and all file reads from the timing loop. The timed code processes the entire stream of 16 sensor records and chooses one command. The GRU is trained separately, and the same-world-model controllers all use the same [C function](../../scripts/evaluate/fetch_catalog_kernel.c) with different offline rankings. The table has 14 × 32 × 32 unsigned 16-bit ranks plus 17 × 17 double-precision success predictions per request. Serializing the arrays without compression requires 30,984 bytes, separate from the two bytes of per-episode memory. Repeated ranks in the short-lookahead and fixed controls could be deduplicated. The custom code computes the same ordered maximum as the reference for each observation.
