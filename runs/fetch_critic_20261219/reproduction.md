# Reproducing the two locked comparisons

Use the single-threaded CPU environment from the [prior physical audit](../fetch_deploy_cost_20261219/reproduction.md). Retain its physical catalog, earlier training and development artifacts and receipts. The G2 collector additionally checks the integrity and independence of the F2 physical bank. No cluster or external services are required once the local dependencies and earlier physical splits are in place.

The two sets of commands below describe a fresh run in a separate copy with empty output directories containing only the two new protocol files. The original reports, results and seals must stay intact. Use Python 3.11, from the repository root, with a C compiler available. Timing and checkpoint files are included in the locks. A fresh run creates a new F2 lock, so the literal parent digest in the G2 scoring script must be pinned to **that fresh lock before using its held-out data**. Existing runs require their original digest. File names in build/ refer to local artifacts outside version control.

### F2

```sh
export PYTHONPATH="$PWD:$PWD/src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p build/fetch_learned_20261219 build/fetch_critic_20261219
python -B -m scripts.aggregate_results.fetch_learned_costs
for seed in 17 29 43; do
    python -B -m scripts.train_scorer.fetch_learned --seed "$seed"
done
python -B -m scripts.evaluate.fetch_learned_score lock
python -B -m scripts.evaluate.fetch_learned_bank --protocol-sha256 3831906da646ebd130834bd689ab2a982b464f47be1c03389ab72bc6f430fbb7
python -B -m scripts.evaluate.fetch_learned_timing
```

### G2 and evaluation

Fit the G2 tables on the same training costs and seal the comparator choices before opening either held-out split. In the original study the simulators generated all branches independently while training ran. Model training had no access to either bank. The three neural seeds ran concurrently, with one CPU thread per fit. Elapsed fitting times reflect that load.

```sh
python -B -m scripts.train_scorer.fetch_critic
python -B -m scripts.evaluate.fetch_critic_score lock
python -B -m scripts.evaluate.fetch_critic_bank
python -B -m scripts.evaluate.fetch_critic_timing
python -B -m scripts.evaluate.fetch_learned_score replay
python -B -m scripts.evaluate.fetch_learned_verify --lock-sha256 "$(shasum -a 256 runs/fetch_learned_20261219/lock.json | cut -d' ' -f1)"
python -B -m scripts.evaluate.fetch_critic_score replay
python -B -m scripts.evaluate.fetch_critic_verify
python -B -m scripts.aggregate_results.fetch_decision_audit runs/fetch_learned_20261219
python -B -m scripts.aggregate_results.fetch_decision_audit runs/fetch_critic_20261219
```

Both evaluations retain the actual commands and paired fixture summaries in actions.npz. The checksums in results.json cover those archives. Every simulated branch is a restored-state physical execution. Independent re-execution uses fresh probes and the deployed policy on a preselected subset. Sequential reuse of the simulator with a new state after each physical command is outside this comparison.

### Lightweight independent check

From the repository root run `python3 runs/fetch_critic_20261219/verify_results.py` in an environment with NumPy. This path uses only the archived decision files and reports. It checks the seals, memory provenance, commands against binary physical outcomes, means per fit and fixture, and all paired intervals. It also computes a descriptive simultaneous band using the 95th percentile of the largest absolute centered bootstrap deviation across the 15 neural comparisons. The physical-verification scripts independently check the recorded branches against MuJoCo.
