# Mem-0 window hook · CPU check, 14 December 2026

**Four local tests passed, zero skipped.** The [optional hook](../../scripts/evaluate/native_mem0_window.py) matched [native Mem-0](https://github.com/RoboTwin-Platform/RMBench/blob/fbd96fc57adef6d2915034fdefbc3f85899873c2/policy/Mem-0/source/models/execution_module/memory_bank/memory_bank.py#L609-L733) exactly under FIFO. The local tests use random weights. A separate Torch job below used the trained weights. Both use synthetic vectors.

- Two independently instantiated banks with identical random weights ran 80 synthetic `update_on_eval` calls across two interleaved episodes. With 30 window slots, one anchor and eight heads, all 20 overflows gave FIFO. Both attention outputs, classifier inputs, flags and saved bank state matched at every step.
- At overflow the callback receives only a detached copy of the window plus the arrival, ordered oldest first. Index 0 evicts the oldest and index 30 rejects the arrival. The anchor is separate. A three-slot test verified middle deletion, arrival rejection, compact chronological ranks, anchor protection and isolation from callback mutation.
- Episode and full resets, clear, save/restore, bad indices, training guards and restoring the native method passed. The hook holds no extra episode history. Use a stateless callback on a single-owner evaluation instance.

```python
from scripts.evaluate.native_mem0_window import window_eviction

with window_eviction(bank, lambda candidates: 0):
    result = bank.update_on_eval(vector, text, classifier, episode_id)
```

The [tests](../../tests/test_native_mem0_window.py) use hidden width 16, synthetic classifier decisions and stubs for display utilities. PyTorch disabled native CUDA autocast on CPU. With the pinned source at `build/native_bench/memory_bank.py` (Git blob `fc765e4ce77faa910d0bc947575383870295fcb3`), rerun with Python 3.11.14 and PyTorch 2.7.1.

```bash
PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  "$HOME/miniconda3/envs/pretrain/bin/python" -B -m unittest discover -s tests -p test_native_mem0_window.py -v
```

## Released weights on Torch

The [trained-bank test](../../scripts/evaluate/native_mem0_checkpoint.py) loaded the full 2048-wide memory and classifier with strict parameter checks. [Job 26591040](trained_bank_26591040.json) matched the original FIFO bank's two outputs, classifier flags and complete memory contents over 61 steps, including 31 overflows, in FP32. Rejecting every new arrival from step 30 changed the first subsequent window read at 31 and the read at 60. The anchor remained identical. This confirms a possible path to different actions. The test did not execute an action head or simulator.

The native BF16 configuration raised a mismatch between BF16 and FP32 during the CPU classifier call. Casting the classifier input alone to FP32 restored exact FIFO parity with the same cast in both arms. CUDA autocast was disabled on CPU. The scheduled evaluation uses the unmodified upstream code. If the error recurs on GPU, retain that failure and disclose any compatibility change before interpreting a rerun.
