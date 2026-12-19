# Chunked policy replay with full-horizon credit

The [optional backward pass](../../src/bounded_memory/methods/sampled_replay.py) limits the selector activations saved for differentiation to a chosen number of decisions. It spends a second selector forward pass to do so. This is a synthetic implementation check. The sparse PushT training runs used the original estimator and remain unchanged.

## Where the memory goes

On a single CPU thread, PyTorch 2.7.1 saved the following peak numbers of live tensor elements for backward. The same policy, draws and costs were used within each row.

| Decisions | Original sampled risk | Replay, 4 decisions | Replay, 16 decisions |
|---:|---:|---:|---:|
| 16 | 568,451 | 142,113 | 568,449 |
| 64 | 2,273,795 | 142,113 | 568,449 |
| 128 | 4,547,587 | 142,113 | 568,449 |

The [test](../../tests/pusht/test_sampled_replay.py) uses three synthetic histories, eight paths, four slots, two 64-unit tanh layers and a scalar deletion score per candidate. It instruments **saved tensor references** with PyTorch's saved_tensors_hooks. Packing adds the tensor's element count to a live counter. Destruction of the saved wrapper subtracts it. Aliases and repeated saves of the same weights count repeatedly. This measure excludes detached traces, temporary operations outside autograd, allocator overhead and optimizer state. It cannot be interpreted as unique storage, peak process memory, GPU memory or speedup.

For \(N\) rows, \(K\) paths, \(T\) decisions, \(B\) retained slots, chunk size \(C\) and \(P\) trainable parameters, the implementation retains

- \(O(TNK)\) detached scalar traces, including sampled deletion indices, selected log probabilities, costs or returns and any draw tape.
- \(O(CNKB)\) temporary memory indices and query keys during sampling. World-model workspace depends on the number of distinct requests in a chunk.
- One chunk's selector graph and \(O(P)\) gradient buffers during replay. For a fixed feedforward selector, the saved graph depends on \(C\) rather than \(T\).

The total memory still grows with the horizon. Recorded inputs can themselves be large. The caller can release the traces returned after backward.

## Why credit crosses chunk boundaries

Let \(S_{itk}\) be the observed pre-deletion state of episode \(i\) at clock \(t\) on sampled path \(k\), and \(D_{itk}\) the deletion. The chronological memory starts with indices \(0,\dots,B-1\). At zero-based clock \(t\), index \(B+t\) arrives. The policy chooses one deletion from these \(B+1\) candidates. Let \(M_{itk}\) denote the resulting memory. With a frozen prediction cost \(\ell\) and fixed nonnegative weights \(w\), define

\[
G_{itk}=\sum_{u=t}^{T-1} w_{iu}\ell(i,u,M_{iuk}),\qquad
A_{itk}=G_{itk}-\frac{1}{K-1}\sum_{j\ne k}G_{itj}.
\]

The baseline excludes path \(k\). Given the recorded history and fixed policy, the other draws are independent of that path. The score identity and causality permit removing costs before \(t\). For a partition \(\mathcal C\) of the decision clocks, the same sampled mean gradient is

\[
\widehat g=\sum_{c\in\mathcal C}
\frac{1}{NK}\sum_{i,k}\sum_{t\in c}
\operatorname{stopgrad}(A_{itk})\,
\nabla_\theta\log\pi_\theta(D_{itk}\mid S_{itk}).
\]

Each score is evaluated at the same sampled state, action and policy parameters. The only algebraic change is the order of addition. Floating-point reduction order and world-model batch shapes can introduce small numerical differences.

1. Sample paths under no-grad using the original sampler's transitions. Carry retained indices between chunks. Score only positive-weight post-deletion requests. Deduplication merges identical episode, global clock and chronological slot tuples. Equal keys cannot cross chunks because the clock ranges are disjoint. A chunk without queries makes no world-model call.
2. Compute a single reverse cumulative sum across all clocks. A zero-cost chunk can still have nonzero advantages from later predictions.
3. Start again from the initial indices and apply the recorded deletions in order. Recompute selected log probabilities with gradients enabled. Differentiate the chunk sum and release its graph. Add the completed gradient to existing policy gradients only after all chunks pass the checks. Apply clipping and the optimizer update once.

## Interface and constraints

~~~python
from bounded_memory.methods.sampled_replay import sampled_replay_backward

policy.eval()
world_model.eval().requires_grad_(False)
optimizer.zero_grad(set_to_none=True)
result = sampled_replay_backward(
    policy, world_model, rows, weights,
    budget=2, paths=16, chunk_size=8, generator=rng,
)
optimizer.step()
~~~

Both modules implement the [sampled-risk callbacks](../../src/bounded_memory/methods/sampled_risk.py) with episode indices, global decision clocks and chronological frame indices as arguments. The policy receives the candidate pool and returns one deletion logit per item. The frozen world model receives the retained slots and returns one cost per row. Any recent-window offset belongs in the callbacks. The selector sees only causal inputs. Equal-length histories and \(K\ge2\) independent paths per history are required.

The function differentiates the **mean** over rows and paths during replay. The loss and diagnostics it returns are detached. Calling backward again is unnecessary. There is no gradient through the world model, the discrete transition, the draw tape or the baseline.

Use deterministic row-independent modules with all trainable parameters registered. Disable dropout and running-statistic updates. Keep observation tensors, weights, buffers and policy parameters fixed throughout the call. Each policy state must be recoverable from the explicit inputs. A recurrent hidden state with a differentiable history would require separate treatment. This implementation targets ordinary parameter gradients without distributed synchronization, custom gradient hooks or gradient scaling.

The checks reject training-mode modules, unfrozen world-model parameters, tracked parameter or buffer changes, changes to the default PyTorch random streams on CPU or the active CUDA/MPS device, and any difference in a replayed chosen log probability. These checks cannot certify arbitrary callbacks. External mutable state, private random generators, hidden cross-row dependencies and untracked storage writes are outside the contract.

## Verification

The tests compare with the original sampler under identical tapes, including synthetic PushT observations, terminal-only and mixed costs, unequal final chunks, repeated rows and budgets from 1 to 72. An eleven-decision terminal-only case makes one world-model call and gives all eleven steps the same nonzero gradient across four chunks. An intermediate-only case checks that later decisions receive zero gradient. No development data are needed.

~~~sh
export PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
~/miniconda3/envs/pretrain/bin/python -B -m unittest discover -s tests/pusht -p 'test_sampled*.py' -v
~/miniconda3/envs/pretrain/bin/python -B tests/pusht/test_sampled_replay.py --measure
~~~
