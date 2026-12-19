"""Fetch-specific planners and response thresholds using the same two observed bytes."""
import numpy as np


NAMES = ("dp", "one_event", "immediate", "peak", "coverage", "utility",
         "reservoir", "fifo", "empty", "recent", "full")


def plans(world, prior):
    """Value of each surviving response pair after each of the 14 writes."""
    # One or both parts may be absent from memory. The decoder still scores every load.
    joint = world[:16, :16]
    single = np.concatenate((world[:16, 16], world[16, :16]))
    terminal = np.maximum(np.maximum.outer(single, single), world[16, 16])
    terminal[:16, 16:] = np.maximum(terminal[:16, 16:], joint)
    terminal[16:, :16] = terminal[:16, 16:].T

    # Back up an independent next observation under the training marginal of its role.
    result = {"immediate": [terminal] * 14}
    for mode in ("one_event", "dp"):
        values = [terminal]
        for j in range(15, 2, -1):
            role = slice(16, 32) if j >= 8 else slice(0, 16)
            later = values[-1] if mode == "dp" else terminal
            new = later[:, role]
            best = np.maximum(later[:, :, None], np.maximum(new[:, None], new[None, :]))
            weights = 2 * prior[role]
            # Preserve the accumulation order of the released policies for exact ties.
            values.append(np.einsum("ijk,k->ij", best, weights) if mode == "dp" else best @ weights)
        result[mode] = values[::-1]

    # First retain two near options. Once far parts arrive, use 0.5 as the
    # continuation score for waiting with two near parts until the last write.
    commit = np.full((32, 32), -1.0)
    commit[:16, :16], commit[:16, 16:] = .5, joint
    far = 2 * prior[16:]
    for name, score in (
        ("peak", np.add.outer(joint.max(1), joint.max(1))),
        ("coverage", np.maximum(joint[:, None], joint[None, :]) @ far),
        ("utility", np.add.outer(joint @ far, joint @ far)),
    ):
        near = np.zeros_like(commit)
        near[:16, :16] = score
        result[name] = [near] * 6 + [commit] * 7 + [terminal]
    return result


def _retain(tokens, plan):
    memory = tokens[:, :2].copy()
    rows = np.arange(len(tokens))
    for j, score in enumerate(plan, start=2):
        pool = np.column_stack([memory, tokens[:, j]])
        pairs = pool[:, [[1, 2], [0, 2], [0, 1]]]
        codes = pairs % 16 + 16 * (pairs >> 7)
        values = score[codes[:, :, 0], codes[:, :, 1]]
        memory = pairs[rows, values.argmax(1)]
    return memory


def select(data, name):
    """Retained addresses used by the common decoder. No physical outcomes are read."""
    if name not in NAMES:
        raise ValueError(f"Unknown Fetch control {name!r}")
    x = data.tokens
    if name == "full":
        memory = x
    elif name in ("empty", "recent"):
        memory = x[:, :0]
    elif name == "fifo":
        memory = x[:, -2:]
    elif name == "reservoir":
        rng = np.random.default_rng(77114)
        memory = x[:, :2].copy()
        for j in range(2, x.shape[1]):
            slot = rng.integers(j + 1, size=len(x))
            admit = slot < 2
            memory[admit, slot[admit]] = x[admit, j]
        memory.sort(axis=1)
    else:
        memory = _retain(x, plans(data.world, data.prior)[name])
    return (memory >> 4).astype(np.int64)


def evaluate(data):
    return {name: data.measure(select(data, name))["success"] for name in NAMES}
