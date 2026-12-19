"""An audit of a fixed 0.5 commitment rule on the two sealed FetchSlide panels."""
import json
from time import perf_counter

import numpy as np

from scripts.aggregate_results import fetch_pairing_gate as gate


def near_scores(h, p):
    peak = h.max(axis=1)
    average = h @ (2 * p[16:])
    return {
        "peak": peak[:, None] + peak[None, :],
        "coverage": np.maximum(h[:, None, :], h[None, :, :]) @ (2 * p[16:]),
        "utility": average[:, None] + average[None, :],
    }


def keep(x, t, rank):
    """Read one item at a time. Only two complete tokens persist between reads."""
    h = t[:16, :16, 0]
    rows = np.arange(len(x))
    state = x[:, :2].copy()
    for j in range(2, 16):
        pairs = gate.allpairs(np.column_stack((state, x[:, j])))
        left, right = pairs[:, :, 0], pairs[:, :, 1]
        if j < 8:
            scores = rank[left % 16, right % 16]
        elif j < 15:
            scores = np.where(left >= 128, -1.,
                              np.where(right < 128, .5, h[left % 16, right % 16]))
        else:
            scores = gate.combine(pairs.reshape(-1, 2), t)[:, :, 0].max(1).reshape(-1, 3)
        state = pairs[rows, scores.argmax(1)]
        assert state.dtype == np.uint8 and state.nbytes == 2 * len(x)
    return state


def check_rule(x, t, rank, terminal, actual):
    """Reproduce all decisions with the existing generic two-record recursion."""
    before = gate.first_stage(x, [rank])
    h = t[:16, :16, 0]
    q = gate.metric(t, h)[0]
    q[:16, :16] = .5
    expected = gate.retain(np.column_stack((before, x[:, 8:])), [q] * 7 + [terminal])
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(actual, x[np.arange(len(x))[:, None], actual // 16])
    assert (actual[:, 0] // 16 < actual[:, 1] // 16).all()


def audit(tag):
    file = gate.PROD / f"{tag}.npz"
    panel = json.loads((gate.OUT / f"{tag}_panel.json").read_text())
    with np.load(file, allow_pickle=False) as data:
        x, y, t, p = (data[k] for k in ("x", "y", "t", "p"))
        n = len(panel["fixture_means"]["ref"])
        assert n == 64 and x.shape == (128*n, 16) and y.shape == (128*n, 64, 1)
        assert x.dtype == np.uint8 and (x // 16 == np.arange(16)).all()
        np.testing.assert_array_equal(t, panel["model"])
        np.testing.assert_array_equal(p, panel["probabilities"])
        np.testing.assert_allclose(p.reshape(2, 16).sum(1), .5)
        plans = [u[:, :, 0] for u in gate.forecast_many(t, p)]
        terminal = plans[-1]
        scores = {}
        def score(state):
            chosen = gate.combine(state, t)[:, :, 0].argmax(1)
            hits = y[np.arange(len(x)), chosen, 0].reshape(n, -1).mean(axis=1)
            return chosen, hits

        for name, values in (("ref", plans), ("one_event", gate.look(terminal, p))):
            state = gate.retain(x, values)
            np.testing.assert_array_equal(state, data[f"tokens_{name}"])
            chosen, hits = score(state)
            np.testing.assert_array_equal(chosen, data[name])
            np.testing.assert_array_equal(hits, panel["fixture_means"][name])
            scores[name] = hits
        ranks = near_scores(t[:16, :16, 0], p)
        before = gate.first_stage(x, [ranks["coverage"]])
        state = gate.retain(np.column_stack((before, x[:, 8:])), [terminal] * 8)
        chosen, hits = score(state)
        np.testing.assert_array_equal(state, data["tokens_coverage"])
        np.testing.assert_array_equal(chosen, data["coverage"])
        np.testing.assert_array_equal(hits, panel["fixture_means"]["coverage"])
        scores["original_coverage"] = hits

        latency = {}
        for name, rank in ranks.items():
            started = perf_counter()
            state = keep(x, t, rank)
            _, scores[name] = score(state)
            latency[name] = perf_counter() - started
            check_rule(x, t, rank, terminal, state)

    def summarize(values):
        return [round(100 * v, 5) for v in gate.paired(values)]
    return dict(sha256=gate.sha(file), fixture_count=n, scores_percent={
        name: summarize(v) for name, v in scores.items()
    }, paired_reference_minus_control_pp={
        name: summarize(scores["ref"]-v) for name, v in scores.items() if name != "ref"
    }, paired_change_to_coverage_pp=summarize(scores["coverage"]-scores["original_coverage"]),
        batch_seconds=latency)


if __name__ == "__main__":
    print(json.dumps({name: audit(name) for name in ("pickup", "offset")}, indent=2))
