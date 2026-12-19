"""Read-only checks of fixed-model utility ranks and the two-byte load estimators."""
import json

import numpy as np

from scripts.aggregate_results import physical_fetch_summary as S


def verify():
    codes = np.arange(41661)
    np.testing.assert_array_equal(S.pack(*S.unpack(codes)), codes)
    assert S.OFFSET[-1] == 41661
    train = S.L.data("train")
    dev = S.L.data("dev")
    bins, x, y = S.L.inputs(train, train, True)
    _, t, target = S.L.inputs(train, dev, True)
    for split in S.SPLITS:
        expanded = S.crossed(bins, train["sequence"][:, :8], split)
        np.testing.assert_array_equal(expanded[np.arange(len(x)), np.arange(len(x))//9],
                                      S.accumulate(x, split))
    config = json.loads(S.LOCK.read_text())["config"]
    assert config == json.loads(json.dumps(S.fit(train)))
    report = json.loads(S.REPORT.read_text())
    for path in [S.LOCK, S.OUT/"load_controls.json", S.OUT/"load_dev.json"]:
        assert report["sources"][path.name] == S.F.sha(path)
    assert all(report["sources"][k] == v for k,v in S.provenance().items())
    model = S.L.Forecast(bins, y)
    for name, row in report["logs"].items():
        decisions = np.array(row["decisions"])
        state = np.asarray(row["memory"])
        if name not in config["configs"]:
            u = np.array(config["utility"]["calibrated_gain" if name == "calibrated_coverage" else name])
            if name != "calibrated_coverage":
                # Batch top two must agree with sequential replacement, ignoring order.
                order = np.argsort(-u[t].mean(2), kind="stable")[:, :2]
                np.testing.assert_array_equal(np.sort(state, axis=1),
                                              np.sort(np.take_along_axis(t, order, 1), axis=1))
            else:
                for stream, code in zip(t, state):
                    keep = stream[:2].tolist()
                    for token in stream[2:]:
                        a, b = keep
                        keep = max([[a,b], [a,token], [b,token]],
                                   key=lambda p:np.maximum(u[p[0]], u[p[1]]).mean())
                    np.testing.assert_array_equal(keep, code)
            np.testing.assert_array_equal(model.predict(state).argmax(1), decisions)
        else:
            split = config["configs"][name]["split"]
            k = t//16 < split
            q = t%16//2
            expected = (k.sum(1), (k*q).sum(1), (~k*q).sum(1), (t%2).sum(1))
            np.testing.assert_array_equal(S.unpack(state), expected)
            np.testing.assert_array_equal(S.accumulate(t[:, ::-1], split), state)
            for code in np.unique(state):
                assert np.all(decisions[state == code] == decisions[state == code][0])
        values = target[np.arange(len(t))[:,None], decisions, np.arange(15)].reshape(48,-1).mean(1)
        np.testing.assert_allclose(values, report["metrics"][name]["families"], atol=1e-12)
    samples = np.random.default_rng(191223).integers(0, 48, (20000, 48))
    for metric in report["metrics"].values():
        score = np.array(metric["families"])
        np.testing.assert_allclose(score.mean(), metric["mean"], atol=1e-12)
        np.testing.assert_allclose(np.quantile(score[samples].mean(1), [.025,.975]), metric["ci"], atol=1e-12)
    print("verified", len(codes), "states,", len(report["logs"])*target.shape[0]*15,
          "action scores,", len(report["metrics"]), "intervals")


if __name__ == "__main__":
    verify()
