"""Independent read-only audit of the sealed FetchSlide catalog replay.

No simulator imports, training, policy code imports, native kernels, or new
timings. Contact flags and calibrated impulses are observations in the sealed
bank. Positions alone cannot independently recover substep contact forces.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BANK = ROOT / "build" / HERE.name
FIT = ROOT / "build/fetch_pairing/rack"
PANELS = ROOT / "runs/fetch_pairing_20261214"
SEEDS = (17, 29, 43)
N = 64 * 128
ROWS = np.arange(N)
TIMED = ("dp", "one_event", "immediate", "peak", "coverage", "utility", "gru")


def require(valid, message):
    if not valid:
        raise ValueError(message)


def exact(a, b, name):
    np.testing.assert_array_equal(a, b, err_msg=name)


def near(a, b, name):
    np.testing.assert_allclose(a, b, rtol=0, atol=1.e-11, equal_nan=False, err_msg=name)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_json(path):
    return json.loads(path.read_text())


def check_lock():
    result = load_json(HERE / "results.json")
    lock = load_json(HERE / "lock.json")
    r = load_json(BANK / "physical_receipt.json")
    for key in ("files", "torch", "numpy", "platform"):
        require(result[key] == lock[key], f"Replay differs from lock for {key}")
    for path, expected in lock["files"].items():
        src = (ROOT / path).resolve()
        require(src.is_relative_to(ROOT) and digest(src) == expected, f"Changed locked input {path}")
    for tag in ("pickup", "offset"):
        for src in (PANELS / f"{tag}_panel.json", FIT / f"{tag}.npz",
                    *(FIT / f"{tag}_gru{s}.pt" for s in SEEDS)):
            require(str(src.relative_to(ROOT)) in lock["files"], f"Missing lock for {src.name}")
    physical = BANK / "bank.npz"
    require(r["physical_checks_passed"] and r["verified_serialization"], "Physical checks failed")
    require(r["protocol"] == digest(HERE / "protocol.md"), "Protocol mismatch")
    require(r["bank_bytes"] == physical.stat().st_size and digest(physical) == r["sha256"], "Bank mismatch")
    for name, src in [("source", "fetch_pairing_grades"), ("calibration", "fetch_pairing"),
                      ("base", "physical_fetch_collision"), ("launcher", "physical_fetch_launch"),
                      ("replay_source", "fetch_catalog_replay")]:
        require(r[name] == digest(ROOT / f"scripts/evaluate/{src}.py"), f"Physical source {name}")
    for key, want in dict(n=64, probes=2048, joint_shots=16384, repeats=128, exclusions=0,
                          seeds=list(range(81500, 81564)), split="prospective_development").items():
        require(r[key] == want, f"Bad receipt {key}")
    for split, old in r["prior_splits"].items():
        require(old["last"] < 81500 or old["first"] > 81563, "Overlapping prior fixtures")
        require(old["receipt_sha256"] == digest(PANELS / f"{split}.json"), "Prior receipt changed")
    return result["results"], lock["results"], r["sha256"]


def exits(xyz):
    # Gymnasium Robotics FetchSlide v4 slide.xml and the registered z floor.
    outside = np.abs(xyz[..., :2] - [1.32441906, .75018422]) > [.625, .45]
    return outside.any(-1) | (xyz[..., 2] < .39)


def physical():
    with np.load(BANK / "bank.npz", allow_pickle=False) as bank:
        seeds = np.arange(81500, 81564)
        exact(bank["seed"], seeds, "trial order")
        stock = np.array([(a, b) for a in (.04, .065, .11, .185) for b in (.85, 1.30, 2., 3.10)])
        profiles = np.stack([stock * np.random.default_rng(s + 140633).uniform(.97, 1.03, (2, 16, 2))
                             for s in seeds])
        exact(bank["profiles"], profiles, "material variations")
        cal, start = bank["probe"], bank["probe_start"]
        displacement = np.stack([cal[:, k, :, 25, sl] - start[:, k, None, 3, sl]
                                 for k, sl in enumerate((slice(3, 6), slice(6, 9)))], axis=1)
        exact(displacement, bank["probe_delta"], "solo probe displacement")
        for k, sl in enumerate((slice(3, 6), slice(6, 9))):
            exact(exits(cal[:, k, :, :, sl]).any(-1), bank["probe_exit"][:, k], "solo workspace")
        impulse = bank["probe_impulse"][..., 0]
        sensor = np.stack([displacement[..., 0], impulse], axis=-1)
        require(np.isfinite(sensor).all(), "Nonfinite sensor")
        trace, initial = bank["trace"], bank["history"]
        require(trace.shape == (64, 16, 16, 26, 18) and np.isfinite(trace).all(), "Bad delivery traces")
        for stream, speed, n in ((cal, .65, 6), (trace, .85, 5)):
            require((stream[..., -1] == np.r_[np.full(n, speed), np.zeros(26 - n)]).all(), "Servo")
        exact((trace[..., -1] ** 2).sum(-1), bank["effort"], "servo effort")
        violation = (exits(trace[..., 3:6]) | exits(trace[..., 6:9])).any(-1)
        exact(violation, bank["violation"], "joint workspace")
        near_dx = trace[..., 25, 3] - initial[:, None, None, 3, 3]
        far_dx = trace[..., 25, 6] - initial[:, None, None, 3, 6]
        exact(far_dx, bank["delta"][..., 0], "far delivery")
        contacts = bank["contact"]
        require((contacts == [True, False, True]).all(), "Contact mismatch")
        return np.log(np.clip(sensor, .001, None)), near_dx, far_dx, contacts[..., 0] & ~violation


def inventory(tag, arrays, data, target):
    sensor, near_dx, far_dx, valid = data
    panel = load_json(PANELS / f"{tag}_panel.json")
    with np.load(FIT / f"{tag}.npz", allow_pickle=False) as old:
        exact(old["t"], panel["model"], "prediction table")
        exact(old["p"], panel["probabilities"], "sensor marginal")
        exact(old["c"], panel["center"], "code centers")
        dev_count = len(old["x"])
    z = (sensor - panel["shift"]) / panel["scale"]
    norms = np.stack([np.sum((z - c)**2, axis=-1) for c in panel["center"]], axis=-1)
    labels = np.argmin(norms, axis=-1)
    rng = np.random.default_rng(190812)
    order = np.argsort(rng.uniform(size=(64, 128, 2, 16)), axis=-1)[..., :8]
    exact(arrays["order"], order, "inventory addresses")
    tokens, outcomes = arrays["x"], arrays["outcomes"]
    require(tokens.dtype == np.uint8 and tokens.shape == (N, 16), "Token format")
    require(outcomes.dtype == bool and outcomes.shape == (N, 64), "Outcome format")
    exact(tokens >> 4, np.tile(np.arange(16), (N, 1)), "token addresses")
    observed = labels[np.arange(64)[:, None, None, None], np.arange(2)[None, None, :, None], order]
    exact(tokens & 15, observed.reshape(N, 16), "sensor codes from raw probes")
    success = valid & (np.abs(near_dx - target) <= .03) & (np.abs(far_dx - .17) <= .03)
    delivered = np.stack([success[i][left[:, :, None], right[:, None, :]]
                          for i, (left, right) in enumerate(order.transpose(0, 2, 1, 3))])
    exact(outcomes, delivered.reshape(N, 64), "physical branch scores")
    table = np.asarray(panel["model"]).squeeze(-1)
    p = np.asarray(panel["probabilities"]).reshape(2, 16) * 2
    near(p.sum(1), [1., 1.], "role probabilities")
    return tokens, outcomes, table, p, dev_count


def policies(table, probabilities):
    joint = table[:16, :16]
    marginal = np.concatenate((table[:16, 16], table[16, :16]))
    last = np.maximum(np.maximum.outer(marginal, marginal), table[16, 16])
    last[:16, 16:] = np.maximum(last[:16, 16:], joint)
    last[16:, :16] = last[:16, 16:].T
    whole, one = [last], [last]
    for j in range(15, 2, -1):
        role = int(j >= 8)
        for seq, value in ((whole, whole[-1]), (one, last)):
            future = value[:, 16 * role:16 * (role + 1)]
            best = np.maximum(value[:, :, None], np.maximum(future[None, :, :], future[:, None, :]))
            weights = probabilities[role]
            # Preserve the locked reduction order for each near-tie comparison.
            seq.append(np.einsum("ijk,k->ij", best, weights) if seq is whole else best @ weights)
    yield "dp", whole[::-1]
    yield "one_event", one[::-1]
    yield "immediate", [last] * 14
    valuation = np.full((32, 32), -1.)
    valuation[:16, :16] = .5
    valuation[:16, 16:] = joint
    means = joint @ probabilities[1]
    for name, rank in [
        ("coverage", np.maximum(joint[None], joint[:, None]) @ probabilities[1]),
        ("peak", np.add.outer(joint.max(1), joint.max(1))),
        ("utility", np.add.outer(means, means)),
    ]:
        yield name, [rank] * 6 + [valuation] * 7 + [last]


def check_actions(arrays, x, table, p, tag):
    summary = {}

    def check(name, scores, drop_ties=None):
        chosen = arrays[name]
        require(chosen.shape == (N,) and chosen.dtype.kind in "iu" and (chosen >= 0).all()
                and (chosen < 64).all(), f"Invalid action {name}")
        winners = scores == scores.max(axis=1)[:, None]
        first = np.where(winners, np.arange(64), 64).min(axis=1)
        exact(chosen, first, f"{tag} {name} first-max ordering")
        summary[name] = dict(tied_actions=int((winners.sum(1) > 1).sum()), tied_decisions=drop_ties)

    def decode(name, retained, ties=None):
        codes = np.full((N, 16), 16)
        for token in retained.T:
            codes[ROWS, token >> 4] = token & 15
        scores = table[codes[:, :8, None], codes[:, None, 8:]]
        check(name, scores.reshape(N, 64), ties)

    for name, plan in policies(table, p):
        a, b = x[:, 0].copy(), x[:, 1].copy()
        ties = 0
        for value, token in zip(plan, x.T[2:], strict=True):
            i, j, k = [(u & 15) + 16 * (u >= 128) for u in (a, b, token)]
            bc, ac, ab = value[j, k], value[i, k], value[i, j]
            best = np.maximum(np.maximum(ab, bc), ac)
            ties += int(((bc == best).astype(int) + (ac == best) + (ab == best) > 1).sum())
            a, b = np.where(bc == best, b, a), np.where(ab > np.maximum(bc, ac), b, token)
        decode(name, np.stack((a, b), axis=1), ties)
    for name, mem in (("full", x), ("fifo", x[:, -2:]), ("empty", x[:, :0]), ("recent", x[:, :0])):
        decode(name, mem)
    rng = np.random.default_rng(77114)
    reservoir = x[:, :2].copy()
    for i in range(2, 16):
        replacement = rng.integers(0, i + 1, size=N)
        for slot in (0, 1):
            reservoir[:, slot] = np.where(replacement == slot, x[:, i], reservoir[:, slot])
    decode("reservoir", reservoir)

    for seed in SEEDS:
        weights = torch.load(FIT / f"{tag}_gru{seed}.pt", map_location="cpu", weights_only=True)
        cell = torch.nn.GRUCell(32, 2)
        cell.load_state_dict({name[5:]: val for name, val in weights.items() if name.startswith("cell.")})

        def layer(prefix, y):
            return F.linear(y, weights[prefix + ".weight"], weights[prefix + ".bias"])

        h = torch.zeros(N, 2)
        for byte in torch.from_numpy(x).unbind(1):
            codes = torch.stack((byte // 16, byte % 16), dim=1).long()
            feature = torch.cat([F.one_hot(codes, 16).flatten(1).float(), codes.float() / 7.5 - 1], dim=1)
            signal = layer("encoder.2", F.silu(layer("encoder.0", feature))).tanh()
            h = torch.round(cell(signal, h).clamp(-1., 1.) * 127.) / 127.
        raw = layer("head.4", F.silu(layer("head.2", F.silu(layer("head.0", h * 4)))))
        check(f"gru{seed}", raw.sigmoid().numpy())
    require(set(arrays.files) == set(summary) | {"outcomes", "x", "order"}, "Unexpected controller set")
    return summary


def verify_metrics(arrays, outcomes, names, results):
    rate = {name: outcomes[ROWS, arrays[name]].reshape(64, 128).sum(1) / 128 for name in names}
    rate["gru"] = sum(rate[f"gru{s}"] for s in SEEDS) / 3
    rate["state"] = outcomes.any(1).reshape(64, 128).mean(1)
    require(set(rate) == set(results), "Score panel mismatch")
    resamples = np.random.default_rng(290812).integers(64, size=(20000, 64))
    counts = np.stack([np.bincount(row, minlength=64) for row in resamples])
    differences = {}
    for name, success in rate.items():
        row = results[name]
        exact(row["fixture_rates"], success, f"{name} fixture means")
        for key, value in [("success", success), ("regret", rate["state"] - success),
                           ("dp_minus", rate["dp"] - success)]:
            boot = counts @ value * (100 / 64)
            ci = np.r_[value.mean() * 100, np.percentile(boot, [2.5, 97.5])]
            near(ci, row[key], f"{name} {key} paired interval")
            if key == "dp_minus":
                differences[name] = ci.tolist()
    return differences


def verify_timings(timing, dev_count, gaps):
    checks = {}
    for batch in (1, 128):
        meta = timing[str(batch)]
        rng = np.random.default_rng(55101 + batch)
        for _ in range(42):
            rng.choice(dev_count, batch, replace=False)
            rng.permutation(len(TIMED))
        indices = rng.integers(39, size=(10000, 39))
        samples = np.stack([meta["blocks"][k] for k in TIMED])
        require(samples.shape == (7, 39) and (samples > 0).all() and np.isfinite(samples).all(), "Timings")
        medians = np.median(samples, axis=1)
        sampled = np.median(samples[:, indices], axis=2)
        checks[batch] = {}
        for j, name in enumerate(TIMED):
            near(medians[j], meta["median_us_per_order"][name], f"latency {name}")
            ratio = medians[0] / medians[j]
            lo, hi = np.percentile(sampled[0] / sampled[j], [2.5, 97.5])
            near([ratio, lo, hi], meta["dp_over_method"][name], f"latency ratio {name}")
            checks[batch][name] = bool(gaps[name][1] > -2 and ratio <= .8 and hi < 1)
    return checks


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    results, lock, digest_bank = check_lock()
    data = physical()
    report = {"bank_sha256": digest_bank}
    for tag, target in (("pickup", .28), ("offset", .32)):
        path = HERE / f"{tag}_actions.npz"
        with np.load(path, allow_pickle=False) as arrays:
            x, outcomes, table, p, dev_count = inventory(tag, arrays, data, target)
            ties = check_actions(arrays, x, table, p, tag)
            gaps = verify_metrics(arrays, outcomes, ties, results[tag])
            cost = verify_timings(lock[tag], dev_count, gaps)
        report[tag] = dict(actions_sha256=digest(path), ties=ties, dp_minus_pp=gaps, cost_pass=cost)
    report["primary_pickup_win"] = report["pickup"]["dp_minus_pp"]["coverage"][1] > 0
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
