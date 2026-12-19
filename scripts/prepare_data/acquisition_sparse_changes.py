"""Fresh v5c distractors during a longer physical hold, paired to the static replay."""
from __future__ import annotations

import importlib.metadata
import json
import multiprocessing
from pathlib import Path

from scripts.prepare_data import acquisition_sparse_hold as H
from scripts.prepare_data.acquisition_sparse_hold import (
    OUT, WORK, ROOT, BANK, S, IDS, LAST_HOLD, DELAYS, CHECK, require, array_hash, sha,
)
import numpy as np

BASE = 10_000
BEGIN = LAST_HOLD + 1


def paired_run(spec, sibling, delay, fresh):
    """Observe each post-solve impulse without changing the original contact handler."""
    make, draw, steps = S.make_env, S.draw_distractors, S.v2.HOLD_STEPS
    events, ticks, sampled = [], [], []

    def measured(cog):
        env = make(cog)
        contact, step = env._handle_collision, env.step

        def monitor(arbiter, space, data):
            if ticks:
                events.append((len(ticks), *arbiter.total_impulse))
            return contact(arbiter, space, data)

        def advance(action):
            ticks.append(1)
            return step(action)

        env._handle_collision = monitor
        env.step = advance
        return env

    def dots(rgb, seed, t):
        if BEGIN <= t < BEGIN+delay:
            index = BASE+t-BEGIN
            sampled.append(index)
        else:
            index = H.clock(t, delay)
        return draw(rgb, seed, index)

    try:
        S.make_env = measured
        if fresh:
            S.draw_distractors = dots
            S.v2.HOLD_STEPS = steps+delay
            moved, actions, phase = S.run_episode(spec, sibling)
            CHECK(sampled, np.arange(BASE, BASE+delay))
        else:
            moved, actions, phase = H.longer(spec, sibling, delay)
        require(len(ticks) == len(actions) and len(events) > 0, "missing simulator steps or impulses")
        impulses = np.asarray(events, dtype=np.float64)
        require(np.isfinite(impulses).all() and np.any(impulses[:, 1:] != 0.), "impulse logging")
        return moved, actions, phase, impulses
    finally:
        S.make_env, S.draw_distractors, S.v2.HOLD_STEPS = make, draw, steps


def reconstruct(native, codes, novel):
    idx = np.asarray(codes, dtype=int)
    out = native[np.maximum(idx, 0)].copy()
    if (idx < 0).any():
        out[idx < 0] = np.asarray(novel)[-1-idx[idx < 0]]
    return out


def simulate(record, references, static_images):
    sid, seed = record["id"], record["environment_seed"]
    require(sid in IDS and 2026162000 <= seed < 2026163000, "validation only")
    spec = S.sample_family(seed)
    sibling = H.generator.sibling_classes(seed)[int(sid[-1])]
    native, controls, phase = S.run_episode(spec, sibling)
    q = phase.index("test")-1
    rgb = native["rgb"]
    require(array_hash(rgb) == record["rgb"] and array_hash(controls.astype(np.float32)) ==
            record["actions_absolute"], "native RGB or controls mismatch")
    require(phase.index("gap") == BEGIN and q == record["query"] and len(rgb) < BASE, "source clock")
    CHECK(np.arange(spec.marker_start, spec.marker_start+3), record["marker"])
    normalize = H.generator.normalize_actions
    archive = {array_hash(frame): t for t, frame in enumerate(rgb[:q+1])}
    local, rows = {}, {}
    for d in DELAYS:
        ref = references[str(d)]
        static, u, labels, original_events = paired_run(spec, sibling, d, False)
        moved, actions, stages, events = paired_run(spec, sibling, d, True)
        end = BEGIN+d
        rs = q-S.RECENT_LENGTH+1
        physical = np.asarray([H.clock(t, d) for t in range(len(stages))])
        command = physical[1:]-1
        CHECK(ref["action_map"], command)
        CHECK(controls[command], actions)
        CHECK(u, actions)
        CHECK(stages, labels)
        CHECK(stages, np.asarray(phase)[physical])
        CHECK(original_events, events)
        require(events[0, 0] > q+d and not moved["contacts"][:q+d+1].any(), "pre-query contact")
        for field in ("contacts", "pose", "keypoints", "agent"):
            CHECK(static[field], moved[field])
        require(moved["marker_px"] == native["marker_px"][:BEGIN]+[None]*d+native["marker_px"][BEGIN:],
                "marker position or schedule changed")
        CHECK(static["rgb"], reconstruct(rgb, ref["frame_map"], static_images))
        CHECK(array_hash(static["rgb"]), ref["receipts"]["rgb"])
        CHECK(moved["rgb"][:BEGIN], static["rgb"][:BEGIN])
        CHECK(moved["rgb"][end:], static["rgb"][end:])
        CHECK(moved["rgb"][rs+d:], rgb[rs:])
        CHECK(actions[rs+d:], controls[rs:])
        CHECK(normalize(actions.astype(np.float32)), normalize(controls.astype(np.float32))[command])
        CHECK(array_hash(actions.astype(np.float32)), ref["receipts"]["actions_absolute"])
        CHECK(np.flatnonzero([dot is not None for dot in moved["marker_px"]]), record["marker"])
        dots = moved["distractors"][BEGIN:end]
        require(all(1 <= len(v) <= 2 for v in dots), "incorrect distractor count")
        if d == DELAYS[0]:
            short = moved["rgb"].copy()
            dot_prefix = dots
        else:
            n = DELAYS[0]
            CHECK(short[:BEGIN+n], moved["rgb"][:BEGIN+n])
            CHECK(short[BEGIN+n:], moved["rgb"][end:])
            require(dots[:n] == dot_prefix, "short and long distractor streams differ")
        mapped = []
        for frame, source in zip(moved["rgb"], physical, strict=True):
            if np.array_equal(frame, rgb[source]):
                mapped.append(int(source))
                continue
            h = array_hash(frame)
            if h in archive:
                CHECK(rgb[archive[h]], frame)
                mapped.append(archive[h])
            else:
                if h not in local:
                    local[h] = (len(local), frame.copy())
                else:
                    CHECK(local[h][1], frame)
                mapped.append(-1-local[h][0])
        CHECK(reconstruct(rgb, mapped, [v[1] for v in local.values()]), moved["rgb"])
        CHECK(mapped[rs+d:], np.arange(rs, len(rgb)))
        receipt = dict(rgb=array_hash(moved["rgb"]), actions_absolute=array_hash(actions.astype(np.float32)),
                       normalized=array_hash(normalize(actions.astype(np.float32))),
                       targets=[array_hash(moved["rgb"][q+d+h]) for h in (6, 12)],
                       suffix=array_hash(moved["rgb"][rs+d:]), impulses=array_hash(events),
                       post_solve_events=len(events), static_rgb=ref["receipts"]["rgb"],
                       hold_frames_changed=int((moved["rgb"][BEGIN:end] != static["rgb"][BEGIN:end])
                                               .any((1, 2, 3)).sum()),
                       clock_changed=int((moved["rgb"] != rgb[physical]).any((1, 2, 3)).sum()),
                       new_observations=sum(t < 0 for t in mapped),
                       distractor_clocks=[BASE, BASE+d-1], one_dot=sum(len(v) == 1 for v in dots),
                       two_dots=sum(len(v) == 2 for v in dots),
                       map_rgb_errors=0, suffix_rgb_errors=0, action_errors=0,
                       static_state_errors=0, static_impulse_errors=0,
                       static_outside_hold_rgb_errors=0, short_prefix_errors=0)
        for field in ("targets", "suffix"):
            CHECK(receipt[field], record[field])
            CHECK(receipt[field], ref["receipts"][field])
        rows[str(d)] = dict(frame_map=mapped, action_map=command.tolist(), query=q+d, receipts=receipt)
    return rows, local, normalize(controls.astype(np.float32))[:q+12]


def family(task):
    S.MARKER_RADIUS_PX, S.DISTRACTOR_DOTS = 4, 2
    records, references, static_images = task
    rows, originals = [], []
    for i, (record, ref) in enumerate(zip(records, references, strict=True)):
        result, images, actions = simulate(record, ref, static_images)
        if i == 0:
            shared = images
        else:
            require(list(images) == list(shared), "inconsistent sibling RGB hashes")
            for h in images:
                CHECK(images[h][1], shared[h][1])
            for d in result:
                for key in ("frame_map", "action_map", "query"):
                    CHECK(result[d][key], rows[0][d][key])
        rows.append(result)
        originals.append(actions)
    return rows, originals, shared


def main():
    prior = json.loads((OUT/"hold_replay.json").read_text())
    baseline = prior["versions"]["v5c"]
    metadata = json.loads((OUT/"native_hashes.json").read_text())["v5c"]
    CHECK(baseline["ids"], IDS)
    CHECK([r["id"] for r in metadata], IDS)
    for r, original in zip(baseline["native"], metadata, strict=True):
        for key, value in original.items():
            CHECK(r[key], value)
    for path, checksum in prior["hashes"].items():
        require(sha(ROOT/path) == checksum, f"source changed: {path}")
    for name, v in prior["packages"].items():
        require(importlib.metadata.version(name) == v, f"package changed: {name}")
    source = ROOT/baseline["new_rgb_file"]
    CHECK(sha(source), baseline["new_rgb_sha256"])
    static_images = np.load(source, allow_pickle=False)
    CHECK([array_hash(a) for a in static_images], baseline["novel_sha256"])
    CHECK(sha(BANK/"v5c"/"validation.pt"), baseline["validation_sha256"])
    CHECK(sha(BANK/"v5c"/"groups.json"), baseline["groups_sha256"])
    keys = ("frame_map", "action_map", "query", "receipts")
    references = [{d: {k: row[k][i] for k in keys} for d, row in baseline["delays"].items()}
                  for i in range(len(IDS))]
    tasks = [(baseline["native"][i:i+3], references[i:i+3], static_images) for i in range(0, len(IDS), 3)]
    delays = {str(d): {k: [] for k in keys} for d in DELAYS}
    unique, normalized = {}, []
    with multiprocessing.get_context("spawn").Pool(2) as pool:
        for i, (siblings, actions, images) in enumerate(pool.imap(family, tasks), 1):
            local_to_global = {}
            for h, (ix, image) in images.items():
                if h not in unique:
                    unique[h] = (len(unique), image)
                CHECK(image, unique[h][1])
                local_to_global[-1-ix] = -1-unique[h][0]
            for rows in siblings:
                for d, row in rows.items():
                    row["frame_map"] = [local_to_global[t] if t < 0 else t for t in row["frame_map"]]
                    for key in keys:
                        delays[d][key].append(row[key])
                CHECK(rows["64"]["frame_map"][:BEGIN+64], rows["192"]["frame_map"][:BEGIN+64])
            normalized.extend(actions)
            if i % 4 == 0:
                print("v5c", i, "of 32 families verified,", len(unique), "unique images", flush=True)
    for d, row in delays.items():
        CHECK(row["query"], baseline["delays"][d]["query"])
        require(row["action_map"] == baseline["delays"][d]["action_map"], "action map changed")
        require(len(row["receipts"]) == 96, "partial output")
        row.update(valid=True, new_occurrences=sum(r["new_observations"] for r in row["receipts"]))
    raw = np.stack([v[1] for v in unique.values()])
    CHECK([array_hash(frame) for frame in raw], list(unique))
    path = WORK/"changes_new_v5c.npy"
    report = {k: baseline[k] for k in ("ids", "native", "query", "marker", "insert_after")}
    report.update(delays=delays, novel_sha256=list(unique), novel_count=len(raw),
                  new_rgb_file=str(path.relative_to(ROOT)))
    H.verify_validation({"v5c": (report, raw, normalized)})
    if path.exists():
        CHECK(np.load(path, allow_pickle=False), raw)
    else:
        with path.open("xb") as file:
            np.save(file, raw, allow_pickle=False)
    report["new_rgb_sha256"] = sha(path)
    sources = [Path(__file__), Path(H.__file__), OUT/"hold_replay.json", OUT/"native_hashes.json", source]
    result = dict(versions={"v5c": report}, errors=0, delays=DELAYS,
                  rule="Insert after frame 42. Use standard v5c distractor clock 10000+j on extra step j. Resume 43.",
                  negative_codes="new_rgb[-1-code]", packages=prior["packages"],
                  hashes={str(p.relative_to(ROOT)): sha(p) for p in sources})
    text = json.dumps(result, allow_nan=False, separators=(",", ":"))+"\n"
    destination = OUT/"changes_replay.json"
    if destination.exists():
        require(destination.read_text() == text, "receipt mismatch")
    else:
        with destination.open("x") as file:
            file.write(text)
    print("Verified", destination, flush=True)


if __name__ == "__main__":
    main()
