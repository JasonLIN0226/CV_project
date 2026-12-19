"""Replay the exact PushT validation setups with longer physical rendezvous holds."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import multiprocessing
import os
from pathlib import Path
import sys

for variable in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SIM = ROOT/"src/bounded_memory/environments/pusht"
sys.path.insert(0, str(SIM))
import prepare_pusht_cog_marker_v5c_data as generator

S = generator.cue
OUT = ROOT/"runs/acquisition_sparse_20261214"
WORK = ROOT/"build/acquisition_sparse_20261214"
BANK = ROOT/"build/acquisition_crossover_local_20261212/acquisition_pusht_20261212"
DELAYS = (64, 192)
VERSIONS = ("v5b", "v5c")
LAST_HOLD = 42
IDS = [f"cog_validation_{i:03d}_s{j}" for i in range(32) for j in range(3)]
CHECK = np.testing.assert_array_equal


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def array_hash(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def clock(t, delay):
    if t <= LAST_HOLD:
        return t
    return max(LAST_HOLD, t-delay)


def longer(spec, sibling, delay):
    """Keep the PD control active for every extra step, freezing only the v5c visual clock."""
    native_hold, draw = S.v2.HOLD_STEPS, S.draw_distractors
    try:
        S.v2.HOLD_STEPS = native_hold+delay
        S.draw_distractors = lambda rgb, seed, t: draw(rgb, seed, clock(t, delay))
        return S.run_episode(spec, sibling)
    finally:
        S.v2.HOLD_STEPS, S.draw_distractors = native_hold, draw


def replay(task):
    version, record = task
    S.MARKER_RADIUS_PX = 4
    S.DISTRACTOR_DOTS = 2 if version == "v5c" else 0
    identity = record["id"]
    seed = record["environment_seed"]
    spec = S.sample_family(seed)
    sibling = generator.sibling_classes(seed)[int(identity[-1])]
    native, actions, phase = S.run_episode(spec, sibling)
    rgb, absolute = native["rgb"], actions.astype(np.float32)
    require(array_hash(rgb) == record["rgb"], f"{version} {identity} original RGB")
    require(array_hash(absolute) == record["actions_absolute"], f"{identity} original actions")
    q = phase.index("test")-1
    require(phase.index("gap") == LAST_HOLD+1 and phase[LAST_HOLD] == "hold", "hold index")
    require(q+12 < len(rgb) and not native["contacts"][:q+1].any(), "native probe")
    marker = np.flatnonzero([point is not None for point in native["marker_px"]])
    CHECK(marker, np.arange(spec.marker_start, spec.marker_start+3))
    result = {}
    for extra in DELAYS:
        moved, trial, stages = longer(spec, sibling, extra)
        frames = np.array([clock(t, extra) for t in range(len(moved["rgb"]))])
        controls = frames[1:]-1
        CHECK(trial, actions[controls])
        CHECK(stages, np.array(phase)[frames])
        CHECK([p is not None for p in moved["marker_px"]], np.isin(np.arange(len(frames)), marker))
        require(stages.index("test") == q+extra+1 and not moved["contacts"][:q+extra+1].any(),
                "pre-query contact or clock")
        CHECK(moved["rgb"][:LAST_HOLD+1], rgb[:LAST_HOLD+1])
        suffix = q-S.RECENT_LENGTH+1
        CHECK(moved["rgb"][suffix+extra:], rgb[suffix:])
        CHECK(trial[suffix+extra:], actions[suffix:])
        CHECK(moved["contacts"][suffix+extra:], native["contacts"][suffix:])
        source = frames.copy()
        unmapped = {}
        diff = (moved["rgb"] != rgb[source]).any((1, 2, 3))
        for index in np.flatnonzero(diff):
            frame = moved["rgb"][index]
            # Do not look up embeddings after q. Such a match is unavailable at the write.
            match = np.flatnonzero((rgb[:q+1] == frame).all((1, 2, 3)))
            if len(match):
                source[index] = int(match[0])
            else:
                code = array_hash(frame)
                unmapped.setdefault(code, frame.copy())
                source[index] = -1-list(unmapped).index(code)
        reconstructed = rgb[np.maximum(source, 0)].copy()
        for j, image in enumerate(unmapped.values()):
            reconstructed[source == -1-j] = image
        CHECK(reconstructed, moved["rgb"])
        CHECK(source[suffix+extra:], np.arange(suffix, len(rgb)))
        normalized = generator.normalize_actions(absolute)
        CHECK(normalized[controls], generator.normalize_actions(trial.astype(np.float32)))
        def error(field):
            return float(np.abs(moved[field][suffix+extra:]-native[field][suffix:]).max())
        result[extra] = dict(frame_map=source, action_map=controls, unmapped=unmapped, query=q+extra,
            receipt=dict(rgb=array_hash(moved["rgb"]), actions_absolute=array_hash(trial.astype(np.float32)),
                         normalized=array_hash(normalized[controls]), suffix=array_hash(moved["rgb"][suffix+extra:]),
                         targets=[array_hash(moved["rgb"][q+extra+h]) for h in (6, 12)],
                         clock_changed=int(diff.sum()), new_observations=int((source < 0).sum()),
                         suffix_rgb_errors=0, action_errors=0, map_rgb_errors=0,
                         max_suffix_agent_error=error("agent"), max_suffix_pose_error=error("pose"),
                         max_suffix_keypoint_error=error("keypoints")))
    info = dict(**record, marker=marker.tolist(), frames=len(rgb), query=q,
                suffix=array_hash(rgb[q-S.RECENT_LENGTH+1:]), targets=[array_hash(rgb[q+h]) for h in (6, 12)])
    return info, generator.normalize_actions(absolute)[:q+12], result


def collect(pool, version, records):
    CHECK([x["id"] for x in records], IDS)
    seeds = np.array([x["environment_seed"] for x in records]).reshape(32, 3)
    CHECK(seeds, seeds[:, :1].repeat(3, 1))
    require(len(set(seeds[:, 0])) == 32 and np.all((2026162000 <= seeds) & (seeds < 2026163000)),
            "unexpected split")
    info, normalized, images = [], [], {}
    order = []
    delays = {str(d): dict(frame_map=[], action_map=[], query=[], receipts=[]) for d in DELAYS}
    for i, (rec, actions, variants) in enumerate(pool.imap(replay, [(version, r) for r in records]), 1):
        info.append(rec)
        normalized.append(actions)
        for delay, variant in variants.items():
            d = delays[str(delay)]
            fmap = variant["frame_map"]
            local = list(variant["unmapped"].items())
            for key, image in local:
                if key not in images:
                    images[key] = image
                    order.append(key)
                CHECK(images[key], image)
            # Translate local negative codes to the per-version global table in one pass.
            source = [int(t) if t >= 0 else -1-order.index(local[-1-t][0]) for t in fmap]
            CHECK([order[-1-j] for j in source if j < 0], [local[-1-j][0] for j in fmap if j < 0])
            d["frame_map"].append(source)
            d["action_map"].append(variant["action_map"].tolist())
            d["query"].append(variant["query"])
            d["receipts"].append(variant["receipt"])
            CHECK(variant["receipt"]["targets"], rec["targets"])
            CHECK(variant["receipt"]["suffix"], rec["suffix"])
        if i % 24 == 0:
            print(version, i, "trajectories, novel images", len(images), flush=True)
    groups = [r["id"].rsplit("_s", 1)[0] for r in records]
    CHECK(json.loads((BANK/version/"groups.json").read_text()), groups)
    for delay, d in delays.items():
        for k in range(0, len(records), 3):
            for field in ("frame_map", "action_map", "query"):
                CHECK(d[field][k], d[field][k+1])
                CHECK(d[field][k], d[field][k+2])
        d["valid"] = True
        d["new_occurrences"] = sum(v["new_observations"] for v in d["receipts"])
    array = np.stack(list(images.values())) if images else np.empty((0, 96, 96, 3), np.uint8)
    report = dict(ids=IDS, native=info, query=[r["query"] for r in info], marker=[r["marker"] for r in info],
                  insert_after=LAST_HOLD, delays=delays, novel_sha256=order, novel_count=len(order),
                  new_rgb_file=str((WORK/f"hold_new_{version}.npy").relative_to(ROOT)))
    return report, array, normalized


def verify_validation(banks):
    sys.path.append(str(Path(sys.base_prefix)/"lib/python3.11/site-packages"))
    import torch

    torch.set_num_threads(1)
    for version, (report, _, normalized) in banks.items():
        path = BANK/version/"validation.pt"
        cache = torch.load(path, map_location="cpu", weights_only=True)
        CHECK(cache["q"].numpy(), report["query"])
        for actions, saved in zip(normalized, cache["actions"].numpy(), strict=True):
            CHECK(actions, saved[:len(actions)])
        report["validation_sha256"] = sha(path)
        report["groups_sha256"] = sha(BANK/version/"groups.json")
        report["matched_validation_actions"] = len(normalized)


def main():
    sources = [Path(__file__), OUT/"native_hashes.json", OUT/"hold_plan.md", Path(generator.__file__),
               Path(S.__file__), Path(S.v1.__file__), Path(S.v2.__file__),
               SIM/"prepare_pusht_cog_v4_data.py", SIM/"pusht.py"]
    manifest = json.loads((OUT/"native_hashes.json").read_text())
    for key in VERSIONS:
        CHECK([r["id"] for r in manifest[key]], IDS)
    with multiprocessing.get_context("spawn").Pool(2) as pool:
        banks = {v: collect(pool, v, manifest[v]) for v in VERSIONS}
    verify_validation(banks)
    versions = {}
    for version, (row, images, _) in banks.items():
        path = ROOT/row["new_rgb_file"]
        if path.exists():
            CHECK(np.load(path, allow_pickle=False), images)
        else:
            with path.open("xb") as f:
                np.save(f, images, allow_pickle=False)
        row["new_rgb_sha256"] = sha(path)
        versions[version] = row
    for key in ("query", "marker"):
        CHECK(versions["v5b"][key], versions["v5c"][key])
    report = dict(versions=versions, errors=0, delays=DELAYS,
                  rule="Insert after 42. Hold target unchanged. Freeze v5c visual clock at 42. Resume at 43.",
                  negative_codes="new_rgb[-1-code]", hashes={str(p.relative_to(ROOT)): sha(p) for p in sources},
                  packages={n: importlib.metadata.version(n) for n in
                            ("gym-pusht", "pymunk", "gymnasium", "pygame", "numpy", "opencv-python", "shapely")})
    dest = OUT/"hold_replay.json"
    output = json.dumps(report, allow_nan=False, separators=(",", ":"))+"\n"
    if dest.exists():
        require(dest.read_text() == output, "replay receipt changed")
    else:
        with dest.open("x") as f:
            f.write(output)
    print("Verified", dest, flush=True)


if __name__ == "__main__":
    main()
