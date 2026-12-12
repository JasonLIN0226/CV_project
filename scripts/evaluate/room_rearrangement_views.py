"""Measure which future-moved objects retain visible reference evidence in a budgeted RoomR walkthrough."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random

import numpy as np

from room_rearrangement_manifest import REVISION, load_split, room_rows


THOR_COMMIT = "a9ccb07faf771377c9ff1615bfe7e0ad01968663"
SIDE = 224
ANCHORS = 8
HEADINGS = 4
BUDGET = 4
POSE_BYTES = 16  # xyz and yaw, four float32s. The fixed camera tilt is shared.
THRESHOLDS = (16, 32, 64)
DETECTION_SCORE = .35
VIEWS = ANCHORS * HEADINGS
BYTE_CAP = BUDGET * (SIDE**2 * 3 + POSE_BYTES)
THUMB_SIDE = math.isqrt((BYTE_CAP // VIEWS - POSE_BYTES) // 3)


def make_controller(cache):
    import ai2thor.build
    from ai2thor.controller import Controller
    from ai2thor.platform import CloudRendering

    class ProjectController(Controller):
        @property
        def base_dir(self):
            return str(cache / "simulator")

    ai2thor.build.base_url = ai2thor.build.base_url.replace("http://", "https://", 1)
    return ProjectController(platform=CloudRendering, commit_id=THOR_COMMIT, width=SIDE,
                             height=SIDE, quality="Low", scene="FloorPlan1", fieldOfView=90,
                             renderInstanceSegmentation=True, server_start_timeout=95)


def walkthrough(controller, room, episode):
    controller.reset(room)
    controller.step("PausePhysicsAutoSim", raise_for_failure=True)
    controller.step("TeleportFull", **episode["agent_position"],
                    rotation={"x": 0, "y": episode["agent_rotation"], "z": 0},
                    horizon=0, standing=True, forceAction=True, raise_for_failure=True)
    by_name = {o["name"]: o["objectId"] for o in controller.last_event.metadata["objects"]}
    for item in episode["openable_data"]:
        controller.step("OpenObject", objectId=by_name[item["name"]], openness=item["target_openness"],
                        forceAction=True, actionSimulationSeconds=.26, fixedDeltaTime=.02,
                        raise_for_failure=True)
    event = controller.step("SetObjectPoses", objectPoses=episode["target_poses"], placeStationary=False,
                            enablePhysicsJitter=True, forceRigidbodySleep=True, skipMoveable=True,
                            raise_for_failure=True)
    return {o["name"]: o["objectId"] for o in event.metadata["objects"]}


def viewpoints(controller, seed):
    positions = controller.step("GetReachablePositions", raise_for_failure=True).metadata["actionReturn"]
    positions = sorted(positions, key=lambda p: (p["x"], p["z"], p["y"]))
    if len(positions) < ANCHORS:
        raise ValueError("The room has fewer reachable positions than specified anchors")
    xz = np.array([[p["x"], p["z"]] for p in positions])
    rng = np.random.default_rng(seed)
    anchor = int(rng.integers(len(positions)))
    distances = np.full(len(positions), np.inf)
    for _ in range(ANCHORS):
        start = int(rng.integers(HEADINGS))
        for offset in range(HEADINGS):
            yield positions[anchor], 90 * ((start + offset) % HEADINGS)
        distances = np.minimum(distances, np.sum((xz - xz[anchor])**2, axis=1))
        anchor = int(np.argmax(distances))


def collect(controller, episode, room, index, keep_rgb=False):
    ids = walkthrough(controller, room, episode)
    candidates = sorted(o["name"] for o in episode["target_poses"])
    thumb_coords = ((np.arange(THUMB_SIDE) + .5) * SIDE / THUMB_SIDE).astype(int)
    pixels = np.zeros((VIEWS, len(candidates)), dtype=int)
    small_pixels = np.zeros_like(pixels)
    deltas, frames, previous = [], [], None
    seed = int.from_bytes(hashlib.sha256(f"room-walk/{room}/{index}".encode()).digest()[:8], "big")
    for i, (position, rotation) in enumerate(viewpoints(controller, seed)):
        event = controller.step("TeleportFull", **position, rotation={"x": 0, "y": rotation, "z": 0},
                                horizon=30, standing=True, forceAction=True, raise_for_failure=True)
        image = event.frame.astype(np.int16)
        if keep_rgb:
            frames.append(event.frame.copy())
        deltas.append(0. if previous is None else float(np.abs(image - previous).mean()))
        previous = image
        for j, name in enumerate(candidates):
            mask = event.instance_masks.get(ids[name])
            if mask is not None:
                pixels[i, j] = np.count_nonzero(mask)
                small_pixels[i, j] = np.count_nonzero(mask[np.ix_(thumb_coords, thumb_coords)])
    categories = [ids[name].split("|", 1)[0] for name in candidates]
    return candidates, pixels, small_pixels, deltas, frames, categories


def coverage_selection(evidence):
    kept = []
    for t in range(len(evidence)):
        kept.append(t)
        if len(kept) > BUDGET:
            options = [kept[:j] + kept[j + 1:] for j in range(len(kept))]
            # Prefer the older set on a tie. No information about the later shuffle enters here.
            kept = max(reversed(options), key=lambda rows: evidence[rows].max(axis=0).sum())
    return kept


class RGBDetector:
    def __init__(self):
        import torch
        from torchvision.models.detection import SSDLite320_MobileNet_V3_Large_Weights, ssdlite320_mobilenet_v3_large

        self.torch = torch
        use_cuda = False
        if torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability()
            use_cuda = f"sm_{major}{minor}" in torch.cuda.get_arch_list()
        self.device = torch.device("cuda" if use_cuda else "cpu")
        if not use_cuda:
            torch.set_num_threads(min(4, int(os.environ.get("SLURM_CPUS_PER_TASK", 1))))
        weights = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
        self.nclasses = len(weights.meta["categories"])
        self.model = ssdlite320_mobilenet_v3_large(weights=weights, progress=False).to(self.device).eval()

    def scores(self, frames):
        evidence = np.zeros((len(frames), self.nclasses), dtype=np.float32)
        with self.torch.inference_mode():
            for start in range(0, len(frames), 8):
                inputs = [self.torch.from_numpy(f).permute(2, 0, 1).to(self.device).float().div_(255)
                          for f in frames[start:start + 8]]
                for i, pred in enumerate(self.model(inputs), start):
                    keep = pred["scores"] >= DETECTION_SCORE
                    labels = pred["labels"][keep].cpu().tolist()
                    scores = pred["scores"][keep].cpu().tolist()
                    for label, confidence in zip(labels, scores):
                        evidence[i, label] = max(evidence[i, label], confidence)
        return evidence


def hindsight_count(visible):
    masks = {sum(1 << j for j in np.flatnonzero(row).tolist()) for row in visible}
    reachable = {0}
    for _ in range(BUDGET):
        reachable = {x | m for x in reachable for m in masks}
    return max(int(x).bit_count() for x in reachable)


def score(candidates, pixels, small_pixels, deltas, moved, detected=None, categories=None):
    moved_idx = [j for j, name in enumerate(candidates) if name in moved]
    top_change = np.argsort(-np.asarray(deltas), kind="stable")[:BUDGET]
    detected_rows = None if detected is None else coverage_selection(detected)
    types = np.asarray(categories) if categories is not None else None
    rows = {}
    for threshold in THRESHOLDS:
        visible = pixels >= threshold
        target = visible[:, moved_idx]
        oracle_coverage = coverage_selection(visible)
        random_count = sum(1 - math.comb(VIEWS - int(n), BUDGET) / math.comb(VIEWS, BUDGET)
                           for n in target.sum(axis=0))
        rows[threshold] = {
            "fifo": int(target[-BUDGET:].any(axis=0).sum()),
            "rgb_change": int(target[top_change].any(axis=0).sum()),
            "reservoir_expectation": random_count,
            "all_thumbnails": int((small_pixels[:, moved_idx] >= threshold).any(axis=0).sum()),
            "privileged_streaming_coverage": int(target[oracle_coverage].any(axis=0).sum()),
            "hindsight_four_views": hindsight_count(target),
            "full_history": int(target.any(axis=0).sum()),
        }
        if detected_rows is not None:
            rows[threshold]["rgb_detected_category_coverage"] = int(target[detected_rows].any(axis=0).sum())
        if types is not None:
            columns = [visible[:, types == label].any(axis=1) for label in np.unique(types)]
            by_type = np.column_stack(columns) if columns else visible
            categories_kept = coverage_selection(by_type)
            rows[threshold]["privileged_category_coverage"] = int(target[categories_kept].any(axis=0).sum())
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--detector", action="store_true", help="Use a frozen RGB detector on a disjoint 60-episode screen")
    mode.add_argument("--categories", action="store_true", help="Compare true category and instance coverage on the same 60 episodes")
    args = parser.parse_args()
    val = load_split(args.cache / "data", "val")
    pilot_rooms = {f"FloorPlan{i}" for low in (21, 221, 321, 421) for i in (low, low + 1)}
    if args.detector or args.categories:
        # Draw three episodes per room without consulting the shuffle or the pilot outcomes.
        rng = random.Random(271828)
        selection = {room: rng.sample([i for i in range(len(val[room])) if i not in (0, 17)], 3)
                     for room in sorted(val)}
    else:
        selection = {room: (0, 17) for room in pilot_rooms}
    chosen = {room: val[room] for room in selection}
    episodes = []
    detector = RGBDetector() if args.detector else None
    controller = make_controller(args.cache)
    try:
        for room, index, _, moved, episode in room_rows(chosen):
            if index not in selection[room]:
                continue
            print(f"Walkthrough {room}/{index}", flush=True)
            candidates, pixels, small_pixels, deltas, frames, categories = collect(controller, episode, room, index, args.detector)
            detected = None if detector is None else detector.scores(frames)
            counts = score(candidates, pixels, small_pixels, deltas, moved, detected, categories if args.categories else None)
            episodes.append(dict(room=room, index=index, moved=len(moved), candidates=len(candidates),
                                 counts=counts, mean_rgb_change=float(np.mean(deltas[1:]))))
            if detected is not None:
                episodes[-1]["distinct_detected_categories"] = int((detected > 0).any(axis=0).sum())
    finally:
        controller.stop()
    aggregate = {k: {m: sum(e["counts"][k][m] for e in episodes) for m in episodes[0]["counts"][k]}
                 for k in THRESHOLDS}
    report = dict(dataset_revision=REVISION, thor_commit=THOR_COMMIT, split="val", views=VIEWS,
                  byte_cap=BYTE_CAP, pose_bytes=POSE_BYTES, small_side=THUMB_SIDE,
                  thumbnails_bytes=VIEWS * (3 * THUMB_SIDE**2 + POSE_BYTES),
                  moved_total=sum(e["moved"] for e in episodes), counts=aggregate, episodes=episodes)
    if detector is not None:
        report["detector"] = dict(weights="SSDLite320_MobileNet_V3_Large_Weights.COCO_V1", device=str(detector.device),
                                  confidence=DETECTION_SCORE, episode_draw_seed=271828, calls_per_episode=VIEWS)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
