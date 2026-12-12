"""Screen the public RoomR development splits for competition between object memories."""

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import pickle
from statistics import mean, median
from urllib.request import urlopen


REVISION = "7fcf881b09ddd88be37ee87bbeea319c01e62bc4"
CHECKSUMS = {
    "train": "e07f0324287d9a28fee7cc1d8a630818bfa9c2d73ac1935eed388bf3bf08336b",
    "val": "06e82da9b5e0cb7ea9ddcbfea5e052a506c72fd2af13509f1e4a964a8e888cc8",
}
TRANSLATION_M = 0.20


class PrimitiveManifest(pickle.Unpickler):
    def find_class(self, module, name):
        raise ValueError(f"Unexpected class in the RoomR manifest: {module}.{name}")


def load_split(cache, split):
    digest = CHECKSUMS[split]
    path = cache / f"{split}-{digest[:12]}.pkl.gz"
    if path.exists():
        blob = path.read_bytes()
    else:
        url = f"https://raw.githubusercontent.com/allenai/ai2thor-rearrangement/{REVISION}/data/2023/{split}.pkl.gz"
        with urlopen(url, timeout=45) as response:
            blob = response.read()
    if hashlib.sha256(blob).hexdigest() != digest:
        raise ValueError(f"Checksum mismatch for {split}")
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        path.write_bytes(blob)
    return PrimitiveManifest(io.BytesIO(gzip.decompress(blob))).load()


def room_rows(rooms):
    for room, episodes in sorted(rooms.items()):
        for index, episode in enumerate(episodes):
            before = {o["name"]: o["position"] for o in episode["target_poses"]}
            after = {o["name"]: o["position"] for o in episode["starting_poses"]}
            if before.keys() != after.keys():
                raise ValueError(f"Unmatched object identities in {room}/{index}")
            moved = {name for name in before if math.dist([before[name][k] for k in "xyz"],
                                                          [after[name][k] for k in "xyz"]) >= TRANSLATION_M}
            yield room, index, sorted(before), moved, episode


def object_type(name):
    return name.split("_", 1)[0]


def fit_type_prior(rooms):
    seen, changed = Counter(), Counter()
    for _, _, names, moved, _ in room_rows(rooms):
        seen.update(map(object_type, names))
        changed.update(map(object_type, moved))
    base = sum(changed.values()) / sum(seen.values())
    return {key: (changed[key] + 20 * base) / (n + 20) for key, n in seen.items()}, base


def evaluate(train, val):
    prior, default = fit_type_prior(train)
    rows = list(room_rows(val))
    positions = [r for r in rows if r[3]]
    capacities = {}
    for budget in (1, 4, 8):
        by_room = defaultdict(list)
        for room, index, names, moved, _ in positions:
            # The fixed hash only breaks equal class scores. It sees no shuffle outcome.
            def rank(name):
                tie = hashlib.sha256(f"{room}/{index}/{name}".encode()).digest()
                return -prior.get(object_type(name), default), tie

            kept = set(sorted(names, key=rank)[:budget])
            by_room[room].append((min(budget, len(names)) / len(names),
                                  len(kept & moved) / len(moved),
                                  min(budget, len(moved)) / len(moved)))
        room_scores = {room: list(map(mean, zip(*values))) for room, values in by_room.items()}
        capacities[budget] = dict(zip(("uniform", "type_prior", "hindsight"), map(mean, zip(*room_scores.values()))))
        capacities[budget]["per_room"] = room_scores
    return {
        "revision": REVISION, "sha256": CHECKSUMS, "translation_m": TRANSLATION_M,
        "fit_rooms": len(train), "fit_episodes": sum(map(len, train.values())),
        "validation_rooms": len(val), "validation_episodes": len(rows),
        "median_pickupable_objects": median(len(r[2]) for r in rows),
        "episodes_with_translation": len(positions),
        "median_objects_translated_given_translation": median(len(r[3]) for r in positions),
        "official_episodes_with_both_position_and_openness_changes": sum(
            r[4]["position_diff_count"] > 0 and r[4]["open_diff_count"] > 0 for r in rows),
        "macro_room_recall_given_translation": capacities,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    report = evaluate(load_split(args.cache, "train"), load_split(args.cache, "val"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
