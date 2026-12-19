"""Generate the first valid v5c families in seed order, or replay validation."""
import os
from pathlib import Path

import numpy as np

from bounded_memory.environments.pusht import prepare_pusht_cog_marker_v5c_data as G
from bounded_memory.environments.pusht.corpora import VERSIONS
from scripts.evaluate.acquisition_content_control import Study, packages, sha


def collect():
    run = Study("collect")
    import gym_pusht.envs.pusht as env
    run.runtime(dict(packages=packages(["gym-pusht", "gymnasium", "pymunk", "shapely", "numpy",
                                       "opencv-python-headless", "pygame"]), gym=sha(Path(env.__file__))))
    G.cue.MARKER_RADIUS_PX, G.cue.DISTRACTOR_DOTS = 4, 2
    fresh = run.cfg["proposed_fresh_block"]
    begin = G.SPLIT_BASE_SEEDS["validation"] if run.dev else fresh["start"]
    if not run.dev and any(begin < s+1000 and s < begin+fresh["candidates"] for s in G.SPLIT_BASE_SEEDS.values()):
        raise ValueError("Overlap with original seeds")
    dest = run.staged / "raw.npz"
    if dest.exists():
        raise FileExistsError(dest)
    source = run.scratch / "pusht" / VERSIONS["v5c"]["corpus"]
    accepted, rejected = [], []
    rgb, actions, clocks, lengths = [], [], [], []
    for seed in range(begin, begin+fresh["candidates"]):
        sample = G.collect_candidate((run.mode, seed))
        if not sample["valid"]:
            rejected.append(dict(seed=seed, reasons=sample["reasons"]))
            continue
        q = sample["result"]["query_frame"]
        if not 50 <= q <= 56:
            raise ValueError("Generator clock outside prespecified limits")
        absolute = sample["actions"].astype(np.float32)
        normalized = G.normalize_actions(absolute)
        for sibling, key in enumerate(G.sibling_classes(seed)):
            frames = sample["runs"][key]["rgb"]
            if (len(frames) != len(absolute)+1 or len(frames) <= q+12 or frames.shape[1:] != (96, 96, 3)
                    or frames.dtype != np.uint8 or not np.isfinite(normalized).all()):
                raise ValueError("Bad generator output")
            if run.dev:
                old = source / "observations" / f"cog_validation_{len(accepted):03d}_s{sibling}.npz"
                with np.load(old, allow_pickle=False) as ref:
                    for name, value in (("rgb", frames), ("actions_absolute", absolute),
                                        ("actions_normalized", normalized), ("timestamps", np.arange(len(frames)))):
                        np.testing.assert_array_equal(value, ref[name])
            rgb.append(frames)
            actions.append(normalized)
            lengths.append(len(frames))
            clocks.append(q)
        accepted.append(seed)
        if len(accepted) == fresh["accepted_families"]:
            break
    if len(accepted) != 32 or len(clocks) != 96:
        raise ValueError("Insufficient valid families")
    with dest.with_suffix(".tmp").open("xb") as f:
        np.savez(f, rgb=np.concatenate(rgb), actions=np.concatenate(actions), lengths=lengths, q=clocks)
    os.replace(dest.with_suffix(".tmp"), dest)
    run.save(dict(accepted=accepted, rejected=rejected, episodes=len(clocks), frames=sum(lengths),
                  actions=sum(lengths)-len(lengths), matched_original=96 if run.dev else None), [dest.name])


if __name__ == "__main__":
    collect()
