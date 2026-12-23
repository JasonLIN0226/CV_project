"""Check pinned controller, valid rollout clocks and original training-table agreement."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import space
from scripts.evaluate.space_pusht_inputs import load, FIRST

REV = "5a073bcc303f006834bfb6ae0010c11747ded615"


def verify_dependency():
    source = Path(space.__file__).parents[2]
    with ZipFile(source) as z:
        if z.comment.decode() != REV:
            raise ValueError("Expected pinned SPACE archive")
    return REV


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data-root", "work", "out", "artifacts"):
        p.add_argument("--"+name, type=Path, required=True)
    args = p.parse_args()
    result = {"upstream": verify_dependency(), "readers": []}
    for v in ("v5b", "v5c"):
        for seed in (17, 29, 43):
            s = load(args.data_root, args.work, v, seed)
            n = s.q[s.train] - FIRST + 1
            stats = dict(version=v, seed=seed, shortest=int(n.min()), longest=int(n.max()),
                         valid32=int(np.sum(n >= 32)), eligible=int(np.maximum(n-31, 0).sum()),
                         **s.validate())
            print(stats)
            if stats["valid32"] < 32 or stats["longest"] <= 32:
                raise ValueError("Insufficient 32-update training trajectories for SPACE")
            result["readers"].append(stats)
    (args.out / "preflight.json").write_text(json.dumps(result, indent=2)+"\n")
