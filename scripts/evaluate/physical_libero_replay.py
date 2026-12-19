"""Re-execute the chosen LIBERO continuations from saved integration states."""
from pathlib import Path
import argparse
import json

import numpy as np

from scripts.evaluate import physical_libero as f
from scripts.evaluate import physical_libero_score as q


def replay(session, seed, policies):
    work = f.ROOT/"build/libero_physical"
    idx = f.VAL.index(seed)
    report = q.load(seed, work/"f1")
    rgb = work/f"rgb_saved/seed_{seed}.npz"
    asset = json.loads((f.OUT/f"rgb_saved/seed_{seed}.json").read_text())
    if asset["array_sha256"] != f.sha(rgb):
        raise ValueError("Pose snapshot changed")
    with np.load(rgb, allow_pickle=False) as fixtures:
        session.model.body_pos[:] = fixtures["body_pos"]
        session.model.body_quat[:] = fixtures["body_quat"]
    runs = []
    with np.load(work/f"f1/seed_{seed}.npz", allow_pickle=False) as anchors:
        for j, sibling in enumerate(report["siblings"]):
            session.coefficients(sibling["mu"])
            start = anchors[f"state_{j}"], anchors[f"drive_{j}"]
            labels = ("reactive", "causal", "fixed")
            actions = {k:policies[k][3*idx+j] for k in labels}
            selected = sorted({a for v in actions.values() for a in v})
            for k in selected:
                outcome = session.trial(start, f.plan(k))
                if outcome != sibling["choices"][k]:
                    raise ValueError(("Changed execution", seed, j, k, outcome, sibling["choices"][k]))
                runs.append(dict(sibling=j, action=k, steps=outcome["steps"]))
    return dict(seed=seed, commands=runs, checked=3*3*3,
                source=f.sha(Path(__file__)), e3_sha=f.sha(f.OUT/"e3.json"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=range(3), type=int, required=True)
    args = ap.parse_args()
    policies = json.loads((f.OUT/"e3.json").read_text())["actions"]
    session = f.Session()
    session.start(13001)
    try:
        for seed in f.VAL[args.part::3]:
            path = f.OUT/f"replayed/seed_{seed}.json"
            path.parent.mkdir(exist_ok=True)
            if path.exists():
                raise FileExistsError(path)
            rec = replay(session, seed, policies)
            with path.open("x") as h:
                h.write(json.dumps(rec)+"\n")
            print(seed, len(rec["commands"]))
    finally:
        session.env.close()


if __name__ == "__main__":
    main()
