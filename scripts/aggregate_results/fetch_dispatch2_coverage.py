"""Confirm that each initial promising candidate faced stronger controls."""
import json
from scripts.aggregate_results import fetch_dispatch2_stress as S
A, F = S.A, S.F


def passing(v):
    return v.get("history", 0) >= .15 and v.get("margin", -1) >= 0 and v.get("lead", -1) >= .10


def same(a,b):
    return all(a[k] == b[k] for k in ("goals","radius","schedule")) and b["speed"] is None


def main():
    load = lambda name: json.loads((A.OUT/f"{name}.json").read_text())["results"]
    initial = [row for row in load("pilot") if passing(row["summary"])]
    previous = load("stress")
    missing = [item for item in initial if not any(same(item,k) for k in previous)]
    a,b = A.train()
    enc = F.encode(a,b,4)
    results = []
    for item in missing:
        p = S.run_one(a,b,enc,item["goals"],item["radius"],None)
        results.extend(p)
        print(item["goals"],item["radius"],[(r["schedule"],r["summary"]["lead"]) for r in p])
    matches = []
    for item in initial:
        rows = [k for k in previous+results if same(item,k)]
        assert len(rows)==1
        matches.append(rows[0]["summary"]["lead"])
    new = [q for q in load("waves") if passing(q["result"])]
    follow = load("register")
    for item in new:
        assert item["result"]["order"]=="far"
        rows = [q for q in follow if q["design"]==item["design"]]
        assert len(rows)==1
        matches.append(rows[0]["summary"]["lead"][0])
    info = dict(initial=len(initial),new=len(new),leading=len(matches),after=sum(s>=.10 for s in matches),
                best=max(matches),script=F.sha(__file__),plan=F.sha(A.OUT/"coverage.md"),stress=F.sha(S.__file__))
    print(info)
    with (A.OUT/"coverage.json").open("x") as f:
        json.dump(dict(**info,results=results),f,allow_nan=False)


if __name__ == "__main__":
    main()
