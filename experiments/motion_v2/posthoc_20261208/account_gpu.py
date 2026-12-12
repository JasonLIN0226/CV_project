#!/usr/bin/env python3
"""事后探索性分析，未预登记 -- A100 accounting for the 2026-12-08 post-hoc.

Task-doc rule: sum over top-level allocations of ElapsedRaw x allocated GPUs, every attempt since 2026-12-08,
failed node boots (ResumeTimeout requeues) included; experiments 1 and 2 together may use at most 8514 A100 seconds.

Input is the text of (run on a Burst node; -D keeps every requeued attempt, -X keeps only allocation rows)

  sacct -u xy3257 -D -X -P -S 2026-12-08 \
    --format=JobIDRaw,JobName,Account,Partition,State,Submit,Start,End,ElapsedRaw,AllocTRES,ExitCode,NodeList,Restarts

Every GPU allocation of the user since the start date is counted; rows whose job id is not in --job-ids are
counted too and listed under "gpu_rows_not_in_job_list", so nothing is dropped silently.
"""
import argparse
import json
import re
import sys
from pathlib import Path

NOTE = "事后探索性分析，未预登记"
BUDGET_A100_SECONDS = 8514
START = "2026-12-08"
NEEDED = ("JobIDRaw", "JobName", "State", "Submit", "Start", "End", "ElapsedRaw", "AllocTRES")


def gpu_count(tres):
    """Allocated GPUs from AllocTRES, e.g. 'billing=4,cpu=4,gres/gpu:a100=1,gres/gpu=1,mem=16G,node=1' -> 1."""
    match = re.search(r"(?:^|,)gres/gpu=(\d+)(?:,|$)", tres or "")
    if match:
        return int(match.group(1))
    typed = [int(m) for m in re.findall(r"(?:^|,)gres/gpu:[^=,]+=(\d+)", tres or "")]
    return sum(typed)


def active(attempt):
    """Still holding or waiting for an allocation: its seconds are not final yet."""
    state = attempt["state"].split()[0] if attempt["state"] else ""
    return state in ("RUNNING", "PENDING", "CONFIGURING", "COMPLETING", "RESIZING", "SUSPENDED") \
        or attempt["end"] in ("Unknown", "None", "")


def parse(text):
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        raise SystemExit("empty sacct output")
    header = lines[0].split("|")
    missing = [name for name in NEEDED if name not in header]
    if missing:
        raise SystemExit(f"sacct output lacks fields {missing}; run it with the --format line in the docstring")
    rows = []
    for line in lines[1:]:
        values = line.split("|")
        if len(values) != len(header):
            raise SystemExit(f"malformed sacct line: {line!r}")
        rows.append(dict(zip(header, values)))
    return header, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sacct", type=Path, required=True, help="saved sacct -P output (see docstring)")
    parser.add_argument("--job-ids", required=True, help="comma-separated post-hoc job ids, e.g. 68847,68855,69886")
    parser.add_argument("--command", default=None, help="the sacct command line, recorded verbatim")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; refusing to overwrite")
    job_ids = sorted({part.strip() for part in args.job_ids.split(",") if part.strip()})
    header, rows = parse(args.sacct.read_text())

    attempts = []
    for row in rows:
        if row["JobIDRaw"].count(".") or row["Submit"][:10] < START:
            continue  # steps (none with -X) and reused ids from before the start date
        gpus = gpu_count(row["AllocTRES"])
        elapsed = int(row["ElapsedRaw"] or 0)
        attempts.append({"job_id": row["JobIDRaw"], "job_name": row["JobName"], "state": row["State"],
                         "submit": row["Submit"], "start": row["Start"], "end": row["End"],
                         "elapsed_raw_seconds": elapsed, "gpus": gpus, "a100_seconds": elapsed * gpus,
                         "alloc_tres": row["AllocTRES"],
                         **{k: row[k] for k in ("Account", "Partition", "ExitCode", "NodeList", "Restarts") if k in row},
                         "in_job_list": row["JobIDRaw"] in job_ids})
    gpu_rows = [a for a in attempts if a["gpus"] > 0]
    listed = [a for a in gpu_rows if a["in_job_list"]]
    others = [a for a in gpu_rows if not a["in_job_list"]]
    running = [a for a in attempts if (a["gpus"] > 0 or a["in_job_list"]) and active(a)]
    total_listed = sum(a["a100_seconds"] for a in listed)
    total_all = sum(a["a100_seconds"] for a in gpu_rows)
    by_job = {}
    for a in gpu_rows:
        entry = by_job.setdefault(a["job_id"], {"attempts": 0, "a100_seconds": 0, "states": []})
        entry["attempts"] += 1
        entry["a100_seconds"] += a["a100_seconds"]
        entry["states"].append(a["state"])
    result = {
        "note": NOTE,
        "rule": "sum over top-level allocations (sacct -X) of ElapsedRaw x allocated GPUs, every attempt (sacct -D) "
                f"submitted on or after {START}, failed boots included",
        "sacct_command": args.command,
        "job_ids_listed": job_ids,
        "budget_a100_seconds_experiments_1_and_2": BUDGET_A100_SECONDS,
        "a100_seconds_listed_jobs": total_listed,
        "a100_seconds_all_gpu_rows_since_start": total_all,
        "remaining_against_budget_all_gpu_rows": BUDGET_A100_SECONDS - total_all,
        "within_budget": total_all <= BUDGET_A100_SECONDS,
        "still_running_or_pending": [a["job_id"] for a in running],
        "per_job": by_job,
        "gpu_rows_not_in_job_list": others,
        "listed_jobs_without_gpu_rows": [j for j in job_ids if j not in by_job],
        "attempts": attempts,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=1)
        handle.write("\n")
    brief = {k: result[k] for k in ("a100_seconds_listed_jobs", "a100_seconds_all_gpu_rows_since_start",
                                    "remaining_against_budget_all_gpu_rows", "within_budget",
                                    "still_running_or_pending", "listed_jobs_without_gpu_rows")}
    brief.update(per_job=by_job, gpu_rows_not_in_job_list=len(others))
    print(json.dumps(brief, ensure_ascii=False))
    return 0 if not running else 2


if __name__ == "__main__":
    sys.exit(main())
