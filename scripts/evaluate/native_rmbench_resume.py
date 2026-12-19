"""Episode-boundary restart for the pinned, sequential Mem-0 M1 evaluator.

run_resumable is the parent entry point after verification of the installed
source, release, and execution checkpoint. install_resume runs in its isolated
child. RM_FIXED_SEEDS=1 replays the published seed list with local expert
feasibility recorded for diagnosis. The default keeps native expert filtering.
"""

from __future__ import annotations

import ast
from contextlib import contextmanager
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import tempfile
from uuid import uuid4

from scripts.aggregate_results.native_rmbench import N, ROW, SOURCE, TASKS
from scripts.evaluate.native_rmbench_trace import compare_traces


KEY = "RM_M1_RESUME"
FIXED = "RM_FIXED_SEEDS"
SCRIPT = "edff5aa9f59627daf925d6caa079b26e02328609eaebba0ea511bf0020095bf6"
OUTPUTS = ("command.json", "deployment.json", "eval_log.txt")


def _fixed():
    value = os.environ.get(FIXED, "0")
    if value not in ("0", "1"):
        raise ValueError("Expected RM_FIXED_SEEDS=0 or 1")
    return value == "1"


def _sha(content):
    return hashlib.sha256(content).hexdigest()


def _bytes(obj):
    return (json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":"))+"\n").encode()


def _write(path, content, *, replace=False):
    """Publish a whole file on the same filesystem. Only the owned prefix mutates."""
    if path.is_symlink():
        raise ValueError(f"Refusing symlink {path}")
    if not replace and path.exists():
        if path.read_bytes() != content:
            raise ValueError(f"Refusing to replace {path}")
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(content)
        tmp.flush()
        os.fsync(tmp.fileno())
    try:
        if replace:
            os.replace(tmp.name, path)
        else:
            os.link(tmp.name, path)
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


@contextmanager
def _lock(path):
    # NFS emulates exclusive flock with a write lock requiring a writable fd.
    with path.open("r+b") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def _method(selector):
    sources = [Path(__file__).with_name(f"native_rmbench_{name}.py")
               for name in ("deploy", "fifo", "trace", "resume")]
    if selector is not None:
        sources += [Path(__file__).with_name("native_mem0_window.py"),
                    Path(__file__).parents[1]/"train_scorer/native_rmbench_selector.py"]
    return {p.name:_sha(p.read_bytes()) for p in sources}


def _identity(root, task, argv, released, selector, provenance):
    seeds = list(released)
    if (task not in TASKS or len(seeds) != N or seeds != sorted(set(seeds))
            or any(type(x) is not int or x < 100000 for x in seeds)):
        raise ValueError("Invalid released M1 seed order")
    if any(not re.fullmatch("[0-9a-f]{64}", (provenance or {}).get(k+"_sha256", ""))
           for k in ("checkpoint", "config", "stats", "instructions")):
        raise ValueError("Missing verified protocol digests")
    return dict(schema="native-m1-resume-v1", command=dict(source=SOURCE, argv=argv,
                selector=str(selector) if selector else None), root=str(root.resolve()),
                task=task, arm="selector" if selector else "m1mix", seeds=seeds, fixed_seeds=_fixed(),
                selector_sha256=_sha(selector.read_bytes()) if selector else None,
                provenance=provenance, method=_method(selector))


def _validate(profile, state):
    log = state["log"].splitlines()
    first = f"Eval log for {profile['task']} | Mem-0 | demo_clean | {profile['arm']}"
    n = len(log)-3
    if (not 1 <= n <= N or log[0] != first or not log[1].startswith("Timestamp: ") or log[2]
            or not state["log"].endswith("\n") or not math.isfinite(state["reward"])):
        raise ValueError("Invalid native log prefix")
    successes = 0
    for index, line in enumerate(log[3:]):
        row = ROW.fullmatch(line)
        if not row or int(row[1]) != index or int(row[2]) != profile["seeds"][index]:
            raise ValueError(f"Wrong M1 episode ID or seed at {index}")
        successes += int(row[3] == "Success")
    audit = state["audit"]
    if profile["fixed_seeds"]:
        checks = audit.get("expert_replay")
        if (not isinstance(checks, list) or len(checks) != n
                or any(row["seed"] != profile["seeds"][i] or type(row["feasible"]) is not bool
                       for i, row in enumerate(checks))):
            raise ValueError("Invalid local expert replay diagnostics")
    elif "expert_replay" in audit:
        raise ValueError("Unexpected fixed-seed diagnostics in native evaluation")
    calls, obs = audit["predict_action"]["calls"], audit["predict"]["calls"]
    if (any(audit[k] != profile[k] for k in ("task", "arm")) or audit["success"] is not False
            or audit.get("selector_sha256") != profile["selector_sha256"]
            or type(calls) is not int or calls < n or type(obs) is not int or obs != n+30*calls):
        raise ValueError("Deployment audit is inconsistent with the log")
    drops = audit.get("drop_counts")
    if profile["arm"] == "selector":
        if (not isinstance(drops, list) or len(drops) != 31 or sum(drops) != obs-30*n
                or any(type(x) is not int or x < 0 for x in drops)):
            raise ValueError("Invalid cumulative eviction counts")
    elif drops is not None:
        raise ValueError("Unexpected FIFO evictions")
    trace = audit["trace"]
    result = compare_traces(trace, trace, expected_seeds=profile["seeds"][:n])
    if trace["task"] != profile["task"] or not result["ok"]:
        raise ValueError(f"Invalid deployment trace {result['mismatches'][:2]}")
    return n, successes


def _load(folder, profile):
    path = folder/"prefix.json"
    if path.is_symlink():
        raise ValueError("Unexpected prefix symlink")
    if not path.exists():
        return None
    saved = json.loads(path.read_bytes())
    state = saved["state"]
    if (saved["identity"] != _sha(_bytes(profile)) or saved["sha256"] != _sha(_bytes(state))):
        raise ValueError("Wrong run identity or damaged prefix")
    _validate(profile, state)
    return state


def _restore(audit, saved):
    """Preserve references captured by the precision, trace and eviction callbacks."""
    for key in ("task", "arm", "torch", "device", "selector_sha256"):
        if audit.get(key) != saved.get(key):
            raise ValueError(f"Deployment changed on resume: {key}")
    for key in ("predict", "predict_action"):
        if audit[key]["calls"] or audit[key]["parameter_dtype"] != saved[key]["parameter_dtype"]:
            raise ValueError(f"Invalid fresh {key} state")
        audit[key].update(saved[key])
    if "drop_counts" in saved:
        audit["drop_counts"][:] = saved["drop_counts"]
    trace = audit["trace"]
    if trace != dict(saved["trace"], episodes=[]):
        raise ValueError("Trace schema or object enumeration changed")
    trace["episodes"].extend(saved["trace"]["episodes"])
    if "exceptions" in saved:
        audit["exceptions"] = saved["exceptions"]
    if "expert_replay" in saved:
        audit["expert_replay"].extend(saved["expert_replay"])


def _schedule(fn, seeds):
    """Run the original expert once per scheduled seed, without skipping on failure."""
    loop, = [x for x in fn.body if isinstance(x, ast.While)]
    expert, = [x for x in loop.body if isinstance(x, ast.If) and ast.unparse(x.test) == "expert_check"]
    predicate = ast.parse("(not expert_check) or (TASK_ENV.plan_success and TASK_ENV.check_success())",
                          mode="eval").body
    gate, = [x for x in loop.body if isinstance(x, ast.If) and ast.dump(x.test) == ast.dump(predicate)]
    # Propagate setup, play_once and close errors instead of the two native
    # exception handlers advancing to a different candidate seed.
    block, = expert.body
    if not isinstance(block, ast.Try) or len(block.handlers) != 2:
        raise ValueError("Changed native expert exception handling")
    expert.body = block.body
    loop.body.insert(0, ast.parse(f"now_seed = {tuple(seeds)!r}[succ_seed]").body[0])
    # Evaluate exactly the previous short-circuit predicate before admission.
    gate.test = ast.Call(func=ast.Name(id="_m1_record_expert", ctx=ast.Load()),
                         args=[ast.Name(id="now_seed", ctx=ast.Load()), gate.test], keywords=[])
    ast.fix_missing_locations(fn)


def _continued(namespace, seeds, successes, reward, schedule=None):
    """Restore counters, optionally fix the expert schedule, and preserve the rollout."""
    path = Path("script/eval_policy.py")
    raw = path.read_bytes()
    if _sha(raw) != SCRIPT:
        raise ValueError("Refusing to resume a different evaluator")
    tree = ast.parse(raw)
    fn, = [x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == "eval_policy"]
    values = {"TASK_ENV.suc": successes, "TASK_ENV.test_num": len(seeds), "now_id": len(seeds),
              "succ_seed": len(seeds), "suc_test_seed_list": seeds, "task_total_reward": reward}
    for node in fn.body:
        if isinstance(node, ast.Assign) and (key := ast.unparse(node.targets[0])) in values:
            if ast.literal_eval(node.value) != ([] if key == "suc_test_seed_list" else 0):
                raise ValueError(f"Changed initializer {key}")
            node.value = ast.parse(repr(values.pop(key)), mode="eval").body
    if values:
        raise ValueError("Missing native evaluator counters")
    if schedule is not None:
        _schedule(fn, schedule)
    functions = {}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), namespace, functions)
    return functions["eval_policy"]


def _evaluate(native, namespace, audit, folder, profile, name, env, args, model, start,
              test_num=N, video_size=None, instruction_type=None):
    if (name != profile["task"] or start != 100000 or test_num != N or instruction_type != "unseen"
            or args["clear_cache_freq"] != 5 or args["policy_name"] != "Mem-0"):
        raise ValueError("Expected the original 100-episode M1 protocol")
    log = Path(args["log_file"])
    if (not log.resolve().is_relative_to(Path.cwd()) or log.is_symlink()
            or len(log.read_text().splitlines()) != 3):
        raise ValueError("Expected a fresh native log in the current attempt")
    previous = _load(folder, profile)
    n, successes, reward = 0, 0, 0.
    fixed = profile["fixed_seeds"]
    if fixed:
        audit["expert_replay"] = []
    if previous:
        n, successes = _validate(profile, previous)
        reward = previous["reward"]
        start = profile["seeds"][n-1]+1
        _restore(audit, previous["audit"])
        model.episode_id = n
        log.write_text(previous["log"])
        version, rng, gaussian = previous["python_random"]
        random.setstate((version, tuple(rng), gaussian))
    output = namespace.get("print", print)

    def record_expert(seed, feasible):
        audit["expert_replay"].append(dict(seed=seed, feasible=bool(feasible)))
        return True

    def progress(*parts, **kwargs):
        nonlocal n, reward
        if len(parts) == 1 and "Success rate:" in str(parts[0]) and "current seed:" in str(parts[0]):
            reward += float(env.max_reward)
            state = dict(attempt=Path.cwd().name, reward=reward, python_random=random.getstate(),
                         log=log.read_text(), audit=audit)
            count, successes = _validate(profile, state)
            if count != n+1 or count != env.test_num or successes != env.suc or model.episode_id != count:
                raise ValueError("Inconsistent native progress counters")
            snapshot = dict(identity=_sha(_bytes(profile)), sha256=_sha(_bytes(state)), state=state)
            _write(folder/"prefix.json", _bytes(snapshot), replace=True)
            n = count
        return output(*parts, **kwargs)

    old = namespace.get("print")
    namespace["print"] = progress
    try:
        if previous or fixed:
            scope = dict(namespace, _m1_record_expert=record_expert) if fixed else namespace
            native = _continued(scope, profile["seeds"][:n], successes, reward,
                                profile["seeds"] if fixed else None)
        result = native(name, env, args, model, start, test_num, video_size, instruction_type)
    finally:
        if old is None:
            del namespace["print"]
        else:
            namespace["print"] = old
    if n != N or result != (profile["seeds"][-1]+1, env.suc, reward):
        raise ValueError("Incomplete evaluator or cumulative reward mismatch")
    return result


def install_resume(namespace, audit):
    """Install after get_model/class_decorator hooks, before entering the native main."""
    if not os.environ.get(KEY):
        if _fixed():
            raise ValueError("Fixed-seed replay requires the verified resume launcher")
        return
    folder = Path(os.environ[KEY]).resolve(strict=True)
    profile = json.loads((folder/"identity.json").read_bytes())
    if (profile["fixed_seeds"] != _fixed() or Path.cwd().parent != folder/"attempts"
            or not re.fullmatch("[0-9a-f]{32}", Path.cwd().name)
            or json.loads(Path("command.json").read_bytes()) != profile["command"]
            or _method(profile["command"]["selector"]) != profile["method"]):
        raise ValueError("Resume belongs to a different attempt, protocol or implementation")
    native = namespace["eval_policy"]

    def evaluate(*args, **kwargs):
        with _lock(folder/"writer.lock"):
            return _evaluate(native, namespace, audit, folder, profile, *args, **kwargs)

    namespace["eval_policy"] = evaluate


def _publish(folder, profile, attempt, state):
    if not re.fullmatch("[0-9a-f]{32}", attempt) or state is None:
        raise ValueError("Missing validated M1 attempt")
    base = folder/"attempts"/attempt
    files = {name:(base/name).read_bytes() for name in OUTPUTS}
    merged = dict(state["audit"], success=True, **profile["provenance"],
                  eval_log_sha256=_sha(files["eval_log.txt"]))
    if (_validate(profile, state)[0] != N or files["eval_log.txt"] != state["log"].encode()
            or json.loads(files["command.json"]) != profile["command"]
            or json.loads(files["deployment.json"]) != merged):
        raise ValueError("Final attempt and durable deployment disagree")
    receipt = dict(attempt=attempt, identity=_sha(_bytes(profile)),
                   files={name:_sha(data) for name,data in files.items()})
    _write(folder/"finished.json", _bytes(receipt))
    for name in OUTPUTS:
        _write(folder/name, files[name])


def run_resumable(run, root, out, task, argv, released, selector, provenance):
    """Run the verified FIFO launcher in an isolated directory per Slurm invocation."""
    profile = _identity(root, task, argv, released, selector, provenance)
    if out.is_symlink():
        raise ValueError("Refusing a symlink as resume destination")
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=out.parent) as pending:
            stage = Path(pending)/"run"
            stage.mkdir()
            (stage/"attempts").mkdir()
            (stage/"writer.lock").touch()
            _write(stage/"identity.json", _bytes(profile))
            stage.rename(out)
    folder = out.resolve(strict=True)
    identity = folder/"identity.json"
    if (identity.is_symlink() or not identity.is_file() or identity.read_bytes() != _bytes(profile)
            or (folder/"attempts").is_symlink() or (folder/"writer.lock").is_symlink()):
        raise ValueError("Unrelated directory or changed evaluation identity")
    with _lock(identity):
        with _lock(folder/"writer.lock"):
            state = _load(folder, profile)
        done = folder/"finished.json"
        if done.exists():
            return _publish(folder, profile, json.loads(done.read_bytes())["attempt"], state)
        if any((folder/k).exists() for k in OUTPUTS):
            raise ValueError("Unowned final output in incomplete evaluation")
        attempt = uuid4().hex
        old = os.environ.get(KEY)
        os.environ[KEY] = str(folder)
        try:
            run(root, folder/"attempts"/attempt, task, argv, released, selector, provenance)
        finally:
            if old is None:
                del os.environ[KEY]
            else:
                os.environ[KEY] = old
        _publish(folder, profile, attempt, _load(folder, profile))
