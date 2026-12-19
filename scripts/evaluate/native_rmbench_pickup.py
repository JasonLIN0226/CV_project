"""Fixed-seed Observe and Pick Up launch with a narrow local expert diagnostic.

The policy still sees a fresh native setup. Only the pinned expert's missing
grasp target records an infeasible plan with an empty instruction parameter map.
"""

from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import sys
import traceback

from scripts.evaluate import native_rmbench_fifo as fifo
from scripts.evaluate import native_rmbench_resume as resume


TASK = "observe_and_pickup"
ERROR = "target_pose cannot be None for move action."
ACTION_SHA = "7bf69e226b98ae7f5b21a523f722271530885cf4778873900f3564003a9b591d"
HERE = Path(__file__).resolve()


def _grasp_failure(exc):
    if type(exc) is not AssertionError or exc.args != (ERROR,):
        return False
    frames = traceback.extract_tb(exc.__traceback__)[-3:]
    sites = (("observe_and_pickup.py", "play_once", (164,)),
             ("_base_task.py", "grasp_actor", (1251, 1256, 1257)),
             ("utils/action.py", "__init__", (76,)))
    return len(frames) == 3 and all(
        frame.name == name and frame.lineno in lines and
        Path(frame.filename).resolve() == (Path("envs")/file).resolve()
        for frame, (file, name, lines) in zip(frames, sites))


@contextmanager
def _replace(obj, key, value):
    old = getattr(obj, key)
    setattr(obj, key, value)
    try:
        yield
    finally:
        setattr(obj, key, old)


def _install(base, namespace, audit):
    if audit["task"] != TASK or not resume._fixed() or not os.environ.get(resume.KEY):
        raise ValueError("Pickup diagnostic requires fixed-seed observe_and_pickup replay")
    if hashlib.sha256(Path("envs/utils/action.py").read_bytes()).hexdigest() != ACTION_SHA:
        raise ValueError("Unexpected action constructor")
    base(namespace, audit)
    evaluate = namespace["eval_policy"]
    compile_loop = resume._continued

    def run(name, env, *args, **kwargs):
        if name != TASK:
            raise ValueError("Unexpected task in pickup launcher")
        play = env.play_once
        pending = False

        def expert():
            nonlocal pending
            try:
                return play()
            except AssertionError as exc:
                if not _grasp_failure(exc):
                    raise
                pending = True
                env.plan_success = False
                env.info["info"] = {}
                return env.info

        def prepare(scope, seeds, successes, reward, schedule):
            record = scope["_m1_record_expert"]

            def observed(seed, feasible):
                nonlocal pending
                admit = record(seed, feasible)
                if pending:
                    row = audit["expert_replay"][-1]
                    if row != dict(seed=seed, feasible=False):
                        raise ValueError("Pickup diagnostic and local expert check disagree")
                    row["expert_error"] = ERROR
                    print(f"[pickup] local expert seed={seed} infeasible: {ERROR}", flush=True)
                    pending = False
                return admit

            return compile_loop(dict(scope, _m1_record_expert=observed), seeds, successes, reward, schedule)

        with _replace(env, "play_once", expert), _replace(resume, "_continued", prepare):
            return evaluate(name, env, *args, **kwargs)

    namespace["eval_policy"] = run


def main():
    if not resume._fixed():
        raise ValueError("Set RM_FIXED_SEEDS=1 for the pickup launcher")
    method = resume._method
    command = fifo.command
    install = resume.install_resume

    def identity(selector):
        return {**method(selector), HERE.name:hashlib.sha256(HERE.read_bytes()).hexdigest()}

    def launcher(task, *args, **kwargs):
        if task != TASK:
            raise ValueError("This launcher is restricted to observe_and_pickup")
        argv = command(task, *args, **kwargs)
        argv[2] = str(HERE)
        return argv

    with _replace(resume, "_method", identity):
        if sys.argv[1:2] == ["--config"]:
            from scripts.evaluate import native_rmbench_deploy as deploy

            def pickup(namespace, audit):
                _install(install, namespace, audit)

            with _replace(resume, "install_resume", pickup):
                return deploy.main()
        if "--execute" in sys.argv and not os.environ.get("SLURM_JOB_ID"):
            raise ValueError("Executing pickup requires the Slurm resume launcher")
        with _replace(fifo, "command", launcher):
            return fifo.main()


if __name__ == "__main__":
    main()
