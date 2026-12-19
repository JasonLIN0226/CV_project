"""Use RMBench's M1 evaluator and change only the overflow write on the candidate arm."""

from contextlib import ExitStack
import hashlib
import importlib
import json
import os
from pathlib import Path
import runpy
import sys
import traceback

import torch

from scripts.evaluate.native_mem0_window import window_eviction


def compatible_call(module, method, audit):
    """Retry an actual mixed-dtype failure at the head's input without advancing its noise."""
    call = getattr(module, method)
    param = next(module.parameters())
    status = audit[method] = {"calls": 0, "cast": False, "parameter_dtype": str(param.dtype)}

    def convert(args):
        return tuple(x.to(param.dtype) if isinstance(x, torch.Tensor) and x.is_floating_point()
                     else x for x in args)

    def checked(*args, **kwargs):
        status["calls"] += 1
        if status["cast"]:
            return call(*convert(args), **kwargs)
        if status["calls"] > 1:
            return call(*args, **kwargs)
        status["input_dtypes"] = [str(x.dtype) for x in args if isinstance(x, torch.Tensor)]
        cpu = torch.get_rng_state()
        device = param.device
        cuda = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
        try:
            return call(*args, **kwargs)
        except RuntimeError as exc:
            if ("same dtype" not in str(exc) or param.dtype != torch.float32 or
                    "torch.bfloat16" not in status["input_dtypes"]):
                raise
            status["original_error"] = str(exc)
            status["cast"] = True
            print(f"[precision] {method} failed with {exc}. Replaying with FP32 head inputs.", flush=True)
        torch.set_rng_state(cpu)
        if cuda is not None:
            torch.cuda.set_rng_state(cuda, device)
        return call(*convert(args), **kwargs)

    setattr(module, method, checked)


def install(model, selector_path, stack, audit):
    executor = model.executor
    bank = executor.memory_bank
    if (bank.window_size, bank.initial_anchor_size, model.action_strip, model.task_type) != (30, 1, 30, "M1"):
        raise ValueError("Expected the official M1 bank, anchor and chunk size")
    compatible_call(executor.classifier, "predict", audit)
    compatible_call(executor.action_model, "predict_action", audit)
    if selector_path is None:
        return
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        from scripts.train_scorer.native_rmbench_selector import load_selector
        drop = load_selector(selector_path, model.device)
    audit["selector_sha256"] = hashlib.sha256(selector_path.read_bytes()).hexdigest()
    audit["drop_counts"] = [0] * 31

    def eviction(candidates):
        index = int(drop(candidates))
        if not 0 <= index < 31:
            raise ValueError("Illegal selector action")
        audit["drop_counts"][index] += 1
        return index

    stack.enter_context(window_eviction(bank, eviction))


def main():
    from scripts.evaluate.native_rmbench_trace import ParityTrace
    from scripts.evaluate.native_rmbench_resume import install_resume
    # Same imports, render test, parser and main loop as script/eval_policy.py.
    sys.path.insert(0, str(Path("script").resolve()))
    entry = runpy.run_path("script/eval_policy.py", run_name="native_m1")
    from test_render import Sapien_TEST
    Sapien_TEST()
    cfg = entry["parse_args_and_config"]()
    selector = os.environ.get("RM_FROZEN_SELECTOR")
    expected = "selector" if selector else "m1mix"
    if cfg["policy_name"] != "Mem-0" or cfg["ckpt_setting"] != expected:
        raise ValueError("Mismatched evaluation arm")
    policy = importlib.import_module("Mem-0")
    original = policy.get_model
    trace = ParityTrace(cfg["task_name"])
    audit = dict(arm=expected, task=cfg["task_name"], torch=str(torch.__version__),
                 device=torch.cuda.get_device_name(), trace=trace.data, success=False)
    path = Path("deployment.json").resolve()
    with ExitStack() as stack:
        def get_model(settings):
            model = original(settings)
            install(model, Path(selector) if selector else None, stack, audit)
            trace.attach(model)
            return model

        policy.get_model = get_model
        # Upstream broad exception handling otherwise hides repeated setup errors.
        namespace = entry["main"].__globals__
        make_task = namespace["class_decorator"]

        def task(name):
            env = make_task(name)
            for method in ("setup_demo", "play_once"):
                def diagnose(*args, _fn=getattr(env, method), _method=method, **kwargs):
                    try:
                        result = _fn(*args, **kwargs)
                        if _method == "setup_demo":
                            trace.on_setup(env, kwargs["seed"])
                        return result
                    except Exception:
                        if audit.get("exceptions", 0) < 3:
                            traceback.print_exc()
                        audit["exceptions"] = audit.get("exceptions", 0) + 1
                        raise
                setattr(env, method, diagnose)
            return env

        namespace["class_decorator"] = task
        install_resume(namespace, audit)
        try:
            entry["main"](cfg)
            if audit["predict_action"]["calls"] < 100 or selector and not sum(audit["drop_counts"]):
                raise RuntimeError("Missing model or selector invocations")
            audit["success"] = True
        finally:
            path.write_text(json.dumps(audit, indent=2)+"\n")


if __name__ == "__main__":
    main()
