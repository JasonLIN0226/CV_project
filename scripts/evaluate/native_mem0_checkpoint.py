"""Replay controlled vector streams through the released Mem-0 memory bank."""

import argparse
import copy
import hashlib
import json
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import yaml

from scripts.evaluate.native_mem0_window import window_eviction
from scripts.evaluate.native_rmbench_fifo import RECEIPT, verify_source


@torch.inference_mode()
def compare(Bank, Classifier, state, config, dtype, device="cpu", cast_classifier_input=False):
    first = Bank(hidden_dim=2048, dtype=dtype, device=torch.device(device),
                 **config["memory_bank"]).eval()
    classifier_cfg = dict(config["classifier"])
    classifier_cfg.pop("threshold")
    classifier = Classifier(**classifier_cfg).to(device).eval()
    sizes = {}
    for prefix, module in (("memory_bank", first), ("classifier", classifier)):
        subset = {k.removeprefix(prefix+"."): v for k, v in state.items() if k.startswith(prefix+".")}
        module.load_state_dict(subset, strict=True)
        sizes[prefix] = sum(t.numel() for t in subset.values())
    if cast_classifier_input:
        predict = classifier.predict
        classifier.predict = lambda features: predict(features.float())
    second = copy.deepcopy(first)
    # The released write runs after the read. Even rejecting every new arrival
    # should leave the read at the first overflow unchanged.
    reject = copy.deepcopy(first)
    affected = []
    generator = torch.Generator().manual_seed(17)
    with window_eviction(second, lambda x: 0), window_eviction(reject, lambda x: len(x)-1):
        for t in range(61):
            x, text = torch.randn(2, 1, 1, 2048, generator=generator).to(device=device, dtype=dtype)
            a, b, flag = first.update_on_eval(x, text, classifier, 0)
            c, d, new_flag = second.update_on_eval(x, text, classifier, 0)
            if not (torch.equal(a, c) and torch.equal(b, d) and flag == new_flag):
                raise ValueError(f"Native and hooked FIFO differed at step {t}")
            orig = first._get_memory_tensor(0)
            paired = second._get_memory_tensor(0)
            if orig[1:] != paired[1:] or not torch.equal(orig[0], paired[0]):
                raise ValueError(f"Native and hooked state differed at step {t}")
            alt, anchor, _ = reject.update_on_eval(x, text, classifier, 0)
            if not torch.equal(b, anchor):
                raise ValueError("Anchor changed")
            if not torch.equal(a, alt):
                affected.append(t)
    if not affected or affected[0] != 31 or 60 not in affected:
        raise ValueError(f"Unexpected overflow effect at {affected}")
    return dict(input_dtype=str(dtype), strict_loaded_elements=sizes, exact_fifo_updates=61,
                overflows=31, first_changed_window_read=affected[0], changed_at_step_60=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    verify_source(args.root)
    receipt = json.loads(RECEIPT.read_text())
    if hashlib.sha256(args.config.read_bytes()).hexdigest() != receipt["files"]["deploy_policy.yml"]["sha256"]:
        raise ValueError("Deployment configuration changed")
    config = yaml.safe_load(args.config.read_text())["execution_module"]
    model = args.root/"policy/Mem-0/source/models/execution_module"
    with patch.dict(sys.modules, {"termcolor": SimpleNamespace(cprint=print),
                                  "source.utils": SimpleNamespace(BOLD="", RESET_BOLD="")}):
        bank = runpy.run_path(str(model/"memory_bank/memory_bank.py"))["MemoryBank"]
        classifier = runpy.run_path(str(model/"classifier/subtask_classifier.py"))["SubtaskEndClassifier"]
    multiarray = getattr(np, "_core", None)
    multiarray = (multiarray or np.core).multiarray
    array_types = [np.dtype, np.ndarray, multiarray.scalar, multiarray._reconstruct]
    for func in array_types[2:]:
        for module in ("numpy.core.multiarray", "numpy._core.multiarray"):
            array_types.append((func, f"{module}.{func.__name__}"))
    array_types.extend({type(np.dtype(t)) for t in ("float32", "float64", "int32", "int64", "uint32", "uint8", "bool")})
    with torch.serialization.safe_globals(array_types):
        weights = torch.load(args.checkpoint, map_location="cpu", mmap=True, weights_only=True)
    state = weights.get("model_state_dict", weights)
    print("Parameter groups", sorted({k.split(".")[0] for k in state}), flush=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    report = dict(scope="Synthetic inputs to released memory and classifier only",
                  torch_version=str(torch.__version__), checkpoint=args.checkpoint.name,
                  device=torch.cuda.get_device_name() if device == "cuda" else "cpu",
                  fp32_control=compare(bank, classifier, state, config, torch.float32, device))
    try:
        report["bf16"] = compare(bank, classifier, state, config, torch.bfloat16, device)
    except RuntimeError as error:
        if "same dtype" not in str(error):
            raise
        report["bf16_error"] = str(error)
        report["bf16_with_fp32_classifier_input"] = compare(
            bank, classifier, state, config, torch.bfloat16, device, cast_classifier_input=True)
    args.out.write_text(json.dumps(report, indent=2)+"\n")
    print(report)


if __name__ == "__main__":
    main()
