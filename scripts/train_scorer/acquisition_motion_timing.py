"""Time a few development optimizer updates, without persisting weights or recording quality."""
import argparse
import contextlib
import io
import json
from pathlib import Path

import torch

from scripts.train_scorer import acquisition_motion as acq


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--run", type=Path, required=True)
    run = args.parse_args().run
    acq.sanitize()
    data = acq.data(run / "reader.pt", "cpu")
    selectors = acq.data(run / "selector.pt", "cpu")
    acq.BASE_EPOCHS = acq.ADAPTER_EPOCHS = acq.SELECTOR_EPOCHS = 2
    with contextlib.redirect_stdout(io.StringIO()):
        base, _, adapter, metrics = acq.fit_readers(data, 390817)
    t = acq.now()
    table, n = acq.table(selectors, base, adapter)
    elapsed = acq.now()-t
    with contextlib.redirect_stdout(io.StringIO()):
        _, stats = acq.fit_actor(selectors, table, 491713)
    estimate = (metrics["recent_seconds"]+metrics["both_adapters_seconds"])*30 + elapsed + stats["seconds"]*75
    print(json.dumps({"threads": torch.get_num_threads(), "pairs": n, "table_seconds": elapsed,
                      "two_base_epochs_s": metrics["recent_seconds"], "two_adapter_epochs_s": metrics["both_adapters_seconds"],
                      "two_selector_epochs_s": stats["seconds"], "one_reader_estimate_s": estimate}))


if __name__ == "__main__":
    main()
