"""Optional, instance-local eviction rule for the Mem-0 evaluation window."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from operator import index

import numpy as np
import torch


@contextmanager
def window_eviction(bank, choose_drop: Callable[[torch.Tensor], int] | None = None) -> Iterator:
    """Run a single-owner evaluation bank with a temporary window write rule.

    The rule receives a detached (K+1, H) copy, oldest through incoming.
    Return 0 for FIFO or K to reject the arrival. Use a stateless rule.
    The bank still owns its anchor, attention, position ranks and resets.
    """
    if choose_drop is None:
        yield bank
        return
    if bank.training or "_upd_to_window" in vars(bank):
        raise RuntimeError("Expected an unmodified Mem-0 bank in evaluation mode")
    native_write = bank._upd_to_window

    def write(episode_id, vector):
        if bank.training:
            raise RuntimeError("Window eviction is evaluation-only")
        if isinstance(episode_id, (torch.Tensor, np.generic)):
            episode_id = int(episode_id.item())
        window = bank.bank.get(episode_id, {}).get("window", [])
        if len(window) < bank.window_size:
            return native_write(episode_id, vector)
        if len(window) != bank.window_size:
            raise ValueError("Stored window exceeds its configured capacity")
        candidates = torch.cat([*window, vector.detach()], dim=0).detach()
        drop = choose_drop(candidates)
        if isinstance(drop, torch.Tensor) and drop.ndim == 0:
            drop = drop.item()
        if isinstance(drop, (bool, np.bool_)) or isinstance(drop, torch.Tensor):
            raise TypeError("Expected one integer eviction index")
        drop = index(drop)
        if not 0 <= drop <= len(window):
            raise IndexError("Eviction index outside candidate window")
        if drop < len(window):
            window.append(vector.detach().clone())
            window.pop(drop)

    bank._upd_to_window = write
    try:
        yield bank
    finally:
        del bank._upd_to_window
