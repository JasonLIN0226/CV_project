"""MIT FrameMorrow selector and losses by Bo Yin, plus the project's bounded replay."""

import torch

from ..stream import rescore
from .losses import ranking_loss, teacher_scores
from .model import FrameMorrow, SelectorConfig

__all__ = ["FrameMorrow", "SelectorConfig", "ranking_loss", "teacher_scores", "online"]


def online(model, budget):
    """Rank only the current residents and the incoming record on overflow."""

    def scores(pool, *, recent, condition):
        history = torch.stack([item.value for item in pool])
        return model(history[None], recent[None], condition[None])[0]

    return rescore(budget, scores)
