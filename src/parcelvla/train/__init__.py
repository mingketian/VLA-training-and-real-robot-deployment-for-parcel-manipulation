"""Task-specific fine-tuning: what to unfreeze, what convention to train in, when to stop."""

from parcelvla.train.rotation import Convention, identify_convention

__all__ = ["Convention", "identify_convention"]
