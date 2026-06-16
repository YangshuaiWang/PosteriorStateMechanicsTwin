"""Deterministic seeding (HANDOFF §6.2: deterministic by default)."""
from __future__ import annotations
import numpy as np


def set_seed(seed: int) -> np.random.Generator:
    """Seed global + return a fresh Generator. Use the returned Generator for draws."""
    np.random.seed(seed)
    return np.random.default_rng(seed)


def get_rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)
