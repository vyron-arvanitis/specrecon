"""Toy data generators used by the model-selection notebook section."""

from __future__ import annotations

import numpy as np


def generate_toy_data(n_samples: int = 100, noise_std: float = 1.0, seed: int | None = None) -> np.ndarray:
    """Generate the notebook's toy regression dataset.

    The original notebook hid the underlying signal behind a base64-encoded
    expression. The package keeps the same cubic toy model but makes it
    explicit and reproducible.
    """

    rng = np.random.default_rng(seed)
    x_values = np.sort(rng.uniform(-5.0, 5.0, size=n_samples))
    y_values = 1.0 + x_values + x_values**2 - 10.0 * x_values**3
    y_values = y_values + rng.normal(0.0, noise_std, size=n_samples)
    return np.column_stack((x_values, y_values))
