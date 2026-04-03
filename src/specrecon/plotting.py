"""Plotting helpers for the notebook outputs."""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np


def plot_polynomials(
    x_fit: np.ndarray,
    polynomials: list[np.poly1d],
    title: str | None = None,
    ax: Any = None,
) -> Any:
    """Plot one or more fitted polynomials over an x-grid."""

    ax = ax or plt.gca()
    for poly in polynomials:
        ax.plot(x_fit, poly(x_fit), label=f"Pol order {len(poly.coefficients) - 1}")

    if title:
        ax.set_title(title)
    ax.grid(True)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.legend()
    return ax


def plot_likelihoods(likelihoods: list[float], orders: list[int], ax: Any = None) -> Any:
    """Plot log-likelihood values against polynomial order."""

    if len(likelihoods) != len(orders):
        raise ValueError("`likelihoods` and `orders` must have the same length.")

    ax = ax or plt.subplots(figsize=(8, 5))[1]
    for value, order in zip(likelihoods, orders):
        ax.plot(order, value, "x", color="C0")
        ax.text(order, value, f"{value:.1e}", fontsize=10, ha="left", va="bottom")

    ax.set_title("Log-Likelihood vs. Polynomial Degree")
    ax.grid(True)
    ax.set_xlabel("Polynomial Order")
    ax.set_ylabel("Log-Likelihood")
    return ax


def plot_posterior_coefficients(
    x: np.ndarray,
    y: np.ndarray,
    yerr: np.ndarray,
    title: str,
    x_label: str,
    y_label: str,
    order: int,
    ax: Any = None,
) -> Any:
    """Plot posterior coefficient means with error bars."""

    ax = ax or plt.gca()
    ax.errorbar(x, y, yerr=yerr, fmt="o", capsize=5, label=f"Order: {order}")
    ax.legend()
    ax.set_title(title)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.grid(True)
    return ax


poly_ploter = plot_polynomials
likelihood_plotter = plot_likelihoods
plotter_post_coeffs = plot_posterior_coefficients
