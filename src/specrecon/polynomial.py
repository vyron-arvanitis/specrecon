"""Polynomial regression helpers extracted from the notebook."""

from __future__ import annotations

import numpy as np


def fit_polynomial(x: np.ndarray, y: np.ndarray, order: int) -> np.poly1d:
    """Fit a polynomial of the requested order."""

    coefficients = np.polyfit(x, y, order)
    return np.poly1d(coefficients)


def design_matrix(x: np.ndarray, degree: int, increasing: bool = False) -> np.ndarray:
    """Construct a Vandermonde design matrix."""

    return np.vander(x, degree, increasing=increasing)


def log_likelihood(
    y: np.ndarray,
    x: np.ndarray,
    poly: np.poly1d,
    sigma_n: float,
    ignore_constants: bool = True,
) -> float:
    """Compute the Gaussian log-likelihood for a fitted polynomial."""

    n_samples = len(y)
    coefficients = poly.coefficients
    X = design_matrix(x, len(coefficients), increasing=False)
    residuals = y - X @ coefficients
    residual_sum_squares = np.sum(residuals**2)

    constant_term = -0.5 * n_samples * np.log(2.0 * np.pi)
    noise_term = -0.5 * n_samples * np.log(sigma_n**2)
    fit_term = -0.5 * residual_sum_squares / (sigma_n**2)

    if ignore_constants:
        constant_term = 0.0

    return float(constant_term + noise_term + fit_term)


def posterior_coefficients(
    x: np.ndarray,
    y: np.ndarray,
    order: int,
    alpha: float,
    sigma_n: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the posterior mean and covariance of polynomial coefficients."""

    X = design_matrix(x, order + 1, increasing=True)
    identity = np.eye(X.shape[1])
    sigma_post = np.linalg.inv(alpha * identity + (1.0 / sigma_n**2) * (X.T @ X))
    mu_post = (1.0 / sigma_n**2) * (sigma_post @ X.T @ y)
    return mu_post, sigma_post


def log_marginal_likelihood(
    x: np.ndarray,
    y: np.ndarray,
    order: int,
    alpha: float,
    sigma_n: float,
    ignore_constants: bool = False,
) -> float:
    """Compute the log marginal likelihood for Bayesian polynomial regression."""

    X = design_matrix(x, order + 1, increasing=False)
    n_samples, n_features = X.shape
    sigma_y = (sigma_n**2) * np.eye(n_samples)
    sigma_prior = (1.0 / alpha) * np.eye(n_features)
    sigma_pred = sigma_y + X @ sigma_prior @ X.T

    chol = np.linalg.cholesky(sigma_pred)
    whitened_y = np.linalg.solve(chol, y)
    quad_form = whitened_y @ whitened_y
    log_det = 2.0 * np.sum(np.log(np.diag(chol)))

    if ignore_constants:
        return float(-0.5 * quad_form - 0.5 * log_det)

    return float(-0.5 * quad_form - 0.5 * log_det - 0.5 * n_samples * np.log(2.0 * np.pi))


post_coeffs = posterior_coefficients
