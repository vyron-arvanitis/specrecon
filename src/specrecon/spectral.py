"""Spectral reconstruction utilities extracted from the notebook."""

from __future__ import annotations

import numpy as np


def omega_grid(
    lambda_min_nm: float,
    lambda_max_nm: float,
    n_omega: int,
    c0: float = 2.998e8,
) -> np.ndarray:
    """Generate an evenly spaced angular-frequency grid from a wavelength range."""

    omega_min = 2.0 * np.pi * c0 / (lambda_max_nm * 1e-9)
    omega_max = 2.0 * np.pi * c0 / (lambda_min_nm * 1e-9)
    return np.linspace(omega_min, omega_max, n_omega)


def rbf_kernel(omega: np.ndarray, sigma_rbf: float, ell_rbf: float) -> np.ndarray:
    """Compute an RBF covariance matrix on the omega grid."""

    omega = omega[:, None]
    squared_distance = (omega - omega.T) ** 2
    return sigma_rbf**2 * np.exp(-0.5 * squared_distance / (ell_rbf**2))


def build_response_matrix(tau_s: np.ndarray, omega: np.ndarray, dc_term: bool = True) -> np.ndarray:
    """Build the cosine response matrix for delay samples and frequencies."""

    cosine_block = np.cos(np.outer(tau_s, omega))
    return 1.0 + cosine_block if dc_term else cosine_block


def invert_prior(K: np.ndarray, jitter: float = 1e-6) -> np.ndarray:
    """Invert a covariance matrix after adding a small diagonal jitter term."""

    dimension = K.shape[0]
    return np.linalg.inv(K + jitter * np.eye(dimension))


def posterior_from_precision(A: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Solve a linear system and return the mean plus marginal standard deviations."""

    mu = np.linalg.solve(A, b)
    inv_A = np.linalg.inv(A)
    std = np.sqrt(np.diag(inv_A))
    return mu, std


def spectral_log_marginal_likelihood(
    y: np.ndarray,
    R: np.ndarray,
    sigma_prior: np.ndarray,
    sigma_n2: float,
    ignore_constants: bool = False,
) -> float:
    """Compute the log marginal likelihood for interferogram observations."""

    n_samples = y.size
    covariance = R @ sigma_prior @ R.T + sigma_n2 * np.eye(n_samples)
    chol = np.linalg.cholesky(covariance)
    alpha = np.linalg.solve(chol, y)
    quad_form = alpha @ alpha
    log_det = 2.0 * np.sum(np.log(np.diag(chol)))

    if ignore_constants:
        return float(-0.5 * (quad_form + log_det))

    return float(-0.5 * (quad_form + log_det + n_samples * np.log(2.0 * np.pi)))


omega_grid_calc = omega_grid
build_R = build_response_matrix
posterior_from_A = posterior_from_precision
log_marginal_likelihood_ft = spectral_log_marginal_likelihood
