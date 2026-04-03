"""Adaptive and random sampling loops for spectral reconstruction."""

from __future__ import annotations

import numpy as np


def posterior_update(
    mu_post: np.ndarray,
    sigma_post: np.ndarray,
    R_tau: np.ndarray,
    y_tau: float,
    sigma_y2: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Update the posterior mean and covariance with one new measurement."""

    R_tau = R_tau.reshape(1, -1)
    denominator = float((R_tau @ sigma_post @ R_tau.T)[0, 0] + sigma_y2)
    kalman_gain = (sigma_post @ R_tau.T) / denominator
    residual = float(y_tau - (R_tau @ mu_post)[0])
    mu_new = mu_post + kalman_gain.ravel() * residual
    sigma_new = sigma_post - (kalman_gain @ R_tau @ sigma_post)
    return mu_new, sigma_new


def adaptive_sampling_loop(
    R_mat: np.ndarray,
    sigma_prior: np.ndarray,
    sigma_y2: float,
    n_steps: int,
    data_norm: np.ndarray,
) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
    """Select measurements greedily by posterior predictive variance."""

    n_candidates, n_features = R_mat.shape
    mu_post = np.zeros(n_features)
    sigma_post = sigma_prior.copy()
    mu_history = [mu_post.copy()]
    sigma_history = [sigma_post.copy()]
    chosen_mask = np.zeros(n_candidates, dtype=bool)
    chosen_indices: list[int] = []

    for _ in range(n_steps):
        gain = np.einsum("ij,jk,ik->i", R_mat, sigma_post, R_mat) + sigma_y2
        gain[chosen_mask] = -np.inf

        idx = int(np.argmax(gain))
        chosen_mask[idx] = True
        chosen_indices.append(idx)

        R_tau = R_mat[idx].reshape(1, -1)
        y_tau = float(data_norm[idx])
        mu_post, sigma_post = posterior_update(mu_post, sigma_post, R_tau, y_tau, sigma_y2)

        mu_history.append(mu_post.copy())
        sigma_history.append(sigma_post.copy())

    return np.asarray(chosen_indices), mu_history, sigma_history


def random_sampling_loop(
    R_mat: np.ndarray,
    sigma_prior: np.ndarray,
    sigma_y2: float,
    n_steps: int,
    data_norm: np.ndarray,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
    """Select measurements uniformly at random without replacement."""

    rng = rng or np.random.default_rng()
    n_candidates, n_features = R_mat.shape
    mu_post = np.zeros(n_features)
    sigma_post = sigma_prior.copy()
    mu_history = [mu_post.copy()]
    sigma_history = [sigma_post.copy()]
    chosen_mask = np.zeros(n_candidates, dtype=bool)
    chosen_indices: list[int] = []

    for _ in range(n_steps):
        available = np.flatnonzero(~chosen_mask)
        idx = int(rng.choice(available))
        chosen_mask[idx] = True
        chosen_indices.append(idx)

        R_tau = R_mat[idx].reshape(1, -1)
        y_tau = float(data_norm[idx])
        mu_post, sigma_post = posterior_update(mu_post, sigma_post, R_tau, y_tau, sigma_y2)

        mu_history.append(mu_post.copy())
        sigma_history.append(sigma_post.copy())

    return np.asarray(chosen_indices), mu_history, sigma_history
