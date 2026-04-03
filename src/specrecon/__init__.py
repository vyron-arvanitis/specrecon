"""Core helpers for the SpecRecon notebook project."""

from .polynomial import (
    design_matrix,
    fit_polynomial,
    log_likelihood,
    log_marginal_likelihood,
    post_coeffs,
    posterior_coefficients,
)
from .sampling import adaptive_sampling_loop, posterior_update, random_sampling_loop
from .spectral import (
    build_R,
    build_response_matrix,
    invert_prior,
    log_marginal_likelihood_ft,
    omega_grid,
    omega_grid_calc,
    posterior_from_A,
    posterior_from_precision,
    rbf_kernel,
    spectral_log_marginal_likelihood,
)
from .toy_data import generate_toy_data

try:
    from .plotting import (
        likelihood_plotter,
        plot_likelihoods,
        plot_polynomials,
        plot_posterior_coefficients,
        plotter_post_coeffs,
        poly_ploter,
    )
except ModuleNotFoundError:
    pass

__all__ = [
    "adaptive_sampling_loop",
    "build_R",
    "build_response_matrix",
    "design_matrix",
    "fit_polynomial",
    "generate_toy_data",
    "invert_prior",
    "likelihood_plotter",
    "log_likelihood",
    "log_marginal_likelihood",
    "log_marginal_likelihood_ft",
    "omega_grid",
    "omega_grid_calc",
    "plot_likelihoods",
    "plot_polynomials",
    "plot_posterior_coefficients",
    "plotter_post_coeffs",
    "poly_ploter",
    "post_coeffs",
    "posterior_coefficients",
    "posterior_from_A",
    "posterior_from_precision",
    "posterior_update",
    "random_sampling_loop",
    "rbf_kernel",
    "spectral_log_marginal_likelihood",
]
