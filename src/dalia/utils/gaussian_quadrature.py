# Copyright 2024-2025 DALIA authors. All rights reserved.

from dalia import xp

from scipy.special import roots_hermite

def compute_variance_gauss_hermite(
    mean_internal, variance_internal, transform, n_points=20
):
    r"""Compute moments of transformed Gaussian marginals.

    Parameters
    ----------
    mean_internal : float or NDArray
        Gaussian mean, either scalar or a vector of marginal means.
    variance_internal : float or NDArray
        Gaussian variance, matching the shape of ``mean_internal``.
    transform : callable
        Transformation called as ``transform(values, direction="backward")``.
        For vector inputs, it acts elementwise on the marginal values.
    n_points : int, optional
        Number of Gauss-Hermite quadrature points. Default is 20.

    Returns
    -------
    dict
        Approximate ``mean``, ``second_moment``, ``variance`` and ``std`` of
        the transformed marginals, each with the input shape.

    Notes
    -----
    For a distribution Y where φ(Y) ∼ N(μ, σ²),
    we want to compute:

        Var(Y) = E[Y²] − (E[Y])².

    Using Gauss-Hermite quadrature by transforming to standard normal form.
    If Z ∼ N(0,1), then:

        X = μ + σZ ∼ N(μ, σ²).

    So:

        Y = φ⁻¹(X) = φ⁻¹(μ + σZ).

    The first and second moments are:

        E[Y] = E[φ⁻¹(X)] = E[φ⁻¹(μ + σZ)],
        E[Y²] = E[φ⁻¹(X)φ⁻¹(X)]
              = E[φ⁻¹(μ + σZ)φ⁻¹(μ + σZ)].

    Vector marginals share quadrature nodes and weights and are evaluated
    one node at a time, without an observation-by-quadrature array.
    """
    # Get Gauss-Hermite quadrature points and weights
    nodes, weights = roots_hermite(n_points)

    # Copy nodes and weights to device
    nodes = xp.array(nodes)
    weights = xp.array(weights)

    # Transform nodes from Hermite polynomial roots to standard normal
    # Hermite nodes are for exp(-x²), we want exp(-x²/2)/√(2π)
    # So we scale by √2: z = √2 * node
    z_nodes = xp.sqrt(2) * nodes

    # Gauss-Hermite weights need to be adjusted for standard normal
    # Original: ∫ f(x) exp(-x²) dx ≈ Σ w_i f(x_i)
    # For standard normal: ∫ f(z) (1/√(2π)) exp(-z²/2) dz
    # After substitution x = z/√2: ∫ f(√2 x) (1/√π) exp(-x²) dx
    adjusted_weights = weights / xp.sqrt(xp.pi)

    std_internal = xp.sqrt(variance_internal)
    mean_y = 0.0
    second_moment_y = 0.0
    for node, weight in zip(z_nodes, adjusted_weights):
        # Compute transformed values Y = φ⁻¹(μ + σZ) for each node
        internal_values = mean_internal + std_internal * node
        y_values = transform(internal_values, direction="backward")

        # Compute first and second moments, elementwise across marginals
        mean_y += weight * y_values
        second_moment_y += weight * y_values**2

    # Variance = E[Y²] - (E[Y])²
    variance_y = second_moment_y - mean_y**2
    return {
        "mean": mean_y,
        "second_moment": second_moment_y,
        "variance": variance_y,
        "std": xp.sqrt(variance_y),
    }
