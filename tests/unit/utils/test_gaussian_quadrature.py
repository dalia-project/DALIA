# Copyright 2024-2025 DALIA authors. All rights reserved.

import pytest

from dalia import xp
from dalia.configs.priorhyperparameters_config import GammaPriorHyperparametersConfig
from dalia.prior_hyperparameters.gamma import GammaPriorHyperparameters
from dalia.utils.gaussian_quadrature import compute_variance_gauss_hermite
from tests.test_config import ATOLS, RTOLS


@pytest.mark.parametrize(
    "input_kind,transformation,mean,variance,n_points",
    [
        ("python_scalar", "identity", 0.2, 0.3, 30),
        ("array_scalar", "identity", 0.2, 0.3, 30),
        ("vector", "identity", [0.2, -0.7, 1.1], [0.1, 0.6, 1.2], 30),
        ("python_scalar", "log", 0.2, 0.3, 30),
        ("array_scalar", "log", 0.2, 0.3, 30),
        ("vector", "log", [0.2, -0.7, 1.1], [0.1, 0.6, 1.2], 30),
        # Original examples: identity, log-normal, affine and gamma rescaling.
        ("python_scalar", "identity", 2.0, 1.5, 20),
        ("python_scalar", "log", 0.5, 0.25, 20),
        ("python_scalar", "affine", 1.0, 0.8, 20),
        ("python_scalar", "gamma", 0.2, 0.3, 20),
    ],
)
def test_transformed_gaussian_moments(
    input_kind, transformation, mean, variance, n_points
):
    """Check the original transformations and distinct vector marginals."""
    if input_kind != "python_scalar":
        mean, variance = xp.array(mean), xp.array(variance)
    a, b = 3.0, -1.5

    if transformation == "gamma":
        gamma_prior = GammaPriorHyperparameters(
            GammaPriorHyperparametersConfig(type="gamma", alpha=2.0, beta=1.0)
        )
        transform = gamma_prior.rescale_hyperparameters_to_internal
    else:

        def transform(values, direction):
            assert direction == "backward"
            if transformation == "identity":
                return values
            if transformation == "affine":
                return a * values + b
            return xp.exp(values)

    if transformation == "identity":
        # Identity should recover the original normal moments.
        expected_mean = mean
        expected_variance = variance
        expected_second_moment = variance + mean**2
    elif transformation == "affine":
        # Y = aX + b: E[Y] = aμ + b and Var[Y] = a²σ².
        expected_mean = a * mean + b
        expected_variance = a**2 * variance
        expected_second_moment = expected_variance + expected_mean**2
    else:
        # log(Y) ~ N(μ, σ²); gamma rescaling uses the same exp transformation.
        expected_mean = xp.exp(mean + variance / 2)
        expected_second_moment = xp.exp(2 * mean + 2 * variance)
        expected_variance = xp.exp(2 * mean + variance) * xp.expm1(variance)

    expected = {
        "mean": expected_mean,
        "second_moment": expected_second_moment,
        "variance": expected_variance,
        "std": xp.sqrt(expected_variance),
    }
    result = compute_variance_gauss_hermite(mean, variance, transform, n_points)
    assert result.keys() == expected.keys()
    for key in expected:
        assert xp.shape(result[key]) == xp.shape(mean)
        xp.testing.assert_allclose(
            result[key],
            expected[key],
            rtol=RTOLS["relaxed"],
            atol=ATOLS["relaxed"],
        )


def test_gauss_hermite_convergence():
    """Check convergence to E[exp(X)] = exp(μ + σ²/2)."""
    mean, variance = 0.1, 0.4
    expected_mean = xp.exp(mean + variance / 2)
    errors = []

    def transform(values, direction):
        assert direction == "backward"
        return xp.exp(values)

    for n_points in [5, 10, 15, 20, 30, 50]:
        result = compute_variance_gauss_hermite(mean, variance, transform, n_points)
        errors.append(abs(result["mean"] - expected_mean) / expected_mean)
        # Once at roundoff, errors need not decrease monotonically.
        if n_points >= 10:
            xp.testing.assert_allclose(
                result["mean"],
                expected_mean,
                rtol=RTOLS["relaxed"],
                atol=ATOLS["relaxed"],
            )
    assert errors[1] < errors[0]
