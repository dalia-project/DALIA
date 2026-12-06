# Copyright 2024-2025 DALIA authors. All rights reserved.

from math import exp, inf, pi, sqrt
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import expit

from dalia import xp
from dalia.configs.likelihood_config import (
    BinomialLikelihoodConfig,
    GaussianLikelihoodConfig,
    PoissonLikelihoodConfig,
)
from dalia.core.dalia import DALIA
from dalia.likelihoods import (
    BinomialLikelihood,
    GaussianLikelihood,
    PoissonLikelihood,
)
from tests.test_config import ATOLS, RTOLS


@pytest.mark.parametrize("likelihood_type", ["gaussian", "poisson", "binomial"])
def test_expected_observation_variances(likelihood_type, monkeypatch):
    """Compare transformed variances with independent reference results."""
    monkeypatch.setattr(np, "load", lambda path: np.array([2, 0, 5, 3]))
    if likelihood_type == "gaussian":
        config = GaussianLikelihoodConfig(type=likelihood_type)
        likelihood = GaussianLikelihood(4, config)
    elif likelihood_type == "poisson":
        config = PoissonLikelihoodConfig(type=likelihood_type, input_dir=".")
        likelihood = PoissonLikelihood(4, config)
    elif likelihood_type == "binomial":
        config = BinomialLikelihoodConfig(type=likelihood_type, input_dir=".")
        likelihood = BinomialLikelihood(4, config)
    else:
        pytest.fail(f"Unsupported likelihood type: {likelihood_type!r}")

    dalia = DALIA.__new__(DALIA)
    dalia.model = SimpleNamespace(
        likelihood=likelihood,
        likelihood_config=config,
    )
    variances_eta = xp.array([0.2, 0.3, 0.0, 0.8])
    mean_eta = xp.array([-0.7, 0.2, 1.1, 0.5])
    scale = xp.array([2, 0, 5, 3])

    actual = dalia.get_marginal_variances_expected_response(mean_eta, variances_eta)
    if likelihood_type == "gaussian":
        expected = variances_eta
    elif likelihood_type == "poisson":
        expected = (
            scale**2 * xp.exp(2 * mean_eta + variances_eta) * xp.expm1(variances_eta)
        )
    elif likelihood_type == "binomial":
        # Integrate over a standard normal independently of Hermite nodes.
        references = []
        for mean, variance, count in zip(
            [-0.7, 0.2, 1.1, 0.5], [0.2, 0.3, 0.0, 0.8], [2, 0, 5, 3]
        ):
            if variance == 0 or count == 0:
                references.append(0.0)
                continue
            moments = [
                quad(
                    lambda z: (
                        expit(mean + sqrt(variance) * z) ** power
                        * exp(-0.5 * z**2)
                        / sqrt(2 * pi)
                    ),
                    -inf,
                    inf,
                    epsabs=ATOLS["relaxed"],
                    epsrel=RTOLS["relaxed"],
                )[0]
                for power in (1, 2)
            ]
            references.append(count**2 * (moments[1] - moments[0] ** 2))
        expected = xp.array(references)
    else:
        pytest.fail(f"Unsupported likelihood type: {likelihood_type!r}")

    xp.testing.assert_allclose(
        actual, expected, rtol=RTOLS["relaxed"], atol=ATOLS["relaxed"]
    )
    xp.testing.assert_array_equal(variances_eta, xp.array([0.2, 0.3, 0.0, 0.8]))
    xp.testing.assert_array_equal(mean_eta, xp.array([-0.7, 0.2, 1.1, 0.5]))
    if likelihood_type != "gaussian":
        xp.testing.assert_array_equal(actual[1:3], xp.zeros(2))

    if likelihood_type == "poisson":
        # Normalize the comparison so absolute tolerance cannot hide cancellation.
        small_variances = xp.full(4, 1e-8)
        small_result = dalia.get_marginal_variances_expected_response(
            mean_eta, small_variances
        )
        small_reference = 4 * xp.exp(2 * mean_eta[0] + 1e-8) * xp.expm1(1e-8)
        xp.testing.assert_allclose(
            small_result[0] / small_reference,
            1.0,
            rtol=RTOLS["relaxed"],
            atol=ATOLS["relaxed"],
        )


def test_unsupported_likelihood():
    """Reject unsupported families before accessing their attributes."""
    dalia = DALIA.__new__(DALIA)
    dalia.model = SimpleNamespace(
        likelihood=object(),
        likelihood_config=SimpleNamespace(type="unsupported"),
    )
    with pytest.raises(NotImplementedError, match="unsupported"):
        dalia.get_marginal_variances_expected_response(xp.zeros(1), xp.ones(1))
