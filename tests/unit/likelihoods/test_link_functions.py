# Copyright 2024-2025 DALIA authors. All rights reserved.

from math import prod

import numpy as np
import pytest

from dalia import xp
from dalia.configs.likelihood_config import (
    BinomialLikelihoodConfig,
    GaussianLikelihoodConfig,
    PoissonLikelihoodConfig,
)
from dalia.likelihoods import (
    BinomialLikelihood,
    GaussianLikelihood,
    PoissonLikelihood,
)
from tests.test_config import ATOLS, RTOLS


@pytest.fixture(params=["gaussian", "poisson", "binomial"])
def likelihood(request, monkeypatch):
    """Construct likelihoods with nonunit observation scaling."""
    # Provide zero and nonunit exposure/trial counts without file reads.
    monkeypatch.setattr(np, "load", lambda path: np.array([0, 2, 4]))
    if request.param == "gaussian":
        config = GaussianLikelihoodConfig(type="gaussian", prec_o=2.5)
        result = GaussianLikelihood(3, config)
    elif request.param == "poisson":
        config = PoissonLikelihoodConfig(type="poisson", input_dir=".")
        result = PoissonLikelihood(3, config)
    elif request.param == "binomial":
        config = BinomialLikelihoodConfig(type="binomial", input_dir=".")
        result = BinomialLikelihood(3, config)
    else:
        pytest.fail(f"Unsupported likelihood kind: {request.param!r}")
    assert result.config is config
    assert result.n_observations == 3
    return result


@pytest.mark.parametrize("shape", [(3,), (2, 3)])
def test_default_link_round_trip(likelihood, shape):
    """Links preserve backend and shape independently of count scaling."""
    eta = xp.linspace(-2.0, 2.0, num=prod(shape)).reshape(shape)
    mu = likelihood.inverse_link(eta)
    recovered = likelihood.link(mu)
    assert isinstance(mu, xp.ndarray)
    assert isinstance(recovered, xp.ndarray)
    assert mu.shape == recovered.shape == shape
    xp.testing.assert_allclose(
        recovered,
        eta,
        rtol=RTOLS["relaxed"],
        atol=ATOLS["relaxed"],
    )
    # Poisson/binomial inverse links exclude exposure/trial scaling.
    if isinstance(likelihood, PoissonLikelihood):
        expected = xp.exp(eta)
    elif isinstance(likelihood, BinomialLikelihood):
        expected = 1 / (1 + xp.exp(-eta))
        xp.testing.assert_array_equal(mu, likelihood.link_function(eta))
    elif isinstance(likelihood, GaussianLikelihood):
        expected = eta
    else:
        pytest.fail(f"Unsupported likelihood type: {type(likelihood).__name__}")
    xp.testing.assert_allclose(
        mu,
        expected,
        rtol=RTOLS["relaxed"],
        atol=ATOLS["relaxed"],
    )


def test_default_likelihood_calculations(likelihood):
    """Explicit links retain the original likelihood values and derivatives."""
    eta = xp.array([-0.7, 0.2, 1.3])
    y = xp.array([0.0, 1.0, 3.0])
    scale = xp.array([0, 2, 4])
    kwargs = {}
    # Use independent formulas as the reference.
    if isinstance(likelihood, PoissonLikelihood):
        mean = scale * xp.exp(eta)
        value = eta @ y - xp.sum(mean)
        gradient = y - mean
        hessian = -mean
    elif isinstance(likelihood, BinomialLikelihood):
        probability = 1 / (1 + xp.exp(-eta))
        value = y @ xp.log(probability) + (scale - y) @ xp.log(1 - probability)
        gradient = y - scale * probability
        hessian = -scale * probability * (1 - probability)
    elif isinstance(likelihood, GaussianLikelihood):
        kwargs["theta"] = 2.5
        residual = eta - y
        value = (
            -0.5 * 3 * xp.log(2 * xp.pi)
            + 0.5 * xp.log(2.5) * 3
            - 0.5 * 2.5 * residual @ residual
        )
        gradient = -2.5 * residual
        hessian = xp.full(3, -2.5)
    else:
        pytest.fail(f"Unsupported likelihood type: {type(likelihood).__name__}")
    # Independent observations give a diagonal Hessian.
    actual = (
        likelihood.evaluate_likelihood(eta, y, **kwargs),
        likelihood.evaluate_gradient_likelihood(eta, y, **kwargs),
        likelihood.evaluate_hessian_likelihood(eta=eta, **kwargs).diagonal(),
    )
    for result, expected in zip(actual, (value, gradient, hessian)):
        xp.testing.assert_allclose(
            result,
            expected,
            rtol=RTOLS["relaxed"],
            atol=ATOLS["relaxed"],
        )
