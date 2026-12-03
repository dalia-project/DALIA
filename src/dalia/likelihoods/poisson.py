# Copyright 2024-2025 DALIA authors. All rights reserved.

from pathlib import Path

import numpy as np

from dalia import ArrayLike, NDArray, sp, xp
from dalia.configs.likelihood_config import PoissonLikelihoodConfig
from dalia.core.likelihood import Likelihood


class PoissonLikelihood(Likelihood):
    """Poisson likelihood."""

    def __init__(
        self,
        n_observations: int,
        config: PoissonLikelihoodConfig,
    ) -> None:
        """Initializes the Poisson likelihood."""
        super().__init__(n_observations, config)

        # Load the extra coeficients for Poisson likelihood
        try:
            e: NDArray = np.load(Path(config.input_dir).joinpath("e.npy"))

        except FileNotFoundError:
            e: NDArray = np.ones((n_observations), dtype=int)

        if xp == np:
            self.e: NDArray = e
        else:
            self.e: NDArray = xp.asarray(e)

    def link(self, mu: NDArray) -> NDArray:
        """Return log(mu) for a positive rate before exposure scaling."""
        return xp.log(mu)

    def inverse_link(self, eta: NDArray) -> NDArray:
        """Return rate mu = exp(eta); expected counts are ``self.e * mu``."""
        return xp.exp(eta)

    def evaluate_likelihood(
        self,
        eta: NDArray,
        y: NDArray,
        **kwargs,
    ) -> float:
        likelihood: float = xp.dot(eta, y) - xp.sum(self.e * self.inverse_link(eta))

        return likelihood

    def evaluate_gradient_likelihood(
        self,
        eta: NDArray,
        y: NDArray,
        **kwargs,
    ) -> NDArray:
        gradient_likelihood: NDArray = y - self.e * self.inverse_link(eta)

        return gradient_likelihood

    def evaluate_hessian_likelihood(
        self,
        **kwargs,
    ) -> ArrayLike:
        eta: NDArray = kwargs.get("eta")

        hessian_likelihood: ArrayLike = -1.0 * sp.sparse.diags(
            self.e * self.inverse_link(eta)
        )

        return hessian_likelihood
