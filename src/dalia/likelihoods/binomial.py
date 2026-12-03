# Copyright 2024-2025 DALIA authors. All rights reserved.

from pathlib import Path

import numpy as np

from dalia import ArrayLike, NDArray, sp, xp
from dalia.configs.likelihood_config import BinomialLikelihoodConfig
from dalia.core.likelihood import Likelihood
from dalia.utils import sigmoid


class BinomialLikelihood(Likelihood):
    """Binomial likelihood."""

    def __init__(
        self,
        n_observations: int,
        config: BinomialLikelihoodConfig,
    ) -> None:
        """Initializes the Binomial likelihood."""
        super().__init__(n_observations, config)

        # Load the extra coeficients for Binomial likelihood
        try:
            n_trials: NDArray = np.load(Path(config.input_dir).joinpath("n_trials.npy"))
            if xp == np:
                self.n_trials: NDArray = n_trials
            else:
                self.n_trials: NDArray = xp.asarray(n_trials)
        except FileNotFoundError:
            self.n_trials: NDArray = xp.ones((n_observations), dtype=int)

        if config.link_function == "sigmoid":
            self.link_function = sigmoid
        else:
            raise NotImplementedError(
                f"Link function {config.link_function} not implemented."
            )

    def link(self, mu: NDArray) -> NDArray:
        """Return logit(mu) for a probability strictly between zero and one."""
        return xp.log(mu) - xp.log1p(-mu)

    def inverse_link(self, eta: NDArray) -> NDArray:
        """Return probability mu = sigmoid(eta), before trial-count scaling."""
        return self.link_function(eta)

    def evaluate_likelihood(
        self,
        eta: NDArray,
        y: NDArray,
        **kwargs,
    ) -> float:
        """Evalutate the a binomial likelihood.

        Parameters
        ----------
        eta : NDArray
            Vector of the linear predictor.
        y : NDArray
            Vector of the observations.

        Returns
        -------
        likelihood : float
            Likelihood.

        Notes
        -----
        - For now only a sigmoid link-function is implemented.
        """
        linkEta: NDArray = self.inverse_link(eta)

        likelihood: float = xp.dot(y, xp.log(linkEta)) + xp.dot(
            self.n_trials - y, xp.log(1 - linkEta)
        )

        return likelihood

    def evaluate_gradient_likelihood(
        self,
        eta: NDArray,
        y: NDArray,
        **kwargs,
    ) -> NDArray:
        """
        Evaluate the gradient of the binomial likelihood with respect to eta.

        Parameters
        ----------
        eta : NDArray
            Linear predictor.
        y : NDArray
            Observed data.

        Returns
        -------
        grad_likelihood : NDArray
            Gradient of the likelihood with respect to eta.
        """

        linkEta: NDArray = self.inverse_link(eta)
        grad_likelihood: NDArray = y - self.n_trials * linkEta

        return grad_likelihood

    def evaluate_hessian_likelihood(
        self,
        **kwargs,
    ) -> ArrayLike:
        """
        Evaluate the Hessian of the binomial likelihood with respect to eta.

        Parameters
        ----------
        eta : NDArray
            Linear predictor.
        y : NDArray
            Observed data.


        Returns
        -------
        hess_likelihood : NDArray
            Hessian of the likelihood with respect to eta.
        """
        eta: NDArray = kwargs.get("eta")

        linkEta: NDArray = self.inverse_link(eta)
        hess_likelihood: ArrayLike = -self.n_trials * linkEta * (1 - linkEta)

        return sp.sparse.diags(hess_likelihood)
