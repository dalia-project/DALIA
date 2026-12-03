# Copyright 2024-2025 DALIA authors. All rights reserved.

from abc import ABC, abstractmethod

from dalia import ArrayLike, NDArray
from dalia.configs.likelihood_config import LikelihoodConfig


class Likelihood(ABC):
    """Abstract core class for likelihood.

    Notes
    -----
    The default link and inverse link are identity functions. Subclasses may
    override them. A different fitted link also requires consistent likelihood
    values, gradients and Hessians.
    DALIA's analytic Gaussian inference path assumes the identity link.
    """

    def __init__(
        self,
        n_observations: int,
        config: LikelihoodConfig,
    ) -> None:
        """Initializes the likelihood."""

        self.config = config
        self.n_observations = n_observations

    def link(self, mu: NDArray) -> NDArray:
        """Map likelihood parameter mu to the predictor using identity.

        Computes ``eta = g(mu)``, where ``g`` is the link function.

        Parameters
        ----------
        mu : NDArray
            Candidate conditional mean for Gaussian likelihoods, rate before
            exposure scaling for Poisson, or success probability before
            trial-count scaling for binomial.

        Returns
        -------
        NDArray
            Linear predictor, preserving the input shape and backend.

        Examples
        --------
        >>> eta = likelihood.link(likelihood.inverse_link(eta))
        """
        return mu

    def inverse_link(self, eta: NDArray) -> NDArray:
        """Map the predictor to likelihood parameter mu using identity.

        Computes ``mu = g^{-1}(eta)``, where ``g^{-1}`` is the inverse link.

        Parameters
        ----------
        eta : NDArray
            Linear predictor.

        Returns
        -------
        NDArray
            Parameter mu, preserving the input shape and backend. This is the
            conditional mean for Gaussian, rate before exposure scaling for
            Poisson, or probability before trial-count scaling for binomial.

        Notes
        -----
        Evaluates the inverse link at the supplied eta. Posterior averaging
        is a separate operation.

        Examples
        --------
        >>> mu = likelihood.inverse_link(eta)
        """
        return eta

    @abstractmethod
    def evaluate_likelihood(
        self,
        eta: NDArray,
        y: NDArray,
        **kwargs,
    ) -> float:
        """Evaluate the likelihood.

        Parameters
        ----------
        eta : NDArray
            Vector of the linear predictor.
        y : NDArray
            Vector of the observations.
        **kwargs : optional
            Hyperparameters for likelihood.

        Returns
        -------
        likelihood : float
            Likelihood.

        Implementation Notes:
        ---------------------
        - This function does not guarantee that the likelihood is a scalar. If evaluated from numpy/cupy dot product it will be a ndarray of shape (1,).
        """
        pass

    @abstractmethod
    def evaluate_gradient_likelihood(
        self,
        eta: NDArray,
        y: NDArray,
        **kwargs,
    ) -> NDArray:
        """Evaluate the gradient of the likelihood wrt to eta = Ax.

        Parameters
        ----------
        y : NDArray
            Vector of the observations.
        eta : NDArray
            Vector of the linear predictor.
        **kwargs : optional
            Hyperparameters for likelihood.

        Returns
        -------
        gradient_likelihood : NDArray
            Gradient of the likelihood.
        """
        pass

    @abstractmethod
    def evaluate_hessian_likelihood(
        self,
        **kwargs,
    ) -> ArrayLike:
        """Evaluate the Hessian of the likelihood wrt to eta = Ax.

        Parameters
        ----------
        eta : NDArray
            Vector of the linear predictor.
        y : NDArray
            Vector of the observations.
        **kwargs : optional
            Hyperparameters for likelihood.


        Returns
        -------
        hessian_likelihood : ArrayLike
            Hessian of the likelihood.
        """
        pass
