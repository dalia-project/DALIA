# Copyright 2024-2025 DALIA authors. All rights reserved.

from abc import abstractmethod

import numpy as np
from tabulate import tabulate

from dalia import NDArray, sp, xp
from dalia.configs.submodels_config import SubModelConfig
from dalia.core.submodel import SubModel
from dalia.utils import add_str_header


class RandomWalkSubModel(SubModel):
    """Base class of the random walk submodels (RW1, RW2): a random walk of
    order `order` lives on one-dimensional locations s_1 < ... < s_n, one per
    latent parameter, and needs at least `order` + 1 of them.

    Its precision matrix is Q = tau * R. The structure matrix R depends only on
    the locations, so it is constructed once, by the construct_structure_matrix
    of each subclass.
    """

    # Order of the random walk, set by each subclass
    order: int

    def __init__(
        self,
        config: SubModelConfig,
    ) -> None:
        """Initializes the model."""
        super().__init__(config)

        n = self.n_latent_parameters
        if n < self.order + 1:
            raise ValueError(
                f"RW{self.order} submodel requires at least {self.order + 1} "
                f"latent parameters, got {n}."
            )

        self.load_locations()

        self.R: sp.sparse.csr_matrix = self.construct_structure_matrix().tocsr()
        self.R.sort_indices()

    @abstractmethod
    def construct_structure_matrix(self) -> sp.sparse.spmatrix:
        """Construct the structure matrix R of the random walk on self.locations."""
        ...

    def construct_Q_prior(self, **kwargs) -> sp.sparse.spmatrix:
        """Construct the prior precision matrix Q = tau * R, in the CSR format
        of R. The random walks are intrinsic: the wrapper of SubModel adds the
        diagonal and returns Q in COO format."""

        # kwargs expects hyperparameters in external scale
        tau = kwargs.get("tau")

        return tau * self.R

    def load_locations(self) -> NDArray:
        """Load the locations of the latent parameters from `locations.npy` in
        the input directory, one per latent parameter, strictly increasing.
        Without the file the grid is regular, s = 0, ..., n - 1.

        Sets `self.locations` and `self.regular_grid`, and returns the locations.
        """
        n = self.n_latent_parameters
        locations_file = self.input_path.joinpath("locations.npy")
        self.regular_grid: bool = not locations_file.exists()
        if self.regular_grid:
            locations = np.arange(n, dtype=float)
        else:
            locations = np.load(locations_file)
        self.locations: NDArray = xp.asarray(locations, dtype=xp.float64)

        if self.locations.shape != (n,):
            raise ValueError(
                f"{self.submodel_type} submodel expects one location per latent "
                f"parameter ({n}), got locations of shape {self.locations.shape}."
            )
        if not bool((xp.diff(self.locations) > 0).all()):
            raise ValueError(
                f"{self.submodel_type} submodel locations must be strictly increasing."
            )

        return self.locations

    def __str__(self) -> str:
        """String representation of the submodel."""
        str_representation = ""

        # --- Make the Submodel table ---
        values = [
            ["Submodel Type", self.submodel_type],
            ["Number of Latent Parameters", self.n_latent_parameters],
            ["tau", f"{self.config.tau:.3f}"],
            ["Diagonal", f"{self.config.diagonal:.1e}"],
            ["Locations", "regular grid" if self.regular_grid else "irregular"],
        ]
        submodel_table = tabulate(
            values,
            tablefmt="fancy_grid",
            colalign=("left", "center"),
        )

        # Add the header title
        submodel_table = add_str_header(
            title=self.submodel_type.replace("_", " ").title(),
            table=submodel_table,
        )
        str_representation += submodel_table

        return str_representation
