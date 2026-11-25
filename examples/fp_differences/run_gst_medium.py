"""Compare gst_medium's reduced factors across ranks before and after solving."""

from pathlib import Path

import numpy as np

from dalia import comm_rank, comm_size, xp
from dalia.configs import likelihood_config, submodels_config
from dalia.configs.dalia_config import DaliaConfig, SolverConfig
from dalia.core.dalia import DALIA
from dalia.core.model import Model
from dalia.submodels import RegressionSubModel, SpatioTemporalSubModel
from dalia.utils import get_host, set_device


if __name__ == "__main__":
    if comm_size < 2:
        raise ValueError("Run this comparison with at least two MPI ranks.")
    input_dir = Path(__file__).resolve().parents[1] / "gst_medium"

    # Construct gst_medium at its initial hyperparameters.
    set_device(comm_rank, comm_size)
    st_config = {
        "type": "spatio_temporal",
        "input_dir": str(input_dir / "inputs_spatio_temporal"),
        "spatial_domain_dimension": 2,
        "r_s": 0.0,
        "r_t": 2.2,
        "sigma_st": 1.3,
        "manifold": "sphere",
        "ph_s": {"type": "penalized_complexity", "alpha": 0.01, "u": 0.5},
        "ph_t": {"type": "penalized_complexity", "alpha": 0.01, "u": 5},
        "ph_st": {"type": "penalized_complexity", "alpha": 0.01, "u": 3},
    }
    regression_config = {
        "type": "regression",
        "input_dir": str(input_dir / "inputs_regression"),
        "n_fixed_effects": 6,
        "fixed_effects_prior_precision": 0.001,
    }
    likelihood = {
        "type": "gaussian",
        "prec_o": 4,
        "prior_hyperparameters": {"type": "gaussian", "mean": 1.4, "precision": 0.5},
    }
    model = Model(
        submodels=[
            RegressionSubModel(config=submodels_config.parse_config(regression_config)),
            SpatioTemporalSubModel(config=submodels_config.parse_config(st_config)),
        ],
        likelihood_config=likelihood_config.parse_config(likelihood),
    )

    # Use every MPI rank in the same Serinv solver group.
    dalia = DALIA(
        model=model,
        config=DaliaConfig(solver=SolverConfig(type="serinv", min_processes=comm_size)),
    )
    solver = dalia.solver
    comm = dalia.comm_qeval
    if comm.size != comm_size:
        raise RuntimeError("All ranks must participate in one solver group.")

    # Assemble the conditional precision and original RHS.
    model.construct_Q_prior()
    eta = xp.zeros_like(model.y, dtype=xp.float64)
    x_initial = xp.zeros_like(model.x, dtype=xp.float64)
    precision = model.construct_Q_conditional(eta)
    rhs = model.construct_information_vector(eta, x_initial)

    solver.factorize(A=precision, sparsity="bta")

    for stage in ("before solve", "after solve"):
        if stage == "after solve":
            solution = solver.solve(rhs=rhs.copy(), sparsity="bta")

        # Compare the replicated reduced factors, excluding unused storage.
        reduced = solver.reduced_system
        arrays = {
            "L_diagonal": reduced["A_diagonal_blocks"][1:],
            "L_lower_diagonal": reduced["A_lower_diagonal_blocks"][1:-1],
            "L_arrow": reduced["A_lower_arrow_blocks"][1:],
            "L_tip": reduced["A_arrow_tip_block"],
        }
        if stage == "after solve":
            arrays["x_tip"] = solution[-solver.arrowhead_blocksize:]

        for name, array in arrays.items():
            values = get_host(array)
            if name in ("L_diagonal", "L_tip"):
                values = np.tril(values)
            reference = comm.bcast(values if comm.rank == 0 else None, root=0)
            max_difference = np.max(np.abs(values - reference), initial=0)
            differences = comm.gather(float(max_difference), root=0)
            if comm.rank == 0:
                different_ranks = [rank for rank, difference in enumerate(differences) if difference != 0]
                print(
                    f"{stage}, {name}: different_ranks={different_ranks}, "
                    f"max_abs={np.max(differences):.17g}",
                    flush=True,
                )
