import numpy as np

from dalia import xp
from dalia.configs import likelihood_config, dalia_config, submodels_config
from dalia.core.model import Model
from dalia.core.dalia import DALIA
from dalia.utils import print_msg, get_host
from dalia.submodels import RegressionSubModel

from .data_generators import generate_regression_data
from .utils import check_iterations, generate_data

# Values used to generate the data
N_OBS = 500
BETA = [1.0, -2.0, 0.5, 3.0, -1.5, 2.5]
PREC_O = 4.0

X_REL_TOL = 5e-2
THETA_TOL = 2e-1
MARG_VAR_TOL = 1e-6
TYPICAL_N_ITER = 5

def test_gr():
    # The data is generated from scratch, no data file of the repository is used
    data_dir = generate_data(
        "gr",
        lambda data_dir: generate_regression_data(
            data_dir,
            likelihood="gaussian",
            n_obs=N_OBS,
            beta=BETA,
            prec_o=PREC_O,
        ),
    )
    theta_original = np.load(f"{data_dir}/reference_outputs/theta_original.npy")
    x_original = np.load(f"{data_dir}/reference_outputs/x_original.npy")

    regression_dict = {
        "type": "regression",
        "input_dir": f"{data_dir}/inputs",
        "n_fixed_effects": 6,
        "fixed_effects_prior_precision": 0.001,
    }
    regression = RegressionSubModel(
        config=submodels_config.parse_config(regression_dict),
    )
    likelihood_dict = {
        "type": "gaussian",
        "prec_o": 1.0,
        "prior_hyperparameters": {"type": "gamma", "alpha": 2.0, "beta": 2.0},
    }
    model = Model(
        submodels=[regression],
        likelihood_config=likelihood_config.parse_config(likelihood_dict),
    )
    # Configurations of DALIA
    dalia_dict = {
        "solver": {"type": "dense"},
        "minimize": {
            "max_iter": 100,
            "gtol": 1e-3,
            "disp": True,
        },
        "inner_iteration_max_iter": 50,
        "eps_inner_iteration": 1e-3,
        "eps_gradient_f": 1e-3,
        "simulation_dir": f"{data_dir}",
    }
    dalia = DALIA(
        model=model,
        config=dalia_config.parse_config(dalia_dict),
    )
    results = dalia.run()

    # The number of iterations is informative, it does not fail the test
    check_iterations(results, TYPICAL_N_ITER)

    # Compare hyperparameters to the values used to generate the data
    theta_dalia = get_host(results["theta"])
    print(f"theta_original: {theta_original}")
    print(f"theta_dalia: {theta_dalia}")
    # . relative error for the large values, absolute error for the small ones
    err_theta = np.abs(theta_dalia - theta_original) / np.maximum(1.0, np.abs(theta_original))
    print_msg("Max error (theta - theta_original): ", f"{np.max(err_theta):.4e}")
    assert np.max(err_theta) <= THETA_TOL, "Tolerance on the hyperparameters exceeded"

    # Compare latent parameters to the values used to generate the data
    x_dalia = get_host(results["x"])
    print(f"x_original: {x_original}")
    print(f"x_dalia: {x_dalia}")
    rel_err_x = np.linalg.norm(x_dalia - x_original) / np.linalg.norm(x_original)
    print_msg("Normalized norm (x - x_original): ", f"{rel_err_x:.4e}")
    assert rel_err_x <= X_REL_TOL, "Tolerance on the latent parameters exceeded"

    # Compare marginal variances of latent parameters against a dense inverse
    var_latent_params = get_host(results["marginal_variances_latent"])
    dalia.model.theta_internal = results["theta_internal"]
    Qconditional = dalia.model.construct_Q_conditional(eta=model.a @ model.x)
    Qinv_ref = xp.linalg.inv(Qconditional.toarray())
    err_marg_var = np.linalg.norm(var_latent_params - get_host(xp.diag(Qinv_ref)))
    print_msg("Norm (marg var latent - ref):    ", f"{err_marg_var:.4e}")
    assert err_marg_var <= MARG_VAR_TOL, "Tolerance on the marginal variances exceeded"
