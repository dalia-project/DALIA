# DALIA testing folder
The DALIA testing suite is in construction. It is made of three categories of tests, all of them run with `pytest`:
- `unit/`: unit tests,
- `component_integration/`: tests of the components (solvers) against reference implementations,
- `integration/`: tests of the entire pipeline on small models, see `integration/readme.md`.


## How to run tests

The tests can either be run directly using `pytest` or through the provided `runner.sh` script. The `runner.sh` script allows for more convenient selection of test categories and backends. 

In a "functionnal" environment, on a cluster with the appropriate modules loaded, and with a working conda environment activated, you can run the tests as follows:
- Directly using: `./runner.sh`
- Check available options: `./runner.sh --help`.
- Select a category: `./runner.sh --unit`, `./runner.sh --component-integration` or `./runner.sh --integration`.

## Continuous integration

The workflow `.github/workflows/tests.yml` runs on every pull request and on every push to `main` and `dev`. On a GitHub hosted runner (CPU only, NumPy backend) it runs, sequentially and with 2 MPI processes:
- the unit and component integration tests: `pytest tests/unit tests/component_integration`,
- the integration tests: `pytest tests/integration`.

The GPU backend (CuPy) is not covered by the workflow, it has to be tested on a machine with a GPU using `ARRAY_MODULE=cupy`.

## Tests status

| Reference | Status | Reason |
| --------- | ------ | ------ |
| `component_integration/solvers/sparse_solvers/sequential/test_selected_inversion()` | Not Implemented | Not Implemented                                                 |
| `component_integration/solvers/sparse_solvers/sequential/test_factorize()` | Limited (cannot check for numerical correctness) | LU decomposition instead of Cholesky due to `scipy` limitations |
| `component_integration/solvers/structured_solvers/distributed/test_factorize()` | Limited (cannot check for numerical correctness) | Distributed factorization is not numerically equal to sequential reference |

