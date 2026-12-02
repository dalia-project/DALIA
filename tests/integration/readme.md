# How to run the integration tests

The integration tests are `pytest` tests, one module `test_<model>.py` per model. From the root of the repository:
```bash
# All the integration tests, sequentially
pytest tests/integration -v

# A single test
pytest tests/integration/test_gst.py -v

# With 2 MPI processes
mpirun -n 2 pytest --with-mpi tests/integration -v
```

The backend is selected through the environment, before DALIA gets imported:
```bash
ARRAY_MODULE=cupy pytest tests/integration -v
```

They can also be run through the `tests/runner.sh` script: `./runner.sh --integration`.

A test fails if the results of DALIA are further from the reference than its tolerances. The number of iterations of the optimization is informative: taking more iterations than typical does not fail the test, it is reported in the warnings summary of `pytest`. The output of DALIA is captured, it is shown for the failing tests (use `-s` to always show it).

## On Daint
I recomend getting on an interactive session where you can directly run the integration tests for all configurtions (in particular types of parallelization).
```bash
srun --pty --partition=debug --account=xxxx bash
```

Then, you can run the integration tests sequentially using:
```bash
pytest tests/integration -v
```

## On Fritz
I recomend getting on an interactive session where you can directly run the integration tests for all configurtions (in particular types of parallelization).
```bash
salloc -N 1 --partition=spr2tb --time=00:30:00
```

Then, you can run the integration tests sequentially using:
```bash
srun pytest tests/integration -v
```

## Data of the tests
The tests do not use any data file of the repository. Each test generates its data from scratch in `tests/integration/_generated/` (not tracked) and compares the results of DALIA to the values used to generate the data:
- the AR tests (`gar1`, `gar2`, `par1`) run the `generate_data.py` script of the matching example,
- the other tests use the generators of `data_generators.py` (regular planar mesh, P1 finite element matrices, latent fields sampled from the prior of the submodels).

With MPI, rank 0 generates the data and the other ranks wait for it.
