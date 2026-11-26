"""Compare arrow-tip factors and solutions between rank snapshots."""

import argparse
from pathlib import Path

import numpy as np


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Iteration directory containing rank_*.npz")
    args = parser.parse_args()
    snapshot_paths = sorted(args.directory.glob("rank_*.npz"))
    reference_values = None
    comparisons = 0

    for snapshot_path in snapshot_paths:
        with np.load(snapshot_path, allow_pickle=False) as snapshot:
            if "A_arrow_tip_block" not in snapshot:
                continue  # This rank only saved other objective terms.
            tip_factor = np.tril(snapshot["A_arrow_tip_block"])
            # Older snapshots stored the whole reduced solution instead.
            tip_solution = (
                snapshot["x_tip"] if "x_tip" in snapshot
                else snapshot["reduced_B"][-tip_factor.shape[0]:].ravel()
            )
            rank_values = {"L_tip": tip_factor, "x_tip": tip_solution}
            theta = snapshot["theta_internal"]

        if reference_values is None:
            reference_path = snapshot_path
            reference_values = rank_values
            reference_theta = theta
            continue
        if not np.array_equal(theta, reference_theta):
            raise ValueError(f"Theta differs in {snapshot_path.name}.")

        print(f"{snapshot_path.stem} vs {reference_path.stem}")
        for name, values in rank_values.items():
            reference = reference_values[name]
            different_entries = np.count_nonzero(values != reference)
            max_difference = np.max(np.abs(values - reference), initial=0)
            all_finite = np.isfinite(values).all() and np.isfinite(reference).all()
            print(
                f"  {name}: different={different_entries}, "
                f"max_abs={max_difference:.17g}, finite={all_finite}"
            )
        comparisons += 1

    if not comparisons:
        parser.error("The directory must contain at least two snapshots with tip solutions.")
