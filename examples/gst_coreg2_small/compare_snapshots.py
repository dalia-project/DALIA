"""Compare active reduced factors and solutions between ranks."""

import argparse
from pathlib import Path

import numpy as np


if __name__ == "__main__":
    # Find the snapshots for one iteration.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory", type=Path, help="Iteration directory containing rank_*.npz"
    )
    args = parser.parse_args()
    snapshot_paths = sorted(args.directory.glob("rank_*.npz"))
    if len(snapshot_paths) < 2:
        parser.error("The directory must contain at least two rank snapshots.")

    reference_path = snapshot_paths[0]
    with np.load(reference_path, allow_pickle=False) as reference_snapshot:
        block_size = reference_snapshot["reduced_A_diagonal_blocks"].shape[1]

        # Serinv allocates extra storage around the active reduced system.
        # Skip the first block, plus the last block for lower-diagonal arrays.
        # The reduced solution skips block_size rows instead of one block.
        active_slices = {
            "reduced_A_diagonal_blocks": slice(1, None),
            "reduced_A_lower_diagonal_blocks": slice(1, -1),
            "reduced_A_lower_arrow_blocks": slice(1, None),
            "reduced_A_arrow_tip_block": slice(None),
            "reduced_B": slice(block_size, None),
        }
        triangular_factors = {
            "reduced_A_diagonal_blocks",
            "reduced_A_arrow_tip_block",
        }

        # Compare each remaining rank with the reference rank.
        for snapshot_path in snapshot_paths[1:]:
            with np.load(snapshot_path, allow_pickle=False) as rank_snapshot:
                if "reduced_B" not in rank_snapshot:
                    continue  # This rank did not capture a reduced solution.

                same_theta = np.array_equal(
                    rank_snapshot["theta_internal"],
                    reference_snapshot["theta_internal"],
                )
                if not same_theta:
                    raise ValueError(f"Theta differs in {snapshot_path.name}.")

                print(f"{snapshot_path.stem} vs {reference_path.stem}")
                for array_name, active_slice in active_slices.items():
                    rank_values = rank_snapshot[array_name][active_slice]
                    reference_values = reference_snapshot[array_name][active_slice]

                    # Only the lower triangle belongs to a Cholesky factor.
                    if array_name in triangular_factors:
                        rank_values = np.tril(rank_values)
                        reference_values = np.tril(reference_values)

                    different_entries = np.count_nonzero(rank_values != reference_values)
                    absolute_difference = np.abs(rank_values - reference_values)
                    max_difference = np.max(absolute_difference, initial=0)
                    all_finite = (
                        np.isfinite(rank_values).all()
                        and np.isfinite(reference_values).all()
                    )
                    print(
                        f"  {array_name}: different={different_entries}, "
                        f"max_abs={max_difference:.17g}, finite={all_finite}"
                    )
