import argparse
from pathlib import Path

import jax
import numpy as np

from .hypergrid import get_hypergrid_target
from .metrics import sample_target_l1
from .target_l1 import DEFAULT_TARGET_L1_FILE, save_target_l1, summarize_target_l1


def main():
    parser = argparse.ArgumentParser(
        description="Estimate empirical endpoint L1 when sampling exactly from R(x)/Z."
    )
    parser.add_argument("--side", type=int, default=20)
    parser.add_argument("--dim", type=int, default=4)
    parser.add_argument("--samples", type=int, default=200_000,
                        help="Number of independent endpoints per repeat (match the completed window size).")
    parser.add_argument("--repeats", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=DEFAULT_TARGET_L1_FILE,
                        help="JSON dictionary to update with this grid and sample size.")
    args = parser.parse_args()
    if args.side < 2:
        parser.error("--side must be at least 2 for the reward function")
    if args.dim < 1:
        parser.error("--dim must be positive")
    if args.samples < 1:
        parser.error("--samples must be positive")
    if args.repeats < 2:
        parser.error("--repeats must be at least 2 to estimate the standard deviation")
    if args.seed < 0:
        parser.error("--seed must be nonnegative")

    # Target enumeration and NumPy sampling do not need a GPU.
    with jax.default_device(jax.devices("cpu")[0]):
        target, exact_log_z = get_hypergrid_target(args.side, args.dim)
    errors = sample_target_l1(target, args.samples, args.repeats, args.seed)
    lower, upper = np.quantile(errors, [0.025, 0.975])
    estimate = summarize_target_l1(errors, args.side, args.dim, args.samples, args.seed, exact_log_z)
    save_target_l1(estimate, args.output)

    print(f"Hypergrid: {'x'.join([str(args.side)] * args.dim)}")
    print(f"Samples per repeat: {args.samples}")
    print(f"Repeats: {args.repeats}, seed: {args.seed}")
    print(f"Exact log Z: {exact_log_z:.8f}")
    print(f"Mean L1: {errors.mean():.8f}")
    print(f"Std L1: {errors.std(ddof=1):.8f}")
    print(f"Central 95% sample range: [{lower:.8f}, {upper:.8f}]")
    print("This is finite-sample noise, not a strict lower bound on L1.")
    print(f"Saved {args.output.resolve()}")


if __name__ == "__main__":
    main()
