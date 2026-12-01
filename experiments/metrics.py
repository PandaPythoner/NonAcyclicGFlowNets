import numpy as np


def endpoint_l1(counts, target):
    """L1 distance from empirical endpoint frequencies to the target."""
    completed = counts.sum()
    if completed == 0:
        return np.nan
    return float(np.abs(counts / completed - target).sum())


def sample_target_l1(target, n_samples, repeats=200, seed=0):
    """Estimate finite-sample L1 noise using independent target histograms."""
    if n_samples < 1:
        raise ValueError("n_samples must be positive")
    if repeats < 1:
        raise ValueError("repeats must be positive")

    rng = np.random.default_rng(seed)
    errors = []
    for _ in range(repeats):
        counts = rng.multinomial(n_samples, target)
        errors.append(endpoint_l1(counts, target))
    return np.asarray(errors)
