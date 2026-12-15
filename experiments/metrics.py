import numpy as np


def endpoint_l1(counts, target):
    """L1 distance from empirical endpoint frequencies to the target."""
    completed = counts.sum()
    if completed == 0:
        return np.nan
    return float(np.abs(counts / completed - target).sum())


def endpoint_calibration(counts, target, exact_log_z, window_trajectories):
    """Group all cells by reward, including cells with zero observed endpoints."""
    counts = np.asarray(counts)
    target = np.asarray(target, dtype=np.float64)
    if counts.ndim != 1 or counts.shape != target.shape:
        raise ValueError("counts and target must be one-dimensional arrays of the same size")
    if np.any(counts < 0) or not np.all(np.isfinite(counts)):
        raise ValueError("counts must be finite and nonnegative")
    if np.any(target <= 0) or not np.isclose(target.sum(), 1):
        raise ValueError("target must be a positive normalized distribution")
    completed = int(counts.sum())
    if completed > window_trajectories or window_trajectories < 1:
        raise ValueError("window must contain at least as many trajectories as completed endpoints")

    rewards, groups = np.unique(target * np.exp(exact_log_z), return_inverse=True)
    result = {
        "window_trajectories": int(window_trajectories),
        "completed_trajectories": completed,
        "truncated_fraction": 1 - completed / window_trajectories,
        "exact_log_z": float(exact_log_z),
        "groups": [],
    }
    for index, reward in enumerate(rewards):
        mask = groups == index
        states = int(mask.sum())
        endpoints = int(counts[mask].sum())
        target_probability = float(target[mask][0])
        result["groups"].append({
            "reward": float(reward), "states": states, "endpoints": endpoints,
            "target_probability": target_probability,
            # Conditional on completion, as in endpoint_l1. Truncation is reported separately.
            "empirical_probability": endpoints / (completed * states) if completed else None,
            "target_mass": float(target[mask].sum()),
            "empirical_mass": endpoints / completed if completed else None,
            "unvisited_fraction": float(np.mean(counts[mask] == 0)),
            "ideal_unvisited_fraction": float((1 - target_probability) ** completed),
        })
    return result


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
