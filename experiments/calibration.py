"""Final-window endpoint diagnostics for TensorBoard."""

import json

import matplotlib.pyplot as plt

from .metrics import endpoint_calibration


def log_endpoint_calibration(writer, counts, target, exact_log_z, window_trajectories, step):
    data = endpoint_calibration(counts, target, exact_log_z, window_trajectories)
    writer.add_text("calibration/reward_data", json.dumps(data, indent=2, allow_nan=False), step)
    groups = data["groups"]
    rewards = [group["reward"] for group in groups]
    figure, axis = plt.subplots(figsize=(9, 5), layout="constrained")
    axis.plot(rewards, [g["empirical_probability"] for g in groups], "o-", label="Empirical mean per cell")
    axis.plot(rewards, [g["target_probability"] for g in groups], "o--", label="Target R/Z")
    axis.set_ylabel("Endpoint probability per cell P(x) (log scale)")
    axis.set_xlabel("Reward R(x) (log scale)")
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.grid(alpha=0.25)
    axis.legend()
    figure.suptitle(
        f"Last {window_trajectories:,} training trajectories · {data['completed_trajectories']:,} completed\n"
        f"truncated: {data['truncated_fraction']:.2%} · zero-count cells included"
    )
    writer.add_figure("calibration/reward_curve", figure, step, close=True)
    writer.flush()
    return data
