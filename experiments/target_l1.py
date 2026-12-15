import json
from pathlib import Path

import numpy as np


DEFAULT_TARGET_L1_FILE = Path(__file__).with_name("target_l1.json")


def target_l1_key(side, dim, samples):
    return f"side={side},dim={dim},samples={samples}"


def summarize_target_l1(errors, side, dim, samples, seed, exact_log_z):
    """Summarize L1 across independent ideal-sampler histograms."""
    mean = float(errors.mean())
    std = float(errors.std(ddof=1))
    return {
        "side": side, "dim": dim, "samples": samples,
        "repeats": len(errors), "seed": seed,
        "mean": mean, "std": std,
        "sample_interval95": np.quantile(errors, [0.025, 0.975]).tolist(),
        "exact_log_z": float(exact_log_z),
    }


def save_target_l1(estimate, path=DEFAULT_TARGET_L1_FILE):
    path = Path(path)
    estimates = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    key = target_l1_key(estimate["side"], estimate["dim"], estimate["samples"])
    estimates[key] = estimate
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(estimates, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def load_target_l1(side, dim, samples, path=DEFAULT_TARGET_L1_FILE):
    path = Path(path)
    estimates = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    key = target_l1_key(side, dim, samples)
    estimate = estimates.get(key)
    if estimate is None:
        print(f"No ideal L1 estimate for {key} in {path}.\n"
              f"Add it with: python3 -m experiments.estimate_target_l1 --side {side} --dim {dim} "
              f"--samples {samples} --output {path}", flush=True)
    return estimate


def plot_target_l1(ax, estimate):
    if estimate is None:
        return
    sample_interval = estimate["sample_interval95"]
    sample_band = ax.axhspan(*sample_interval, color="0.4", alpha=0.12,
                            label="95% ideal-sample range")
    line = ax.axhline(estimate["mean"], color="0.2", linestyle="--",
                     label=f"Ideal mean L1 = {estimate['mean']:.4f} (N={estimate['samples']:,})")
    ax.legend(handles=[line, sample_band], fontsize="small")


def log_target_l1(writer, estimate, step):
    if estimate is None:
        return
    if step == 0:
        writer.add_text("ideal_l1", json.dumps(estimate, indent=2), 0)
    # Use the same scalar tag as the learned L1 so the reference curves share its chart.
    writer.add_scalars("sampling/endpoint_l1", {
        "ideal_mean": estimate["mean"],
        "ideal_sample95_lower": estimate["sample_interval95"][0],
        "ideal_sample95_upper": estimate["sample_interval95"][1],
    }, step)
