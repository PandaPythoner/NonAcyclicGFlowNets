"""Final training checkpoints stored alongside a run's TensorBoard events."""

import json
from pathlib import Path

import equinox as eqx
import jax
from jax import random
import numpy as np
import optax

from .hypergrid import MLPGFNModel, TabularGFNModel


def optimizer_labels(params):
    labels = jax.tree.map(lambda _: "model", params)
    return eqx.tree_at(lambda model: model.log_z, labels, "log_z")


def make_optimizer(lr, log_z_lr):
    return optax.partition(
        {"model": optax.adam(lr), "log_z": optax.adam(log_z_lr)}, optimizer_labels,
    )


def save_checkpoint(directory, model, opt_state, key, step, config, counts, recent,
                    *, dual_model=None, dual_opt_state=None):
    """Save the state after `step` updates, including the endpoint metric window."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    state = {"model": model, "opt_state": opt_state, "key_data": random.key_data(key)}
    has_dual = dual_model is not None
    if has_dual:
        if dual_opt_state is None:
            raise ValueError("dual_opt_state is required with dual_model")
        state.update(dual_model=dual_model, dual_opt_state=dual_opt_state)

    # Typed JAX keys cannot be converted to NumPy directly. Save their uint32
    # bits and record the PRNG implementation so load_checkpoint can rebuild them.
    eqx.tree_serialise_leaves(directory / "checkpoint.eqx", state)
    np.savez_compressed(directory / "endpoint_window.npz",
                        counts=np.asarray(counts), cell_ids=np.asarray(recent, dtype=np.int64))
    metadata = {
        "format_version": 1, "step": int(step), "key_impl": str(random.key_impl(key)),
        "has_dual": has_dual, "config": config,
        "trajectories_per_model": int(step * config["batch_size"]),
        "versions": {"jax": jax.__version__, "equinox": eqx.__version__, "optax": optax.__version__},
    }
    # Write metadata last: its presence marks a fully written checkpoint.
    path = directory / "checkpoint.json"
    path.write_text(json.dumps(metadata, default=str, indent=2), encoding="utf-8")
    return path


def load_checkpoint(directory):
    """Return model, optimizer, Adam state, typed key, step, config and metric window.

    For dual runs the result also contains dual_model, dual_optimizer and
    dual_opt_state. The model constructors and optimizer settings come from the
    saved configuration; arrays and Adam counters come from checkpoint.eqx.
    """
    directory = Path(directory)
    metadata = json.loads((directory / "checkpoint.json").read_text(encoding="utf-8"))
    if metadata["format_version"] != 1:
        raise ValueError(f"Unsupported checkpoint format: {metadata['format_version']}")
    config = metadata["config"]
    init_key = random.fold_in(random.key(config["seed"]), 0)
    if config["model"] == "mlp":
        model = MLPGFNModel(config["side"], config["dim"], key=init_key)
    elif config["model"] == "tabular":
        model = TabularGFNModel(config["side"], config["dim"])
    else:
        raise ValueError(f"Unknown checkpoint model: {config['model']}")
    optimizer = make_optimizer(config["lr"], config["log_z_lr"])
    key = random.key(0, impl=metadata["key_impl"])
    template = {
        "model": model, "opt_state": optimizer.init(eqx.filter(model, eqx.is_inexact_array)),
        "key_data": random.key_data(key),
    }
    extra = {"optimizer": optimizer}
    if metadata["has_dual"]:
        from .hypergrid_dual import MLPDualModel

        dual_model = MLPDualModel(config["side"], config["dim"],
                                  key=random.fold_in(random.key(config["seed"]), 1))
        dual_optimizer = optax.adam(config["dual_lr"])
        template.update(dual_model=dual_model,
                        dual_opt_state=dual_optimizer.init(eqx.filter(dual_model, eqx.is_inexact_array)))
        extra["dual_optimizer"] = dual_optimizer

    state = eqx.tree_deserialise_leaves(directory / "checkpoint.eqx", template)
    state["key"] = random.wrap_key_data(state.pop("key_data"), impl=metadata["key_impl"])
    state.update(extra, step=metadata["step"], config=config)
    with np.load(directory / "endpoint_window.npz", allow_pickle=False) as window:
        state["endpoint_counts"] = window["counts"]
        state["window_cell_ids"] = window["cell_ids"]
    return state
