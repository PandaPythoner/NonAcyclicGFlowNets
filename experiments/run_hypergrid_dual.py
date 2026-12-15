import argparse
from collections import deque
from datetime import datetime, timezone
import json
from pathlib import Path
from uuid import uuid4

import equinox as eqx
import jax
import jax.numpy as jnp
import matplotlib
import numpy as np
import optax
from jax import random
from tensorboardX import SummaryWriter
from tqdm.auto import tqdm

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .hypergrid import MLPGFNModel, TabularGFNModel, get_hypergrid_target, valid_actions
from .hypergrid_dual import (
    MLPDualModel, calc_loss_dual, mean_db_by_type,
    train_dual_primal_update, train_dual_dual_update,
)
from .metrics import endpoint_l1
from .run_hypergrid import positive_int
from .checkpoints import make_optimizer, save_checkpoint
from .target_l1 import DEFAULT_TARGET_L1_FILE, load_target_l1, log_target_l1, plot_target_l1


@eqx.filter_jit
def train_batch(model, optimizer, opt_state, dual_model, dual_optimizer, dual_opt_state,
                key, batch_size, max_length, rho, flow_penalty):
    # One outer iteration: a primal step, then a dual step using the updated model.
    (model, opt_state, dual_model, key, primal_loss, db_loss,
     primal_trajectories, components) = train_dual_primal_update(
        model, optimizer, opt_state, dual_model, key, batch_size,
        max_length=max_length, rho=rho, flow_penalty=flow_penalty,
        return_trajectories=True, return_metrics=True,
    )
    model, dual_model, dual_opt_state, key, dual_loss, dual_trajectories = train_dual_dual_update(
        model, dual_model, dual_optimizer, dual_opt_state, key, batch_size,
        max_length=max_length, rho=rho, flow_penalty=flow_penalty, return_trajectories=True,
    )
    # Both batches count toward the sampling budget and the endpoint window.
    trajectories = jnp.concatenate((primal_trajectories, dual_trajectories), axis=0)
    lengths = (trajectories[..., 0] != -1).sum(axis=1)
    finished = lengths < max_length
    last_cells = trajectories[jnp.arange(2 * batch_size), lengths - 1]
    cell_ids = jnp.ravel_multi_index(
        tuple(last_cells.T), (model.side,) * model.dim, mode="clip"
    )
    return (model, opt_state, dual_model, dual_opt_state, key, primal_loss, db_loss,
            dual_loss, components, lengths.mean(), jnp.where(finished, cell_ids, -1))


def make_db_probe(side, dim, size, key):
    """Fixed uniform grid states with one valid move and one stop edge per state."""
    state_key, action_key = random.split(key)
    states = random.randint(state_key, (size, dim), 0, side)
    valid_moves = valid_actions(states, side)[..., :2 * dim]
    actions = random.categorical(action_key, jnp.where(valid_moves, 0.0, -jnp.inf))
    direction = jnp.where(actions < dim, -1, 1)
    next_states = states + jax.nn.one_hot(actions % dim, dim, dtype=states.dtype) * direction[:, None]
    grid_trajectories = jnp.stack((states, next_states), axis=1)
    terminal_trajectories = jnp.stack((states, jnp.full_like(states, -1)), axis=1)
    # Grid examples are truncated after the move; terminal examples execute stop.
    trajectories = jnp.concatenate((grid_trajectories, terminal_trajectories), axis=0)
    probe_actions = jnp.concatenate((actions, jnp.full_like(actions, 2 * dim)))[:, None]
    return trajectories, probe_actions


@eqx.filter_jit
def evaluate_db_probe(model, dual_model, trajectories, actions):
    values = jax.vmap(
        calc_loss_dual, in_axes=(None, None, 0, 0, None, None, None, None, None)
    )(model, dual_model, trajectories, actions, 1.0, False, True, "raw", True)
    db_sums, db_counts = values[-2:]
    return mean_db_by_type(db_sums.sum(axis=0), db_counts.sum(axis=0))


def main():
    parser = argparse.ArgumentParser(description="Train cyclic Hypergrid with neural dual ascent (method A).")
    parser.add_argument("--model", choices=("tabular", "mlp"), default="tabular")
    parser.add_argument("--side", type=positive_int, default=7)
    parser.add_argument("--dim", type=positive_int, default=2)
    parser.add_argument("--steps", type=positive_int, default=10_000,
                        help="Outer iterations, each with one primal and one dual update.")
    parser.add_argument("--batch-size", type=positive_int, default=64,
                        help="Trajectories per update; an outer iteration samples twice this many.")
    parser.add_argument("--max-length", type=positive_int, default=128)
    parser.add_argument("--window", type=positive_int, default=200_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--log-z-lr", type=float, default=0.5)
    parser.add_argument("--dual-lr", type=float, default=1e-3)
    parser.add_argument("--rho", type=float, default=1.0)
    parser.add_argument("--flow-penalty", choices=("raw", "normalized", "normalized-stopgrad"), default="raw")
    parser.add_argument("--log-every", type=positive_int, default=100)
    parser.add_argument("--probe-size", type=positive_int, default=2048,
                        help="Fixed probe states; evaluate source, movement, and stop constraints.")
    parser.add_argument("--probe-every", type=positive_int, default=1000)
    parser.add_argument("--log-dir", type=Path, default=Path("runs/dual"))
    parser.add_argument("--output", type=Path, default=Path("experiments/images/hypergrid_dual.png"))
    parser.add_argument("--target-l1-file", type=Path, default=DEFAULT_TARGET_L1_FILE,
                        help="JSON estimates of ideal-sampler L1 for each grid and window size.")
    args = parser.parse_args()
    if args.side < 2:
        parser.error("--side must be at least 2 for the reward function")
    if args.max_length < 2:
        parser.error("--max-length must be at least 2 so the policy can choose stop")
    for name in ("lr", "log_z_lr", "dual_lr", "rho"):
        if not np.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be finite and positive")

    target, exact_log_z = get_hypergrid_target(args.side, args.dim)
    ideal_l1 = load_target_l1(args.side, args.dim, args.window, args.target_l1_file)
    init_key = random.fold_in(random.key(args.seed), 0)
    if args.model == "mlp":
        model = MLPGFNModel(args.side, args.dim, key=init_key)
    else:
        model = TabularGFNModel(args.side, args.dim)
    dual_model = MLPDualModel(args.side, args.dim, key=random.fold_in(random.key(args.seed), 1))
    optimizer = make_optimizer(args.lr, args.log_z_lr)
    dual_optimizer = optax.adam(args.dual_lr)
    opt_state = optimizer.init(eqx.filter(model, eqx.is_inexact_array))
    dual_opt_state = dual_optimizer.init(eqx.filter(dual_model, eqx.is_inexact_array))
    key = random.key(args.seed)
    probe_trajectories, probe_actions = make_db_probe(
        args.side, args.dim, args.probe_size, random.fold_in(random.key(args.seed), 2)
    )
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_name = (f"{args.model}_{args.side}pow{args.dim}_rho{args.rho:g}_{args.flow_penalty}_"
                f"dual_lr{args.dual_lr:g}_seed{args.seed}_{timestamp}_{uuid4().hex[:8]}")
    log_dir = args.log_dir / run_name
    print(f"TensorBoard run: {log_dir.resolve()}", flush=True)
    print(f"Each iteration samples {2 * args.batch_size} trajectories (primal + dual).", flush=True)
    print(f"Plot and TensorBoard X axis: {args.batch_size} trajectories per model per iteration.", flush=True)

    recent = deque()
    counts = np.zeros(target.size, dtype=np.int64)
    history = {name: [] for name in ("db", "l1", "length", "log_z", "flow", "linear", "quadratic")}
    edge_types = ("source", "grid", "terminal")
    with SummaryWriter(str(log_dir), flush_secs=5) as writer, tqdm(
        total=args.steps, desc=f"{args.model} primal-dual ρ={args.rho:g}", unit="step", dynamic_ncols=True,
    ) as progress:
        config = dict(vars(args), x_axis="trajectories_per_model", trajectories_per_iteration=2 * args.batch_size)
        writer.add_text("config", json.dumps(config, default=str, indent=2), 0)
        log_target_l1(writer, ideal_l1, 0)
        writer.add_scalars("log_z/learned", {"learned": float(model.get_log_z()), "exact": float(exact_log_z)}, 0)
        probe_db = np.asarray(evaluate_db_probe(model, dual_model, probe_trajectories, probe_actions))
        writer.add_scalars("db_by_type/probe", dict(zip(edge_types, probe_db)), 0)
        writer.flush()

        for step in range(1, args.steps + 1):
            (model, opt_state, dual_model, dual_opt_state, key, primal_loss, db_loss,
             dual_loss, components, mean_length, cell_ids) = train_batch(
                model, optimizer, opt_state, dual_model, dual_optimizer, dual_opt_state,
                key, args.batch_size, args.max_length, args.rho, args.flow_penalty,
            )
            primal_loss, db_loss, dual_loss, components, mean_length, cell_ids, log_z = jax.device_get(
                (primal_loss, db_loss, dual_loss, components, mean_length, cell_ids, model.get_log_z())
            )
            for cell_id in cell_ids.tolist():
                if len(recent) == args.window:
                    oldest = recent.popleft()
                    if oldest >= 0:
                        counts[oldest] -= 1
                recent.append(cell_id)
                if cell_id >= 0:
                    counts[cell_id] += 1
            completed = counts.sum()
            distance = endpoint_l1(counts, target)
            truncated = 1 - completed / len(recent)
            values = dict(db=db_loss, l1=distance, length=mean_length, log_z=log_z,
                          flow=components["flow"], linear=components["linear"], quadratic=components["quadratic"])
            for name, value in values.items():
                history[name].append(float(value))
            samples = step * args.batch_size
            if step == 1 or step == args.steps or step % args.log_every == 0:
                for name, value in {
                    "loss/primal": primal_loss, "loss/db": db_loss, "loss/dual": dual_loss,
                    "sampling/endpoint_l1": distance, "sampling/mean_observed_length": mean_length,
                    "sampling/truncated_fraction": truncated, "log_z/absolute_error": abs(log_z - exact_log_z),
                    "sampling/trajectories_per_model": samples,
                    "sampling/trajectories_total": 2 * samples,
                }.items():
                    writer.add_scalar(name, float(value), samples)
                log_target_l1(writer, ideal_l1, samples)
                writer.add_scalars("loss/primal_components", {
                    name: float(components[name]) for name in ("flow", "linear", "quadratic")
                }, samples)
                writer.add_scalars("db_by_type/train", {
                    name: float(value) for name, value in zip(edge_types, components["db_by_type"])
                }, samples)
                writer.add_scalars("db_by_type/train_count", {
                    name: int(value) for name, value in zip(edge_types, components["edge_counts"])
                }, samples)
                writer.add_scalars("log_z/learned", {"learned": float(log_z), "exact": float(exact_log_z)}, samples)
                progress.set_postfix(DB=f"{db_loss:.3g}", L1=f"{distance:.4f}", length=f"{mean_length:.1f}",
                                     log_Z=f"{log_z:.4f}", dual=f"{dual_loss:.3g}", refresh=False)
            if step == 1 or step == args.steps or step % args.probe_every == 0:
                probe_db = np.asarray(evaluate_db_probe(model, dual_model, probe_trajectories, probe_actions))
                writer.add_scalars("db_by_type/probe", dict(zip(edge_types, probe_db)), samples)
            progress.update(1)

        checkpoint = save_checkpoint(
            log_dir, model, opt_state, key, args.steps, config, counts, recent,
            dual_model=dual_model, dual_opt_state=dual_opt_state,
        )
        writer.add_text("checkpoint/final", str(checkpoint.resolve()), args.steps * args.batch_size)
        writer.flush()
        print(f"Saved final checkpoint: {checkpoint.resolve()}", flush=True)

    samples = np.arange(1, args.steps + 1) * args.batch_size
    fig, axes = plt.subplots(5, 1, figsize=(10, 12), sharex=True, layout="constrained")
    grid_label = "×".join([str(args.side)] * args.dim)
    fig.suptitle(f"Cyclic Hypergrid {grid_label} · {args.model} · neural dual ascent (seed {args.seed})\n"
                 f"ρ = {args.rho:g} · flow penalty: {args.flow_penalty} · dual LR: {args.dual_lr:g}")
    for ax, name, label in zip(axes, ("db", "l1", "length", "log_z"),
                               ("Batch DB loss", "Endpoint L1 error", "Mean observed length\n(grid visits)", "Learned log Z")):
        ax.plot(samples, history[name])
        ax.set_ylabel(label)
    plot_target_l1(axes[1], ideal_l1)
    axes[3].axhline(exact_log_z, color="0.25", linestyle="--", label=f"Exact log Z = {exact_log_z:.5f}")
    axes[3].legend()
    for name, label in (("flow", "Flow"), ("linear", "λ · DB residual"), ("quadratic", "ρ/2 · DB loss")):
        axes[4].plot(samples, history[name], label=label)
    axes[4].set_ylabel("Primal-loss components")
    axes[4].axhline(0, color="0.5", linewidth=0.7)
    axes[4].legend()
    for ax in axes:
        ax.grid(alpha=0.25)
    axes[-1].set_xlabel("Training trajectories per model")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=160)
    plt.close(fig)
    print(f"Saved {args.output.resolve()}")


if __name__ == "__main__":
    main()
