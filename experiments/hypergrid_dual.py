
from abc import abstractmethod

import jax
import jax.numpy as jnp
from jax import random
import equinox as eqx
import numpy as np


from .hypergrid import BasicGFNModel, TabularGFNModel, get_hypergrid_target, train_step, run_trajectory
from .metrics import endpoint_l1
from .hypergrid import valid_actions, valid_inverse_actions, get_reward


class MLPDualModel(eqx.Module):
    network: eqx.nn.MLP
    side: int = eqx.field(static=True)
    dim: int = eqx.field(static=True)

    def __init__(self, side, dim, *, key):
        self.side = side
        self.dim = dim
        self.network = eqx.nn.MLP(
            in_size=side * dim, out_size=2 * dim + 2,
            width_size=256, depth=2, key=key,
        )

    def predict(self, states):
        # returns array, where for each state 2 * dim + 2 values are returned
        # 1. First 2 * dim values are predicted dual variables for basic actions (movement) from this state
        # 2. Next value is predicted dual variable for moving into this state from start
        # 3. Last value is predicted dual variable for moving from this state to finish
        inputs = jax.nn.one_hot(states, self.side).reshape(-1, self.dim * self.side)
        outputs = jax.vmap(self.network)(inputs)
        outputs = outputs.reshape(states.shape[:-1] + (2 * self.dim + 2,))
        return outputs

    def __call__(self, states):
        # Terminal slots use a valid cell for lookup and are masked in the loss.
        return self.predict(jnp.maximum(states, 0))




def calc_loss_dual(model: BasicGFNModel, dual_model: MLPDualModel, trajectory, actions, rho, model_stopgrad: bool, dual_stopgrad: bool, flow_penalty="raw", return_db_by_type=False):
    dim, side = model.dim, model.side

    length = trajectory.shape[0]
    length_to_done = (trajectory[:, 0] != -1).sum()

    flow, forward_logits, backward_logits = model(trajectory)
    if model_stopgrad:
        flow = jax.lax.stop_gradient(flow)
        forward_logits = jax.lax.stop_gradient(forward_logits)
        backward_logits = jax.lax.stop_gradient(backward_logits)
    lambdas = dual_model(trajectory)
    if dual_stopgrad:
        lambdas = jax.lax.stop_gradient(lambdas)

    forward_valid = valid_actions(trajectory, side)
    backward_valid = valid_inverse_actions(trajectory, side)

    forward_logits = jnp.where(forward_valid, forward_logits, -jnp.inf)
    backward_logits = jnp.where(backward_valid, backward_logits, -jnp.inf)

    forward_logprobs = jax.nn.log_softmax(forward_logits, axis=1)
    backward_logprobs = jax.nn.log_softmax(backward_logits, axis=1)

    forward_logprobs = jnp.where(forward_valid, forward_logprobs, 0)
    backward_logprobs = jnp.where(backward_valid, backward_logprobs, 0)

    def calculate_dual_loss(lambdas, db_diff):
        return -jnp.sum(lambdas * jax.lax.stop_gradient(db_diff))

    # left part of detailed balance
    rows = jnp.arange(length - 1)
    log_a = forward_logprobs[rows, actions] + flow[:-1]
    # right part of detailed balance
    log_b = backward_logprobs[rows + 1, actions] + flow[1:]

    good_moves = (trajectory[1:, 0] != -1)
    db_diff = jnp.where(good_moves, log_a - log_b, 0)
    cur_lambdas = lambdas[rows, actions]
    db_loss = jnp.sum(db_diff ** 2)
    grid_db_loss = db_loss
    lagrangian_linear_term = jnp.sum(cur_lambdas * db_diff)
    dual_loss = calculate_dual_loss(cur_lambdas, db_diff)
    total_moves = good_moves.sum()


    # loss for the first move
    log_total_states = jnp.log(side) * dim
    first_log_a = -log_total_states + model.get_log_z()
    first_log_b = backward_logprobs[0, -1] + flow[0]
    first_db_diff = first_log_a - first_log_b
    first_lambda = lambdas[0, -2]
    db_loss = db_loss + first_db_diff ** 2
    lagrangian_linear_term = lagrangian_linear_term + first_db_diff * first_lambda
    dual_loss = dual_loss + calculate_dual_loss(first_lambda, first_db_diff)
    total_moves = total_moves + 1


    # loss for the last move
    done = length_to_done < length
    finish = trajectory[length_to_done - 1]
    last_log_a = forward_logprobs[length_to_done - 1, -1] + flow[length_to_done - 1]
    last_log_b = jnp.log(get_reward(finish, side))
    last_db_diff = last_log_a - last_log_b
    last_lambda = lambdas[length_to_done - 1, -1]
    db_loss = db_loss + jnp.where(done, last_db_diff ** 2, 0)
    lagrangian_linear_term = lagrangian_linear_term + jnp.where(done, last_db_diff * last_lambda, 0)
    dual_loss = dual_loss + jnp.where(done, calculate_dual_loss(last_lambda, last_db_diff), 0)
    total_moves = total_moves + done

    # total flow
    good_states = trajectory[:, 0] != -1
    if flow_penalty == "raw":
        penalty_log_flow = flow
    elif flow_penalty == "normalized":
        penalty_log_flow = flow - model.get_log_z()
    elif flow_penalty == "normalized-stopgrad":
        penalty_log_flow = flow - jax.lax.stop_gradient(model.get_log_z())
    else:
        raise ValueError(f"Unknown flow penalty: {flow_penalty!r}")

    flow_exp = jnp.exp(jnp.where(good_states, penalty_log_flow, 0))
    total_flow = jnp.where(good_states, flow_exp, 0).sum()
    total_flow_states = length_to_done

    if return_db_by_type:
        # Source, grid movement, and terminal edges; missing edge types have count zero.
        db_sums = jnp.stack((first_db_diff ** 2, grid_db_loss,
                             jnp.where(done, last_db_diff ** 2, 0)))
        db_counts = jnp.stack((jnp.array(1), good_moves.sum(), done.astype(jnp.int32)))
        return (db_loss, lagrangian_linear_term, dual_loss, total_moves,
                total_flow, total_flow_states, db_sums, db_counts)
    return db_loss, lagrangian_linear_term, dual_loss, total_moves, total_flow, total_flow_states


def mean_db_by_type(db_sums, db_counts):
    """Average each edge type separately; NaN means no such edge was observed."""
    return jnp.where(db_counts > 0, db_sums / jnp.maximum(db_counts, 1), jnp.nan)



@eqx.filter_jit
def train_dual_primal_update(
    model, optimizer, opt_state, dual_model,
    key, batch_size=64, *,
    max_length=128, return_trajectories=False, rho=1, flow_penalty="raw",
    return_metrics=False,
):
    key, rollout_key = random.split(key)
    keys = random.split(rollout_key, batch_size)
    # Sample outside the differentiated loss so reverse mode never enters the rollout.
    trajectories, actions = jax.vmap(run_trajectory, in_axes=(None, 0, None))(
        model, keys, max_length
    )

    def batch_loss(model):
        (db_losses, lagrangian_linear_terms, dual_losses, edge_counts,
         flow_sums, states_counts, db_sums, db_counts) = jax.vmap(
            calc_loss_dual, in_axes=(None, None, 0, 0, None, None, None, None, None)
        )(model, dual_model, trajectories, actions, rho, False, True, flow_penalty, True)
        db_loss = db_losses.sum() / edge_counts.sum()
        lagrangian_linear_term = lagrangian_linear_terms.sum() / edge_counts.sum()
        flow_loss = flow_sums.sum() / states_counts.sum()
        db_counts = db_counts.sum(axis=0)
        db_by_type = mean_db_by_type(db_sums.sum(axis=0), db_counts)
        metrics = {
            "flow": flow_loss,
            "linear": lagrangian_linear_term,
            "quadratic": db_loss * (rho / 2),
            "db_by_type": db_by_type,
            "edge_counts": db_counts,
        }
        return db_loss, lagrangian_linear_term, flow_loss, metrics


    def total_loss(model):
        db_loss, lagrangian_linear_term, flow_loss, metrics = batch_loss(model)
        return db_loss * (rho / 2) + lagrangian_linear_term + flow_loss, (db_loss, metrics)

    (loss, (db_loss, metrics)), grads = eqx.filter_value_and_grad(total_loss, has_aux=True)(model)

    updates, opt_state = optimizer.update(grads, opt_state)

    model = eqx.apply_updates(model, updates)
    result = (model, opt_state, dual_model, key, loss, db_loss)
    if return_trajectories:
        result = (*result, trajectories)
    if return_metrics:
        result = (*result, metrics)
    return result


@eqx.filter_jit
def train_dual_dual_update(
    model, dual_model, dual_optimizer, dual_opt_state,
    key, batch_size=64, *,
    max_length=128, return_trajectories=False, rho=1, flow_penalty="raw",
):
    key, rollout_key = random.split(key)
    keys = random.split(rollout_key, batch_size)
    # Sample outside the differentiated loss so reverse mode never enters the rollout.
    trajectories, actions = jax.vmap(run_trajectory, in_axes=(None, 0, None))(
        model, keys, max_length
    )

    def batch_loss(dual_model):
        db_losses, lagrangian_linear_terms, dual_losses, edge_counts, flow_sums, states_counts = jax.vmap(
            calc_loss_dual, in_axes=(None, None, 0, 0, None, None, None, None)
        )(model, dual_model, trajectories, actions, rho, True, False, flow_penalty)
        dual_loss = dual_losses.sum() / edge_counts.sum()
        return dual_loss

    (dual_loss), grads = eqx.filter_value_and_grad(batch_loss, has_aux=False)(dual_model)

    updates, dual_opt_state = dual_optimizer.update(grads, dual_opt_state)

    dual_model = eqx.apply_updates(dual_model, updates)
    if return_trajectories:
        return model, dual_model, dual_opt_state, key, dual_loss, trajectories
    return model, dual_model, dual_opt_state, key, dual_loss
