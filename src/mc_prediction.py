from __future__ import annotations

from typing import Iterable

import numpy as np

from .mdp_forest import Episode, ForestTreeMDP


def _returns_from_rewards(rewards: Iterable[float], gamma: float) -> np.ndarray:
    rewards_arr = np.asarray(list(rewards), dtype=float)
    returns = np.zeros_like(rewards_arr)

    g = 0.0
    for t in range(len(rewards_arr) - 1, -1, -1):
        g = rewards_arr[t] + gamma * g
        returns[t] = g
    return returns


def _state_returns_for_episode(
    episode: Episode,
    target_state: int,
    gamma: float,
    first_visit: bool,
) -> list[float]:
    states_t = episode.states[:-1]
    returns_t = _returns_from_rewards(episode.rewards, gamma)

    indices = [idx for idx, state in enumerate(states_t) if state == target_state]
    if not indices:
        return []

    if first_visit:
        return [float(returns_t[indices[0]])]
    return [float(returns_t[idx]) for idx in indices]


def mc_prediction_batch_mean(
    mdp: ForestTreeMDP,
    target_state: int,
    episodes: int,
    first_visit: bool,
    seed: int,
) -> np.ndarray:
    """Algorithm 4.1: MC prediction by averaging all observed returns."""
    rng = np.random.default_rng(seed)
    all_returns: list[float] = []

    estimates = np.zeros(episodes + 1, dtype=float)
    for episode_idx in range(1, episodes + 1):
        episode = mdp.rollout(policy=mdp.random_policy, rng=rng)
        returns = _state_returns_for_episode(
            episode=episode,
            target_state=target_state,
            gamma=mdp.gamma,
            first_visit=first_visit,
        )

        all_returns.extend(returns)
        if all_returns:
            estimates[episode_idx] = float(np.mean(all_returns))
        else:
            estimates[episode_idx] = estimates[episode_idx - 1]

    return estimates


def mc_prediction_incremental_mean(
    mdp: ForestTreeMDP,
    target_state: int,
    episodes: int,
    first_visit: bool,
    seed: int,
) -> np.ndarray:
    """Algorithm 4.2: incremental sample mean update."""
    rng = np.random.default_rng(seed)

    estimates = np.zeros(episodes + 1, dtype=float)
    mu = 0.0
    count = 0

    for episode_idx in range(1, episodes + 1):
        episode = mdp.rollout(policy=mdp.random_policy, rng=rng)
        returns = _state_returns_for_episode(
            episode=episode,
            target_state=target_state,
            gamma=mdp.gamma,
            first_visit=first_visit,
        )

        for g in returns:
            count += 1
            mu = mu + (g - mu) / count

        estimates[episode_idx] = mu if count > 0 else estimates[episode_idx - 1]

    return estimates


def mc_prediction_constant_alpha(
    mdp: ForestTreeMDP,
    target_state: int,
    episodes: int,
    alpha: float,
    first_visit: bool,
    seed: int,
) -> np.ndarray:
    """Algorithm 4.3: constant step-size (forgetting factor) MC update."""
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0, 1).")

    rng = np.random.default_rng(seed)

    estimates = np.zeros(episodes + 1, dtype=float)
    mu = 0.0

    for episode_idx in range(1, episodes + 1):
        episode = mdp.rollout(policy=mdp.random_policy, rng=rng)
        returns = _state_returns_for_episode(
            episode=episode,
            target_state=target_state,
            gamma=mdp.gamma,
            first_visit=first_visit,
        )

        for g in returns:
            mu = mu + alpha * (g - mu)

        estimates[episode_idx] = mu

    return estimates
