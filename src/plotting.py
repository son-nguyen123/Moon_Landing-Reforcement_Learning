from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np

from .mc_prediction import (
    mc_prediction_batch_mean,
    mc_prediction_constant_alpha,
    mc_prediction_incremental_mean,
)
from .mdp_forest import ForestTreeMDP


@dataclass
class AggregatedRuns:
    mean: np.ndarray
    std: np.ndarray
    traces: np.ndarray


def _aggregate_runs(
    runner: Callable[[int], np.ndarray],
    runs: int,
) -> AggregatedRuns:
    traces = []
    for run_idx in range(runs):
        traces.append(runner(run_idx))

    trace_arr = np.asarray(traces, dtype=float)
    return AggregatedRuns(
        mean=np.mean(trace_arr, axis=0),
        std=np.std(trace_arr, axis=0),
        traces=trace_arr,
    )


def _plot_mean_std(
    ax: plt.Axes,
    x: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    line_label: str,
    line_color: str,
    band_label: str,
    band_color: str,
    band_alpha: float = 0.35,
) -> None:
    ax.fill_between(
        x,
        mean - std,
        mean + std,
        color=band_color,
        alpha=band_alpha,
        label=band_label,
    )
    ax.plot(x, mean, color=line_color, linewidth=2.0, label=line_label)


def plot_figure_4_4(
    mdp: ForestTreeMDP,
    episodes: int,
    runs: int,
    first_visit: bool,
    seed: int,
    out_path: Path,
) -> None:
    x = np.arange(episodes + 1)

    aggregate = _aggregate_runs(
        runner=lambda run_idx: mc_prediction_incremental_mean(
            mdp=mdp,
            target_state=mdp.start_state,
            episodes=episodes,
            first_visit=first_visit,
            seed=seed + run_idx,
        ),
        runs=runs,
    )

    fig, ax = plt.subplots(figsize=(8, 5))
    _plot_mean_std(
        ax,
        x=x,
        mean=aggregate.mean,
        std=aggregate.std,
        line_label="mean",
        line_color="red",
        band_label="std.",
        band_color="cyan",
    )
    ax.set_title("Figure 4.4 - MC prediction on forest tree MDP")
    ax.set_xlabel("Number of episodes")
    ax.set_ylabel("v_hat_pi(x=1)")
    ax.set_xlim(0, episodes)
    ax.grid(alpha=0.2)
    ax.legend()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_figure_4_6(
    mdp: ForestTreeMDP,
    episodes: int,
    runs: int,
    first_visit: bool,
    seed: int,
    out_path: Path,
) -> None:
    x = np.arange(episodes + 1)

    batch = _aggregate_runs(
        runner=lambda run_idx: mc_prediction_batch_mean(
            mdp=mdp,
            target_state=mdp.start_state,
            episodes=episodes,
            first_visit=first_visit,
            seed=seed + run_idx,
        ),
        runs=runs,
    )

    incremental = _aggregate_runs(
        runner=lambda run_idx: mc_prediction_incremental_mean(
            mdp=mdp,
            target_state=mdp.start_state,
            episodes=episodes,
            first_visit=first_visit,
            seed=seed + run_idx,
        ),
        runs=runs,
    )

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(x, batch.mean, color="red", linewidth=2.0, label="Algo 4.1 batch mean")
    ax.fill_between(
        x,
        batch.mean - batch.std,
        batch.mean + batch.std,
        color="cyan",
        alpha=0.2,
    )

    ax.plot(
        x,
        incremental.mean,
        color="blue",
        linewidth=1.8,
        linestyle="--",
        label="Algo 4.2 incremental mean",
    )
    ax.fill_between(
        x,
        incremental.mean - incremental.std,
        incremental.mean + incremental.std,
        color="orange",
        alpha=0.15,
    )

    ax.set_title("Figure 4.6 - Batch vs Incremental sample mean")
    ax.set_xlabel("Number of episodes")
    ax.set_ylabel("v_hat_pi(x=1)")
    ax.set_xlim(0, episodes)
    ax.grid(alpha=0.2)
    ax.legend()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_figure_4_7(
    mdp: ForestTreeMDP,
    episodes: int,
    runs: int,
    first_visit: bool,
    seed: int,
    alphas: list[float],
    out_path: Path,
) -> None:
    x = np.arange(episodes + 1)
    colors = ["red", "blue", "green", "black", "magenta", "brown"]

    fig, ax = plt.subplots(figsize=(8, 5))
    for idx, alpha in enumerate(alphas):
        aggregate = _aggregate_runs(
            runner=lambda run_idx, a=alpha: mc_prediction_constant_alpha(
                mdp=mdp,
                target_state=mdp.start_state,
                episodes=episodes,
                alpha=a,
                first_visit=first_visit,
                seed=seed + run_idx,
            ),
            runs=runs,
        )

        color = colors[idx % len(colors)]
        ax.plot(
            x,
            aggregate.mean,
            color=color,
            linewidth=2.0,
            label=f"alpha={alpha}",
        )
        ax.fill_between(
            x,
            aggregate.mean - aggregate.std,
            aggregate.mean + aggregate.std,
            color=color,
            alpha=0.12,
        )

    ax.set_title("Figure 4.7 - Effect of constant step-size")
    ax.set_xlabel("Number of episodes")
    ax.set_ylabel("v_hat_pi(x=1)")
    ax.set_xlim(0, episodes)
    ax.grid(alpha=0.2)
    ax.legend()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
