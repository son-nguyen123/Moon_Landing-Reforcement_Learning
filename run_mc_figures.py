from __future__ import annotations

import argparse
from pathlib import Path

from src.mdp_forest import ForestTreeMDP
from src.plotting import plot_figure_4_4, plot_figure_4_6, plot_figure_4_7


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run MC prediction experiments and generate Figures 4.4, 4.6, 4.7."
    )
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--runs", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--outdir", type=str, default="artifacts")
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument(
        "--alphas",
        type=float,
        nargs="+",
        default=[0.05, 0.1, 0.2],
        help="Alpha sweep for Figure 4.7.",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="first",
        choices=["first", "every"],
        help="State-visit mode for MC returns.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not (10 <= args.runs <= 100):
        raise ValueError("--runs must be in [10, 100].")

    if args.episodes <= 0:
        raise ValueError("--episodes must be > 0.")

    first_visit = args.mode == "first"
    outdir = Path(args.outdir)

    # Reward scale is chosen so v_pi(x=1) is around 1.0-1.2 in expectation.
    mdp = ForestTreeMDP(right_terminal_reward=2.0, gamma=1.0)

    plot_figure_4_4(
        mdp=mdp,
        episodes=args.episodes,
        runs=args.runs,
        first_visit=first_visit,
        seed=args.seed,
        out_path=outdir / "fig_4_4.png",
    )

    plot_figure_4_6(
        mdp=mdp,
        episodes=args.episodes,
        runs=args.runs,
        first_visit=first_visit,
        seed=args.seed,
        out_path=outdir / "fig_4_6.png",
    )

    # Include --alpha in the sweep only if user passes a non-default value not already listed.
    alphas = list(args.alphas)
    if args.alpha not in alphas:
        alphas.append(args.alpha)

    plot_figure_4_7(
        mdp=mdp,
        episodes=args.episodes,
        runs=args.runs,
        first_visit=first_visit,
        seed=args.seed,
        alphas=sorted(alphas),
        out_path=outdir / "fig_4_7.png",
    )

    print("Saved:")
    print(f"- {outdir / 'fig_4_4.png'}")
    print(f"- {outdir / 'fig_4_6.png'}")
    print(f"- {outdir / 'fig_4_7.png'}")


if __name__ == "__main__":
    main()
