"""
experiments/reproduce_results.py
=================================
Reproduction script: sweeps over a range of cut-off values, trains a
Monte Carlo agent for each, evaluates the greedy policy, and prints a
result table.

This mirrors the core experiment from BoxiLi/repeater-cut-off-optimization:
comparing key performance metrics (success probability, average steps,
throughput proxy) across different cut-off thresholds.

Usage
-----
    # With default parameters from config/default.yaml:
    python experiments/reproduce_results.py

    # With a custom config:
    python experiments/reproduce_results.py --config config/default.yaml

    # Override specific values:
    python experiments/reproduce_results.py --p_gen 0.3 --p_swap 0.9

    # Save results to a JSON file:
    python experiments/reproduce_results.py --output results/sweep.json
"""

import argparse
import os
import sys

# Allow running as a top-level script (python experiments/reproduce_results.py)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from mdp.environment import RepeaterMDP
from solvers.monte_carlo_control import MCControl
from utils.io import load_config, save_results


def run_cutoff_sweep(
    cutoffs,
    p_gen: float = 0.2,
    p_swap: float = 0.8,
    max_steps: int = 500,
    train_episodes: int = 20000,
    eval_episodes: int = 3000,
    gamma: float = 0.99,
    alpha: float = 0.02,
    epsilon: float = 0.10,
    seed: int = 42,
    verbose: bool = True,
) -> list:
    """Train and evaluate an MC agent for each cut-off value.

    Parameters
    ----------
    cutoffs        : iterable of int – cut-off values to sweep
    p_gen          : float
    p_swap         : float
    max_steps      : int
    train_episodes : int
    eval_episodes  : int
    gamma          : float
    alpha          : float
    epsilon        : float
    seed           : int | None
    verbose        : bool

    Returns
    -------
    list of dicts, one per cut-off, with keys:
      cutoff, avg_return, success_prob, avg_steps, throughput_proxy
    """
    results = []

    for c in cutoffs:
        if verbose:
            print(f"\n[cutoff={c}] Training for {train_episodes} episodes …")

        env = RepeaterMDP(
            p_gen=p_gen,
            p_swap=p_swap,
            cutoff=c,
            max_steps=max_steps,
            seed=seed,
        )
        agent = MCControl(
            actions=env.actions,
            gamma=gamma,
            alpha=alpha,
            epsilon=epsilon,
            seed=seed,
        )

        agent.train(env, episodes=train_episodes, verbose=verbose)

        if verbose:
            print(f"[cutoff={c}] Evaluating for {eval_episodes} episodes …")

        metrics = agent.evaluate(env, episodes=eval_episodes)
        metrics["cutoff"] = c
        results.append(metrics)

        if verbose:
            _print_row(metrics)

    return results


def _print_row(row: dict):
    """Pretty-print a single result row."""
    print(
        f"  cutoff={row['cutoff']:>3d}  "
        f"avg_return={row['avg_return']:>8.3f}  "
        f"success_prob={row['success_prob']:.4f}  "
        f"avg_steps={row['avg_steps']:.1f}  "
        f"throughput_proxy={row['throughput_proxy']:.6f}"
    )


def print_table(results: list):
    """Print a formatted summary table of all results."""
    header = f"{'cutoff':>8}  {'avg_return':>12}  {'success_prob':>13}  {'avg_steps':>10}  {'throughput_proxy':>17}"
    print("\n" + "=" * len(header))
    print("CUT-OFF SWEEP RESULTS")
    print("=" * len(header))
    print(header)
    print("-" * len(header))
    for row in results:
        print(
            f"{row['cutoff']:>8d}  "
            f"{row['avg_return']:>12.3f}  "
            f"{row['success_prob']:>13.4f}  "
            f"{row['avg_steps']:>10.1f}  "
            f"{row['throughput_proxy']:>17.6f}"
        )
    print("=" * len(header))

    # Highlight best cut-off
    best = max(results, key=lambda r: r["throughput_proxy"])
    print(f"\n  Best cut-off by throughput proxy: {best['cutoff']}")


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------

def _parse_args():
    parser = argparse.ArgumentParser(
        description="Sweep cut-off values and compare repeater MDP performance."
    )
    parser.add_argument("--config", default=None, help="Path to YAML config file")
    parser.add_argument("--p_gen", type=float, default=None)
    parser.add_argument("--p_swap", type=float, default=None)
    parser.add_argument("--cutoffs", nargs="+", type=int, default=None,
                        help="Space-separated list of cut-off values, e.g. --cutoffs 2 4 6 8")
    parser.add_argument("--train_episodes", type=int, default=None)
    parser.add_argument("--eval_episodes", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output", default=None,
                        help="Path to save JSON results (e.g. results/sweep.json)")
    parser.add_argument("--quiet", action="store_true", help="Suppress per-episode logs")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()

    # Load base config (defaults)
    cfg_path = args.config or os.path.join(
        os.path.dirname(__file__), "..", "config", "default.yaml"
    )
    cfg = load_config(cfg_path)

    # CLI overrides take precedence over config file
    p_gen = args.p_gen if args.p_gen is not None else cfg.get("p_gen", 0.2)
    p_swap = args.p_swap if args.p_swap is not None else cfg.get("p_swap", 0.8)
    cutoffs = args.cutoffs if args.cutoffs is not None else cfg.get("sweep_cutoffs", [2, 4, 6, 8, 10, 12])
    train_episodes = args.train_episodes if args.train_episodes is not None else cfg.get("train_episodes", 20000)
    eval_episodes = args.eval_episodes if args.eval_episodes is not None else cfg.get("eval_episodes", 3000)
    seed = args.seed if args.seed is not None else cfg.get("seed", 42)

    print(f"Configuration:")
    print(f"  p_gen={p_gen}, p_swap={p_swap}")
    print(f"  cutoffs={cutoffs}")
    print(f"  train_episodes={train_episodes}, eval_episodes={eval_episodes}")
    print(f"  seed={seed}")

    results = run_cutoff_sweep(
        cutoffs=cutoffs,
        p_gen=p_gen,
        p_swap=p_swap,
        train_episodes=train_episodes,
        eval_episodes=eval_episodes,
        seed=seed,
        verbose=not args.quiet,
    )

    print_table(results)

    if args.output:
        save_results(results, args.output)
        print(f"\nResults saved to {args.output}")
