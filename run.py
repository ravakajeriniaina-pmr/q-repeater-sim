"""
run.py
======
Top-level runner script.  Provides a single entry-point to:
  - train a Monte Carlo agent for a single cut-off value,
  - evaluate the greedy policy,
  - optionally save Q-table and results,
  - optionally plot training curve and metrics.

Usage
-----
    # Quick run with defaults:
    python run.py

    # Custom parameters:
    python run.py --p_gen 0.3 --p_swap 0.85 --cutoff 6 --train 10000

    # Use a YAML config file:
    python run.py --config config/default.yaml

    # Save outputs:
    python run.py --output results/single_run.json --plot results/curve.png

For the full cut-off sweep experiment, use:
    python experiments/reproduce_results.py
"""

import argparse
import os
import sys

from mdp.environment import RepeaterMDP
from solvers.monte_carlo_control import MCControl
from utils.io import load_config, save_results


def main():
    parser = argparse.ArgumentParser(
        description="Train and evaluate a Monte Carlo agent on the repeater MDP."
    )
    parser.add_argument("--config", default=None, help="Path to YAML config file")
    parser.add_argument("--p_gen", type=float, default=None)
    parser.add_argument("--p_swap", type=float, default=None)
    parser.add_argument("--cutoff", type=int, default=None)
    parser.add_argument("--max_steps", type=int, default=None)
    parser.add_argument("--train", type=int, default=None, dest="train_episodes",
                        help="Number of training episodes")
    parser.add_argument("--eval", type=int, default=None, dest="eval_episodes",
                        help="Number of evaluation episodes")
    parser.add_argument("--gamma", type=float, default=None)
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--epsilon", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output", default=None,
                        help="Path to save JSON results")
    parser.add_argument("--plot", default=None,
                        help="Path to save training-curve plot (requires matplotlib)")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    # ------------------------------------------------------------------ #
    # Load config
    # ------------------------------------------------------------------ #
    cfg_path = args.config or os.path.join(
        os.path.dirname(__file__), "config", "default.yaml"
    )
    cfg = load_config(cfg_path)

    p_gen          = args.p_gen          if args.p_gen          is not None else cfg.get("p_gen", 0.2)
    p_swap         = args.p_swap         if args.p_swap         is not None else cfg.get("p_swap", 0.8)
    cutoff         = args.cutoff         if args.cutoff         is not None else cfg.get("cutoff", 8)
    max_steps      = args.max_steps      if args.max_steps      is not None else cfg.get("max_steps", 500)
    train_episodes = args.train_episodes if args.train_episodes is not None else cfg.get("train_episodes", 20000)
    eval_episodes  = args.eval_episodes  if args.eval_episodes  is not None else cfg.get("eval_episodes", 3000)
    gamma          = args.gamma          if args.gamma          is not None else cfg.get("gamma", 0.99)
    alpha          = args.alpha          if args.alpha          is not None else cfg.get("alpha", 0.02)
    epsilon        = args.epsilon        if args.epsilon        is not None else cfg.get("epsilon", 0.10)
    seed           = args.seed           if args.seed           is not None else cfg.get("seed", 42)
    verbose        = not args.quiet

    # ------------------------------------------------------------------ #
    # Build environment and agent
    # ------------------------------------------------------------------ #
    print(f"Environment: p_gen={p_gen}, p_swap={p_swap}, cutoff={cutoff}, max_steps={max_steps}")
    env = RepeaterMDP(
        p_gen=p_gen, p_swap=p_swap,
        cutoff=cutoff, max_steps=max_steps,
        seed=seed,
    )

    agent = MCControl(
        actions=env.actions,
        gamma=gamma, alpha=alpha, epsilon=epsilon,
        seed=seed,
    )

    # ------------------------------------------------------------------ #
    # Train
    # ------------------------------------------------------------------ #
    print(f"\nTraining for {train_episodes} episodes …")
    history = agent.train(env, episodes=train_episodes, verbose=verbose)

    # ------------------------------------------------------------------ #
    # Evaluate
    # ------------------------------------------------------------------ #
    print(f"\nEvaluating greedy policy for {eval_episodes} episodes …")
    metrics = agent.evaluate(env, episodes=eval_episodes)
    metrics["cutoff"] = cutoff

    print("\n--- Results ---")
    for k, v in metrics.items():
        print(f"  {k:>20s}: {v}")

    # ------------------------------------------------------------------ #
    # Save / plot
    # ------------------------------------------------------------------ #
    if args.output:
        save_results([metrics], args.output)
        print(f"\nResults saved to {args.output}")

    if args.plot:
        from utils.plotting import plot_training_curve
        plot_training_curve(history, save_path=args.plot, show=False)

    return metrics


if __name__ == "__main__":
    main()
