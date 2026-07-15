"""
utils/plotting.py
=================
Plotting helpers for visualising cut-off sweep results.

Requires matplotlib (listed as an optional dependency in requirements.txt).
All functions print a clear error if matplotlib is not installed instead of
crashing with an ImportError.

Usage example
-------------
    from utils.plotting import plot_cutoff_sweep
    plot_cutoff_sweep(results, save_path="results/sweep.png")
"""

import os


def _check_matplotlib():
    try:
        import matplotlib.pyplot as plt  # noqa: F401
        return True
    except ImportError:
        print(
            "matplotlib is not installed.  Install it with:\n"
            "  pip install matplotlib\n"
            "then re-run the plotting function."
        )
        return False


def plot_cutoff_sweep(results: list, save_path: str = None, show: bool = True):
    """Plot key metrics from a cut-off sweep.

    Creates a 2x2 grid of subplots:
      - Average return vs cut-off
      - Success probability vs cut-off
      - Average episode length vs cut-off
      - Throughput proxy vs cut-off

    Parameters
    ----------
    results   : list of dicts (output of run_cutoff_sweep)
    save_path : str | None – if provided, saves the figure to this path
    show      : bool – if True, calls plt.show()
    """
    if not _check_matplotlib():
        return

    import matplotlib.pyplot as plt

    cutoffs = [r["cutoff"] for r in results]
    avg_returns = [r["avg_return"] for r in results]
    success_probs = [r["success_prob"] for r in results]
    avg_steps = [r["avg_steps"] for r in results]
    throughputs = [r["throughput_proxy"] for r in results]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle("Quantum Repeater Cut-off Sweep Results", fontsize=14)

    # ---- subplot 1: average return ----
    axes[0, 0].plot(cutoffs, avg_returns, marker="o")
    axes[0, 0].set_xlabel("Cut-off")
    axes[0, 0].set_ylabel("Average Return")
    axes[0, 0].set_title("Average Return vs Cut-off")
    axes[0, 0].grid(True)

    # ---- subplot 2: success probability ----
    axes[0, 1].plot(cutoffs, success_probs, marker="s", color="green")
    axes[0, 1].set_xlabel("Cut-off")
    axes[0, 1].set_ylabel("Success Probability")
    axes[0, 1].set_title("Success Probability vs Cut-off")
    axes[0, 1].set_ylim(0, 1)
    axes[0, 1].grid(True)

    # ---- subplot 3: average steps ----
    axes[1, 0].plot(cutoffs, avg_steps, marker="^", color="orange")
    axes[1, 0].set_xlabel("Cut-off")
    axes[1, 0].set_ylabel("Average Steps")
    axes[1, 0].set_title("Average Episode Length vs Cut-off")
    axes[1, 0].grid(True)

    # ---- subplot 4: throughput proxy ----
    best_c = cutoffs[throughputs.index(max(throughputs))]
    axes[1, 1].plot(cutoffs, throughputs, marker="D", color="red")
    axes[1, 1].axvline(x=best_c, linestyle="--", color="gray", alpha=0.7,
                        label=f"best cutoff={best_c}")
    axes[1, 1].set_xlabel("Cut-off")
    axes[1, 1].set_ylabel("Throughput Proxy")
    axes[1, 1].set_title("Throughput Proxy vs Cut-off")
    axes[1, 1].legend()
    axes[1, 1].grid(True)

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        plt.savefig(save_path, dpi=150)
        print(f"Figure saved to {save_path}")

    if show:
        plt.show()

    return fig


def plot_training_curve(returns_history: list, window: int = 200, save_path: str = None, show: bool = True):
    """Plot a smoothed training return curve.

    Parameters
    ----------
    returns_history : list[float] – per-episode returns from MCControl.train()
    window          : int         – smoothing window size
    save_path       : str | None
    show            : bool
    """
    if not _check_matplotlib():
        return

    import matplotlib.pyplot as plt

    smoothed = []
    for i in range(len(returns_history)):
        start = max(0, i - window + 1)
        smoothed.append(sum(returns_history[start:i + 1]) / (i - start + 1))

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(returns_history, alpha=0.3, label="raw")
    ax.plot(smoothed, label=f"smoothed (window={window})")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Total Return")
    ax.set_title("Training Curve")
    ax.legend()
    ax.grid(True)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        plt.savefig(save_path, dpi=150)
        print(f"Figure saved to {save_path}")

    if show:
        plt.show()

    return fig
