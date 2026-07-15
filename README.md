# q-repeater-sim

> **MDP-based simulation for quantum repeater cut-off optimization using Monte Carlo control.**

This project provides a clean, modular simulation of a quantum repeater segment modelled
as a Markov Decision Process (MDP), solved with first-visit Monte Carlo control.  The goal
is to find the optimal memory cut-off policy that maximises the end-to-end entanglement
delivery rate — a key metric in quantum networking.

The implementation follows the modelling style and goals of
[BoxiLi/repeater-cut-off-optimization](https://github.com/BoxiLi/repeater-cut-off-optimization)
while being reorganized for clarity, reproducibility, and ease of modification.

---

## Table of contents

1. [Project purpose](#project-purpose)
2. [MDP formulation](#mdp-formulation)
3. [Monte Carlo approach](#monte-carlo-approach)
4. [Project structure](#project-structure)
5. [Installation](#installation)
6. [How to run — quick start](#how-to-run--quick-start)
7. [How to run training & evaluation](#how-to-run-training--evaluation)
8. [How to run the cut-off sweep](#how-to-run-the-cut-off-sweep)
9. [Explanation of outputs](#explanation-of-outputs)
10. [How to change parameters](#how-to-change-parameters)
11. [Extending the model](#extending-the-model)

---

## Project purpose

Quantum repeaters extend the reach of quantum communication by storing and
manipulating entanglement across multiple segments.  In each segment, two
elementary links must be generated (one on each side) before entanglement
swapping can produce a longer-range link.

Links stored in quantum memory **degrade over time**.  A *cut-off* policy
discards links that have been waiting too long, restarting the generation
process rather than continuing with a degraded resource.

The optimal cut-off depends on the generation probability `p_gen`, swapping
success probability `p_swap`, and the memory coherence time.  This project
trains a reinforcement learning agent (Monte Carlo control) to discover that
optimal policy by interacting with a stochastic simulation of the repeater.

---

## MDP formulation

### State space *S*

Each state is a `RepeaterState` object with four fields:

| Field | Type | Meaning |
|---|---|---|
| `left_ready` | 0 or 1 | Left elementary link present? |
| `right_ready` | 0 or 1 | Right elementary link present? |
| `age_left` | int ≥ 0 | Steps the left link has been stored |
| `age_right` | int ≥ 0 | Steps the right link has been stored |

A terminal flag `done=1` marks states where successful delivery occurred.

### Action space *A*

| Action | When useful | Effect |
|---|---|---|
| `WAIT` | Always | Try to generate each missing link (each independently with prob. `p_gen`) |
| `SWAP` | Both links ready | Attempt swapping with prob. `p_swap`; on success → terminal delivery |
| `RESET_LEFT` | Left link exists | Discard the left link |
| `RESET_RIGHT` | Right link exists | Discard the right link |
| `RESET_BOTH` | Both links exist | Discard both links |

### Transition function *P(s′ | s, a)*

Each time step:
1. Age all stored links by +1.
2. Auto-discard any link with `age > cutoff`.
3. Apply the chosen action (stochastic for `WAIT` and `SWAP`).

### Reward function *R(s, a, s′)*

- Per-step cost: **−1** (penalizes slow delivery).
- Terminal bonus: **+1** when `next_state.done = 1` (successful end-to-end link).

With discount `γ < 1`, maximizing the expected discounted return is
equivalent to minimizing expected delivery time.

### Terminal conditions

An episode ends when:
- A successful swap produces an end-to-end link (`done=1`), or
- The step counter reaches `max_steps` (timeout).

---

## Monte Carlo approach

We use **on-policy first-visit MC control** with ε-greedy exploration:

```
Initialize Q(s, a) = 0  for all (s, a)

For each episode:
  1. Generate a full trajectory using ε-greedy(Q)
  2. G ← 0
  3. For each (s_t, a_t, r_{t+1}) in reversed order:
       G ← γ·G + r_{t+1}
       if (s_t, a_t) is first visit in this episode:
           Q(s_t, a_t) ← Q(s_t, a_t) + α·(G − Q(s_t, a_t))
  4. Policy improvement is implicit: next episode uses greedy(Q) w.p. (1−ε)
```

After training, the greedy policy `π(s) = argmax_a Q(s, a)` is evaluated
without exploration to measure true performance.

---

## Project structure

```
q-repeater-sim/
├── README.md                        ← This file
├── requirements.txt                 ← Python dependencies
├── run.py                           ← Top-level runner (single cut-off)
│
├── config/
│   └── default.yaml                 ← All configurable parameters
│
├── mdp/                             ← MDP building blocks
│   ├── __init__.py
│   ├── state.py                     ← RepeaterState dataclass
│   ├── actions.py                   ← Action constants and valid_actions()
│   ├── transition.py                ← Pure stochastic transition function
│   ├── reward.py                    ← Reward function
│   ├── environment.py               ← RepeaterMDP (reset/step API)
│   └── policy.py                    ← EpsilonGreedyPolicy, GreedyPolicy
│
├── solvers/                         ← Learning algorithms
│   ├── __init__.py
│   └── monte_carlo_control.py       ← MCControl: train(), evaluate()
│
├── simulators/                      ← Episode generation helpers
│   ├── __init__.py
│   └── repeater_episode.py          ← rollout(), random_rollout(), compute_returns()
│
├── experiments/                     ← Reproduction scripts
│   ├── __init__.py
│   └── reproduce_results.py         ← Cut-off sweep experiment
│
└── utils/                           ← I/O and plotting helpers
    ├── __init__.py
    ├── io.py                         ← load_config, save_results, Q-table I/O
    └── plotting.py                   ← plot_cutoff_sweep, plot_training_curve
```

---

## Installation

**Requirements:** Python 3.8+

```bash
# Clone the repository
git clone https://github.com/ravakajeriniaina-pmr/q-repeater-sim.git
cd q-repeater-sim

# Install dependencies
pip install -r requirements.txt
```

`matplotlib` is optional (only needed for plots).  The simulation itself
only requires `numpy` and `pyyaml`.

---

## How to run — quick start

```bash
# Train and evaluate with all defaults (cutoff=8, p_gen=0.2, p_swap=0.8)
python run.py
```

Expected output:
```
Environment: p_gen=0.2, p_swap=0.8, cutoff=8, max_steps=500

Training for 20000 episodes …
  Episode    2000/20000  avg_return=-7.123
  ...

Evaluating greedy policy for 3000 episodes …

--- Results ---
              cutoff: 8
          avg_return: -6.45
        success_prob: 0.9123
           avg_steps: 7.48
   throughput_proxy: 0.122001
```

---

## How to run training & evaluation

```bash
# Default config
python run.py

# Override any parameter
python run.py --p_gen 0.3 --p_swap 0.9 --cutoff 6

# Change training budget
python run.py --train 50000 --eval 5000

# Use a custom YAML config file
python run.py --config config/default.yaml

# Save results to JSON
python run.py --output results/single_run.json

# Save training curve plot
python run.py --plot results/training_curve.png

# Suppress verbose per-episode logging
python run.py --quiet
```

---

## How to run the cut-off sweep

The sweep trains a separate agent for each cut-off value and reports
comparative metrics.

```bash
# Default sweep (cutoffs from config/default.yaml)
python experiments/reproduce_results.py

# Custom cut-off list
python experiments/reproduce_results.py --cutoffs 2 4 6 8 10 12 15

# Save results
python experiments/reproduce_results.py --output results/sweep.json

# Override physical parameters
python experiments/reproduce_results.py --p_gen 0.15 --p_swap 0.75

# Quick run (fewer episodes)
python experiments/reproduce_results.py --train_episodes 5000 --eval_episodes 1000
```

---

## Explanation of outputs

| Metric | Description |
|---|---|
| `avg_return` | Mean total (undiscounted) return per episode.  Higher = faster delivery. |
| `success_prob` | Fraction of episodes that end in successful delivery (not timeout). |
| `avg_steps` | Mean number of time steps per episode. |
| `throughput_proxy` | `success_prob / avg_steps` — approximates the entanglement delivery rate. |

The **throughput proxy** is the primary figure of merit: it rewards both high
success probability *and* short delivery time.

---

## How to change parameters

All parameters have sensible defaults in `config/default.yaml`:

```yaml
# Physical model
p_gen: 0.2        # Link generation probability per attempt
p_swap: 0.8       # Swapping success probability
cutoff: 8         # Memory cut-off (steps)
max_steps: 500    # Episode timeout

# Monte Carlo hyper-parameters
gamma: 0.99       # Discount factor
alpha: 0.02       # Q-value learning rate
epsilon: 0.10     # Exploration probability
train_episodes: 20000
eval_episodes: 3000

# Sweep
sweep_cutoffs: [2, 4, 6, 8, 10, 12, 15]

# Reproducibility
seed: 42
```

**Option 1 – Edit `config/default.yaml`** and re-run `python run.py`.

**Option 2 – CLI flags** (take precedence over the config file):
```bash
python run.py --p_gen 0.25 --cutoff 10 --train 30000
```

**Option 3 – In code** (most flexible):
```python
from mdp.environment import RepeaterMDP
from solvers.monte_carlo_control import MCControl

env = RepeaterMDP(p_gen=0.25, p_swap=0.85, cutoff=10)
agent = MCControl(gamma=0.99, alpha=0.01, epsilon=0.05)
history = agent.train(env, episodes=30000)
metrics = agent.evaluate(env, episodes=5000)
print(metrics)
```

---

## Extending the model

The modular design makes several extensions straightforward:

| Extension | Where to change |
|---|---|
| Add fidelity tracking to state | `mdp/state.py` |
| Fidelity-weighted reward | `mdp/reward.py` |
| Multi-hop (nested) repeater | `mdp/transition.py`, `mdp/state.py` |
| Different RL algorithm (Q-learning, TD) | `solvers/` (add a new file) |
| Parallel episode generation | `simulators/repeater_episode.py` |
| Custom plots | `utils/plotting.py` |
