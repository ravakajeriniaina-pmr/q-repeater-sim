"""
simulators/repeater_episode.py
==============================
Episode-generation helpers for the repeater MDP.

A *rollout* generates one full episode:

  state_0, action_0, reward_1, state_1, action_1, reward_2, …, state_T

and returns a list of (state_t, action_t, reward_{t+1}) tuples which is
the standard format consumed by the MC solver.

Having this in a separate module makes it easy to:
  - swap in different environments,
  - inject callbacks (e.g., for logging or visualisation),
  - parallelise episode generation.
"""

from typing import Callable, Dict, List, Tuple


def rollout(
    env,
    policy: Callable,
    Q: Dict,
    max_steps: int = None,
) -> List[Tuple]:
    """Generate one full episode using ``policy``.

    Parameters
    ----------
    env       : RepeaterMDP  – the environment (must implement reset/step)
    policy    : callable     – policy(state, Q) -> action
    Q         : dict         – Q-table passed through to the policy callable
    max_steps : int | None   – override env.max_steps if provided

    Returns
    -------
    list of (state, action, reward) tuples
    """
    episode = []
    state = env.reset()
    done = False
    step = 0
    limit = max_steps if max_steps is not None else env.max_steps

    while not done and step < limit:
        action = policy(state, Q)
        next_state, r, done = env.step(state, action)
        episode.append((state, action, r))
        state = next_state
        step += 1

    return episode


def random_rollout(env) -> List[Tuple]:
    """Generate one episode by taking uniformly random actions.

    Useful as a baseline or for initialising Q-tables.

    Parameters
    ----------
    env : RepeaterMDP

    Returns
    -------
    list of (state, action, reward) tuples
    """
    import random as _random

    class _RandomPolicy:
        def __call__(self, state, Q):
            return _random.choice(env.actions)

    return rollout(env, policy=_RandomPolicy(), Q={})


def compute_returns(
    episode: List[Tuple],
    gamma: float = 0.99,
) -> List[Tuple]:
    """Compute discounted returns for each step of an episode.

    Parameters
    ----------
    episode : list of (state, action, reward)
    gamma   : float – discount factor

    Returns
    -------
    list of (state, action, reward, G_t) tuples where G_t is the return
    from time-step t onwards.
    """
    G = 0.0
    result = []
    for state, action, r in reversed(episode):
        G = gamma * G + r
        result.append((state, action, r, G))
    result.reverse()
    return result
