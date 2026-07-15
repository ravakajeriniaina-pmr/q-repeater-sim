"""
mdp/policy.py
=============
Policy helpers for the repeater MDP.

Two policy classes are provided:

  EpsilonGreedyPolicy
      Selects the greedy action with probability (1 - epsilon) and a
      random action with probability epsilon.  Used during training.

  GreedyPolicy
      Always selects the action with the highest Q-value.  Used for
      evaluation after training.

Both classes accept a Q-table (dict of dicts) and a list of actions.
By default they restrict selection to ``valid_actions(state)`` so that
clearly meaningless moves (e.g., RESET_BOTH on an already-empty state)
are never chosen.
"""

import random
from typing import Dict

from mdp.actions import valid_actions as _valid_actions


class EpsilonGreedyPolicy:
    """Epsilon-greedy policy over a Q-table.

    Parameters
    ----------
    actions       : list[str] – full action space
    epsilon       : float     – exploration probability (0 = greedy, 1 = random)
    use_valid_mask: bool      – if True (default), restrict to valid_actions(state)
    seed          : int | None
    """

    def __init__(
        self,
        actions: list,
        epsilon: float = 0.1,
        use_valid_mask: bool = True,
        seed: int = None,
    ):
        self.actions = actions
        self.epsilon = epsilon
        self.use_valid_mask = use_valid_mask
        self._rng = random.Random(seed)

    def __call__(self, state, Q: Dict) -> str:
        """Select an action for ``state`` given Q-table ``Q``.

        Parameters
        ----------
        state : RepeaterState (hashable)
        Q     : dict  -- Q[state][action] -> float

        Returns
        -------
        str -- chosen action
        """
        candidates = _valid_actions(state) if self.use_valid_mask else self.actions

        if self._rng.random() < self.epsilon:
            return self._rng.choice(candidates)

        if state not in Q:
            return self._rng.choice(candidates)

        q_values = {a: Q[state].get(a, 0.0) for a in candidates}
        return max(q_values, key=q_values.get)


class GreedyPolicy:
    """Purely greedy policy -- always pick the best known action.

    Parameters
    ----------
    actions       : list[str] – used as fallback when state is unseen
    use_valid_mask: bool      – if True (default), restrict to valid_actions(state)
    seed          : int | None
    """

    def __init__(self, actions: list, use_valid_mask: bool = True, seed: int = None):
        self.actions = actions
        self.use_valid_mask = use_valid_mask
        self._rng = random.Random(seed)

    def __call__(self, state, Q: Dict) -> str:
        """Select the greedy action for ``state``.

        Returns
        -------
        str -- action with highest Q-value; random fallback for unseen states
        """
        candidates = _valid_actions(state) if self.use_valid_mask else self.actions

        if state not in Q:
            return self._rng.choice(candidates)

        q_values = {a: Q[state].get(a, 0.0) for a in candidates}
        return max(q_values, key=q_values.get)
