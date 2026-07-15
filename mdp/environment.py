"""
mdp/environment.py
==================
RepeaterMDP – the main RL environment.

This class follows a gym-like API (reset / step) and bundles the physical
parameters together with the transition and reward functions.

Usage
-----
>>> from mdp.environment import RepeaterMDP
>>> env = RepeaterMDP(p_gen=0.2, p_swap=0.8, cutoff=8)
>>> state = env.reset()
>>> next_state, r, done = env.step(state, "WAIT")
"""

import random

from mdp.state import RepeaterState
from mdp.actions import ACTIONS
from mdp.transition import transition
from mdp.reward import reward


class RepeaterMDP:
    """Quantum repeater environment modelled as a finite-horizon MDP.

    Parameters
    ----------
    p_gen      : float – elementary-link generation probability per attempt
    p_swap     : float – entanglement-swapping success probability
    cutoff     : int   – maximum memory age before a link is auto-discarded
    max_steps  : int   – episode time-out (prevents infinite loops)
    success_bonus : float – terminal reward added on successful delivery
    step_penalty  : float – per-step reward (should be <= 0)
    seed       : int | None – if set, uses a private seeded RNG for reproducibility
    """

    def __init__(
        self,
        p_gen: float = 0.2,
        p_swap: float = 0.8,
        cutoff: int = 8,
        max_steps: int = 500,
        success_bonus: float = 1.0,
        step_penalty: float = -1.0,
        seed: int = None,
    ):
        self.p_gen = p_gen
        self.p_swap = p_swap
        self.cutoff = cutoff
        self.max_steps = max_steps
        self.success_bonus = success_bonus
        self.step_penalty = step_penalty
        self.actions = ACTIONS

        # Private RNG for reproducibility (does not affect module-level random)
        self._rng = random.Random(seed)

        # Episode step counter (updated by reset/step)
        self._steps = 0

    # ------------------------------------------------------------------
    # Core interface
    # ------------------------------------------------------------------

    def reset(self) -> RepeaterState:
        """Reset the environment to the initial state.

        Returns
        -------
        RepeaterState – initial state (no links, all ages zero)
        """
        self._steps = 0
        return RepeaterState(left_ready=0, right_ready=0, age_left=0, age_right=0, done=0)

    def step(self, state: RepeaterState, action: str):
        """Apply ``action`` in ``state`` and return (next_state, reward, done).

        Parameters
        ----------
        state  : RepeaterState
        action : str  – must be one of ACTIONS

        Returns
        -------
        next_state : RepeaterState
        r          : float
        done       : bool   – True if episode ended (success or timeout)
        """
        if state.done:
            # Already terminal; no further transitions
            return state, 0.0, True

        self._steps += 1

        next_state = transition(
            state,
            action,
            p_gen=self.p_gen,
            p_swap=self.p_swap,
            cutoff=self.cutoff,
            rng=self._rng,
        )

        r = reward(
            state,
            action,
            next_state,
            success_bonus=self.success_bonus,
            step_penalty=self.step_penalty,
        )

        timed_out = self._steps >= self.max_steps
        done = bool(next_state.done) or timed_out

        return next_state, r, done

    # ------------------------------------------------------------------
    # Convenience helpers
    # ------------------------------------------------------------------

    def sample_action(self) -> str:
        """Return a uniformly random action."""
        return self._rng.choice(self.actions)

    def __repr__(self) -> str:
        return (
            f"RepeaterMDP(p_gen={self.p_gen}, p_swap={self.p_swap}, "
            f"cutoff={self.cutoff}, max_steps={self.max_steps})"
        )
