"""
mdp/transition.py
=================
Pure stochastic transition function for the repeater MDP.

The transition is kept as a *standalone function* (separate from the
environment class) so it can be unit-tested and reused in model-based
planning extensions without instantiating the full environment.

Transition logic summary
------------------------
Each time-step:
1. Age all stored links by +1.
2. Auto-discard any link whose age exceeds the cut-off.
3. Apply the chosen action:
   - WAIT        : attempt generation of each missing link independently.
   - SWAP        : attempt swapping if both links are ready.
   - RESET_LEFT  : discard left link.
   - RESET_RIGHT : discard right link.
   - RESET_BOTH  : discard both links.
"""

import random

from mdp.state import RepeaterState
from mdp.actions import WAIT, SWAP, RESET_LEFT, RESET_RIGHT, RESET_BOTH


def transition(
    state: RepeaterState,
    action: str,
    p_gen: float,
    p_swap: float,
    cutoff: int,
    rng: random.Random = None,
) -> RepeaterState:
    """Compute the next state given the current state and action.

    Parameters
    ----------
    state   : RepeaterState  – current state
    action  : str            – one of the ACTIONS constants
    p_gen   : float          – link generation probability per attempt
    p_swap  : float          – swapping success probability
    cutoff  : int            – maximum allowed link age before auto-discard
    rng     : random.Random  – optional seeded RNG; uses module-level random
                               if None

    Returns
    -------
    RepeaterState  – the new state after taking ``action``
    """
    if rng is None:
        rng = random

    # ------------------------------------------------------------------ #
    # Step 1 – age stored links
    # ------------------------------------------------------------------ #
    al = state.age_left + 1 if state.left_ready else 0
    ar = state.age_right + 1 if state.right_ready else 0
    l = state.left_ready
    r = state.right_ready

    # ------------------------------------------------------------------ #
    # Step 2 – auto-discard links that exceed the cut-off
    # ------------------------------------------------------------------ #
    if l and al > cutoff:
        l, al = 0, 0
    if r and ar > cutoff:
        r, ar = 0, 0

    # ------------------------------------------------------------------ #
    # Step 3 – apply action
    # ------------------------------------------------------------------ #
    if action == WAIT:
        # Try to generate each missing link independently
        if not l and rng.random() < p_gen:
            l, al = 1, 0
        if not r and rng.random() < p_gen:
            r, ar = 1, 0
        return RepeaterState(l, r, al, ar, done=0)

    if action == SWAP:
        if l and r and rng.random() < p_swap:
            # Successful swap -> end-to-end link produced
            return RepeaterState(0, 0, 0, 0, done=1)
        # Failed swap or precondition not met -> links consumed / state unchanged
        return RepeaterState(l, r, al, ar, done=0)

    if action == RESET_LEFT:
        return RepeaterState(0, r, 0, ar, done=0)

    if action == RESET_RIGHT:
        return RepeaterState(l, 0, al, 0, done=0)

    if action == RESET_BOTH:
        return RepeaterState(0, 0, 0, 0, done=0)

    raise ValueError(f"Unknown action: {action!r}")
