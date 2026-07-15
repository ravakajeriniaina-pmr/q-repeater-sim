"""
mdp/reward.py
=============
Reward function for the repeater MDP.

Design rationale
----------------
The objective is to *minimize expected delivery time*, which is equivalent
to *maximizing the expected sum of step rewards* when:

  - Each time-step costs -1 (time penalty).
  - A successful end-to-end connection (done=1) earns +0 extra (the -1 step
    cost already applied this step), OR equivalently a terminal bonus.

This formulation is standard in quantum networking literature where the
figure of merit is the *waiting time* (or its inverse, the *rate*).

The reward function is separated from the environment so it can be swapped
out easily (e.g., to incorporate fidelity-weighted reward).
"""

from mdp.state import RepeaterState


def reward(
    state: RepeaterState,
    action: str,
    next_state: RepeaterState,
    success_bonus: float = 1.0,
    step_penalty: float = -1.0,
) -> float:
    """Compute the immediate reward for a (state, action, next_state) triple.

    Parameters
    ----------
    state        : RepeaterState – state before the action
    action       : str           – action taken
    next_state   : RepeaterState – state after the action
    success_bonus: float         – extra reward on successful link delivery
    step_penalty : float         – per-step cost (should be <= 0)

    Returns
    -------
    float
    """
    # Every step costs ``step_penalty`` to incentivize fast delivery
    r = step_penalty

    # Bonus on successful end-to-end entanglement delivery
    if next_state.done:
        r += success_bonus

    return r
