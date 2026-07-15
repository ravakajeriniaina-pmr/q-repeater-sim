"""
mdp/actions.py
==============
Defines the action space for the repeater MDP.

Available actions
-----------------
WAIT        – Attempt to generate any missing elementary links this time-step.
              Both sides are tried independently with probability p_gen.
SWAP        – Perform entanglement swapping when both links are ready.
              Succeeds with probability p_swap; fails and keeps current state.
RESET_LEFT  – Discard the left link (e.g., because it is too old).
RESET_RIGHT – Discard the right link.
RESET_BOTH  – Discard both links simultaneously.

The list ``ACTIONS`` is the canonical ordering used throughout the code.
"""

# ---------------------------------------------------------------------------
# Action constants
# ---------------------------------------------------------------------------
WAIT = "WAIT"
SWAP = "SWAP"
RESET_LEFT = "RESET_LEFT"
RESET_RIGHT = "RESET_RIGHT"
RESET_BOTH = "RESET_BOTH"

# Ordered list of all valid actions
ACTIONS = [WAIT, SWAP, RESET_LEFT, RESET_RIGHT, RESET_BOTH]


def valid_actions(state) -> list:
    """Return the subset of actions that are *meaningful* in ``state``.

    While the environment accepts any action from ACTIONS, returning only the
    meaningful ones during training can speed up learning and avoids spending
    samples on obviously useless moves.

    Parameters
    ----------
    state : RepeaterState

    Returns
    -------
    list of str
    """
    actions = [WAIT]  # WAIT is always available

    # SWAP only makes sense when both links are ready
    if state.left_ready and state.right_ready:
        actions.append(SWAP)

    # Resets only make sense for existing links
    if state.left_ready:
        actions.append(RESET_LEFT)
    if state.right_ready:
        actions.append(RESET_RIGHT)
    if state.left_ready and state.right_ready:
        actions.append(RESET_BOTH)

    return actions
