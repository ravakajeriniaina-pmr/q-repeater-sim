"""
mdp/state.py
============
Defines the RepeaterState dataclass that encodes the full MDP state.

Physical interpretation
-----------------------
A single repeater segment has *two* elementary links (left and right).
Each link is either absent (ready=0) or present (ready=1).  When a link
has been stored in quantum memory for ``age`` time-steps without being
used, it may have degraded or we may choose to discard it (cut-off).

State fields
------------
left_ready  : int   – 1 if the left elementary link exists, else 0
right_ready : int   – 1 if the right elementary link exists, else 0
age_left    : int   – number of time-steps the left link has been stored
age_right   : int   – number of time-steps the right link has been stored
done        : int   – 1 if a successful end-to-end link has been produced
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class RepeaterState:
    """Immutable state of the repeater MDP.

    Using a frozen dataclass makes instances hashable, so they can be used
    directly as dictionary keys in Q-tables.
    """

    left_ready: int   # 0 or 1
    right_ready: int  # 0 or 1
    age_left: int     # >= 0
    age_right: int    # >= 0
    done: int = 0     # 0 or 1 (terminal success flag)

    def __repr__(self) -> str:
        return (
            f"RepeaterState(L={self.left_ready}@{self.age_left}, "
            f"R={self.right_ready}@{self.age_right}, done={self.done})"
        )
