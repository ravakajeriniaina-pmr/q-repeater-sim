"""
solvers/monte_carlo_control.py
==============================
First-visit Monte Carlo control with epsilon-greedy policy improvement.

Algorithm (on-policy MC control)
---------------------------------
1.  Initialize Q(s, a) = 0 for all (s, a).
2.  For each training episode:
    a.  Generate a full episode: s0, a0, r1, s1, a1, r2, … using the
        current epsilon-greedy policy.
    b.  Compute returns backward:
          G <- 0
          for each (s_t, a_t, r_{t+1}) in reversed order:
              G <- gamma * G + r_{t+1}
              if (s_t, a_t) is first visit in this episode:
                  Q(s_t, a_t) <- Q(s_t, a_t) + alpha * (G - Q(s_t, a_t))
    c.  The policy is implicitly improved: next episode uses greedy(Q)
        with probability (1 - epsilon).

The class keeps all state in a plain dict-of-dicts Q-table so it remains
lightweight and easy to inspect / serialise.
"""

from collections import defaultdict
from typing import Callable, List, Tuple

from mdp.actions import ACTIONS
from mdp.policy import EpsilonGreedyPolicy, GreedyPolicy
from simulators.repeater_episode import rollout


class MCControl:
    """On-policy first-visit Monte Carlo control.

    Parameters
    ----------
    actions       : list[str] – action space (default: all ACTIONS)
    gamma         : float     – discount factor
    alpha         : float     – Q-value update step-size
    epsilon       : float     – exploration probability
    seed          : int | None
    """

    def __init__(
        self,
        actions: list = None,
        gamma: float = 0.99,
        alpha: float = 0.02,
        epsilon: float = 0.10,
        seed: int = None,
    ):
        self.actions = actions if actions is not None else ACTIONS
        self.gamma = gamma
        self.alpha = alpha
        self.epsilon = epsilon

        # Q-table: Q[state][action] = float
        self.Q: dict = defaultdict(lambda: {a: 0.0 for a in self.actions})

        self._policy = EpsilonGreedyPolicy(self.actions, epsilon=epsilon, seed=seed)

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train(self, env, episodes: int = 20000, verbose: bool = False) -> List[float]:
        """Run ``episodes`` training episodes and update Q.

        Parameters
        ----------
        env      : RepeaterMDP
        episodes : int  – number of MC episodes
        verbose  : bool – if True, print progress every 10 % of episodes

        Returns
        -------
        list[float] – undiscounted total return per episode (for diagnostics)
        """
        returns_history = []

        for ep in range(1, episodes + 1):
            # Generate a full episode using current epsilon-greedy policy
            episode = rollout(env, policy=self._policy, Q=self.Q)
            # episode: list of (state, action, reward) tuples

            # Compute returns backward (first-visit MC update)
            G = 0.0
            visited = set()
            for state, action, r in reversed(episode):
                G = self.gamma * G + r
                if (state, action) not in visited:
                    visited.add((state, action))
                    old_q = self.Q[state][action]
                    self.Q[state][action] = old_q + self.alpha * (G - old_q)

            # Track undiscounted return for monitoring
            undiscounted = sum(r for _, _, r in episode)
            returns_history.append(undiscounted)

            if verbose and ep % max(1, episodes // 10) == 0:
                recent = returns_history[-max(1, episodes // 10):]
                avg = sum(recent) / len(recent)
                print(f"  Episode {ep:>7d}/{episodes}  avg_return={avg:.3f}")

        return returns_history

    # ------------------------------------------------------------------
    # Evaluation / policy extraction
    # ------------------------------------------------------------------

    def greedy_action(self, state) -> str:
        """Return the greedy action for ``state`` under current Q."""
        return GreedyPolicy(self.actions)(state, self.Q)

    def evaluate(self, env, episodes: int = 3000) -> dict:
        """Evaluate the greedy policy (no exploration) over ``episodes`` episodes.

        Parameters
        ----------
        env      : RepeaterMDP
        episodes : int

        Returns
        -------
        dict with keys:
          avg_return        – mean total (undiscounted) return per episode
          success_prob      – fraction of episodes ending in success
          avg_steps         – mean number of steps per episode
          throughput_proxy  – success_prob / avg_steps  (rate-like metric)
        """
        greedy = GreedyPolicy(self.actions)
        total_return = 0.0
        successes = 0
        total_steps = 0

        for _ in range(episodes):
            # Run episode directly so we can inspect the terminal next_state
            state = env.reset()
            done = False
            ep_return = 0.0
            ep_steps = 0
            success = False

            while not done:
                action = greedy(state, self.Q)
                next_state, r, done = env.step(state, action)
                ep_return += r
                ep_steps += 1
                if next_state.done:
                    success = True
                state = next_state

            total_return += ep_return
            total_steps += ep_steps
            if success:
                successes += 1

        avg_return = total_return / episodes
        success_prob = successes / episodes
        avg_steps = total_steps / episodes
        throughput_proxy = success_prob / avg_steps if avg_steps > 0 else 0.0

        return {
            "avg_return": avg_return,
            "success_prob": success_prob,
            "avg_steps": avg_steps,
            "throughput_proxy": throughput_proxy,
        }

    # ------------------------------------------------------------------
    # Persistence helpers
    # ------------------------------------------------------------------

    def q_table_as_plain_dict(self) -> dict:
        """Return Q as a plain (non-defaultdict) dict for serialisation."""
        return {str(k): dict(v) for k, v in self.Q.items()}
