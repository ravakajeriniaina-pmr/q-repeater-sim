"""
mdp package
===========
Defines every building block of the Markov Decision Process (MDP) used
to model a quantum repeater with memory cut-off:

  state        – RepeaterState dataclass
  actions      – action constants and helpers
  transition   – pure stochastic transition function (separate from env)
  reward       – reward function
  environment  – RepeaterMDP: the interactive RL environment
  policy       – deterministic / epsilon-greedy policy wrappers
"""
