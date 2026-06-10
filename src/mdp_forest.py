from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

ActionPolicy = Callable[[int, np.random.Generator], int]


@dataclass
class Episode:
    """Single trajectory generated from the forest tree MDP."""

    states: list[int]
    rewards: list[float]
    actions: list[int]


@dataclass
class ForestTreeMDP:
    """Simple episodic random-walk style forest tree MDP.

    Non-terminal states: 1, 2, 3
    Terminal states: 0 (left), 4 (right)
    Start state: 1
    """

    left_terminal_state: int = 0
    right_terminal_state: int = 4
    start_state: int = 1
    gamma: float = 1.0
    right_terminal_reward: float = 2.0

    def is_terminal(self, state: int) -> bool:
        return state in (self.left_terminal_state, self.right_terminal_state)

    def random_policy(self, _state: int, rng: np.random.Generator) -> int:
        """Given policy pi: move left or right with equal probability."""
        return -1 if rng.random() < 0.5 else 1

    def step(self, state: int, action: int) -> tuple[int, float, bool]:
        if action not in (-1, 1):
            raise ValueError("Action must be -1 (left) or 1 (right).")

        next_state = state + action
        if next_state == self.left_terminal_state:
            return next_state, 0.0, True
        if next_state == self.right_terminal_state:
            return next_state, self.right_terminal_reward, True
        return next_state, 0.0, False

    def rollout(
        self,
        policy: Optional[ActionPolicy] = None,
        rng: Optional[np.random.Generator] = None,
        max_steps: int = 1000,
    ) -> Episode:
        """Generate one episode following the provided policy."""
        if rng is None:
            rng = np.random.default_rng()
        if policy is None:
            policy = self.random_policy

        states = [self.start_state]
        rewards: list[float] = []
        actions: list[int] = []

        state = self.start_state
        for _ in range(max_steps):
            if self.is_terminal(state):
                break

            action = policy(state, rng)
            next_state, reward, done = self.step(state, action)

            actions.append(action)
            rewards.append(reward)
            states.append(next_state)
            state = next_state

            if done:
                break

        return Episode(states=states, rewards=rewards, actions=actions)
