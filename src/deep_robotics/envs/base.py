"""Base interface for robotics environments.

Real robots (and good sims) give you:
- proprioception (joint positions, velocities, end-effector pose, forces)
- vision (RGB / depth / both)
- sometimes tactile / force-torque

This base class forces you to think about that contract early.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class BaseRobotEnv(gym.Env, ABC):
    """Minimal contract for a robot training environment."""

    metadata = {"render_modes": ["rgb_array", "human"]}

    def __init__(self, render_mode: str | None = None):
        super().__init__()
        self.render_mode = render_mode

        # Subclasses must define these
        self.observation_space: spaces.Space
        self.action_space: spaces.Space

    @abstractmethod
    def reset(
        self, *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """Return observation dict with at least 'proprio' and optionally 'image'."""
        ...

    @abstractmethod
    def step(
        self, action: np.ndarray
    ) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        """Standard gymnasium step. Observation is a dict."""
        ...

    def get_proprio(self) -> np.ndarray:
        """Current proprioceptive state. Override for clarity."""
        raise NotImplementedError

    def get_image(self) -> np.ndarray | None:
        """Current camera image (H, W, C) or None."""
        return None
