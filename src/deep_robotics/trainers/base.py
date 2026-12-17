"""Base trainer interface.

Concrete trainers (PPO, SAC, BC, ACT, ...) inherit from this.
Keeps the training loop contract explicit.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import torch
from omegaconf import DictConfig


class BaseTrainer(ABC):
    def __init__(self, cfg: DictConfig, device: torch.device | None = None):
        self.cfg = cfg
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.step_count = 0

    @abstractmethod
    def train(self) -> None:
        """Run the full training loop."""
        ...

    @abstractmethod
    def save(self, path: Path) -> None:
        """Persist model + optimizer state."""
        ...

    @abstractmethod
    def load(self, path: Path) -> None:
        """Restore from checkpoint."""
        ...

    def log(self, metrics: dict[str, Any]) -> None:
        """Hook for wandb / tensorboard / print. Override as needed."""
        # Default: just print the important numbers
        interesting = {k: v for k, v in metrics.items() if not k.startswith("_")}
        if interesting:
            print(f"[step {self.step_count}] {interesting}")
