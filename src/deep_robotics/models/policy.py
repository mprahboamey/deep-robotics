"""Policy networks for robotics.

Start simple. Add complexity only when the simple thing fails.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
from torch import Tensor


def mlp(in_dim: int, hidden_dims: Sequence[int], out_dim: int, activation: str = "relu") -> nn.Sequential:
    act = {"relu": nn.ReLU, "tanh": nn.Tanh, "elu": nn.ELU}[activation]
    layers: list[nn.Module] = []
    prev = in_dim
    for h in hidden_dims:
        layers += [nn.Linear(prev, h), act()]
        prev = h
    layers.append(nn.Linear(prev, out_dim))
    return nn.Sequential(*layers)


class MLPPolicy(nn.Module):
    """Classic continuous control policy. Mean + log_std."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dims: Sequence[int] = (256, 256),
        activation: str = "relu",
        log_std_init: float = -0.5,
    ):
        super().__init__()
        self.mean_net = mlp(obs_dim, hidden_dims, action_dim, activation)
        self.log_std = nn.Parameter(torch.ones(action_dim) * log_std_init)

    def forward(self, obs: Tensor) -> tuple[Tensor, Tensor]:
        mean = self.mean_net(obs)
        log_std = self.log_std.expand_as(mean)
        return mean, log_std

    def act(self, obs: Tensor, deterministic: bool = False) -> Tensor:
        mean, log_std = self.forward(obs)
        if deterministic:
            return mean
        std = log_std.exp()
        return mean + std * torch.randn_like(std)


class VisionProprioPolicy(nn.Module):
    """Fuse image features + proprioception → action distribution.

    This is the shape you actually want for real robots.
    Backbone is deliberately simple so you can replace it later.
    """

    def __init__(
        self,
        proprio_dim: int,
        action_dim: int,
        image_shape: tuple[int, int, int] = (3, 128, 128),  # C, H, W
        hidden_dims: Sequence[int] = (256, 256),
        activation: str = "relu",
        log_std_init: float = -0.5,
    ):
        super().__init__()
        c, h, w = image_shape

        # Tiny CNN — replace with ResNet/ViT when data justifies it
        self.vision = nn.Sequential(
            nn.Conv2d(c, 32, 8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=1),
            nn.ReLU(),
            nn.Flatten(),
        )

        # Infer feature dim with a dummy pass
        with torch.no_grad():
            dummy = torch.zeros(1, c, h, w)
            vision_dim = self.vision(dummy).shape[-1]

        fused_dim = vision_dim + proprio_dim
        self.mean_net = mlp(fused_dim, hidden_dims, action_dim, activation)
        self.log_std = nn.Parameter(torch.ones(action_dim) * log_std_init)

    def forward(self, image: Tensor, proprio: Tensor) -> tuple[Tensor, Tensor]:
        v = self.vision(image)
        x = torch.cat([v, proprio], dim=-1)
        mean = self.mean_net(x)
        log_std = self.log_std.expand_as(mean)
        return mean, log_std

    def act(
        self,
        image: Tensor,
        proprio: Tensor,
        deterministic: bool = False,
    ) -> Tensor:
        mean, log_std = self.forward(image, proprio)
        if deterministic:
            return mean
        std = log_std.exp()
        return mean + std * torch.randn_like(std)
