#!/usr/bin/env python3
"""Entry point for training runs.

Usage:
    python scripts/train.py
    python scripts/train.py --config-name=default
"""

from __future__ import annotations

import sys
from pathlib import Path

# Make src importable when running as script
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import hydra
from omegaconf import DictConfig, OmegaConf
from rich import print as rprint


@hydra.main(version_base=None, config_path="../configs", config_name="default")
def main(cfg: DictConfig) -> None:
    rprint("[bold green]deep-robotics training[/bold green]")
    rprint(OmegaConf.to_yaml(cfg))

    # TODO: build env from cfg.env
    # TODO: build policy from cfg.policy
    # TODO: build trainer from cfg.trainer
    # TODO: trainer.train()

    rprint("[yellow]Scaffold is ready. Wire the pieces and start training.[/yellow]")
    rprint("Next concrete step: implement a minimal PPO loop on a continuous control env.")


if __name__ == "__main__":
    main()
