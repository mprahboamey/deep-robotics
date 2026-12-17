# deep-robotics

**Build the brain that moves metal.**

Scaffold for deep robotics training focused on physically intelligent systems:
- Vision + proprioception policies
- Reinforcement learning (PPO/SAC) and imitation learning (BC / ACT-style)
- Sim-to-real hooks (stubs for Isaac Lab, MuJoCo, custom)
- Config-driven experiments
- Logging that doesn't waste your time

This is not a finished framework. It is a clean, opinionated starting point so you can stop staring at empty folders and start training.

## Philosophy

Most robotics codebases are either:
1. Academic spaghetti that only the original PhD can run, or
2. Over-engineered "frameworks" that take 3 weeks to configure before you see a single reward curve.

This one tries to be neither. You should be able to:
- Swap the environment
- Swap the policy architecture
- Swap the trainer (RL vs IL)
- Run something real in under an hour of setup

If it feels too clean, good. Complexity should come from the problem, not the scaffolding.

## Structure

```
deep-robotics/
├── configs/               # Hydra-style or plain YAML configs
├── src/deep_robotics/
│   ├── envs/              # Environment wrappers & interfaces
│   ├── models/            # Policy networks (vision + proprio)
│   ├── trainers/          # RL / IL training loops
│   ├── data/              # Demo loading, replay buffers
│   └── utils/             # Logging, metrics, seeding
├── scripts/               # train.py, eval.py, collect_demos.py
├── tests/
├── pyproject.toml
└── README.md
```

## Quick start (once you fill in the meat)

```bash
# create env
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# train (example)
python scripts/train.py --config configs/default.yaml
```

## Roadmap (brutal version)

- [x] Repo + structure + config skeleton
- [ ] Minimal working PPO on a simple continuous control env
- [ ] Vision encoder (ResNet / ViT / custom) + proprio fusion
- [ ] Imitation learning baseline (behavior cloning)
- [ ] Demo collection + dataset format
- [ ] Isaac Lab / MuJoCo environment adapters
- [ ] Domain randomization + sim-to-real checklist
- [ ] Multi-task / multi-embodiment experiments

## Why this exists

Because the future of robotics is not going to be written by people who spend six months arguing about config systems.  
It will be written by people who ship working policies that survive contact with the real world.

Star it. Fork it. Break it. Make the robot move.

---

*Physically intelligent systems. Optical attention was step one. This is the body.*
