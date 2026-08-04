# mat-mamujoco

A from-scratch implementation of the **Multi-Agent Transformer (MAT)** ([Wen et al., 2022](https://arxiv.org/abs/2205.14953)) for continuous-control multi-agent RL, evaluated on **MaMuJoCo**. MAT frames multi-agent policy optimization as sequence modeling: a shared encoder-decoder transformer decodes each agent's action conditioned on the actions already decoded for prior agents, giving CTDE-style coordination with a monotonic improvement guarantee.

The transformer itself isn't implemented yet. What's here now is a working **MAPPO baseline** it'll be benchmarked against.

## MAPPO baseline

Shared MLP actor (local obs & one-hot agent ID -> diagonal Gaussian action), single centralized MLP critic (global MaMuJoCo state → value), clipped-surrogate PPO updates with GAE(λ), running obs/state normalization, and an approx-KL early stop per cycle.

- [`common/env.py`](common/env.py) — MaMuJoCo (`gymnasium_robotics.mamujoco_v1`) wrapper
- [`common/buffer.py`](common/buffer.py) — rollout storage + GAE
- [`models/mappo.py`](models/mappo.py) — actor/critic networks
- [`algos/mappo.py`](algos/mappo.py) — `MAPPOTrainer`: rollout collection + PPO update loop
- [`configs/mappo.py`](configs/mappo.py) — hyperparameters ([tyro](https://github.com/brentyi/tyro) CLI)
- [`train.py`](train.py) — entry point

## Usage

```bash
python train.py --env HalfCheetah --agent-conf 2x3
```

Run `python train.py --help` for the full hyperparameter list. Logs go to TensorBoard under `tests/runs/`.

## Requirements

Python 3.13, PyTorch, `gymnasium` + `gymnasium_robotics`, `tyro`, `tensorboard`, `tqdm`, `numpy`.

## AI Assistance

All foundational code in the repo was written manually. AI coding assistance was used to help with some of 
the more repetitive or boilerplate code and also to help organize into different modules.