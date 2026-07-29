import os
import random
import time
from datetime import datetime
from dataclasses import dataclass
from typing import Any, cast
import tyro
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as f
from torch.distributions import Independent, Normal
from torch.utils.tensorboard import SummaryWriter
import numpy as np

import gymnasium as gym
from gymnasium.spaces import Discrete, Box
from gymnasium_robotics import mamujoco_v1

from env import MaMuJoCoEnv

'''
Single-file temporary implementation of MAPPO for MaMuJoCo library
Based on Yu. et al. 2022
Includes Tensorboard logging
'''

# stackoverflow.com/questions/57416925/best-practices-for-generating-a-random-seeds-to-seed-pytorch 
def seed_everything(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def linear_init(layer: torch.nn.Linear, std=np.sqrt(2), bias=0.0):
    ''' 
    Initialize linear layer with orthagonal weights and constant bias 
    '''
    with torch.no_grad():
        nn.init.orthogonal_(layer.weight, gain=std)
        nn.init.constant_(layer.bias, val=bias)
    return layer


# ----------- Configure Actor and Critic ----------- # 
class MAPPO(nn.Module):
    def __init__(self, obs_dim, full_obs_dim, action_dim, h_dim):
        super().__init__()
        self.obs_dim = obs_dim
        self.full_obs_dim = full_obs_dim
        self.action_dim = action_dim

        # define actor 
        self.actor = nn.Sequential(
            linear_init(nn.Linear(self.obs_dim, h_dim)),
            nn.Tanh(),
            linear_init(nn.Linear(h_dim, h_dim)),
            nn.Tanh(),
            linear_init(nn.Linear(h_dim, self.action_dim), std=0.01)
        )
        self.log_std = nn.Parameter(torch.zeros(action_dim))

        # define critic
        self.critic = nn.Sequential(
            linear_init(nn.Linear(self.full_obs_dim, h_dim)),
            nn.Tanh(),
            linear_init(nn.Linear(h_dim, h_dim)),
            nn.Tanh(),
            linear_init(nn.Linear(h_dim, 1), std=1.0)
        )

    def get_value(self, x: torch.Tensor):
        # we assume a centralized critic & use full observability
        assert x.size()[-1] == self.full_obs_dim
        return self.critic(x)

    def get_action(self, x: torch.Tensor, action=None):
        # we assume partial observaility with actions 
        assert x.size()[-1] == self.obs_dim
        mu = self.actor(x)  # returns mean of all dimensions
        std = self.log_std.exp()

        dist = Independent(Normal(mu, std), 1)
        if action == None:
            action = dist.sample()
        logprob = dist.log_prob(action)
        entropy = dist.entropy()

        assert action is not None
        return action, logprob, entropy 


# --------- Set up Argument Parser (Tyro) ---------- #
@dataclass
class Args:
    '''
    Defines all hyperparameters and settings used to create enviornment 
    and train the MAPPO agents. Used with Tyro for seamless input.
    '''
    run_name: str                       # name of run for tensorboard logging
    env: str = "HalfCheetah"            # e.g., simple_spread_v3
    capture_video: bool = False         # should video be captured
    device: str = "mps"                 # device to use
    debugging: bool = True              # controls debug logging
    seeding: bool = True                # controls whether to seed the environment
    seed = 42 if seeding else None      # seed for reproducibility (if seeding)

    num_agents: int = 3                 # total number of agents
    num_cycles: int = 3000              # total number of cycles to train
    num_steps: int = 900                # number of experiences each agent explores per env
    num_epochs: int = 10                # number of training iters per cycle
    episode_len: int = 1000             # max length of episode (depending on env)
    actor_batch_size: int = 900         # number of experiences to train per epoch for actor
    critic_batch_size: int = 900        # number of experiences to train per epoch for critic
    h_dim: int = 128                    # size of hidden dimension in MAPPO neural nets

    local_ratio: float = 0.0            # keep all rewards same for all agents
    lr: float = 3e-4                    # learning rate
    gae_lambda: float = 0.95            # gae discount factor
    gamma: float = 0.99                 # reward discount factor 
    beta: float = 1e-3                  # running mean and variance update factor
    clip_eps: float = 0.2               # epsilon used to clip gradient
    norm_eps: float = 1e-6              # epsilon used to normalize return & advantage
    var_clamp_eps: float = 1e-2         # epsilon used to clamp running variance             
    norm_adv: bool = True               # should advantages be normalized (unit gaussian)
    clip_vloss: bool = False            # should value loss be clipped 
    target_kl: float = 0.01             # distance between old and new policy when training

    entropy_coeff: float = 0.01         # coefficient for entropy loss
    vf_coeff: float = 0.5               # (currently unused) coefficient for value loss


 # ---------- Set up Buffers ---------------
class RolloutBuffer:
    '''
    On-policy rollout storage for MAPPO. Holds one rollout of length
    `num_steps` for all `num_agents` agents, with a decentralized
    (per-agent) observation buffer for the actor and a centralized
    joint-observation buffer for the critic.
    '''
    def __init__(
        self, num_steps: int, num_agents: int,
        obs_dim: int, full_obs_dim: int, action_dim: int,
        device: torch.device
    ):
        self.num_steps = num_steps
        self.num_agents = num_agents
        self.device = device

        shape = (num_steps, num_agents)

        # observation buffers
        self.obs = torch.zeros((*shape, obs_dim), device=device)             # actor: per-agent partial obs
        self.joint_obs = torch.zeros((num_steps, full_obs_dim), device=device)  # critic: centralized/global obs

        # action + policy buffers
        self.actions = torch.zeros((*shape, action_dim), device=device)
        self.logprobs = torch.zeros(shape, device=device)

        # env feedback buffers
        self.rewards = torch.zeros(shape, device=device)
        self.terminations = torch.zeros(shape, device=device)
        self.truncations = torch.zeros(shape, device=device)

        # critic + advantage buffers (returns/advantages filled in externally via GAE)
        self.values = torch.zeros(shape, device=device)
        self.advantages = torch.zeros(shape, device=device)
        self.returns = torch.zeros(shape, device=device)

        # bootstrap value of the observation immediately following a given step, only
        # populated where truncations is set (or on the rollout's last step)
        self.next_values = torch.zeros(num_steps, device=device)

        self.episode_return = torch.zeros(num_agents, device=device)
        self.step = 0

    def insert(
        self, obs: torch.Tensor, joint_obs: torch.Tensor,
        actions: torch.Tensor, logprobs: torch.Tensor,
        rewards: torch.Tensor, terminations: torch.Tensor,
        truncations: torch.Tensor, values: torch.Tensor
    ):
        assert self.step < self.num_steps, "rollout buffer is full, call reset() before inserting again"

        self.obs[self.step] = obs
        self.joint_obs[self.step] = joint_obs
        self.actions[self.step] = actions
        self.logprobs[self.step] = logprobs
        self.rewards[self.step] = rewards
        self.terminations[self.step] = terminations
        self.truncations[self.step] = truncations
        self.values[self.step] = values

        self.episode_return += rewards
        self.step += 1

    def set_bootstrap(self, value: torch.Tensor):
        ''' Records the bootstrap value for the step just inserted (see `next_values`) '''
        self.next_values[self.step - 1] = value

    def pop_episode_return(self):
        total = self.episode_return.sum().item()
        self.episode_return.zero_()
        return total

    def get_actor_batches(self, batch_size: int):
        ''' Yields shuffled minibatches of (obs, actions, logprobs, advantages) flattened over steps x agents '''
        obs = self.obs.reshape(-1, self.obs.shape[-1])
        actions = self.actions.reshape(-1, self.actions.shape[-1])
        logprobs = self.logprobs.reshape(-1)
        advantages = self.advantages.reshape(-1)

        idx = torch.randperm(obs.shape[0], device=self.device)
        for start in range(0, obs.shape[0], batch_size):
            batch_idx = idx[start:start + batch_size]
            yield obs[batch_idx], actions[batch_idx], logprobs[batch_idx], advantages[batch_idx]

    def get_critic_batches(self, batch_size: int):
        ''' Yields shuffled minibatches of (joint_obs, returns) flattened over steps x agents '''
        joint_obs = self.joint_obs.reshape(-1, self.joint_obs.shape[-1])
        returns = self.returns.reshape(-1)

        indices = torch.randperm(joint_obs.shape[0], device=self.device)
        for start in range(0, joint_obs.shape[0], batch_size):
            batch_idx = indices[start:start + batch_size]
            yield joint_obs[batch_idx], returns[batch_idx]

    def reset(self):
        ''' Zero all buffers and rewind the write pointer for the next rollout '''
        self.obs.zero_()
        self.joint_obs.zero_()
        self.actions.zero_()
        self.logprobs.zero_()
        self.rewards.zero_()
        self.terminations.zero_()
        self.truncations.zero_()
        self.values.zero_()
        self.advantages.zero_()
        self.returns.zero_()
        self.next_values.zero_()
        self.step = 0


# --------- Model & Enviornment Init -----------
if __name__ == "__main__":
    '''
    Main MAPPO training loop. Inferences from the enviornment, runs
    GAE, then trains for `num_epochs` epochs.
    '''
    args = tyro.cli(Args)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    device = torch.device(device)

    # set up tensorboard statistics
    writer = SummaryWriter(f"runs2/{args.run_name}")

    # for debugging purposes, seed
    if args.seeding and args.seed is not None:
        print("Seeding to seed ", args.seed)
        seed_everything(args.seed)

    # set up parallelized MaMuJoCo enviornment
    mamujoco_env = MaMuJoCoEnv(
        scenario=args.env, show=args.capture_video,
        seed=args.seed if args.seeding else None
    )
    env = mamujoco_env.env

    '''
    Note: this makes *many* simplifying assumptions, e.g., continuous
    action & observation spaces, each agent has the same dimensions for
    action and observation space, etc.
    '''
    agents_list = env.possible_agents
    for agent in agents_list:
        assert isinstance(env.action_space(agent), Box), "action spaces must be continuous (box)"
        assert isinstance(env.observation_space(agent), Box), "observation spaces must be continuous (box)"

    num_agents = len(agents_list)
    obs_dim = int(np.prod(env.observation_space(agents_list[0]).shape))
    action_dim = int(np.prod(env.action_space(agents_list[0]).shape))
    full_obs_dim = int(np.prod(env.state().shape))  # joint/centralized obs = MaMuJoCo global state

    for agent in agents_list[1:]:
        assert obs_dim == int(np.prod(env.observation_space(agent).shape))
        assert action_dim == int(np.prod(env.action_space(agent).shape))

    # create MAPPO agent (shared actor/critic across all agents) and optimizer
    mappo = MAPPO(obs_dim, full_obs_dim, action_dim, args.h_dim).to(device)
    optimizer = torch.optim.Adam(mappo.parameters(), lr=args.lr, eps=1e-5)

    # rollout buffer
    rollout = RolloutBuffer(args.num_steps, num_agents, obs_dim, full_obs_dim, action_dim, device)

    # ------------- Game Logic ------------
    cum_steps = 0
    next_obs, _ = env.reset(seed=args.seed) if args.seeding else env.reset()
    next_obs_t = torch.stack([
        torch.as_tensor(next_obs[agent], dtype=torch.float32, device=device)
        for agent in agents_list
    ])

    last_return = float("nan")
    pbar = tqdm(range(args.num_cycles), desc="Training", unit="cycle")
    for cycle in pbar:
        rollout.reset()

        # -- Experience collection --
        pbar.set_postfix(phase="collecting experience", steps=cum_steps, episodic_return=f"{last_return:.2f}")
        for t in range(args.num_steps):
            cum_steps += 1

            obs_t = next_obs_t  # o_t, per-agent partial obs
            joint_obs_t = torch.as_tensor(env.state(), dtype=torch.float32, device=device)  # centralized/joint obs for critic

            with torch.no_grad():
                actions, logprobs, _ = mappo.get_action(obs_t)  # a_t
                values = mappo.get_value(joint_obs_t.unsqueeze(0)).squeeze(0).expand(num_agents)

            next_obs, rewards, terminations, truncations = mamujoco_env.step(actions)
            next_obs_t = next_obs.to(device=device, dtype=torch.float32)
            rewards = rewards.to(device=device, dtype=torch.float32)
            terminations = terminations.to(device=device, dtype=torch.float32)
            truncations = truncations.to(device=device, dtype=torch.float32)

            # update rollout buffer
            rollout.insert(obs_t, joint_obs_t, actions, logprobs, rewards, terminations, truncations, values)
            episode_done = bool(torch.logical_or(terminations.bool(), truncations.bool()).all())

            # if a truncation or last step, store the would-be next value to be used in GAE
            if (episode_done and not bool(terminations.bool().all())) or t == args.num_steps - 1:
                with torch.no_grad():
                    boundary_joint_obs_t = torch.as_tensor(env.state(), dtype=torch.float32, device=device)
                    bootstrap_value = mappo.get_value(boundary_joint_obs_t.unsqueeze(0)).squeeze()
                rollout.set_bootstrap(bootstrap_value)

            # check if episode is done and log info
            if episode_done:
                last_return = rollout.pop_episode_return()
                writer.add_scalar("charts/episodic_return", last_return, cum_steps)
                next_obs, _ = env.reset()
                next_obs_t = torch.stack([
                    torch.as_tensor(next_obs[agent], dtype=torch.float32, device=device)
                    for agent in agents_list
                ])

        pbar.set_postfix(phase="gae", steps=cum_steps, episodic_return=f"{last_return:.2f}")

        # -- Bootstrap / calculate GAE --
        # rollout.rewards, rollout.values, rollout.terminations, rollout.truncations,
        # and rollout.next_values are all populated and ready for GAE here.

        

