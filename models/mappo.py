from typing import cast

import torch
import torch.nn as nn
import torch.nn.functional as f
from torch.distributions import Independent, Normal

from common.normalizers import RunningMeanStd
from common.utils import linear_init


# ----------- Configure Actor and Critic ----------- #
class MAPPO(nn.Module):
    def __init__(
        self, num_agents: int,
        obs_dims: list,
        full_obs_dim: int,
        action_dims: list,
        h_dim: int
    ):
        super().__init__()
        self.num_agents = num_agents
        self.obs_dims = obs_dims
        self.full_obs_dim = full_obs_dim
        self.action_dims = action_dims
        self.max_obs_dim = max(self.obs_dims) + self.num_agents  # add one-hot encoding of agent ID to obs)

        # define actor
        self.actor = nn.Sequential(
            linear_init(nn.Linear(self.max_obs_dim, h_dim)),
            nn.Tanh(),
            linear_init(nn.Linear(h_dim, h_dim)),
            nn.Tanh(),
            linear_init(nn.Linear(h_dim, self.action_dims[0]), std=0.01)
        )
        self.log_std = nn.Parameter(torch.zeros(self.action_dims[0]))

        # define critic
        self.critic = nn.Sequential(
            linear_init(nn.Linear(self.full_obs_dim, h_dim)),
            nn.Tanh(),
            linear_init(nn.Linear(h_dim, h_dim)),
            nn.Tanh(),
            linear_init(nn.Linear(h_dim, 1), std=1.0)
        )

        # define observation normalizers
        self.obs_rms = nn.ModuleList([RunningMeanStd(shape=(obs_dim,)) for obs_dim in self.obs_dims])
        self.state_rms = RunningMeanStd(shape=(self.full_obs_dim,))

    def build_joint_obs(self, joint_obs, update=True):
        assert joint_obs.shape[-1] == self.full_obs_dim, "improper joint obs dimension"
        if update:
            self.state_rms.update_rms(joint_obs.unsqueeze(0))
        joint_obs = self.state_rms.normalize(joint_obs)
        return joint_obs

    def build_obs(self, obs, update=True):
        assert len(obs) == self.num_agents, "improper batch dimension"

        padded = []
        for i in range(self.num_agents):
            agent_obs = obs[i]
            obs_rms_i = cast(RunningMeanStd, self.obs_rms[i])
            if update:
                obs_rms_i.update_rms(agent_obs.unsqueeze(0))
            agent_obs = obs_rms_i.normalize(agent_obs)

            pad = torch.zeros(max(self.obs_dims) - self.obs_dims[i], device=agent_obs.device)
            onehot = f.one_hot(torch.tensor(i), self.num_agents).to(dtype=torch.float32, device=agent_obs.device)
            padded.append(torch.cat([agent_obs, pad, onehot]))

        return torch.stack(padded)

    def get_value(self, x: torch.Tensor):
        # we assume a centralized critic & use full observability
        assert x.size()[-1] == self.full_obs_dim
        return self.critic(x)

    def get_action(self, x: torch.Tensor, action=None):
        # we assume partial observaility with actions
        assert x.size()[-1] == self.max_obs_dim
        mu = self.actor(x)  # returns mean of all dimensions
        std = self.log_std.exp()

        dist = Independent(Normal(mu, std), 1)
        if action is None:
            action = dist.sample()
        logprob = dist.log_prob(action)
        entropy = dist.entropy()

        assert action is not None
        return action, logprob, entropy