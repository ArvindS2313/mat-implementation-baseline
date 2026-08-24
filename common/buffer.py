import torch

class RolloutBuffer:
    '''
    Base on-policy rollout storage shared by MAPPO and MAT.
    '''
    def __init__(
        self, num_steps: int,
        num_agents: int,
        action_dim: int,
        device: torch.device
    ):
        self.num_steps = num_steps
        self.num_agents = num_agents
        self.device = device

        shape = (num_steps, num_agents)
        self.shape = shape

        # action + policy buffers
        self.actions = torch.zeros((*shape, action_dim), device=device)
        self.logprobs = torch.zeros(shape, device=device)

        # env feedback buffers
        self.rewards = torch.zeros(shape, device=device)
        self.terminations = torch.zeros(shape, device=device)
        self.truncations = torch.zeros(shape, device=device)
        self.dones = torch.zeros(shape, device=device)

        # critic + advantage buffers (returns/advantages filled in externally via GAE)
        self.values = torch.zeros(shape, device=device)
        self.advantages = torch.zeros(shape, device=device)
        self.returns = torch.zeros(shape, device=device)

        self.episode_return = torch.zeros(num_agents, device=device)
        self.step = 0

    def insert(
        self, actions: torch.Tensor, logprobs: torch.Tensor,
        rewards: torch.Tensor, terminations: torch.Tensor,
        truncations: torch.Tensor, values: torch.Tensor
    ):
        assert self.step < self.num_steps, "rollout buffer is full, call reset() before inserting again"

        self.actions[self.step] = actions
        self.logprobs[self.step] = logprobs
        self.rewards[self.step] = rewards
        self.terminations[self.step] = terminations
        self.truncations[self.step] = truncations
        self.dones[self.step] = torch.logical_or(terminations, truncations)
        self.values[self.step] = values

        self.episode_return += rewards
        self.step += 1

    def pop_episode_return(self):
        total = self.episode_return.sum().item()
        self.episode_return.zero_()
        return total

    def reset(self):
        ''' Zero all buffers and rewind the write pointer for the next rollout '''
        self.actions.zero_()
        self.logprobs.zero_()
        self.rewards.zero_()
        self.terminations.zero_()
        self.truncations.zero_()
        self.values.zero_()
        self.advantages.zero_()
        self.returns.zero_()
        self.step = 0

class MAPPORolloutBuffer(RolloutBuffer):
    '''
    On-policy rollout storage for MAPPO. Adds a decentralized (per-agent)
    observation buffer for the actor and a centralized joint-observation
    buffer for the critic on top of the shared `RolloutBuffer` fields.
    '''
    def __init__(
        self, num_steps: int, num_agents: int,
        obs_dim: int, full_obs_dim: int, action_dim: int,
        device: torch.device
    ):
        super().__init__(num_steps, num_agents, action_dim, device)

        # observation buffers
        self.obs = torch.zeros((num_steps, num_agents, obs_dim), device=device)    # actor: per-agent partial obs
        self.joint_obs = torch.zeros((num_steps, full_obs_dim), device=device)     # critic: centralized/global obs

        # bootstrap value + raw per-agent obs of the observation immediately following a
        # given step, only populated where truncations is set (or on the rollout's last step)
        self.next_values = torch.zeros(num_steps, device=device)
        self.next_obs = torch.zeros((num_steps, num_agents, obs_dim), device=device)

    def insert(
        self, actions: torch.Tensor, logprobs: torch.Tensor,
        rewards: torch.Tensor, terminations: torch.Tensor,
        truncations: torch.Tensor, values: torch.Tensor,
        obs: torch.Tensor | None = None, joint_obs: torch.Tensor | None = None
    ):
        assert obs is not None and joint_obs is not None, "obs and joint_obs are required"
        self.obs[self.step] = obs
        self.joint_obs[self.step] = joint_obs
        super().insert(actions, logprobs, rewards, terminations, truncations, values)

    def set_bootstrap(self, value: torch.Tensor, obs: torch.Tensor):
        ''' Records the bootstrap value + obs for the step just inserted (see `next_values`/`next_obs`) '''
        self.next_values[self.step - 1] = value
        self.next_obs[self.step - 1] = obs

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
        ''' Yields shuffled minibatches of (joint_obs, returns) flattened over steps, averaging returns across agents '''
        joint_obs = self.joint_obs.reshape(-1, self.joint_obs.shape[-1])
        returns = self.returns.mean(dim=-1)

        indices = torch.randperm(joint_obs.shape[0], device=self.device)
        for start in range(0, joint_obs.shape[0], batch_size):
            batch_idx = indices[start:start + batch_size]
            yield joint_obs[batch_idx], returns[batch_idx]

    def reset(self):
        self.obs.zero_()
        self.joint_obs.zero_()
        self.next_values.zero_()
        self.next_obs.zero_()
        super().reset()


class MATRolloutBuffer(RolloutBuffer):
    '''
    On-policy rollout storage for MAT. Adds a per-agent observation 
    buffer on top of the shared `RolloutBuffer` fields.
    '''
    def __init__(
        self, num_steps: int, num_agents: int,
        obs_dims: list[int], action_dim: int,
        device: torch.device
    ):
        super().__init__(num_steps, num_agents, action_dim, device)
        assert len(obs_dims) == num_agents, f"Expected {num_agents} observation dimensions, got {len(obs_dims)}"

        # per-agent observation buffers (obs_dims may differ across agents)
        # unlike MAPPO, we can directly store obs with unequal obs_dims
        self.obs = [torch.zeros((num_steps, obs_dim), device=device) for obs_dim in obs_dims]

        # bootstrap value + raw per-agent obs of the observation immediately following a
        # given step, only populated where truncations is set (or on the rollout's last step)
        self.next_values = torch.zeros(num_steps, device=device)
        self.next_obs = [torch.zeros((num_steps, obs_dim), device=device) for obs_dim in obs_dims]

    def insert(
        self, actions: torch.Tensor, logprobs: torch.Tensor,
        rewards: torch.Tensor, terminations: torch.Tensor,
        truncations: torch.Tensor, values: torch.Tensor,
        obs: list[torch.Tensor] | None = None
    ):
        assert obs is not None, "obs is required"
        assert len(obs) == self.num_agents, f"Expected {self.num_agents} observations, got {len(obs)}"
        # for NOW, perform a santity check of B=1 (so no parallel envs)
        for i in obs:
            assert obs[i].shape[0] == 1, f"Expected a batch size of 1, got {obs[i].shape[0]}"

        # each obs[i] has shape (B=1, obs_dim[i])
        for i in range(self.num_agents):
            self.obs[i][self.step] = obs[i][0]
        super().insert(actions, logprobs, rewards, terminations, truncations, values)

    def set_bootstrap(self, value: torch.Tensor, obs: list[torch.Tensor]):
        ''' Records the bootstrap value + obs for the step just inserted (see `next_values`/`next_obs`) '''
        assert len(obs) == self.num_agents, f"Expected {self.num_agents} observations, got {len(obs)}"
        self.next_values[self.step - 1] = value
        for i in range(self.num_agents):
            self.next_obs[i][self.step - 1] = obs[i]

    def get_batches(self, batch_size: int):
        obs = [o.reshape(-1, o.shape[-1]) for o in self.obs]
        actions = self.actions.reshape(-1, self.actions.shape[-1])
        logprobs = self.logprobs.reshape(-1)
        advantages = self.advantages.reshape(-1)
        returns = self.returns.mean(dim=-1)

        idx = torch.randperm(actions.shape[0], device=self.device)
        for start in range(0, actions.shape[0], batch_size):
            batch_idx = idx[start:start + batch_size]
            obs_idx = [o[batch_idx] for o in obs]
            yield obs_idx, actions[batch_idx], logprobs[batch_idx], advantages[batch_idx], returns[batch_idx]

    def reset(self):
        for obs_i in self.obs:
            obs_i.zero_()
        self.next_values.zero_()
        for obs_i in self.next_obs:
            obs_i.zero_()
        super().reset()
