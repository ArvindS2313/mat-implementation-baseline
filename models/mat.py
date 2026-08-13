import torch
import torch.nn as nn
from torch.distributions import Independent, Normal
from models.transformer import Encoder, Decoder


# --------- MAT Model ----------
class MAT(nn.Module):
    '''
    A full MAT model consisting of an encoder and decoder.
    '''
    def __init__(
        self, obs_dims: list[int],
        n_agents: int,
        act_dim: int,
        n_embd: int,
        n_head: int,
        n_layer: int
    ):
        super().__init__()
        assert len(obs_dims) == n_agents, f"Expected {n_agents} observation dimensions, got {len(obs_dims)}"
        self.n_agents = n_agents
        self.act_dim = act_dim
        self.encoder = Encoder(n_agents, n_embd, n_head, n_layer, obs_dims)
        self.decoder = Decoder(act_dim, n_agents, n_embd, n_head, n_layer)

    @torch.no_grad()
    def act(self, obs_list: list[torch.Tensor], perm: torch.Tensor):
        device = obs_list[0].device
        assert len(obs_list) == self.n_agents, f"Expected {self.n_agents} agents, got {len(obs_list)}"
        B = obs_list[0].shape[0]

        # get observations and values from encoder
        o_hat, values = self.encoder(obs_list)

        # permute observation
        o_hat = o_hat[:, perm]

        logps = []
        act = torch.zeros(B, 1, self.act_dim + 1)   # start with T=1
        act[:, 0, 0] = 1

        for i in range(self.n_agents):
            mus = self.decoder(act, o_hat)  # (B, T, act_dim)
            dist = Independent(Normal(mus, self.decoder.log_std.exp()), 1)
            action = dist.sample()   # (B, T, act_dim)
            logprob = dist.log_prob(action)  # (B, T)

            # concatenate actions and logprobs
            last_act = torch.cat([torch.zeros((B, 1, 1)), action[:, -1:, :]], dim=-1)  # (B, 1, act_dim+1)
            last_logp = logprob[:, -1]  # (B, )
            act = torch.cat([act, last_act], dim=1)
            logps.append(last_logp)

        act = act[:, 1:, 1:]  # (B, T=n_agents, act_dim)
        inv = torch.argsort(perm)
        return act[:, inv], torch.stack(logps, dim=1)[:, inv], values

    def evaluate(self, obs_list, actions, perm):
        device = obs_list[0].device
        assert len(obs_list) == self.n_agents, f"Expected {self.n_agents} agents, got {len(obs_list)}"
        B = obs_list[0].shape[0]

        # get observations and values from encoder
        o_hat, values = self.encoder(obs_list)

        # permute observation and action
        o_hat = o_hat[:, perm]
        actions = actions[:, perm]

        # build shifted actions
        shifted = actions[:, :-1, :]
        act = torch.cat([torch.zeros(B, self.n_agents - 1, 1), shifted], dim=-1)
        start = torch.zeros(B, 1, self.act_dim + 1)
        start[:, 0, 0] = 1
        act = torch.cat([start, act], dim=1)

        mus = self.decoder(act, o_hat)
        dist = Independent(Normal(mus, self.decoder.log_std.exp()), 1)
        new_logprobs = dist.log_prob(actions)
        new_entropies = dist.entropy()

        inv = torch.argsort(perm)
        return new_logprobs[:, inv], new_entropies[:, inv], values
