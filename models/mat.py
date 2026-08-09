from typing import cast 
import torch
import torch.nn as nn
import torch.nn.functional as f
from torch.distributions import Independent, Normal


# ---------- Transformer Helper Classes ----------
class SelfAttention(nn.Module):
    '''A self-attention layer with multiple heads'''
    def __init__(self, n_agents: int, n_embd: int, n_head: int, mask: bool = True):
        super().__init__()
        self.n_agents = n_agents
        self.n_embd = n_embd
        self.n_head = n_head
        self.head_size = n_embd // n_head

        # if decoder, mask future weights
        self.mask = mask
        if self.mask:
            self.register_buffer(
                "mask_tensor",
                torch.tril(torch.ones((n_agents, n_agents), dtype=torch.bool)),
            )

        # define key, query, value
        self.key = nn.Linear(n_embd, n_embd)
        self.query = nn.Linear(n_embd, n_embd)
        self.value = nn.Linear(n_embd, n_embd)
        self.proj = nn.Linear(n_embd, n_embd)

    def forward(self, x: torch.Tensor):
        B, T, C = x.shape
        assert C == self.n_embd, f"Expected C={self.n_embd}, got {C}"

        k = self.key(x).view(B, T, self.n_head, self.head_size).transpose(1, 2) # (B, n_head, T, head_size)
        q = self.query(x).view(B, T, self.n_head, self.head_size).transpose(1, 2) # (B, n_head, T, head_size)

        affin = torch.matmul(q, k.transpose(-2, -1)) * (self.head_size ** -0.5) # (B, n_head, T, T)
        if self.mask:
            mask_tensor = cast(torch.Tensor, self.mask_tensor)
            affin = affin.masked_fill(~mask_tensor[None, None, :T, :T], float("-inf"))
            affin = f.softmax(affin, dim=-1)

        v = self.value(x).view(B, T, self.n_head, self.head_size).transpose(1, 2) # (B, n_head, T, head_size)
        out = torch.matmul(affin, v).transpose(1, 2).reshape(B, T, C) # (B, T, n_head, head_size) -> (B, T, C)
        out = self.proj(out)
        return out


class CrossAttention(nn.Module):
    '''A cross-attention layer with multiple heads'''
    def __init__(self, n_embd: int, n_head: int):
        super().__init__()
        self.n_embd = n_embd
        self.n_head = n_head
        self.head_size = n_embd // n_head

        self.key = nn.Linear(n_embd, n_embd)
        self.query = nn.Linear(n_embd, n_embd)
        self.value = nn.Linear(n_embd, n_embd)
        self.proj = nn.Linear(n_embd, n_embd)

    def forward(self, x: torch.Tensor, context: torch.Tensor):
        B, T, C = x.shape
        assert C == self.n_embd, f"Expected C={self.n_embd}, got {C}"

        k = self.key(context).view(B, -1, self.n_head, self.head_size).transpose(1, 2) # (B, n_head, T_context, head_size)
        q = self.query(x).view(B, T, self.n_head, self.head_size).transpose(1, 2) # (B, n_head, T_query, head_size)

        affin = torch.matmul(q, k.transpose(-2, -1)) * (self.head_size ** -0.5) # (B, n_head, T_query, T_context)
        affin = f.softmax(affin, dim=-1)

        v = self.value(context).view(B, -1, self.n_head, self.head_size).transpose(1, 2) # (B, n_head, T_context, head_size)
        out = torch.matmul(affin, v).transpose(1, 2).reshape(B, T, C) # (B, T_query, n_head, head_size) -> (B, T_query, C)
        out = self.proj(out)
        return out


class FeedForward(nn.Module):
    def __init__(self, n_embd: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
        )

    def forward(self, x: torch.Tensor):
        return self.net(x)


class SelfAttentionBlock(nn.Module):
    '''
    Transformer block consisting of a self-attention layer followed 
    by a feedforward layer, with residual connections and layer normalization
    '''
    def __init__(self, n_agents: int, n_embd: int, n_head: int, mask: bool = True):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)
        self.attn = SelfAttention(n_agents, n_embd, n_head, mask)
        self.ffwd = FeedForward(n_embd)

    def forward(self, x: torch.Tensor):
        x = x + self.attn(self.ln1(x))  # resid. connection
        x = x + self.ffwd(self.ln2(x))
        return x


class CrossAttentionBlock(nn.Module):
    '''
    Transformer block consisting of a cross-attention layer followed 
    by a feedforward layer, with residual connections and layer normalization
    '''
    def __init__(self, n_embd: int, n_head: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)
        self.attn = CrossAttention(n_embd, n_head)
        self.ffwd = FeedForward(n_embd)

    def forward(self, x: torch.Tensor, context: torch.Tensor):
        x = x + self.attn(self.ln1(x), context)
        x = x + self.ffwd(self.ln2(x))
        return x


# --------- Transformer Encoder ----------
class Encoder(nn.Module):
    def __init__(self, n_agents: int, n_embd: int, n_head: int, n_layer: int, obs_dims: list):
        super().__init__()
        self.obs_dims = obs_dims # observation dimensions for each agent
        self.obs_encoders = nn.ModuleList([
            nn.Sequential(
                nn.Linear(obs_dims[i], n_embd),
                nn.LayerNorm(n_embd),
                nn.GELU()
            ) for i in range(len(obs_dims))
        ])
        self.blocks = nn.Sequential(
            *[SelfAttentionBlock(n_agents, n_embd, n_head, mask=False) for _ in range(n_layer)]
        )
        self.ln_f = nn.LayerNorm(n_embd)

        # value (critic) head
        self.head = nn.Sequential(
            nn.Linear(n_embd, n_embd),
            nn.GELU(),
            nn.Linear(n_embd, 1)
        )

    def forward(self, obs: list):
        # obs = list of tensors, each of shape (B, obs_dim_i)
        assert len(obs) == len(self.obs_dims), f"Expected {len(self.obs_dims)} observations, got {len(obs)}"

        x = torch.stack([self.obs_encoders[i](obs[i]) for i in range(len(obs))], dim=1) # (B, T, n_embd)
        x = self.blocks(x)
        x = self.ln_f(x)  # (B, T, n_embd)

        values = self.head(x) # (B, T, 1)
        return x, values.squeeze(-1) # (B, T, n_embd), (B, T)


class Decoder(nn.Module):
    def __init__(self, act_dim: int, n_agents: int, n_embd: int, n_head: int, n_layer: int):
        super().__init__()
        self.act_dim = act_dim
        # we use act_dim + 1 to represent position for start token
        self.act_encoder = nn.Sequential(
            nn.Linear(self.act_dim + 1, n_embd),
            nn.GELU()
        )
        self.blocks = nn.Sequential(*[
            nn.Sequential(
                SelfAttentionBlock(n_agents, n_embd, n_head, mask=True),
                CrossAttentionBlock(n_embd, n_head)
            ) for _ in range(n_layer)
        ])
        self.ln_f = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, self.act_dim)

        # we pass std as learnable parameter rather than a network output
        self.log_std = nn.Parameter(torch.zeros(self.act_dim))

    def forward(self, x: torch.Tensor, context: torch.Tensor):
        x = self.act_encoder(x) # (B, T, n_embd)
        x = self.blocks(x, context) # (B, T, n_embd)
        x = self.ln_f(x) # (B, T, n_embd)
        logits = self.head(x) # (B, T, act_dim)
        return logits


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
