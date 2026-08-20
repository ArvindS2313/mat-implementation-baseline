import torch

def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    next_values: torch.Tensor,
    terminations: torch.Tensor,
    truncations: torch.Tensor,
    dones: torch.Tensor,
    gamma: float,
    gae_lambda: float,
) -> tuple[torch.Tensor, torch.Tensor]:

    num_steps = rewards.shape[0]
    advantages = torch.zeros_like(rewards)

    gae = 0
    for t in reversed(range(num_steps)):
        if terminations[t].bool().all():
            # if episode is terminated, no bootstrapping
            next_value = 0
        elif truncations[t].bool().all() or t == num_steps - 1:
            # if episode is truncated, use the bootstrapped value
            next_value = next_values[t]
        else:
            next_value = values[t + 1]

        pred_value = rewards[t] + gamma * next_value
        delta = pred_value - values[t]

        episode_done = dones[t].bool().all().int()
        gae = delta + gamma * gae_lambda * (1 - episode_done) * gae
        advantages[t] = gae

    returns = advantages + values
    return advantages, returns