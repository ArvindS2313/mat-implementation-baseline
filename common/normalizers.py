from typing import cast
import torch
import torch.nn as nn

# ----------- Util class: Running mean and std. dev. ---------- #
class RunningMeanStd(nn.Module):
    def __init__(self, shape, eps=1e-4):
        super().__init__()
        self.shape = shape
        self.register_buffer("mean", torch.zeros(shape))
        self.register_buffer("var", torch.ones(shape))
        self.register_buffer("count", torch.tensor(eps))

    @torch.no_grad()
    def update_rms(self, x: torch.Tensor):
        batch_mean = x.mean(dim=0)
        batch_var = x.var(dim=0, unbiased=False)
        num_batches = x.shape[0]

        # perform Chan's update...
        mean = cast(torch.Tensor, self.mean)
        var = cast(torch.Tensor, self.var)
        count = cast(torch.Tensor, self.count)

        delta = batch_mean - mean
        total_count = count + num_batches

        new_mean = mean + delta * num_batches / total_count
        m_a = var * count
        m_b = batch_var * num_batches
        m2 = m_a + m_b + delta.pow(2) * count * num_batches / total_count
        new_var = m2 / total_count

        mean.copy_(new_mean)
        var.copy_(new_var)
        count.copy_(total_count)

    def normalize(self, x, clip=10.0):
        var = cast(torch.Tensor, self.var)
        return torch.clamp((x - self.mean) / torch.sqrt(var + 1e-8), -clip, clip)