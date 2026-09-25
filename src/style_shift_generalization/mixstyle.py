"""MixStyle (Zhou et al., Domain Generalization with MixStyle, ICLR 2021).

Adapted from Dassl.pytorch (dassl/modeling/ops/mixstyle.py), MIT License,
Copyright (c) 2020 Kaiyang Zhou. Only the "random" mixing mode is kept, and the
random draws use torch instead of Python's random so the run seed controls them.
"""

import torch
from torch import nn


class MixStyle(nn.Module):
    def __init__(self, p: float = 0.5, alpha: float = 0.1, eps: float = 1e-6):
        super().__init__()
        self.p = p
        self.alpha = alpha
        self.eps = eps
        self.beta = torch.distributions.Beta(alpha, alpha)

    def extra_repr(self) -> str:
        return f"p={self.p}, alpha={self.alpha}, eps={self.eps}"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or torch.rand(1).item() > self.p:
            return x

        # Gets the first dimension of the input
        batch = x.size(0)
        mu = x.mean(dim=[2, 3], keepdim=True)
        sig = (x.var(dim=[2, 3], keepdim=True) + self.eps).sqrt()
        # Detached as in the official code: gradients should not flow through the style.
        mu, sig = mu.detach(), sig.detach()
        x_normed = (x - mu) / sig

        lmda = self.beta.sample((batch, 1, 1, 1)).to(x.device)
        perm = torch.randperm(batch)
        # mu[perm] is the random permutation that is coming from the batch
        mu_mix = mu * lmda + mu[perm] * (1 - lmda)
        sig_mix = sig * lmda + sig[perm] * (1 - lmda)
        return x_normed * sig_mix + mu_mix
