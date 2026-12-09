"""Verified screening variants; the historical TopKSAE is unchanged.

BatchTopK budgets k * token_batch_size positive coefficients across a token batch.
JumpReLU uses explicit rectangle-kernel surrogate gradients for threshold learning.
"""
from __future__ import annotations
import math
import torch
from torch import nn
from topk_sae.models.train_topk_sae import TopKSAE


class _Jump(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, threshold, bandwidth):
        ctx.save_for_backward(value, threshold, bandwidth)
        return value * (value > threshold)

    @staticmethod
    def backward(ctx, gradient):
        value, threshold, bandwidth = ctx.saved_tensors
        rectangle = ((value - threshold).abs() <= bandwidth / 2).to(value.dtype) / bandwidth
        return gradient * (value > threshold), -(gradient * threshold * rectangle).sum(0), None


class _CountGate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, threshold, bandwidth):
        ctx.save_for_backward(value, threshold, bandwidth)
        return (value > threshold).to(value.dtype)

    @staticmethod
    def backward(ctx, gradient):
        value, threshold, bandwidth = ctx.saved_tensors
        rectangle = ((value - threshold).abs() <= bandwidth / 2).to(value.dtype) / bandwidth
        return torch.zeros_like(value), -(gradient * rectangle).sum(0), None


class ScreeningSAE(TopKSAE):
    def __init__(self, d_in=384, d_sae=4096, k=32, architecture='topk',
                 jump_bandwidth_fraction=.1, jump_penalty=.001):
        if architecture not in {'topk', 'batchtopk', 'jumprelu'}:
            raise ValueError('Unknown architecture')
        if not 1 <= k <= d_sae or d_in < 1 or d_sae < 1:
            raise ValueError('Invalid SAE dimensions or target sparsity')
        if jump_bandwidth_fraction <= 0 or jump_penalty <= 0:
            raise ValueError('JumpReLU bandwidth/penalty must be positive')
        super().__init__(d_in, d_sae, k)
        self.architecture = architecture
        self.jump_bandwidth_fraction = jump_bandwidth_fraction
        self.register_buffer('l0_penalty', torch.tensor(float(jump_penalty)))
        if architecture == 'jumprelu':
            self.log_threshold = nn.Parameter(torch.full((d_sae,), math.log(.1)))

    @torch.no_grad()
    def calibrate_from_training(self, x):
        if self.architecture == 'jumprelu':
            pre = self.encoder(x[:128]).relu()
            # Target k only initializes thresholds; realized L0 is always measured.
            threshold = torch.quantile(pre.flatten(), 1 - self.k / self.d_sae).clamp_min(1e-4)
            self.log_threshold.fill_(threshold.log())

    def forward(self, x):
        if self.normalize_decoder:
            self.normalize_decoder_weights_()
        pre = self.encode_pre(x)
        positive = pre.relu()
        if self.architecture == 'topk':
            z, _ = self.topk_sparse(pre)
            regularizer = positive.new_zeros(())
        elif self.architecture == 'batchtopk':
            quota = min(positive.numel(), self.k * positive.shape[0])
            values, indices = positive.flatten().topk(quota)
            z = torch.zeros_like(positive).flatten().scatter(0, indices, values).reshape_as(positive)
            regularizer = positive.new_zeros(())
        else:
            threshold = self.log_threshold.exp()
            bandwidth = (threshold.detach() * self.jump_bandwidth_fraction).clamp_min(1e-5)
            z = _Jump.apply(positive, threshold, bandwidth)
            surrogate_count = _CountGate.apply(positive, threshold, bandwidth).sum(-1).mean()
            regularizer = self.l0_penalty * surrogate_count / self.k
        return {'x_hat': self.decode(z), 'z': z, 'z_pre': pre,
                'l0': (z > 0).float().sum(-1).mean(), 'regularizer': regularizer}

    @torch.no_grad()
    def update_sparsity_controller(self, measured_l0):
        if self.architecture == 'jumprelu':
            update = .001 * (float(measured_l0) / self.k - 1)
            self.l0_penalty.mul_(math.exp(max(-.1, min(.1, update)))).clamp_(1e-8, .1)


def build_screening_sae(config):
    return ScreeningSAE(**{key: config[key] for key in ['d_in', 'd_sae', 'k', 'architecture',
        'jump_bandwidth_fraction', 'jump_penalty'] if key in config})
