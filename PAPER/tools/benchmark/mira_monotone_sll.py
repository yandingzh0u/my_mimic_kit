"""Monotone SLL block with one single-coordinate and all ordered pair units."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class MonotoneSLLBlock(nn.Module):
    """Represent W implicitly by its signed incidence directions and amplitudes.

    Unit (i, j) has direction e_i - e_j for i != j and e_i for i == j.
    With amplitude a_ij and incident amplitude sum d_i, the exact absolute
    Gram row sum is a_ij (d_i + d_j) off diagonal and a_ii d_i on diagonal.
    The amplitude cancels from W T^-1, and a positive-homogeneous ReLU
    embeds the nonpositive bias as an input threshold.
    """

    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.raw_amplitude = nn.Parameter(torch.empty(dim, dim))
        self.raw_threshold = nn.Parameter(torch.empty(dim, dim))
        nn.init.uniform_(self.raw_amplitude, -0.5, 0.5)
        nn.init.uniform_(self.raw_threshold, 0.02 ** 0.5, 0.30 ** 0.5)

    def factors(self):
        """Return W amplitudes, hinge thresholds, Gram row sums and update gains."""
        amplitude = F.softplus(self.raw_amplitude) + torch.finfo(self.raw_amplitude.dtype).eps
        amplitude = amplitude / amplitude.amax()
        degree = amplitude.sum(dim=0) + amplitude.sum(dim=1) - amplitude.diagonal()
        diagonal_degree = torch.diag(degree)
        budget = degree[:, None] + degree[None, :] - diagonal_degree
        threshold = self.raw_threshold.square()
        return amplitude, threshold, amplitude * budget, amplitude / budget

    @staticmethod
    def _hinges(inputs, threshold):
        differences = inputs.unsqueeze(-1) - inputs.unsqueeze(-2)
        differences = differences + torch.diag_embed(inputs)
        return F.relu(differences - threshold)

    def forward(self, inputs):
        """Apply the vector-valued residual block to a batch of errors."""
        _, threshold, _, gain = self.factors()
        corrections = self._hinges(inputs, threshold) * gain
        return inputs - corrections.sum(dim=-1) + corrections.sum(dim=-2) - corrections.diagonal(
            dim1=-2, dim2=-1)

    def energy(self, inputs, readout_weight, bias):
        """Evaluate the scalar readout with the residual and readout fused."""
        _, threshold, _, gain = self.factors()
        weight = readout_weight.flatten()
        pair_weight = weight[:, None] - weight[None, :] + torch.diag(weight)
        coefficient = gain * pair_weight
        if inputs.is_cuda and inputs.dtype == torch.float32 and not inputs.requires_grad:
            from learning.mira_monotone_sll_cuda import sll_correction

            correction = sll_correction(inputs, threshold, coefficient)
        else:
            correction = self._hinges(inputs, threshold).flatten(start_dim=-2) @ coefficient.flatten()
        return F.linear(inputs, readout_weight, bias) - correction.unsqueeze(-1)
