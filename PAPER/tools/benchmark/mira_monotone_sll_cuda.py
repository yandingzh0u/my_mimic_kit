"""CUDA reduction for the sparse monotone SLL scalar readout."""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _hinge_tile(inputs, thresholds, rows, units, count, dim: tl.constexpr):
    left = units // dim
    right = units % dim
    offset = rows[:, None] * dim
    valid = (rows[:, None] < count) & (units[None, :] < dim * dim)
    left_value = tl.load(inputs + offset + left[None, :], valid, other=0)
    right_value = tl.load(inputs + offset + right[None, :], valid & (left != right)[None, :], other=0)
    threshold = tl.load(thresholds + units, units < dim * dim, other=0)
    return left_value - right_value - threshold[None, :]


@triton.jit
def _correction_forward(inputs, thresholds, coefficients, result, count,
                        dim: tl.constexpr, batch_block: tl.constexpr, unit_block: tl.constexpr):
    unit_tile = tl.program_id(0)
    rows = tl.program_id(1) * batch_block + tl.arange(0, batch_block)
    units = unit_tile * unit_block + tl.arange(0, unit_block)
    values = _hinge_tile(inputs, thresholds, rows, units, count, dim)
    coefficients = tl.load(coefficients + units, units < dim * dim, other=0)
    sums = tl.sum(tl.maximum(values, 0) * coefficients[None, :], axis=1)
    tl.store(result + unit_tile * count + rows, sums, rows < count)


@triton.jit
def _correction_backward(inputs, thresholds, coefficients, grad, result_threshold, result_coefficient,
                         count, dim: tl.constexpr, batch_block: tl.constexpr, unit_block: tl.constexpr):
    batch_tile = tl.program_id(1)
    rows = batch_tile * batch_block + tl.arange(0, batch_block)
    units = tl.program_id(0) * unit_block + tl.arange(0, unit_block)
    values = _hinge_tile(inputs, thresholds, rows, units, count, dim)
    output_grad = tl.load(grad + rows, rows < count, other=0)
    coefficients = tl.load(coefficients + units, units < dim * dim, other=0)
    threshold_grad = -coefficients * tl.sum(tl.where(values > 0, output_grad[:, None], 0), axis=0)
    coefficient_grad = tl.sum(tl.maximum(values, 0) * output_grad[:, None], axis=0)
    location = batch_tile * dim * dim + units
    tl.store(result_threshold + location, threshold_grad, units < dim * dim)
    tl.store(result_coefficient + location, coefficient_grad, units < dim * dim)


class _SLLCorrection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs, threshold, coefficient):
        inputs = inputs.contiguous()
        threshold = threshold.contiguous()
        coefficient = coefficient.contiguous()
        ctx.save_for_backward(inputs, threshold, coefficient)
        count, dim = inputs.shape
        unit_tiles = triton.cdiv(dim * dim, 512)
        partials = inputs.new_empty((unit_tiles, count))
        _correction_forward[(unit_tiles, triton.cdiv(count, 8))](
            inputs, threshold, coefficient, partials, count, dim, 8, 512)
        return partials.sum(dim=0)

    @staticmethod
    def backward(ctx, grad):
        inputs, threshold, coefficient = ctx.saved_tensors
        count, dim = inputs.shape
        batch_tiles = triton.cdiv(count, 128)
        shape = (batch_tiles, dim * dim)
        grad_threshold = threshold.new_empty(shape)
        grad_coefficient = coefficient.new_empty(shape)
        _correction_backward[(triton.cdiv(dim * dim, 32), batch_tiles)](
            inputs, threshold, coefficient, grad.contiguous(), grad_threshold, grad_coefficient,
            count, dim, 128, 32)
        return (None, grad_threshold.sum(dim=0).view_as(threshold),
                grad_coefficient.sum(dim=0).view_as(coefficient))


def sll_correction(inputs, threshold, coefficient):
    """Reduce hinge responses without materializing the per-sample unit activations."""
    flattened = inputs.reshape(-1, inputs.shape[-1])
    if flattened.shape[0] == 0:
        return (flattened.sum() + threshold.sum() + coefficient.sum()).expand(inputs.shape[:-1])
    return _SLLCorrection.apply(flattened, threshold, coefficient).reshape(inputs.shape[:-1])
