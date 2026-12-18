"""Selected-token log probabilities with an explicitly accumulated non-target tail."""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from skyrl.backends.skyrl_train.utils.numerics import IGNORE_INDEX, LOGPROB_DTYPE

BLOCK = 4096
NUM_WARPS = 8


@triton.jit(debug=True)  # Keep the target bounds assertion enabled in production.
def _forward(logits, labels, output, normalizers, stride_row, vocab, IGNORE: tl.constexpr, BLOCK: tl.constexpr):
    # int64 row: row * stride_row overflows int32 once N * V > 2^31.
    row = tl.program_id(0).to(tl.int64)
    row_logits = logits + row * stride_row
    target = tl.load(labels + row)
    if (target < 0) | (target >= vocab):
        tl.device_assert(target == IGNORE, "label outside vocabulary")
        tl.store(output + row, 0.0)
        return
    columns = tl.arange(0, BLOCK)
    # One online-softmax pass; the target column stays out of the tail so 1 - p_y survives.
    maximum = tl.full((), -float("inf"), tl.float32)
    tail = tl.full((), 0.0, tl.float32)
    for start in range(0, vocab, BLOCK):
        ids = start + columns
        values = tl.load(row_logits + ids, ids < vocab, other=-float("inf")).to(tl.float32)
        new_maximum = tl.maximum(maximum, tl.max(values, 0))
        shift = tl.where(new_maximum == -float("inf"), 0.0, new_maximum)  # avoid -inf - -inf
        exps = tl.where(ids != target, tl.exp(values - shift), 0.0)
        tail = tail * tl.exp(maximum - shift) + tl.sum(exps, 0)
        maximum = new_maximum
    target_logit = tl.load(row_logits + target)
    shifted_target = target_logit.to(tl.float32) - maximum
    denominator = tail + tl.exp(shifted_target)
    log_denominator = tl.where(shifted_target == 0, libdevice.log1p(tail), tl.log(denominator))
    # Finish in fp64 so the KL log-ratio is not rounded at |log p| (numerics.selected_log_softmax).
    log_prob = target_logit.to(tl.float64) - maximum.to(tl.float64) - log_denominator.to(tl.float64)
    tl.store(output + row, log_prob)
    tl.store(normalizers + row * 2, maximum)
    tl.store(normalizers + row * 2 + 1, denominator)


@triton.jit
def _backward(
    logits,
    labels,
    logprobs,
    normalizers,
    upstream,
    grad,
    stride_row,
    stride_upstream,
    vocab,
    IGNORE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    row_logits = logits + row * stride_row
    row_grad = grad + row * stride_row
    target = tl.load(labels + row)
    columns = tl.arange(0, BLOCK)
    if target == IGNORE:
        for start in range(0, vocab, BLOCK):
            ids = start + columns
            tl.store(row_grad + ids, 0.0, ids < vocab)
        return
    maximum = tl.load(normalizers + row * 2)
    # The fp64 log-prob and its upstream gradient are per-row scalars; the vocabulary tile stays fp32.
    scale = tl.load(upstream + row * stride_upstream).to(tl.float32)
    neg_scale_over_denominator = -scale / tl.load(normalizers + row * 2 + 1)
    target_grad = -libdevice.expm1(tl.load(logprobs + row).to(tl.float32)) * scale
    for start in range(0, vocab, BLOCK):
        ids = start + columns
        values = tl.load(row_logits + ids, ids < vocab, other=-float("inf")).to(tl.float32)
        result = tl.where(ids == target, target_grad, tl.exp(values - maximum) * neg_scale_over_denominator)
        tl.store(row_grad + ids, result, ids < vocab)


class _Logprobs(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, labels, inplace_backward):
        if logits.ndim != 2 or labels.shape != logits.shape[:1]:
            raise ValueError("Expected 2D logits and one label per row")
        logits = logits.contiguous()
        labels = labels.contiguous()
        output = torch.empty(labels.shape, device=logits.device, dtype=LOGPROB_DTYPE)
        normalizers = torch.empty((labels.numel(), 2), device=logits.device, dtype=torch.float32)
        _forward[(labels.numel(),)](
            logits,
            labels,
            output,
            normalizers,
            logits.stride(0),
            logits.shape[-1],
            IGNORE=IGNORE_INDEX,
            BLOCK=BLOCK,
            num_warps=NUM_WARPS,
            sanitize_overflow=False,  # Enable only the label check on this hot path.
        )
        ctx.save_for_backward(logits, labels, output, normalizers)
        ctx.inplace_backward = inplace_backward
        return output

    @staticmethod
    def backward(ctx, grad_output):
        logits, labels, output, normalizers = ctx.saved_tensors
        grad = logits if ctx.inplace_backward else torch.empty_like(logits)
        _backward[(labels.numel(),)](
            logits,
            labels,
            output,
            normalizers,
            grad_output,
            grad,
            logits.stride(0),
            grad_output.stride(0),
            logits.shape[-1],
            IGNORE=IGNORE_INDEX,
            BLOCK=BLOCK,
            num_warps=NUM_WARPS,
        )
        if ctx.inplace_backward:
            # Other consumers that saved these logits must fail loudly rather than read the gradient.
            torch.autograd.graph.increment_version(logits)
        return grad, None, None


def logprobs_from_logits(logits: torch.Tensor, labels: torch.Tensor, inplace_backward: bool = True) -> torch.Tensor:
    """Selected fp64 log probabilities for 2D CUDA logits, with zero output and gradient for ignored rows."""
    return _Logprobs.apply(logits, labels, inplace_backward)
