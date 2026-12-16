"""Cancellation-free loss arithmetic (https://arxiv.org/abs/2610.31642)."""

import math

import torch
import torch.distributed as dist

IGNORE_INDEX = -100


def _series_threshold(dtype: torch.dtype) -> float:
    """|x| below which the degree-8 series beats expm1(x) - x; its truncation stays under the dtype's epsilon."""
    return 0.01 if dtype == torch.float64 else 0.3


def _expm1_remainder_series(x: torch.Tensor) -> torch.Tensor:
    return x.square() * (0.5 + x * (1 / 6 + x * (1 / 24 + x * (1 / 120 + x * (1 / 720 + x * (1 / 5040 + x / 40320))))))


def expm1(value: torch.Tensor) -> torch.Tensor:
    """Preserve small arguments even when a compiler lowers expm1 to exp-1."""
    threshold = _series_threshold(value.dtype)
    x = value.clamp(-threshold, threshold)
    return torch.where(value.abs() < threshold, x + _expm1_remainder_series(x), torch.expm1(value))


def vocab_sum(value: torch.Tensor, group: dist.ProcessGroup | None) -> torch.Tensor:
    result = value.sum(dim=-1, keepdim=True)
    if group is not None:
        dist.all_reduce(result, group=group)
    return result


# Selected log-probs leave in fp64 so a log-ratio of two of them is not rounded at |log p| (arXiv 2611.18511, issue 1).
LOGPROB_DTYPE = torch.float64


def log_softmax_parts(
    logits: torch.Tensor, group: dist.ProcessGroup | None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(logits - max, max, log_normalizer)`` with ``log_softmax = (logits - max) - log_normalizer``.

    Each shard's leading exp(0) term stays out of the tail sum. ``max`` and ``log_normalizer`` keep
    the reduced dimension. The shifted logits are fp32/fp64 and may be overwritten by the caller.
    """
    local_max, index = logits.max(dim=-1, keepdim=True)
    local_max = local_max.to(torch.promote_types(logits.dtype, torch.float32))
    maximum = local_max
    if group is not None:
        maximum = local_max.clone()
        dist.all_reduce(maximum, op=dist.ReduceOp.MAX, group=group)
    shifted = logits - maximum
    tail = shifted.exp().scatter_(-1, index, 0.0).sum(dim=-1, keepdim=True)
    if group is None:
        return shifted, maximum, tail.log1p_()
    # Ranks holding the global maximum count it apart from the tail (ties across
    # ranks need no extra collective); other ranks add their dropped term back.
    is_max = local_max == maximum
    tail += torch.where(is_max, 0.0, (local_max - maximum).exp())
    stats = torch.cat((tail, is_max.to(tail.dtype)), dim=-1)
    dist.all_reduce(stats, group=group)
    tail, count = stats.unbind(-1)
    log_normalizer = count.log() + torch.log1p(tail / count)
    return shifted, maximum, log_normalizer.unsqueeze(-1)


def _log_softmax(logits: torch.Tensor, group: dist.ProcessGroup | None) -> torch.Tensor:
    """fp32/fp64 log-probs over the (global) vocabulary."""
    shifted, _, log_normalizer = log_softmax_parts(logits, group)
    return shifted.sub_(log_normalizer)


def selected_log_softmax(
    logits: torch.Tensor, indices: torch.Tensor, maximum: torch.Tensor, log_normalizer: torch.Tensor
) -> torch.Tensor:
    """``z_a - max - log_normalizer`` at ``indices`` (keepdim), finished in fp64.

    Rounding this sum to fp32 costs up to half an ulp of ``|log p|`` (about 2.4e-7 at log p = -7),
    which can merge two nearly equal log-probs and lose their difference: the sampled log-ratio every
    KL estimator and PPO ratio starts from. In fp64 the sum adds no rounding, so a log-ratio carries
    only the error of the two fp32 log-normalizers, ``log1p(tail) <= |log p|``. The max is subtracted
    exactly and never added back, unlike a ``log Z = max + log_normalizer`` interface, whose rounding
    at ``|log Z|`` (about 25 for a 150k vocabulary) would be larger than either.

    For the argmax token ``z_a == max``, so the result equals the fp32 value exactly; the gain is for
    lower-probability tokens, where ``max - z_a`` makes up most of ``|log p|``.
    """
    selected = logits.gather(-1, indices).to(LOGPROB_DTYPE)
    return selected.sub_(maximum.to(LOGPROB_DTYPE)).sub_(log_normalizer.to(LOGPROB_DTYPE))


class _LogSoftmax(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits):
        log_probs = _log_softmax(logits, None)
        ctx.save_for_backward(log_probs)
        ctx.input_dtype = logits.dtype
        return log_probs

    @staticmethod
    def backward(ctx, grad_output):
        (log_probs,) = ctx.saved_tensors
        grad_output = grad_output.to(log_probs.dtype)
        top, index = log_probs.max(dim=-1, keepdim=True)
        top_grad = grad_output.gather(-1, index)
        # g - p*sum(g), with sum(g) split at the maximum so neither part is rounded away.
        grad = grad_output.scatter(-1, index, 0.0)
        rest = grad.sum(dim=-1, keepdim=True)
        grad.sub_(log_probs.exp().mul_(rest + top_grad))
        # At the maximum this is -g*expm1(log p) - p*rest, keeping a small 1 - p.
        grad.scatter_(-1, index, -top_grad * expm1(top) - top.exp() * rest)
        return grad.to(ctx.input_dtype)


def log_softmax(logits: torch.Tensor, group: dist.ProcessGroup | None = None) -> torch.Tensor:
    """Log-softmax over the (global) vocabulary, in fp32 or fp64.

    The distributed form is for explicit-backward operators: its collectives
    are not differentiable. The single-device form supports ordinary autograd.
    """
    if group is None:
        return _LogSoftmax.apply(logits)
    return _log_softmax(logits, group)


class _SelectedLogprobs(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, labels):
        ignored = labels == IGNORE_INDEX
        indices = labels.masked_fill(ignored, 0).unsqueeze(-1)
        ctx.save_for_backward(logits, indices, ignored)
        maximum, log_normalizer = log_softmax_parts(logits, None)[1:]
        selected = selected_log_softmax(logits, indices, maximum, log_normalizer).squeeze(-1)
        return selected.masked_fill_(ignored, 0.0)

    @staticmethod
    def backward(ctx, grad_output):
        logits, indices, ignored = ctx.saved_tensors
        log_probs = _log_softmax(logits, None)
        selected = log_probs.gather(-1, indices)
        grad = log_probs.exp_().neg_()
        # 1 - exp(log p_y), without subtracting two values rounded to one.
        grad.scatter_(-1, indices, -expm1(selected))
        # grad_output is fp64 (fp64 log-probs); cast the per-row scalar so the vocabulary math stays fp32.
        grad.mul_(grad_output.to(grad.dtype).unsqueeze(-1)).masked_fill_(ignored.unsqueeze(-1), 0.0)
        return grad.to(logits.dtype), None


def selected_logprobs(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Selected-token fp64 log probabilities with a cancellation-free first derivative."""
    return _SelectedLogprobs.apply(logits, labels)


class _Entropy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits):
        maximum, index = logits.max(dim=-1, keepdim=True)
        maximum = maximum.to(torch.promote_types(logits.dtype, torch.float32))
        shifted = logits - maximum
        exp = shifted.exp().scatter_(-1, index, 0.0)
        tail = exp.sum(dim=-1, keepdim=True)
        # H = log Z + E_p[-shifted] with Z = 1 + tail: two non-negative
        # terms; the leading e = 1 has shifted = 0.
        mean_gap = exp.mul_(shifted).sum(dim=-1, keepdim=True).neg_().div_(1 + tail)
        ctx.save_for_backward(logits, maximum, mean_gap, tail)
        return (torch.log1p(tail) + mean_gap).squeeze(-1)

    @staticmethod
    def backward(ctx, grad_output):
        logits, maximum, mean_gap, tail = ctx.saved_tensors
        # dH/dz = -p * (shifted + E_p[-shifted]): the saved gap is not lost at maxima
        # (including ties), where log p + H would cancel.
        shifted = logits - maximum
        exp = shifted.exp()
        scale = grad_output.unsqueeze(-1).to(tail.dtype).div(1 + tail).neg_()
        grad = shifted.add_(mean_gap).mul_(exp).mul_(scale)
        return grad.to(logits.dtype)


def entropy(logits: torch.Tensor) -> torch.Tensor:
    """Single-device fp32/fp64 entropy of softmax(logits) that keeps tiny tails."""
    return _Entropy.apply(logits)


def _dot(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Per-row ``sum(a * b)`` without a vocab-sized product tensor."""
    return torch.einsum("...v,...v->...", a, b)


def soft_cross_entropy_and_grad(
    student: torch.Tensor, teacher: torch.Tensor, group: dist.ProcessGroup | None = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-token ``-sum p log q`` and its student gradient ``q - p = grad * grad_scale`` (``grad_scale`` per row),
    for ``p``/``q`` the teacher/student softmax.

    ``q - p = p * expm1(x)`` with ``x = log(q/p) = d - log E_p[exp(d)]``, ``d`` the logit difference centered
    at its p-mean, so near agreement the gradient keeps its relative accuracy instead of cancelling. Rows where
    that form is not finite (teacher-masked tokens, ratios beyond float range) use ``q - p``, which cannot
    cancel there. Inputs are not modified; ``group`` shards the last dim.
    """
    dtype = student.dtype if student.dtype in (torch.float32, torch.float64) else torch.float32
    log_q = log_softmax(student, group)
    maximum = teacher.amax(dim=-1, keepdim=True).to(dtype)
    if group is None:
        p = torch.softmax(teacher, dim=-1, dtype=dtype)
        normalizer = None
    else:
        dist.all_reduce(maximum, op=dist.ReduceOp.MAX, group=group)
        p = (teacher - maximum).exp_()
        normalizer = vocab_sum(p, group)
        p.div_(normalizer)
    # Exact for nearby logits; a logit masked in both (-inf - -inf) carries no mass and no gradient.
    d = student.to(dtype, copy=True).sub_(teacher).nan_to_num_(nan=0.0, posinf=torch.inf, neginf=-torch.inf)
    stats = torch.stack((_dot(p, log_q), _dot(p, d)), dim=-1)
    if group is not None:
        dist.all_reduce(stats, group=group)
    loss, mean = stats[..., 0].neg(), stats[..., 1:]
    x = d.sub_(mean)
    tiny = torch.finfo(dtype).tiny
    # Only logits more than -log(tiny) below the max can underflow p; non-finite rows fall back anyway.
    row_may_underflow = (teacher.amin(dim=-1, keepdim=True) < maximum + math.log(tiny)) & mean.isfinite()
    underflow = (p < tiny) & (x > 1) & row_may_underflow if row_may_underflow.any() else None
    ratio = x.expm1_().mul_(p)
    if underflow is not None:
        # There p * exp(x) = exp(student - mean - log Z_teacher) is still representable.
        exact = torch.sub(teacher, maximum)
        if normalizer is None:
            normalizer = exact.exp_().sum(dim=-1, keepdim=True)
        torch.sub(student, mean + maximum + normalizer.log(), out=exact).exp_().sub_(p)
        torch.where(underflow, exact, ratio, out=ratio)
        del exact, underflow
    # c = E_p[exp(x)] - 1 >= 0, so expm1(log(q/p)) = (expm1(x) - c) / (1 + c) divides by no cancelled sum.
    c = vocab_sum(ratio, group)
    grad = ratio.addcmul_(p, c, value=-1)
    grad_scale = (c + 1).reciprocal_()
    # loss and c are reduced, so every rank takes the same branch.
    loss_finite, grad_finite = loss.isfinite(), c.isfinite()
    if not (loss_finite.all() & grad_finite.all()):
        # Clamping -inf keeps p = 0 entries out of the loss (0 * -inf).
        clamped_loss = _dot(p, log_q.clamp_(min=torch.finfo(dtype).min)).neg_()
        if group is not None:
            dist.all_reduce(clamped_loss, group=group)
        loss = torch.where(loss_finite, loss, clamped_loss)
        grad = torch.where(grad_finite, grad, log_q.exp_().sub_(p), out=grad)
        grad_scale.masked_fill_(~grad_finite, 1.0)
    return loss, grad, grad_scale


class _SoftCrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, student, teacher, group):
        loss, grad, grad_scale = soft_cross_entropy_and_grad(student, teacher, group)
        ctx.save_for_backward(grad, grad_scale)
        ctx.input_dtype = student.dtype
        return loss

    @staticmethod
    def backward(ctx, grad_output):
        grad, grad_scale = ctx.saved_tensors
        grad_input = torch.empty_like(grad, dtype=ctx.input_dtype)
        return torch.mul(grad, grad_scale * grad_output.unsqueeze(-1), out=grad_input), None, None


def soft_cross_entropy(
    student: torch.Tensor, teacher: torch.Tensor, group: dist.ProcessGroup | None = None
) -> torch.Tensor:
    """Per-token soft CE with a detached teacher and stable student gradients."""
    return _SoftCrossEntropy.apply(student, teacher, group)


class _Expm1MinusX(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value):
        ctx.save_for_backward(value)
        threshold = _series_threshold(value.dtype)
        x = value.clamp(-threshold, threshold)
        return torch.where(value.abs() < threshold, _expm1_remainder_series(x), torch.expm1(value) - value)

    @staticmethod
    def backward(ctx, grad_output):
        (value,) = ctx.saved_tensors
        return grad_output * expm1(value)


def expm1_minus_x(value: torch.Tensor) -> torch.Tensor:
    """Evaluate k3's exp(x)-1-x and its derivative accurately near zero."""
    if value.dtype not in (torch.float32, torch.float64):
        value = value.float()
    return _Expm1MinusX.apply(value)
