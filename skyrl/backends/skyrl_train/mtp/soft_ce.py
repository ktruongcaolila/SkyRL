# Explicit draft-head losses for decoupled Multi-Token Prediction (MTP).
#
# The default soft cross-entropy gives the forward-KL student gradient
# (``softmax(student) - softmax(teacher)``); the teacher is the policy's own detached next-token
# distribution, so training the draft head never pulls on the policy trunk.

from typing import Optional

import torch
import torch.distributed

from skyrl.backends.skyrl_train.utils.numerics import (
    soft_cross_entropy,
    soft_cross_entropy_and_grad,
)
from skyrl.backends.skyrl_train.utils.torch_utils import masked_mean


def _assert_teacher_detached(teacher_logits: torch.Tensor) -> None:
    """The teacher is the policy's own distribution: attached, the draft loss would train the policy
    to be easier to draft. Callers detach it; not every loss path would refuse the gradient."""
    assert not teacher_logits.requires_grad, "MTP draft loss: teacher_logits must be detached"


def build_teacher_logits(
    main_logits: torch.Tensor,
    mtp_layer_number: int = 0,
) -> torch.Tensor:
    """Build the soft-distillation teacher for MTP depth ``k`` (0-indexed).

    Depth ``k`` predicts ``seq[t+k+2]`` at position ``t``, whose teacher distribution is the policy's
    own distribution at ``t+k+1`` — i.e. ``main_logits`` rolled left by ``k+1`` (detached, so no
    gradient reaches the policy). The wrapped tail positions are invalid; the caller's loss mask zeros
    them (see ``shift_mask_for_mtp``).
    """
    return torch.roll(main_logits.detach(), shifts=-(mtp_layer_number + 1), dims=1)


def shift_mask_for_mtp(
    mask: torch.Tensor, mtp_layer_number: int = 0, cu_seqlens: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """Roll a ``[batch, seq]`` loss mask to align with an MTP teacher/label at depth ``k``.

    Supervision at position ``t`` is valid only if both the source ``t`` and the target ``t+shift``
    are real tokens. Re-ANDing the source mask is what keeps left padding correct: rolling a
    left-padded mask left would otherwise unmask a pad slot whose de-padded zero-logit (uniform)
    inflates the loss by up to ``log(V)``.

    With THD sample packing (``trainer.remove_microbatch_padding=true``) the whole micro-batch is one
    packed row ``[1, T]`` holding many concatenated sub-sequences, so a single ``torch.roll`` would
    leak each sub-sequence's target across its boundary into the next one. Pass ``cu_seqlens``
    (the packed *padded* segment boundaries, ``packed_seq_params.cu_seqlens_q_padded``) to roll
    *within* each segment and zero the trailing ``shift`` positions of every segment instead of only
    the global tail. This masks exactly the positions whose teacher/label roll crosses a boundary,
    so those rolls can stay plain global ``torch.roll`` (their wrong values land only on now-zeroed positions).
    Mirrors the CP=1 branch of megatron-core's ``_roll_tensor_packed_seq``; CP>1 is rejected upstream for MTP.
    """
    shift = mtp_layer_number + 1
    if cu_seqlens is None:
        rolled = torch.roll(mask, shifts=-shift, dims=1)
        rolled[:, -shift:] = 0
        return mask * rolled

    # Packed: roll each [start, end) segment independently, zeroing its last `shift` positions.
    bounds = cu_seqlens.tolist() if torch.is_tensor(cu_seqlens) else list(cu_seqlens)
    rolled = torch.zeros_like(mask)
    for i in range(len(bounds) - 1):
        start, end = int(bounds[i]), int(bounds[i + 1])
        seg_len = end - start
        if seg_len <= 0:
            continue
        seg_rolled = torch.roll(mask[:, start:end], shifts=-shift, dims=1)
        # Zero the wrapped tail; the whole segment if it is no longer than the shift.
        if shift < seg_len:
            seg_rolled[:, -shift:] = 0
        else:
            seg_rolled.zero_()
        rolled[:, start:end] = seg_rolled
    return mask * rolled


def unpadded_vocab_shard_width(
    true_vocab_size: Optional[int],
    vocab_shard_width: int,
    tp_rank: int,
) -> int:
    """Width of this rank's vocab shard excluding Megatron's padded tail.

    When the vocab is padded to divide across TP (``should_pad_vocab``), the padding lands in the tail
    of the last rank(s)' shards. Those rows are never trained, so their logits must not enter the draft
    loss (they leak ~uniform mass into the teacher softmax / top-k). Callers slice ``logits[..., :width]``
    (a view; autograd zero-fills the dropped tail's grad). Returns the full width when ``true_vocab_size``
    is ``None`` or the shard holds no padding.
    """
    if true_vocab_size is None:
        return vocab_shard_width
    start = tp_rank * vocab_shard_width
    return max(0, min(vocab_shard_width, true_vocab_size - start))


def _masked_mean_or_global(per_token_loss, mask, global_normalization_factor):
    """Masked mean of a ``[batch, seq]`` per-token loss, using either the local token count or a
    provided global valid-token count as the denominator."""
    if global_normalization_factor is not None:
        return (per_token_loss * mask).sum() / global_normalization_factor.clamp(min=1.0)
    return masked_mean(per_token_loss, mask)


def _chunked_masked_loss(per_token_fn, sliceable_args, mask, chunk_size, global_normalization_factor):
    """Masked-mean loss computed in ``chunk_size`` slices along the sequence dim.

    ``per_token_fn(*sliced_args)`` returns the ``[batch, chunk]`` per-token loss for a slice. Each
    chunk is gradient-checkpointed, so the (large, full-vocab) softmax tensors are recomputed in
    backward instead of all being held at once -- this bounds peak memory to a *single* chunk's vocab
    tensors. Required for large-vocab models (Qwen3.5's 248K vocab) where the full-sequence softmax
    OOMs even after the lean kernel. The result is numerically identical to the un-chunked masked mean
    (same global denominator); only the activation memory differs.
    """
    import torch.utils.checkpoint as checkpoint

    seq_len = sliceable_args[0].shape[1]
    masked_sum = None
    for start in range(0, seq_len, chunk_size):
        end = min(start + chunk_size, seq_len)
        sliced = [a[:, start:end] for a in sliceable_args]
        chunk_mask = mask[:, start:end]

        def _chunk_masked_sum(*args, _m=chunk_mask):
            return (per_token_fn(*args) * _m).sum()

        chunk_sum = checkpoint.checkpoint(_chunk_masked_sum, *sliced, use_reentrant=False)
        masked_sum = chunk_sum if masked_sum is None else masked_sum + chunk_sum

    if masked_sum is None:  # empty sequence
        masked_sum = mask.sum() * 0.0
    denom = (
        global_normalization_factor.clamp(min=1.0)
        if global_normalization_factor is not None
        else mask.sum().clamp(min=1.0)
    )
    return masked_sum / denom


def draft_soft_ce(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    mask: torch.Tensor,
    global_normalization_factor: Optional[torch.Tensor] = None,
    vocab_parallel_group: Optional[torch.distributed.ProcessGroup] = None,
    chunk_size: Optional[int] = None,
) -> torch.Tensor:
    """Masked-mean soft cross-entropy between draft (student) and policy (teacher).

    Args:
        student_logits: ``[batch, seq, vocab(/tp)]`` draft-head logits (require grad).
        teacher_logits: ``[batch, seq, vocab(/tp)]`` policy logits (detached).
        mask: ``[batch, seq]`` token mask (1 for supervised tokens).
        global_normalization_factor: Optional global valid-token count used as the
            masked-mean denominator (for correct cross-microbatch / DP reduction).
            When ``None``, uses the local masked mean.
        vocab_parallel_group: TP group when logits are vocab-sharded; ``None`` for
            full-vocab logits (single device / FSDP).
        chunk_size: If set, compute the loss in sequence-chunks of this size with gradient
            checkpointing to bound peak memory (large-vocab models). ``None`` computes the whole
            sequence at once. The result is identical either way.

    Returns:
        Scalar loss.
    """
    _assert_teacher_detached(teacher_logits)
    use_vp = vocab_parallel_group is not None and torch.distributed.get_world_size(vocab_parallel_group) > 1
    group = vocab_parallel_group if use_vp else None

    def per_token(student, teacher):
        return soft_cross_entropy(student, teacher, group)

    if chunk_size is not None and student_logits.shape[1] > chunk_size:
        return _chunked_masked_loss(
            per_token, (student_logits, teacher_logits), mask, chunk_size, global_normalization_factor
        )
    return _masked_mean_or_global(per_token(student_logits, teacher_logits), mask, global_normalization_factor)


class _VocabParallelTopkSoftCE(torch.autograd.Function):
    """Top-k approximation of the soft cross-entropy that never materializes a full-vocab softmax.

    Only the teacher's top-k tokens are distilled (teacher and student renormalized over that set), so
    memory is ``O(seq*k)`` instead of ``O(seq*vocab)`` -- fits at a 248K vocab without fragmentation.
    Under TP, each rank takes its shard's local top-k and reconciles the normalizers and per-token CE
    across the ``group`` (MAX for the stable-softmax shift, SUM for the rest); no all-gather is needed
    since student and teacher share the vocab partition. The distilled set is the union of per-rank
    top-k (<= ``k*tp_size``) -- a benign, richer signal. Backward scatters the
    ``softmax(student) - softmax(teacher)`` gradient to this rank's own top-k columns.
    """

    @staticmethod
    def forward(ctx, student_logits, teacher_logits, k, group, roll_shift):
        k_eff = min(int(k), teacher_logits.shape[-1])
        # Teacher's local top-k (teacher is detached). When roll_shift != 0, teacher_logits is the
        # UN-rolled policy logits: position t's draft target is the policy distribution at t+roll_shift,
        # so we top-k the policy logits once (no full-vocab copy) and roll only the small [B, S, k]
        # result -- avoiding a ~[S, vocab] rolled-teacher copy. The wrapped boundary positions are
        # zeroed by the caller's shifted loss mask.
        t_vals, t_idx = teacher_logits.topk(k_eff, dim=-1)
        if roll_shift:
            t_vals = torch.roll(t_vals, shifts=-int(roll_shift), dims=1)
            t_idx = torch.roll(t_idx, shifts=-int(roll_shift), dims=1)
        t_vals = t_vals.float()
        # student at position t, teacher's top-k indices for position t (already rolled).
        s_vals = student_logits.gather(-1, t_idx).float()

        per_token_loss, grad, grad_scale = soft_cross_entropy_and_grad(s_vals, t_vals, group)
        ctx.save_for_backward(grad, grad_scale, t_idx)
        ctx.vocab_size = student_logits.shape[-1]
        ctx.input_dtype = student_logits.dtype
        return per_token_loss

    @staticmethod
    def backward(ctx, grad_output):
        grad, grad_scale, t_idx = ctx.saved_tensors
        # d(H(p,q))/d(student_logit_v) = softmax(student)_v - softmax(teacher)_v, over the union; zero
        # elsewhere. Scatter the k per-token grads back to this rank's own vocab columns. The full-vocab
        # buffer is allocated directly in the input dtype (the only fp32->input cast is the tiny [.., k]
        # grad); an fp32 buffer here would double the largest transient of the whole loss.
        grad_topk = grad * (grad_scale * grad_output.unsqueeze(-1))
        grad_student = torch.zeros(*t_idx.shape[:-1], ctx.vocab_size, dtype=ctx.input_dtype, device=grad_topk.device)
        grad_student.scatter_(-1, t_idx, grad_topk.to(ctx.input_dtype))
        return grad_student, None, None, None, None


def draft_soft_ce_topk(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    mask: torch.Tensor,
    k: int,
    global_normalization_factor: Optional[torch.Tensor] = None,
    vocab_parallel_group: Optional[torch.distributed.ProcessGroup] = None,
    roll_shift: int = 0,
) -> torch.Tensor:
    """Masked-mean **top-k** soft cross-entropy between draft (student) and policy (teacher).

    Distills only the teacher's top-``k`` tokens (renormalized over that set) -- ``O(seq*k)`` memory,
    no full-vocab softmax, so it fits + avoids fragmentation at large vocab. See
    :class:`_VocabParallelTopkSoftCE` for the (parallelism-scalable) implementation. Approximate: drops
    the teacher tail, which is benign for a draft head (acceptance is governed by the top tokens).

    Args mirror :func:`draft_soft_ce` (``teacher_logits`` must already be detached), plus:
        k: number of top teacher tokens to distill.
        roll_shift: if non-zero, ``teacher_logits`` is the *un-rolled* policy logits and the draft
            target for position ``t`` is the policy distribution at ``t + roll_shift`` (= the MTP-depth
            roll). Top-k is taken on the un-rolled logits and only the small ``[B, S, k]`` result is
            rolled, avoiding a full ``[S, vocab]`` rolled-teacher copy. ``0`` means ``teacher_logits``
            is already aligned/rolled (the caller's ``build_teacher_logits`` path).
    """
    _assert_teacher_detached(teacher_logits)
    per_token_loss = _VocabParallelTopkSoftCE.apply(student_logits, teacher_logits, k, vocab_parallel_group, roll_shift)
    return _masked_mean_or_global(per_token_loss, mask, global_normalization_factor)
