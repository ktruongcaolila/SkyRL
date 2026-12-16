# MTP draft-loss helpers: the positions both draft losses train (``mtp_draft_mask``) and their per-depth token counts,
# the hard-label loss and its alignment (see ``mtp_target_aligned``), and the distribution loss's packed (CP-sharded)
# mask. Megatron is imported inside the functions that use it, so CPU CI can import this module without the megatron
# extra.

from __future__ import annotations

from typing import TYPE_CHECKING, List, Optional, Tuple

import torch

from skyrl.train.fused_lm_head import FusedLmHeadBackend

if TYPE_CHECKING:
    from skyrl.backends.skyrl_train.distributed.megatron.rank_microbatch import (
        HostMicrobatch,
    )


def generated_token_mask(loss_mask: torch.Tensor, num_actions: int, seq_len: int) -> torch.Tensor:
    """``[batch, seq_len]`` bool: the trainable generated tokens. ``loss_mask`` (``[batch, num_actions]``) covers a
    row's last ``num_actions`` tokens."""
    mask = torch.zeros(loss_mask.shape[0], seq_len, dtype=torch.bool, device=loss_mask.device)
    if num_actions > 0:
        mask[:, seq_len - num_actions :] = loss_mask > 0
    return mask


def _segment_ids(attention_mask: torch.Tensor, sub_seq_lengths=None) -> torch.Tensor:
    """``[batch, seq]``: each real token's packed segment (its row, or its ``sub_seq_lengths`` sub-sequence), -1 on
    padding. Sub-sequences hold a row's real tokens in order, as ``segment_real_lengths`` counts them."""
    real = attention_mask.to(torch.bool)
    if sub_seq_lengths is None:
        rows = torch.arange(real.shape[0], device=real.device).unsqueeze(1).expand_as(real)
        return torch.where(real, rows, -1)
    lengths = segment_real_lengths(real, sub_seq_lengths).to(real.device)
    ids = torch.full(real.shape, -1, dtype=torch.long, device=real.device)
    ids[real] = torch.repeat_interleave(torch.arange(lengths.numel(), device=real.device), lengths)
    return ids


def mtp_draft_mask(
    depth: int,
    attention_mask: torch.Tensor,
    num_actions: int,
    loss_mask: torch.Tensor,
    sub_seq_lengths=None,
    *,
    generations_only: bool = True,
    real_sample_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """``[batch, seq]`` bool: the head positions both draft losses train at MTP ``depth``, and
    ``mtp_draft_token_counts`` counts. Position ``t`` trains when it and its target ``t + depth + 2`` are real tokens
    of the same row or packed sub-sequence and, with ``generations_only`` (``trainer.mtp.train_on_generations_only``),
    the target is a trainable generated token. The distribution loss's teacher, ``depth + 1`` on
    (``build_teacher_logits``), is then a real token of the segment too. A synthetic row (``real_sample_mask``
    False: DP or microbatch padding) trains nothing.

    Unpacked, a row's padding and its last ``depth + 2`` real tokens never train; packed, this is
    ``distribution_valid_mask``'s mask in the canonical layout.
    """
    shift = depth + 2
    segment = _segment_ids(attention_mask, sub_seq_lengths)
    mask = torch.zeros(segment.shape, dtype=torch.bool, device=segment.device)
    if shift < segment.shape[1]:
        head, target = segment[:, :-shift], segment[:, shift:]
        mask[:, :-shift] = (head >= 0) & (head == target)
        if generations_only:
            mask[:, :-shift] &= generated_token_mask(loss_mask, num_actions, segment.shape[1])[:, shift:]
    if real_sample_mask is not None:
        mask &= real_sample_mask.to(device=mask.device, dtype=torch.bool)[:, None]
    return mask


def mtp_target_aligned(
    token_lp: torch.Tensor, target_shift: int, heads: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """MTP log-probs moved to the columns of the tokens they score, and the mask of those that train.

    Args:
        token_lp: ``[batch, seq - 1]``; column ``s`` scores ``seq[s + target_shift]``.
        target_shift: ``d + 2`` for MTP depth ``d``.
        heads: ``[batch, seq]``; the head positions that train (``mtp_draft_mask``).

    Returns:
        ``(lp, valid)``, both ``[batch, seq]``: ``lp[:, c]`` scores token ``c`` from the position ``target_shift``
        earlier, zeroed where invalid; ``valid`` (in ``lp``'s dtype) is 1 where that position trains. The first
        ``target_shift`` tokens have no head position. Targets the log-prob helpers wrap or take from padding, or
        from the next packed sub-sequence, are never a head's in ``heads``.
    """
    batch, cols = token_lp.shape
    lp = token_lp.new_zeros(batch, cols + 1)
    valid = torch.zeros(batch, cols + 1, dtype=torch.bool, device=heads.device)
    if target_shift <= cols:
        lp[:, target_shift:] = token_lp[:, : cols + 1 - target_shift]
        valid[:, target_shift:] = heads[:, : cols + 1 - target_shift]
    return lp.masked_fill(~valid, 0.0), valid.to(lp.dtype)


def segment_real_lengths(attention_mask: torch.Tensor, sub_seq_lengths=None) -> torch.Tensor:
    """Real tokens per packed segment, in packing order: one segment per row, or each row's ``sub_seq_lengths``."""
    if sub_seq_lengths is None:
        return attention_mask.sum(-1, dtype=torch.long)
    return torch.cat([torch.as_tensor(row, dtype=torch.long).flatten() for row in sub_seq_lengths])


def distribution_valid_lengths(segment_lengths: torch.Tensor, depth: int) -> torch.Tensor:
    """Per packed segment, how many leading real tokens can train at MTP ``depth``: those whose target, ``depth + 2``
    tokens on, is a real token of the same segment (``mtp_draft_mask``)."""
    return (segment_lengths - (depth + 2)).clamp(min=0)


def distribution_valid_mask(
    segment_lengths: torch.Tensor,
    depth: int,
    cu_seqlens: torch.Tensor,
    cp_size: int = 1,
    cp_rank: int = 0,
    generated: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Boolean ``[1, T / cp_size]`` mask over this CP rank's shard of a packed stream whose segments start at
    ``cu_seqlens``: ``mtp_draft_mask``'s positions, packed. Those are the first ``distribution_valid_lengths`` tokens
    of each segment, whose target and teacher (``build_teacher_logits``) are real tokens of their segment; with
    ``generated``, the full stream's ``[1, T]`` generated-token mask (``generated_token_mask``, packed), only those
    whose target is a generated token."""
    cu_seqlens = cu_seqlens.to(torch.long)
    keep = distribution_valid_lengths(segment_lengths.to(cu_seqlens.device), depth)
    pos = torch.arange(int(cu_seqlens[-1]), device=cu_seqlens.device)
    seg = torch.searchsorted(cu_seqlens[1:], pos, right=True)
    mask = (pos - cu_seqlens[seg]) < keep[seg]
    shift = depth + 2
    if generated is not None and shift < mask.numel():
        # The kept positions' targets lie in their own segment, so the shift never reads the next one.
        mask[:-shift] &= generated.reshape(-1)[shift:].to(mask.device, torch.bool)
    if cp_size > 1:
        from skyrl.backends.skyrl_train.distributed.megatron.model_utils import (
            packed_cp_local_values,
        )

        mask = packed_cp_local_values(mask, cu_seqlens, cp_size, cp_rank)
    return mask.unsqueeze(0)


def mtp_draft_token_counts(
    micro_batches: List[HostMicrobatch], num_depths: int, *, generations_only: bool = True
) -> torch.Tensor:
    """Per MTP depth, the valid draft-loss tokens of the whole mini-batch: every microbatch, summed over DP. Both
    losses train the same positions (``mtp_draft_mask``), packed or not.

    The draft loss is a token mean over the mini-batch, like the policy loss's reduction, so each microbatch divides
    its CE sum by these counts. They are taken up front: under PP a microbatch's backward runs before later
    microbatches' forwards. Every DP rank runs ``forward_backward_mini_batch`` in lockstep, and its TP / CP / PP peers
    hold the same full sequences, so each rank counts its own microbatches once.
    """
    import megatron.core.parallel_state as mpu

    counts = torch.zeros(num_depths, dtype=torch.long)
    for batch in micro_batches:
        for depth in range(num_depths):
            valid = mtp_draft_mask(
                depth,
                batch.attention_mask,
                batch.num_actions,
                batch.loss.loss_mask,
                batch.sub_seq_lengths,
                generations_only=generations_only,
                real_sample_mask=batch.loss.real_sample_mask,
            )
            counts[depth] += int(valid.sum())
    counts = counts.to(torch.cuda.current_device())
    torch.distributed.all_reduce(counts, group=mpu.get_data_parallel_group(with_context_parallel=False))
    return counts.float()


def combine_depth_losses(per_depth: torch.Tensor, gamma: Optional[float] = None) -> torch.Tensor:
    """The draft loss from its ``[num_depths]`` per-depth losses: their mean, or with ``gamma``
    (``trainer.mtp.depth_loss_gamma``) their sum weighted by ``exp(-(j - 1) / gamma)`` for depth ``j``, the weights
    normalized to sum to 1."""
    if gamma is None:
        return per_depth.mean()
    weights = torch.exp(-torch.arange(per_depth.numel(), dtype=torch.float32, device=per_depth.device) / gamma)
    return (per_depth * (weights / weights.sum()).to(per_depth.dtype)).sum()


def mtp_hard_label_draft_loss(*args, depth_loss_gamma: Optional[float] = None, **kwargs) -> torch.Tensor:
    """``mtp_hard_label_depth_losses`` combined over the depths (``combine_depth_losses``)."""
    return combine_depth_losses(mtp_hard_label_depth_losses(*args, **kwargs), depth_loss_gamma)


def mtp_hard_label_depth_losses(
    student_outputs: List[torch.Tensor],
    *,
    fused: bool,
    lm_head_weight: Optional[torch.Tensor],
    sequences: Optional[torch.Tensor],
    seq_len: int,
    attention_mask: torch.Tensor,
    sub_seq_lengths: Optional[List[List[int]]],
    num_actions: int,
    loss_mask: torch.Tensor,
    cu_seqlens_padded: Optional[torch.Tensor],
    packed_sequences: Optional[torch.Tensor],
    tp_grp,
    tp_rank: int,
    chunk_size: Optional[int],
    fused_backend: FusedLmHeadBackend,
    token_counts: torch.Tensor,
    softcap: Optional[float] = None,
    generations_only: bool = True,
    real_sample_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """For each MTP depth ``d``, the sum over ``mtp_draft_mask``'s positions ``t`` of ``-log q_d(seq[t + 2 + d])``
    divided by ``token_counts[d]`` (the mini-batch's valid tokens; see ``mtp_draft_token_counts``): this microbatch's
    share of the mini-batch token mean, one per depth (``[num_depths]``). ``student_outputs`` holds each depth's hidden
    states when ``fused`` (scored with ``lm_head_weight`` through the fused LM-head op), else its logits.

    The token ids are the microbatch's loss inputs (``LossInputs``): packed, ``packed_sequences`` is the full
    ``[1, T]`` packed stream before CP sharding, whose segments start at ``cu_seqlens_padded``; unpacked
    (``cu_seqlens_padded`` is None), ``sequences`` is the canonical ``[batch, seq_len]`` batch. ``attention_mask``
    is canonical ``[batch, seq_len]`` either way.

    Scored through the policy's own packed / CP / fused-LM-head log-prob path, with the target shifted
    ``d + 2`` positions instead of one. With ``generations_only`` only generated (loss-mask) targets count: they are
    samples from the sampler that verifies the drafts. Otherwise every real target of the position's row or
    sub-sequence counts, the prompt's included, as in LM pretraining. The output weight is detached, so only the heads
    get gradient, as with Megatron's ``mtp_detach_heads=True`` (see ``MTPLossType``). ``chunk_size`` and
    ``fused_backend`` are the policy's ``mtp_loss_chunk_size`` and fused LM-head backend. ``softcap`` is the
    model's final logit softcap, which the fused op applies itself (the logits path gets it from the output layer).
    Synthetic rows (``real_sample_mask`` False) train nothing, as ``mtp_draft_token_counts`` counts none of them.
    """
    import megatron.core.parallel_state as mpu

    from skyrl.backends.skyrl_train.distributed.megatron.model_utils import (
        from_parallel_hidden_to_logprobs,
        from_parallel_hidden_to_logprobs_packed_sequences,
        from_parallel_logits_to_logprobs,
        from_parallel_logits_to_logprobs_packed_sequences,
    )

    extra = {}
    if fused:
        lm_head_weight = lm_head_weight.detach()
        # The block-sparse backend needs the policy's active spans; score every position here.
        extra["fused_backend"] = (
            FusedLmHeadBackend.TRITON if fused_backend == FusedLmHeadBackend.TRITON_BLOCK_SPARSE else fused_backend
        )
        extra["softcap"] = softcap
        packed_fn, unpacked_fn = from_parallel_hidden_to_logprobs_packed_sequences, from_parallel_hidden_to_logprobs
    else:
        packed_fn, unpacked_fn = from_parallel_logits_to_logprobs_packed_sequences, from_parallel_logits_to_logprobs
    per_depth = []
    for depth, head in enumerate(student_outputs):
        shift = depth + 2
        # The fused ops take the hidden states and the output weight in place of the logits.
        inputs = (head, lm_head_weight) if fused else (head,)
        v_local = int(lm_head_weight.shape[0]) if fused else int(head.shape[-1])
        kwargs = dict(
            vocab_start_index=tp_rank * v_local,
            vocab_end_index=(tp_rank + 1) * v_local,
            inference_only=False,
            chunk_size=chunk_size,
            **extra,
        )
        if cu_seqlens_padded is not None:
            # Labels come from the full packed sequence every rank holds, so they're right across CP chunk boundaries.
            token_lp = packed_fn(
                *inputs,
                packed_sequences,
                cu_seqlens_padded,
                seq_len,
                group=tp_grp,
                cp_group=mpu.get_context_parallel_group(),
                attention_mask=attention_mask,
                sub_seq_lengths=sub_seq_lengths,
                target_shift=shift,
                **kwargs,
            )
        else:
            # The helper rolls by one more, so column s scores seq[(s + shift) % seq_len]; its shift - 1
            # wrapped columns sit at or past seq_len - shift, where mtp_draft_mask has no head.
            rolled = torch.roll(sequences, shifts=-(shift - 1), dims=1)
            token_lp = unpacked_fn(*inputs, rolled, tp_group=tp_grp, cp_group=None, **kwargs)
        heads = mtp_draft_mask(
            depth,
            attention_mask,
            num_actions,
            loss_mask,
            sub_seq_lengths,
            generations_only=generations_only,
            real_sample_mask=real_sample_mask,
        )
        lp, valid = mtp_target_aligned(token_lp, shift, heads)
        per_depth.append(-(lp * valid).sum() / token_counts[depth].clamp(min=1.0))
    return torch.stack(per_depth)
