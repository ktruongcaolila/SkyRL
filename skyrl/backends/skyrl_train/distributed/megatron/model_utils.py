# Utils ported from NeMo-Aligner by way of NeMo-RL
# https://github.com/NVIDIA-NeMo/RL/blob/9301d36cbf847212430b84a27cfe6990f773b7cf/nemo_rl/distributed/model_utils.py#L4
# The original copyright is reproduced below:

#  Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import warnings
from functools import cache
from math import prod
from typing import Any, Optional

import megatron.core.parallel_state as mpu
import torch
import torch.distributed as dist

from skyrl.backends.skyrl_train.distributed.megatron.active_spans import ActiveSpans
from skyrl.backends.skyrl_train.utils.numerics import (
    expm1,
    log_softmax,
    log_softmax_parts,
    selected_log_softmax,
)
from skyrl.backends.skyrl_train.utils.packed_tensor import lengths_from_offsets
from skyrl.train.fused_lm_head import FusedLmHeadBackend


@torch.no_grad()
def _compute_distributed_log_softmax(
    vocab_parallel_logits: torch.Tensor, group: torch.distributed.ProcessGroup
) -> torch.Tensor:
    """Compute a stable distributed log softmax across tensor parallel workers.

    Taken from: https://github.com/NVIDIA/NeMo-Aligner/blob/9faab404f21994a7eb1d6ed5890b76152b941636/nemo_aligner/utils/distributed.py#L265

    Args:
        vocab_parallel_logits (torch.Tensor): Logits tensor with shape [batch_size, seq_length, vocab_size//TP]
            where TP is the tensor parallel size.
        group (torch.distributed.ProcessGroup): Process group for the all-reduce operations.

    Returns:
        torch.Tensor: Log softmax output with the same shape as input, but values represent
            log probabilities normalized across the full vocabulary dimension.
    """
    return log_softmax(vocab_parallel_logits, group)


@torch.no_grad()
def _distributed_log_softmax_parts(
    vocab_parallel_logits: torch.Tensor, group: torch.distributed.ProcessGroup
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(logits - max, max, log_normalizer)`` over the full vocabulary; see :func:`log_softmax_parts`."""
    return log_softmax_parts(vocab_parallel_logits, group)


class DistributedLogprob(torch.autograd.Function):
    """Custom autograd function for computing log probabilities in a distributed setting.

    Taken from https://github.com/NVIDIA/NeMo-Aligner/blob/9faab404f21994a7eb1d6ed5890b76152b941636/nemo_aligner/utils/distributed.py#L286
    """

    @staticmethod
    def forward(  # pyrefly: ignore[bad-override]  Always ignore torch.autograd.Function.forward's type since it's always more specific than the base class
        ctx: Any,
        vocab_parallel_logits: torch.Tensor,
        target: torch.Tensor,
        vocab_start_index: int,
        vocab_end_index: int,
        group: torch.distributed.ProcessGroup,
        inference_only: bool = False,
    ) -> torch.Tensor:
        # Create a mask of valid vocab ids (1 means it needs to be masked).
        target_mask = (target < vocab_start_index) | (target >= vocab_end_index)
        masked_target = target - vocab_start_index
        masked_target[target_mask] = 0

        shifted, maximum, log_normalizer = _distributed_log_softmax_parts(vocab_parallel_logits, group=group)
        # fp64 selected log-probs; the shard that owns no target contributes an exact 0 to the sum.
        log_probs = selected_log_softmax(
            vocab_parallel_logits, masked_target.unsqueeze(-1), maximum, log_normalizer
        ).squeeze(-1)
        log_probs[target_mask] = 0.0
        vocab_log_probs = shifted.sub_(log_normalizer)

        torch.distributed.all_reduce(
            log_probs,
            op=torch.distributed.ReduceOp.SUM,
            group=group,
        )

        if not inference_only:
            # only save for backward when we have inference only=False. The backward uses this shard's
            # fp32 selected log-prob, as ChunkedDistributedLogprob recomputes it, so the two match exactly.
            selected_log_probs = vocab_log_probs.gather(-1, masked_target.unsqueeze(-1)).squeeze(-1)
            ctx.save_for_backward(vocab_log_probs.exp_(), selected_log_probs, target_mask, masked_target)

        return log_probs

    @staticmethod
    def backward(
        ctx: Any,
        *grad_outputs: torch.Tensor,
    ) -> tuple[torch.Tensor, None, None, None, None, None, None]:
        grad_output = grad_outputs[0]
        softmax, selected_log_probs, target_mask, masked_target = ctx.saved_tensors

        grad_input = softmax.neg()
        grad_input.scatter_(
            -1,
            masked_target.unsqueeze(-1),
            torch.where(
                target_mask,
                grad_input.gather(-1, masked_target.unsqueeze(-1)).squeeze(-1),
                -expm1(selected_log_probs),
            ).unsqueeze(-1),
        )
        # grad_output is fp64 (fp64 log-probs); cast the per-row scalar so the vocabulary math stays fp32.
        grad_input.mul_(grad_output.to(grad_input.dtype).unsqueeze(-1))
        return grad_input, None, None, None, None, None, None


class ChunkedDistributedLogprob(torch.autograd.Function):
    """Custom autograd function for computing log probabilities in a distributed setting.

    The log probabilities computation is chunked in the sequence dimension
    to mitigate GPU OOM (especially during backward pass).
    In addition, logits casting from float16 or bfloat16 -> float32 is performed
    inside the chunk loop to avoid materializing a whole float32 logits tensor.

    Adapted from https://github.com/NVIDIA/NeMo-Aligner/blob/9faab404f21994a7eb1d6ed5890b76152b941636/nemo_aligner/utils/distributed.py#L286
    """

    @staticmethod
    def forward(  # pyrefly: ignore[bad-override]  Always ignore torch.autograd.Function.forward's type since it's always more specific than the base class
        ctx: Any,
        vocab_parallel_logits: torch.Tensor,
        target: torch.Tensor,
        vocab_start_index: int,
        vocab_end_index: int,
        chunk_size: int,
        tp_group: torch.distributed.ProcessGroup,
        inference_only: bool = False,
    ) -> torch.Tensor:
        # Create a mask of valid vocab ids (1 means it needs to be masked).
        target_mask = (target < vocab_start_index) | (target >= vocab_end_index)
        masked_target = target - vocab_start_index
        masked_target[target_mask] = 0

        seq_size = int(vocab_parallel_logits.shape[1])
        num_chunks = (seq_size + chunk_size - 1) // chunk_size
        all_log_probs = []

        for chunk_idx in range(num_chunks):
            chunk_start = chunk_idx * chunk_size
            chunk_end = min(seq_size, (chunk_idx + 1) * chunk_size)

            logits = vocab_parallel_logits[:, chunk_start:chunk_end, :]

            # Drop the shifted chunk at once so the next chunk's does not coexist with it.
            maximum, log_normalizer = _distributed_log_softmax_parts(logits, group=tp_group)[1:]
            log_probs = selected_log_softmax(
                logits, masked_target[:, chunk_start:chunk_end].unsqueeze(-1), maximum, log_normalizer
            ).squeeze(-1)
            log_probs[target_mask[:, chunk_start:chunk_end]] = 0.0

            torch.distributed.all_reduce(
                log_probs,
                op=torch.distributed.ReduceOp.SUM,
                group=tp_group,
            )

            all_log_probs.append(log_probs)

        log_probs = torch.cat(all_log_probs, dim=1)

        if not inference_only:
            # only save for backward when we have inference only=False
            ctx.save_for_backward(vocab_parallel_logits, target_mask, masked_target)
            ctx.chunk_size = chunk_size
            ctx.tp_group = tp_group

        return log_probs

    @staticmethod
    def backward(
        ctx: Any,
        *grad_outputs: torch.Tensor,
    ) -> tuple[torch.Tensor, None, None, None, None, None, None]:
        grad_output = grad_outputs[0]
        vocab_parallel_logits, target_mask, masked_target = ctx.saved_tensors
        chunk_size = ctx.chunk_size
        tp_group = ctx.tp_group

        partition_vocab_size = int(vocab_parallel_logits.shape[-1])
        seq_size = int(vocab_parallel_logits.shape[1])
        num_chunks = (seq_size + chunk_size - 1) // chunk_size

        batch_size = int(vocab_parallel_logits.shape[0])

        # Stream chunk grads into a preallocated buffer instead of keeping every
        # chunk alive until torch.cat. Each chunk owns one contiguous seq slice.
        grad_input = torch.empty(
            (batch_size, seq_size, partition_vocab_size),
            dtype=torch.float32,
            device=vocab_parallel_logits.device,
        )

        for chunk_idx in range(num_chunks):
            chunk_start = chunk_idx * chunk_size
            chunk_end = min(seq_size, (chunk_idx + 1) * chunk_size)
            chunk_len = chunk_end - chunk_start

            logits = vocab_parallel_logits[:, chunk_start:chunk_end, :]

            softmax_output = _compute_distributed_log_softmax(
                logits,
                group=tp_group,
            )
            selected_log_probs = softmax_output.gather(
                -1, masked_target[:, chunk_start:chunk_end].unsqueeze(-1)
            ).squeeze(-1)
            softmax_output = softmax_output.exp_()

            # Build -p in place, then overwrite the target with -expm1(log p_y).
            # This preserves small target gradients without a vocabulary-sized one-hot.
            chunk_target_mask = target_mask[:, chunk_start:chunk_end]
            chunk_masked_target = masked_target[:, chunk_start:chunk_end]
            # grad_output is fp64 (fp64 log-probs); fp32 per-row scalars keep the vocabulary math fp32
            # and match DistributedLogprob's backward bit for bit.
            chunk_grad_output = grad_output[:, chunk_start:chunk_end].to(softmax_output.dtype)

            row = torch.arange(batch_size, device=softmax_output.device).view(-1, 1).expand(-1, chunk_len).reshape(-1)
            col = torch.arange(chunk_len, device=softmax_output.device).expand(batch_size, -1).reshape(-1)
            # Flat offset to the start of each [b, s, :] row in the chunk's flattened tensor.
            flat_idx = (row * chunk_len + col) * partition_vocab_size

            valid_mask = ~chunk_target_mask
            flat_chosen = flat_idx.masked_select(valid_mask.reshape(-1)) + chunk_masked_target.masked_select(valid_mask)

            # `neg` is zero-copy; the subsequent mul_ writes in place.
            chunk_grad_input = softmax_output.neg_()
            chunk_grad_input.mul_(chunk_grad_output.unsqueeze(-1))

            grad_output_selected = (-expm1(selected_log_probs) * chunk_grad_output).masked_select(valid_mask)
            chunk_grad_input.view(-1).scatter_(0, flat_chosen, grad_output_selected.to(chunk_grad_input.dtype))

            # Write this chunk into its non-overlapping sequence slice.
            grad_input[:, chunk_start:chunk_end, :] = chunk_grad_input
            del softmax_output, chunk_grad_input

        # if you add an argument to the forward method, then you must add a corresponding None here
        return grad_input, None, None, None, None, None, None


def _capped_chunk_logits(
    logits: torch.Tensor, softcap: Optional[float], temperature: float
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Apply a final logit softcap (in fp32), then the temperature, to chunk logits.

    Returns ``(softcap * tanh(z / softcap) / temperature, tanh(z / softcap))``; backward needs the
    tanh (``d/dz = (1 - tanh²) / temperature``). Without a softcap the callers fold the
    temperature into the weight, and this returns ``(logits, None)``.
    """
    if softcap is None:
        return logits, None
    tanh = torch.tanh(logits.float() / softcap)
    return tanh * (softcap / temperature), tanh


class FusedLinearChunkedDistributedLogprob(torch.autograd.Function):
    """Fused LM-head + distributed token-logprob, chunked over the sequence.

    This brings the Liger fused-linear-cross-entropy memory technique
    (https://github.com/linkedin/Liger-Kernel) to Megatron RL: the per-token
    log-prob is computed straight from the decoder ``hidden`` states and the
    output-layer ``weight`` without ever building the logits. We generalize it
    beyond Liger's stock kernel along two axes Liger does not cover — Megatron
    **tensor/vocab + context parallelism** (the cross-rank max / sum-exp /
    chosen-logit all-reduces) and **per-token log-probs** (Liger's FLCE only
    supports reduction='mean'/'sum' in backward, not 'none').

    Identical math to :class:`ChunkedDistributedLogprob`, but the output-layer
    matmul ``logits = hidden @ weightᵀ`` is folded into the chunk loop so the
    full ``[B, S, V//TP]`` logits tensor (and, in backward, its float32
    gradient) is *never* materialized. Only ``hidden`` and ``weight`` are saved
    for backward; per-chunk logits are recomputed. Peak memory for this op drops
    from O(S · V//TP) to O(chunk · V//TP) + O(S · H), which is what makes
    very long contexts (e.g. 262k) fit.

    Args mirror ``ChunkedDistributedLogprob`` with ``vocab_parallel_logits``
    replaced by ``(hidden, weight)``:
        hidden: [B, S, H]                (decoder output, this CP/TP rank)
        weight: [V//TP, H]               (output-layer weight, this TP rank)
        target: [B, S]                   (already rolled by the caller)
        softcap: final logit softcap (``softcap * tanh(logits / softcap)``, e.g. Beam), or None.
        temperature: applied after the softcap; only used with a softcap (otherwise the caller
            folds it into ``weight``).
    """

    @staticmethod
    def forward(  # pyrefly: ignore[bad-override]
        ctx: Any,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        target: torch.Tensor,
        vocab_start_index: int,
        vocab_end_index: int,
        chunk_size: int,
        tp_group: torch.distributed.ProcessGroup,
        inference_only: bool = False,
        compute_entropy: bool = False,
        entropy_requires_grad: bool = False,
        softcap: Optional[float] = None,
        temperature: float = 1.0,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if entropy_requires_grad and not compute_entropy:
            raise ValueError("entropy_requires_grad=True requires compute_entropy=True")
        if entropy_requires_grad and inference_only:
            raise ValueError("entropy gradients are unavailable with inference_only=True")
        target_mask = (target < vocab_start_index) | (target >= vocab_end_index)
        masked_target = target - vocab_start_index
        masked_target[target_mask] = 0

        seq_size = int(hidden.shape[1])
        num_chunks = (seq_size + chunk_size - 1) // chunk_size
        all_log_probs = []
        all_entropy = []

        for chunk_idx in range(num_chunks):
            chunk_start = chunk_idx * chunk_size
            chunk_end = min(seq_size, (chunk_idx + 1) * chunk_size)

            # Fused output projection for this chunk only; the log-softmax
            # works in fp32, so a full fp32 logits tensor is never materialized.
            # Cast hidden to the weight dtype first (matches what the
            # ColumnParallelLinear output layer does: hidden may be bf16 while
            # the output weight is fp32, or vice versa).
            logits = torch.matmul(hidden[:, chunk_start:chunk_end, :].to(weight.dtype), weight.t())
            logits, _ = _capped_chunk_logits(logits, softcap, temperature)

            shifted, maximum, log_normalizer = _distributed_log_softmax_parts(logits, group=tp_group)
            selected_log_probs = selected_log_softmax(
                logits, masked_target[:, chunk_start:chunk_end].unsqueeze(-1), maximum, log_normalizer
            ).squeeze(-1)
            del logits
            if compute_entropy:
                distributed_log_probs = shifted.sub_(log_normalizer)
                entropy = -distributed_log_probs.exp().mul_(distributed_log_probs).sum(dim=-1)
                torch.distributed.all_reduce(entropy, group=tp_group)
                all_entropy.append(entropy)
                del distributed_log_probs
            del shifted
            selected_log_probs[target_mask[:, chunk_start:chunk_end]] = 0.0
            all_log_probs.append(selected_log_probs)

        # Defer the cross-TP combine to a single all_reduce over the full [B, S]
        # log-prob tensor instead of one per chunk. Each rank holds the log-prob
        # for targets in its own vocab shard (0 elsewhere), and SUM is
        # associative across the sequence concat, so this is numerically
        # identical to reducing per chunk while cutting the number of (blocking)
        # collective calls from num_chunks to 1 (e.g. 256 -> 1 at S=262k,
        # chunk=1024), removing the per-chunk launch/sync overhead.
        log_probs = torch.cat(all_log_probs, dim=1)
        torch.distributed.all_reduce(
            log_probs,
            op=torch.distributed.ReduceOp.SUM,
            group=tp_group,
        )

        if not inference_only:
            ctx.save_for_backward(hidden, weight, target_mask, masked_target)
            ctx.chunk_size = chunk_size
            ctx.tp_group = tp_group
            ctx.entropy_requires_grad = entropy_requires_grad
            ctx.softcap = softcap
            ctx.temperature = temperature

        if not compute_entropy:
            return log_probs

        entropy = torch.cat(all_entropy, dim=1)
        if not entropy_requires_grad:
            ctx.mark_non_differentiable(entropy)
        return log_probs, entropy

    @staticmethod
    def backward(
        ctx: Any,
        *grad_outputs: torch.Tensor,
    ) -> tuple[Optional[torch.Tensor], ...]:
        grad_output = grad_outputs[0]
        grad_entropy = grad_outputs[1] if ctx.entropy_requires_grad else None
        hidden, weight, target_mask, masked_target = ctx.saved_tensors
        chunk_size = ctx.chunk_size
        tp_group = ctx.tp_group

        partition_vocab_size = int(weight.shape[0])
        hidden_size = int(weight.shape[1])
        batch_size = int(hidden.shape[0])
        seq_size = int(hidden.shape[1])
        num_chunks = (seq_size + chunk_size - 1) // chunk_size

        # grad_hidden has the same (small) [B, S, H] shape as the input; the
        # weight grad is accumulated in fp32. The full [B, S, V//TP] logit grad
        # is never built — each chunk's logit grad is immediately projected onto
        # grad_hidden / grad_weight and then freed.
        # A frozen output layer (LoRA, or any run that does not train the LM head) needs no
        # weight gradient: skip the per-chunk [V//TP, H] GEMM and the fp32 accumulator.
        compute_weight_grad = ctx.needs_input_grad[1]
        grad_hidden = torch.empty_like(hidden)
        grad_weight = (
            torch.zeros((partition_vocab_size, hidden_size), dtype=torch.float32, device=weight.device)
            if compute_weight_grad
            else None
        )
        entropy_grad_needed = ctx.entropy_requires_grad and grad_entropy is not None

        for chunk_idx in range(num_chunks):
            chunk_start = chunk_idx * chunk_size
            chunk_end = min(seq_size, (chunk_idx + 1) * chunk_size)
            chunk_len = chunk_end - chunk_start

            h_chunk = hidden[:, chunk_start:chunk_end, :]
            logits = torch.matmul(h_chunk.to(weight.dtype), weight.t())
            logits, tanh = _capped_chunk_logits(logits, ctx.softcap, ctx.temperature)
            distributed_log_probs = _compute_distributed_log_softmax(logits, group=tp_group)
            del logits
            selected_log_probs = distributed_log_probs.gather(
                -1, masked_target[:, chunk_start:chunk_end].unsqueeze(-1)
            ).squeeze(-1)
            if ctx.entropy_requires_grad:
                softmax_output = distributed_log_probs.exp()
                # The log-prob buffer now holds p * log p.
                chunk_entropy = -distributed_log_probs.mul_(softmax_output).sum(dim=-1)
                torch.distributed.all_reduce(chunk_entropy, group=tp_group)
            else:
                softmax_output = distributed_log_probs.exp_()

            # Reuse the chunk buffer and overwrite the target gradient directly.
            chunk_target_mask = target_mask[:, chunk_start:chunk_end]
            chunk_masked_target = masked_target[:, chunk_start:chunk_end]
            chunk_grad_output = (
                grad_output[:, chunk_start:chunk_end].to(softmax_output.dtype)
                if grad_output is not None
                else torch.zeros_like(softmax_output[..., 0])
            )

            row = torch.arange(batch_size, device=softmax_output.device).view(-1, 1).expand(-1, chunk_len).reshape(-1)
            col = torch.arange(chunk_len, device=softmax_output.device).expand(batch_size, -1).reshape(-1)
            flat_idx = (row * chunk_len + col) * partition_vocab_size

            valid_mask = ~chunk_target_mask
            flat_chosen = flat_idx.masked_select(valid_mask.reshape(-1)) + chunk_masked_target.masked_select(valid_mask)

            if entropy_grad_needed:
                # dH/dz = -p * (log p + H), built in the p * log p buffer.
                chunk_grad_entropy = grad_entropy[:, chunk_start:chunk_end].unsqueeze(-1)
                distributed_log_probs.addcmul_(softmax_output, chunk_entropy.unsqueeze(-1))
                distributed_log_probs.mul_(chunk_grad_entropy.neg())
            grad_logits = softmax_output.neg_()
            grad_logits.mul_(chunk_grad_output.unsqueeze(-1))
            grad_output_selected = (-expm1(selected_log_probs) * chunk_grad_output).masked_select(valid_mask)
            grad_logits.view(-1).scatter_(0, flat_chosen, grad_output_selected.to(grad_logits.dtype))
            if entropy_grad_needed:
                grad_logits.add_(distributed_log_probs)
            if tanh is not None:
                # Chain through the softcap and temperature: d/dz = (1 - tanh²) / T.
                grad_logits.mul_(tanh.square_().neg_().add_(1.0).div_(ctx.temperature))

            grad_logits = grad_logits.to(dtype=weight.dtype)  # [B, cs, V//TP]
            del distributed_log_probs, softmax_output

            # Project chunk logit-grad back to hidden / weight grads.
            grad_hidden[:, chunk_start:chunk_end, :] = torch.matmul(grad_logits, weight)
            if compute_weight_grad:
                grad_logits_2d = grad_logits.reshape(-1, partition_vocab_size)
                h_2d = h_chunk.reshape(-1, hidden_size)
                # Run the [V//TP, H] weight-grad matmul in the low-precision compute
                # dtype (grad_logits.dtype == weight.dtype) so it hits Tensor Cores,
                # then cast up to fp32 for the accumulator. This matches what
                # ColumnParallelLinear's own backward does and is much faster / uses
                # less memory than an fp32 matmul, while the cross-chunk accumulation
                # still happens in fp32.
                grad_weight.add_(torch.matmul(grad_logits_2d.t(), h_2d.to(dtype=grad_logits.dtype)).to(torch.float32))

        # forward args: hidden, weight, target, vocab_start, vocab_end,
        # chunk_size, tp_group, inference_only, compute_entropy, entropy_requires_grad,
        # softcap, temperature
        grad_weight_out = grad_weight.to(weight.dtype) if compute_weight_grad else None
        grads = (grad_hidden, grad_weight_out, None, None, None, None, None, None, None, None, None, None)
        return grads[: len(ctx.needs_input_grad)]


def _fused_lm_head_logprob_apply(
    backend: str,
    hidden: torch.Tensor,
    weight: torch.Tensor,
    target: torch.Tensor,
    vocab_start_index: int,
    vocab_end_index: int,
    chunk_size: int,
    tp_group: torch.distributed.ProcessGroup,
    inference_only: bool,
    active_mask: Optional[torch.Tensor] = None,
    active_spans: Optional[ActiveSpans] = None,
    compute_entropy: bool = False,
    entropy_requires_grad: bool = False,
    softcap: Optional[float] = None,
    temperature: float = 1.0,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Dispatch the fused LM-head token-logprob to the requested backend.

    ``"torch"`` uses :class:`FusedLinearChunkedDistributedLogprob`; both Triton
    backends require CUDA and Triton; import and execution errors propagate.
    Both return TP-combined ``[B, S]``
    log-probs and, when requested, entropy. ``entropy_requires_grad`` keeps the
    entropy output in the fused backward graph for an RL entropy bonus. Only the
    torch backend applies a final logit ``softcap`` (and then ``temperature``);
    with a softcap, both Triton backends fall back to it.
    """
    if entropy_requires_grad and not compute_entropy:
        raise ValueError("entropy_requires_grad=True requires compute_entropy=True")
    triton_backends = (FusedLmHeadBackend.TRITON, FusedLmHeadBackend.TRITON_BLOCK_SPARSE)
    if backend in triton_backends and softcap is not None:
        warnings.warn(
            f"fused_lm_head_logprob_backend={backend!r} has no final logit softcap; using the PyTorch backend.",
            stacklevel=2,
        )
        backend = FusedLmHeadBackend.TORCH
    if backend in triton_backends:
        from skyrl.backends.skyrl_train.distributed.megatron.fused_linear_logprob_triton import (
            FusedLinearLogprobTriton,
        )

        return FusedLinearLogprobTriton.apply(
            hidden,
            weight,
            target,
            vocab_start_index,
            vocab_end_index,
            chunk_size,
            tp_group,
            inference_only,
            active_mask,
            active_spans,
            compute_entropy,
            entropy_requires_grad,
        )

    result = FusedLinearChunkedDistributedLogprob.apply(
        hidden,
        weight,
        target,
        vocab_start_index,
        vocab_end_index,
        chunk_size,
        tp_group,
        inference_only,
        compute_entropy,
        entropy_requires_grad,
        softcap,
        temperature,
    )
    if compute_entropy:
        logprobs, entropy = result
    else:
        logprobs = result
    if active_mask is not None:
        active_mask = active_mask.to(torch.bool)
        logprobs = logprobs.masked_fill(~active_mask, 0.0)
    if not compute_entropy:
        return logprobs  # type: ignore[no-any-return]
    if active_mask is not None:
        entropy = entropy.masked_fill(~active_mask, 0.0)
    return logprobs, entropy


def from_parallel_logits_to_logprobs(
    vocab_parallel_logits: torch.Tensor,
    target: torch.Tensor,
    vocab_start_index: int,
    vocab_end_index: int,
    tp_group: torch.distributed.ProcessGroup,
    inference_only: bool = False,
    cp_group: Optional[torch.distributed.ProcessGroup] = None,
    chunk_size: Optional[int] = None,
) -> torch.Tensor:
    """Get log probabilities from TP+CP sharded vocab logits.

    Args:
        vocab_parallel_logits (torch.Tensor): Logits tensor with shape [batch_size, seq_len // CP, vocab_size // TP]
            where TP is the tensor parallel size.
        target (torch.Tensor): Target token indices with shape [batch_size, seq_len].
            NOTE: Must be the unmodified targets as this function will shift them internally.
        vocab_start_index (int): Starting vocabulary index for this worker's partition.
        vocab_end_index (int): Ending vocabulary index for this worker's partition.
        tp_group (torch.distributed.ProcessGroup): Process group for distributed communication.
        inference_only (bool, optional): If True, tensors won't be saved for backward pass. Defaults to False.
        cp_group (torch.distributed.ProcessGroup, optional): Context parallelism process group. Defaults to None.
        chunk_size (int, optional): Sequence dimension chunk size for computing the log probabilities.

    Returns:
        torch.Tensor: Log probabilities tensor with shape [batch_size, seq_len-1].
            The sequence dimension is reduced by 1 due to the target shifting.

    Taken from: https://github.com/NVIDIA/NeMo-Aligner/blob/9faab404f21994a7eb1d6ed5890b76152b941636/nemo_aligner/utils/distributed.py#L354
    """
    target = target.roll(shifts=-1, dims=-1)
    cp_size = 1 if cp_group is None else torch.distributed.get_world_size(cp_group)
    pad_len = 0
    # if cp_size > 1:
    # Pad the targets to local size * cp_size
    pad_len = vocab_parallel_logits.shape[1] * cp_size - target.shape[1]
    if pad_len > 0:
        target = torch.nn.functional.pad(target, (0, pad_len), value=0)

    # Shard the targets by context parallelism
    cp_rank = torch.distributed.get_rank(cp_group)
    target = _get_tokens_on_this_cp_rank(target, cp_rank, cp_size, seq_dim=1)

    # Only use the chunked path when chunking actually splits the sequence into
    # multiple chunks. When chunk_size >= seq_len the whole sequence is one
    # chunk, but ChunkedDistributedLogprob still saves the raw
    # vocab_parallel_logits and recomputes softmax in backward (~3x peak memory
    # vs DistributedLogprob's ~2x), so chunking actively hurts in that regime.
    seq_len_local = vocab_parallel_logits.shape[1]
    if chunk_size is not None and chunk_size < seq_len_local:
        logprobs: torch.Tensor = ChunkedDistributedLogprob.apply(  # type: ignore
            vocab_parallel_logits,
            target,
            vocab_start_index,
            vocab_end_index,
            chunk_size,
            tp_group,
            inference_only,
        ).contiguous()
    else:
        logprobs: torch.Tensor = DistributedLogprob.apply(  # type: ignore
            vocab_parallel_logits,
            target,
            vocab_start_index,
            vocab_end_index,
            tp_group,
            inference_only,
        ).contiguous()

    if cp_size > 1:
        # we need to gather the logits by context parallelism
        logprobs = allgather_cp_sharded_tensor(logprobs, cp_group, seq_dim=1)  # , unpadded_seqlen=target.shape[1])

    if pad_len > 0:
        logprobs = logprobs[:, :-pad_len]

    return logprobs[:, :-1]


def from_parallel_logits_to_logprobs_packed_sequences(
    vocab_parallel_logits: torch.Tensor,
    target: torch.Tensor,
    cu_seqlens_padded: torch.Tensor,
    unpacked_seqlen: int,
    vocab_start_index: int,
    vocab_end_index: int,
    group: torch.distributed.ProcessGroup,
    inference_only: bool = False,
    cp_group: Optional[torch.distributed.ProcessGroup] = None,
    chunk_size: Optional[int] = None,
    attention_mask: Optional[torch.Tensor] = None,
    sub_seq_lengths: Optional[list[list[int]]] = None,
    targets_rolled: bool = False,
    target_shift: int = 1,
) -> torch.Tensor:
    """Get log probabilities from TP sharded vocab logits for packed sequences.

    Every tensor argument is already on the logits' device; Megatron uploads them with the
    microbatch.

    Args:
        vocab_parallel_logits (torch.Tensor): Packed logits tensor with shape [1, T // CP, vocab_size//TP]
            where T is the total number of tokens across all packed sequences.
        target (torch.Tensor): Packed target token indices with shape [1, T].
            NOTE: Must be the unmodified targets as this function will shift them internally,
            unless ``targets_rolled``.
        cu_seqlens (torch.Tensor): Cumulative sequence lengths tensor with shape [batch_size + 1].
            cu_seqlens[i] indicates the start position of sequence i in the packed format.
        unpacked_seqlen (int): The length of the unpacked sequence tensor.
        vocab_start_index (int): Starting vocabulary index for this worker's partition.
        vocab_end_index (int): Ending vocabulary index for this worker's partition.
        group (torch.distributed.ProcessGroup): Process group for distributed communication.
        inference_only (bool, optional): If True, tensors won't be saved for backward pass. Defaults to False.
        cp_group (torch.distributed.ProcessGroup, optional): Context parallelism process group. Defaults to None.
        chunk_size (int, optional): Sequence dimension chunk size for computing the log probabilities.
        attention_mask (torch.Tensor, optional): Original unpacked attention mask with shape [batch_size, unpacked_seqlen].
            When provided, packed log probabilities are scattered back to their original padded sequence positions.
        sub_seq_lengths (list[list[int]], optional): Per-row sub-sequence lengths for controller-side sequence packing.
            When provided, ``cu_seqlens_padded`` is interpreted as one entry per sub-sequence, and output values are
            scattered back to the row offsets used by ``PackedDataCollator``.
        targets_rolled (bool, optional): ``target`` is already this CP rank's ``[1, T // CP]`` next-token
            targets, as built by :func:`packed_rolled_targets`.
        target_shift (int, optional): Position ``t`` scores the token ``target_shift`` positions ahead within
            its sequence. ``1`` is next-token log-probs; an MTP head at depth ``d`` (0-based) uses ``d + 2``.
            The last ``target_shift`` positions of each sequence wrap around and must be masked by the caller.
            Not used with ``targets_rolled``, whose targets are already shifted.

    Returns:
        torch.Tensor: Unpacked log probabilities tensor with shape [batch_size, unpacked_seqlen-1].
            The total length is reduced by batch_size due to target shifting (one token per sequence).
    """
    # This packed logprob path has been verified by Megatron GSM8K E2E runs covering no-CP, CP ring, and CP a2a.
    # Remove batch dimension to work with [T, vocab_size] and [T]
    vocab_parallel_logits = vocab_parallel_logits.squeeze(0)
    target = target.squeeze(0)

    batch_size = len(sub_seq_lengths) if sub_seq_lengths is not None else cu_seqlens_padded.shape[0] - 1
    cp_size = 1 if cp_group is None else torch.distributed.get_world_size(cp_group)
    cp_rank = 0 if cp_group is None else torch.distributed.get_rank(cp_group)
    if attention_mask is not None:
        attention_mask = attention_mask.to(torch.bool)

    cu_seqlens_padded = cu_seqlens_padded.to(torch.long)
    if targets_rolled and target_shift != 1:
        raise ValueError("target_shift applies to unrolled targets; rolled targets are already shifted")
    rolled_targets = (
        target
        if targets_rolled
        else packed_rolled_targets(target, cu_seqlens_padded, cp_size, cp_rank, target_shift=target_shift)
    )

    # Add batch dimension back for DistributedLogprob
    rolled_targets = rolled_targets.unsqueeze(0)
    vocab_parallel_logits = vocab_parallel_logits.unsqueeze(0)

    # Apply distributed log probability computation.
    #
    # Only use the chunked path when chunking actually splits the sequence into
    # multiple chunks. When chunk_size >= seq_len the whole sequence is one
    # chunk, but ChunkedDistributedLogprob still saves the raw
    # vocab_parallel_logits and recomputes softmax in backward (~3x peak memory
    # vs DistributedLogprob's ~2x), so chunking actively hurts in that regime.
    seq_len_local = vocab_parallel_logits.shape[1]
    if chunk_size is not None and chunk_size < seq_len_local:
        probs: torch.Tensor = ChunkedDistributedLogprob.apply(  # type: ignore
            vocab_parallel_logits,
            rolled_targets,
            vocab_start_index,
            vocab_end_index,
            chunk_size,
            group,
            inference_only,
        ).contiguous()
    else:
        probs: torch.Tensor = DistributedLogprob.apply(  # type: ignore
            vocab_parallel_logits,
            rolled_targets,
            vocab_start_index,
            vocab_end_index,
            group,
            inference_only,
        ).contiguous()

    # Remove batch dimension for filtering
    probs = probs.squeeze(0)

    # Ensure probs is 1D after squeezing
    if probs.dim() != 1:
        raise ValueError(
            f"Expected probs to be 1D after squeezing, but got shape {probs.shape}. "
            f"Original shape before squeeze: {probs.unsqueeze(0).shape}"
        )

    if cp_size > 1:
        probs = allgather_cp_sharded_packed_tensor(probs, cu_seqlens_padded, cp_group)

    out_logprobs = torch.zeros((batch_size, unpacked_seqlen - 1), dtype=probs.dtype, device=probs.device)
    _, _, seq_indices, seq_offsets, seq_lens_padded = _packed_sequence_indices(
        cu_seqlens_padded, probs.shape[0], probs.device
    )

    if sub_seq_lengths is not None:
        row_indices, row_offsets, seq_lens = _packed_subseq_row_indices_offsets_and_lens(
            cu_seqlens_padded, sub_seq_lengths, probs.device
        )
        valid_counts = torch.clamp(seq_lens - 1, min=0)
        packed_mask = seq_offsets < valid_counts[seq_indices]
        output_cols = row_offsets[seq_indices[packed_mask]] + seq_offsets[packed_mask]
        output_rows = row_indices[seq_indices[packed_mask]]
        output_in_bounds = output_cols < unpacked_seqlen - 1
        out_logprobs[output_rows[output_in_bounds], output_cols[output_in_bounds]] = probs[packed_mask][
            output_in_bounds
        ]
        return out_logprobs

    if attention_mask is not None:
        seq_lens = attention_mask.sum(dim=1, dtype=torch.long)
        token_ordinals = attention_mask.to(torch.long).cumsum(dim=1)
        output_mask = attention_mask[:, :-1] & (token_ordinals[:, :-1] < seq_lens.unsqueeze(1))
        valid_counts = torch.clamp(seq_lens - 1, min=0)
        packed_mask = seq_offsets < valid_counts[seq_indices]
        out_logprobs[output_mask] = probs[packed_mask]
        return out_logprobs

    valid_counts = torch.clamp(seq_lens_padded - 1, min=0)
    packed_mask = (seq_offsets < valid_counts[seq_indices]) & (seq_offsets < unpacked_seqlen - 1)
    out_logprobs[seq_indices[packed_mask], seq_offsets[packed_mask]] = probs[packed_mask]

    return out_logprobs


def from_parallel_hidden_to_logprobs(
    hidden: torch.Tensor,
    lm_head_weight: torch.Tensor,
    target: torch.Tensor,
    vocab_start_index: int,
    vocab_end_index: int,
    tp_group: torch.distributed.ProcessGroup,
    inference_only: bool = False,
    cp_group: Optional[torch.distributed.ProcessGroup] = None,
    chunk_size: Optional[int] = None,
    temperature: float = 1.0,
    fused_backend: str = "torch",
    active_mask: Optional[torch.Tensor] = None,
    active_spans: Optional[ActiveSpans] = None,
    return_entropy: bool = False,
    entropy_requires_grad: bool = False,
    softcap: Optional[float] = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Fused-LM-head variant of :func:`from_parallel_logits_to_logprobs`.

    Takes the decoder ``hidden`` states [B, S//CP, H] and the output-layer
    ``lm_head_weight`` [V//TP, H] instead of pre-computed vocab-parallel logits,
    and folds the output projection into the chunked logprob op so the full
    logits tensor is never materialized. Numerically identical to
    ``from_parallel_logits_to_logprobs((hidden @ lm_head_weightᵀ) / temperature, ...)``.

    ``temperature`` scaling is applied by dividing the weight (``hidden @
    (W/T)ᵀ == logits/T``); autograd then chains the ``1/T`` factor onto both
    ``grad_hidden`` and ``grad_weight`` exactly, so the op itself stays
    temperature-agnostic. With a final logit ``softcap`` (the output layer's
    ``softcap * tanh(logits / softcap)``) the temperature has to follow the cap,
    so the op applies both itself. ``return_entropy`` reuses the same projection
    and returns entropy alongside the log-probs. Set ``entropy_requires_grad`` for
    an RL entropy bonus; metric-only callers retain the cheaper no-grad backward.
    """
    if entropy_requires_grad and not return_entropy:
        raise ValueError("entropy_requires_grad=True requires return_entropy=True")
    if temperature != 1.0 and softcap is None:
        lm_head_weight = lm_head_weight / temperature
    if active_mask is not None:
        expected_shape = (target.shape[0], target.shape[1] - 1)
        if active_mask.shape != expected_shape:
            raise ValueError(f"Expected active_mask shape {expected_shape}, got {tuple(active_mask.shape)}")
        active_mask = torch.nn.functional.pad(active_mask.to(torch.bool), (0, 1))

    target = target.roll(shifts=-1, dims=-1)
    cp_size = 1 if cp_group is None else torch.distributed.get_world_size(cp_group)
    pad_len = hidden.shape[1] * cp_size - target.shape[1]
    if active_spans is not None and (pad_len != 0 or cp_size != 1):
        raise ValueError("Unpacked active_spans require an unpadded sequence and CP size 1")
    if pad_len > 0:
        target = torch.nn.functional.pad(target, (0, pad_len), value=0)

    cp_rank = torch.distributed.get_rank(cp_group)
    target = _get_tokens_on_this_cp_rank(target, cp_rank, cp_size, seq_dim=1)
    if active_mask is not None:
        if pad_len > 0:
            active_mask = torch.nn.functional.pad(active_mask, (0, pad_len), value=False)
        active_mask = _get_tokens_on_this_cp_rank(active_mask, cp_rank, cp_size, seq_dim=1)

    seq_len_local = hidden.shape[1]
    eff_chunk = chunk_size if (chunk_size is not None and chunk_size < seq_len_local) else seq_len_local
    result = _fused_lm_head_logprob_apply(
        fused_backend,
        hidden,
        lm_head_weight,
        target,
        vocab_start_index,
        vocab_end_index,
        eff_chunk,
        tp_group,
        inference_only,
        active_mask,
        active_spans,
        return_entropy,
        entropy_requires_grad,
        softcap=softcap,
        temperature=temperature,
    )
    if return_entropy:
        logprobs, entropy = result
        entropy = entropy.contiguous()
    else:
        logprobs = result
    logprobs = logprobs.contiguous()

    if cp_size > 1:
        logprobs = allgather_cp_sharded_tensor(logprobs, cp_group, seq_dim=1)
        if return_entropy:
            entropy = allgather_cp_sharded_tensor(entropy, cp_group, seq_dim=1)

    if pad_len > 0:
        logprobs = logprobs[:, :-pad_len]
        if return_entropy:
            entropy = entropy[:, :-pad_len]

    logprobs = logprobs[:, :-1]
    if return_entropy:
        return logprobs, entropy[:, :-1]
    return logprobs


def _unpack_prediction_values(
    values: torch.Tensor,
    cu_seqlens_padded: torch.Tensor,
    unpacked_seqlen: int,
    seq_indices: torch.Tensor,
    seq_offsets: torch.Tensor,
    seq_lens_padded: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    sub_seq_lengths: Optional[list[list[int]]],
) -> torch.Tensor:
    """Scatter packed prediction values into the original batch layout."""
    batch_size = len(sub_seq_lengths) if sub_seq_lengths is not None else cu_seqlens_padded.shape[0] - 1
    output = torch.zeros((batch_size, unpacked_seqlen - 1), dtype=values.dtype, device=values.device)
    if sub_seq_lengths is not None:
        row_indices, row_offsets, seq_lens = _packed_subseq_row_indices_offsets_and_lens(
            cu_seqlens_padded, sub_seq_lengths, values.device
        )
        valid_counts = torch.clamp(seq_lens - 1, min=0)
        packed_mask = seq_offsets < valid_counts[seq_indices]
        output_cols = row_offsets[seq_indices[packed_mask]] + seq_offsets[packed_mask]
        output_rows = row_indices[seq_indices[packed_mask]]
        output_in_bounds = output_cols < unpacked_seqlen - 1
        output[output_rows[output_in_bounds], output_cols[output_in_bounds]] = values[packed_mask][output_in_bounds]
        return output

    if attention_mask is not None:
        seq_lens = attention_mask.sum(dim=1, dtype=torch.long)
        token_ordinals = attention_mask.to(torch.long).cumsum(dim=1)
        output_mask = attention_mask[:, :-1] & (token_ordinals[:, :-1] < seq_lens.unsqueeze(1))
        valid_counts = torch.clamp(seq_lens - 1, min=0)
        packed_mask = seq_offsets < valid_counts[seq_indices]
        output[output_mask] = values[packed_mask]
        return output

    valid_counts = torch.clamp(seq_lens_padded - 1, min=0)
    packed_mask = (seq_offsets < valid_counts[seq_indices]) & (seq_offsets < unpacked_seqlen - 1)
    output[seq_indices[packed_mask], seq_offsets[packed_mask]] = values[packed_mask]
    return output


def from_parallel_hidden_to_logprobs_packed_sequences(
    hidden: torch.Tensor,
    lm_head_weight: torch.Tensor,
    target: torch.Tensor,
    cu_seqlens_padded: torch.Tensor,
    unpacked_seqlen: int,
    vocab_start_index: int,
    vocab_end_index: int,
    group: torch.distributed.ProcessGroup,
    inference_only: bool = False,
    cp_group: Optional[torch.distributed.ProcessGroup] = None,
    chunk_size: Optional[int] = None,
    attention_mask: Optional[torch.Tensor] = None,
    sub_seq_lengths: Optional[list[list[int]]] = None,
    temperature: float = 1.0,
    fused_backend: str = "torch",
    targets_rolled: bool = False,
    active_mask: Optional[torch.Tensor] = None,
    active_spans: Optional[ActiveSpans] = None,
    return_entropy: bool = False,
    entropy_requires_grad: bool = False,
    softcap: Optional[float] = None,
    target_shift: int = 1,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Fused-LM-head variant of
    :func:`from_parallel_logits_to_logprobs_packed_sequences` (``target_shift`` as there).

    Identical packed-sequence / CP / scatter-back logic, but the output
    projection is fused into the chunked logprob op (``hidden`` [1, T//CP, H] +
    ``lm_head_weight`` [V//TP, H] instead of logits [1, T//CP, V//TP]).
    ``temperature`` and ``softcap`` are applied as in
    ``from_parallel_hidden_to_logprobs``. Optional entropy uses the same packed
    CP gather and scatter-back layout as log-probs. Set
    ``entropy_requires_grad`` when entropy contributes to the RL loss.
    """
    if entropy_requires_grad and not return_entropy:
        raise ValueError("entropy_requires_grad=True requires return_entropy=True")
    if temperature != 1.0 and softcap is None:
        lm_head_weight = lm_head_weight / temperature
    if active_mask is not None:
        if active_mask.shape != target.shape:
            raise ValueError(f"Expected packed active_mask shape {tuple(target.shape)}, got {tuple(active_mask.shape)}")
        active_mask = active_mask.to(torch.bool).squeeze(0)
    hidden = hidden.squeeze(0)
    target = target.squeeze(0)

    cp_size = 1 if cp_group is None else torch.distributed.get_world_size(cp_group)
    cp_rank = 0 if cp_group is None else torch.distributed.get_rank(cp_group)
    if attention_mask is not None:
        attention_mask = attention_mask.to(torch.bool)

    cu_seqlens_padded = cu_seqlens_padded.to(torch.long)
    if targets_rolled and target_shift != 1:
        raise ValueError("target_shift applies to unrolled targets; rolled targets are already shifted")
    rolled_targets = (
        target
        if targets_rolled
        else packed_rolled_targets(target, cu_seqlens_padded, cp_size, cp_rank, target_shift=target_shift)
    )

    if active_mask is not None:
        if cp_size > 1 and not targets_rolled:
            active_mask = packed_cp_local_values(active_mask, cu_seqlens_padded, cp_size, cp_rank)
        active_mask = active_mask.unsqueeze(0)

    # Add batch dimension back for the fused logprob op after CP-local scatters,
    # whose indices address the one-dimensional packed token layout.
    rolled_targets = rolled_targets.unsqueeze(0)
    hidden = hidden.unsqueeze(0)

    seq_len_local = hidden.shape[1]
    eff_chunk = chunk_size if (chunk_size is not None and chunk_size < seq_len_local) else seq_len_local
    result = _fused_lm_head_logprob_apply(
        fused_backend,
        hidden,
        lm_head_weight,
        rolled_targets,
        vocab_start_index,
        vocab_end_index,
        eff_chunk,
        group,
        inference_only,
        active_mask,
        active_spans,
        return_entropy,
        entropy_requires_grad,
        softcap=softcap,
        temperature=temperature,
    )
    if return_entropy:
        probs, entropy_probs = result
        entropy_probs = entropy_probs.contiguous()
    else:
        probs = result
    probs = probs.contiguous()

    probs = probs.squeeze(0)
    if probs.dim() != 1:
        raise ValueError(f"Expected probs to be 1D after squeezing, but got shape {probs.shape}.")
    if return_entropy:
        entropy_probs = entropy_probs.squeeze(0)
        if entropy_probs.dim() != 1:
            raise ValueError(f"Expected entropy to be 1D after squeezing, but got shape {entropy_probs.shape}.")

    if cp_size > 1:
        probs = allgather_cp_sharded_packed_tensor(probs, cu_seqlens_padded, cp_group)
        if return_entropy:
            entropy_probs = allgather_cp_sharded_packed_tensor(entropy_probs, cu_seqlens_padded, cp_group)

    _, _, seq_indices, seq_offsets, seq_lens_padded = _packed_sequence_indices(
        cu_seqlens_padded, probs.shape[0], probs.device
    )

    logprobs = _unpack_prediction_values(
        probs,
        cu_seqlens_padded,
        unpacked_seqlen,
        seq_indices,
        seq_offsets,
        seq_lens_padded,
        attention_mask,
        sub_seq_lengths,
    )
    if return_entropy:
        entropy = _unpack_prediction_values(
            entropy_probs,
            cu_seqlens_padded,
            unpacked_seqlen,
            seq_indices,
            seq_offsets,
            seq_lens_padded,
            attention_mask,
            sub_seq_lengths,
        )
        return logprobs, entropy
    return logprobs


def packed_cp_local_values(
    values: torch.Tensor, cu_seqlens_padded: torch.Tensor, cp_size: int, cp_rank: int
) -> torch.Tensor:
    """Select this CP rank's mirrored chunks from a full packed ``[T]`` tensor."""
    if cp_size <= 1:
        return values
    cu_seqlens_padded, _, seq_indices, seq_offsets, seq_lens_padded = _packed_sequence_indices(
        cu_seqlens_padded, values.shape[0], values.device
    )
    cp_rank_for_token, local_indices = _packed_cp_rank_and_local_indices(
        cu_seqlens_padded, seq_indices, seq_offsets, seq_lens_padded, cp_size
    )
    local = torch.empty(values.shape[0] // cp_size, dtype=values.dtype, device=values.device)
    selected = cp_rank_for_token == cp_rank
    local[local_indices[selected]] = values[selected]
    return local


def packed_rolled_targets(
    target: torch.Tensor, cu_seqlens_padded: torch.Tensor, cp_size: int, cp_rank: int, target_shift: int = 1
) -> torch.Tensor:
    """Roll each packed segment ``target_shift`` tokens ahead into targets and select this CP rank's rows.
    Offset ``o`` of a segment of padded length ``n`` gets the segment's token at ``(o + target_shift) % n``.
    ``1`` gives next-token targets; an MTP head at depth ``d`` (0-based) uses ``d + 2``. Labels past a
    segment's last real token are padding or wrap to its start; the caller masks them (for the MTP heads,
    mtp_draft_mask trains no position whose target lies past its row's or sub-sequence's last real token)."""
    cu_seqlens_padded, _, seq_indices, seq_offsets, seq_lens_padded = _packed_sequence_indices(
        cu_seqlens_padded, target.shape[0], target.device
    )
    next_offsets = torch.remainder(seq_offsets + target_shift, seq_lens_padded[seq_indices])
    rolled = target[cu_seqlens_padded[seq_indices] + next_offsets]
    return packed_cp_local_values(rolled, cu_seqlens_padded, cp_size, cp_rank)


def _packed_subseq_row_indices_offsets_and_lens(
    cu_seqlens_padded: torch.Tensor, sub_seq_lengths: list[list[int]], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return per-packed-segment row metadata for controller-side sequence packing."""
    cu_seqlens_cpu = cu_seqlens_padded.detach().cpu().tolist()
    padded_lens = [cu_seqlens_cpu[i + 1] - cu_seqlens_cpu[i] for i in range(len(cu_seqlens_cpu) - 1)]

    row_indices: list[int] = []
    row_offsets: list[int] = []
    seq_lens: list[int] = []
    seg_idx = 0
    for row_idx, row_lens in enumerate(sub_seq_lengths):
        row_offset = 0
        for seq_len in row_lens:
            if seg_idx >= len(padded_lens):
                raise ValueError("sub_seq_lengths contains more sub-sequences than cu_seqlens_padded")
            row_indices.append(row_idx)
            row_offsets.append(row_offset)
            seq_lens.append(int(seq_len))
            row_offset += padded_lens[seg_idx]
            seg_idx += 1

    if seg_idx != len(padded_lens):
        raise ValueError(
            f"sub_seq_lengths describes {seg_idx} sub-sequences, but cu_seqlens_padded describes {len(padded_lens)}"
        )

    return (
        torch.tensor(row_indices, dtype=torch.long, device=device),
        torch.tensor(row_offsets, dtype=torch.long, device=device),
        torch.tensor(seq_lens, dtype=torch.long, device=device),
    )


def _packed_sequence_indices(
    cu_seqlens_padded: torch.Tensor, total_tokens: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    cu_seqlens_padded = cu_seqlens_padded.to(torch.long)
    token_indices = torch.arange(total_tokens, device=device)
    seq_indices = torch.searchsorted(cu_seqlens_padded[1:], token_indices, right=True)
    seq_offsets = token_indices - cu_seqlens_padded[seq_indices]
    seq_lens_padded = lengths_from_offsets(cu_seqlens_padded)
    return cu_seqlens_padded, token_indices, seq_indices, seq_offsets, seq_lens_padded


def _packed_cp_rank_and_local_indices(
    cu_seqlens_padded: torch.Tensor,
    seq_indices: torch.Tensor,
    seq_offsets: torch.Tensor,
    seq_lens_padded: torch.Tensor,
    cp_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if cp_size == 1:
        return torch.zeros_like(seq_indices), cu_seqlens_padded[seq_indices] + seq_offsets

    seq_lens_for_token = seq_lens_padded[seq_indices]
    chunk_size = torch.div(seq_lens_for_token, 2 * cp_size, rounding_mode="floor")
    chunk_indices = torch.div(seq_offsets, chunk_size, rounding_mode="floor")
    rank_for_token = torch.where(chunk_indices < cp_size, chunk_indices, 2 * cp_size - chunk_indices - 1)
    within_chunk_offsets = seq_offsets - chunk_indices * chunk_size
    within_rank_offsets = torch.where(
        chunk_indices < cp_size,
        within_chunk_offsets,
        chunk_size + within_chunk_offsets,
    )
    local_starts = torch.div(cu_seqlens_padded[:-1], cp_size, rounding_mode="floor")
    local_indices = local_starts[seq_indices] + within_rank_offsets
    return rank_for_token, local_indices


def _get_tokens_on_this_cp_rank(
    input_ids: torch.Tensor,
    cp_rank: int,
    cp_size: int,
    seq_dim: int = 1,
) -> torch.Tensor:
    """Get tokens on this context parallelism rank.

    Assumes that input_ids are already padded to a multiple of cp_size * 2 or cp_size == 1.

    Args:
        input_ids: Input token IDs [seq_length, ]
        cp_rank: Context parallelism rank
        cp_size: Context parallelism size

    Returns:
        Tokens on this context parallelism rank [1, seq_length // cp_size]
    """
    if cp_size == 1:
        return input_ids

    # load balance for causal attention
    shard_size = input_ids.shape[seq_dim] // (cp_size * 2)
    shard_inds = (cp_rank, (cp_size * 2) - cp_rank - 1)

    # Create slices for each dimension
    slices = [slice(None)] * input_ids.dim()
    ids_chunks = []

    for ind in shard_inds:
        slices[seq_dim] = slice(ind * shard_size, (ind + 1) * shard_size)
        ids_chunks.append(input_ids[slices])

    ids = torch.cat(ids_chunks, dim=seq_dim)
    return ids


def allgather_cp_sharded_tensor(tensor, cp_group, seq_dim=1):  # , unpadded_seqlen=None):
    return AllGatherCPTensor.apply(tensor, cp_group, seq_dim)  # , unpadded_seqlen)


def allgather_cp_sharded_packed_tensor(tensor, cu_seqlens_padded, cp_group):
    return AllGatherPackedCPTensor.apply(tensor, cu_seqlens_padded, cp_group)


def vocab_parallel_entropy_packed_sequences(
    vocab_parallel_logits: torch.Tensor,
    cu_seqlens_padded: torch.Tensor,
    unpacked_seqlen: int,
    num_actions: int,
    attention_mask: torch.Tensor,
    loss_mask: Optional[torch.Tensor],
    cp_group: Optional[torch.distributed.ProcessGroup],
    sub_seq_lengths: Optional[list[list[int]]] = None,
    chunk_size: Optional[int] = None,
    chunk_memory_mb: int = 512,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute action-token entropy directly on TP+CP sharded packed logits.

    Returns:
        A tuple of (global entropy metric, local entropy term for loss). The
        local term is normalized by the global action-token count. Megatron's
        schedule already applies the CP loss scale for two-output loss funcs.
    """
    device = vocab_parallel_logits.device
    dtype = torch.promote_types(vocab_parallel_logits.dtype, torch.float32)

    attention_mask = attention_mask.to(torch.bool)
    cu_seqlens_padded = cu_seqlens_padded.to(torch.long)
    batch_size = attention_mask.shape[0]

    action_weights = torch.zeros((batch_size, unpacked_seqlen - 1), dtype=dtype, device=device)
    if loss_mask is None:
        action_weights[:, -num_actions:] = 1.0
    else:
        action_weights[:, -num_actions:] = loss_mask.to(dtype)

    packed_weights = torch.zeros((int(cu_seqlens_padded[-1].item()),), dtype=dtype, device=device)
    if sub_seq_lengths is not None:
        _, _, seq_indices, seq_offsets, _ = _packed_sequence_indices(cu_seqlens_padded, packed_weights.shape[0], device)
        row_indices, row_offsets, seq_lens = _packed_subseq_row_indices_offsets_and_lens(
            cu_seqlens_padded, sub_seq_lengths, device
        )
        valid_counts = torch.clamp(seq_lens - 1, min=0)
        packed_mask = seq_offsets < valid_counts[seq_indices]
        output_cols = row_offsets[seq_indices[packed_mask]] + seq_offsets[packed_mask]
        output_rows = row_indices[seq_indices[packed_mask]]
        output_in_bounds = output_cols < action_weights.shape[1]
        packed_weights[torch.arange(packed_weights.shape[0], device=device)[packed_mask][output_in_bounds]] = (
            action_weights[output_rows[output_in_bounds], output_cols[output_in_bounds]]
        )
    else:
        seq_lens = attention_mask.sum(dim=1, dtype=torch.long)
        token_ordinals = attention_mask.to(torch.long).cumsum(dim=1)
        output_mask = attention_mask[:, :-1] & (token_ordinals[:, :-1] < seq_lens.unsqueeze(1))

        token_offsets = token_ordinals - 1
        packed_indices = cu_seqlens_padded[:-1].unsqueeze(1) + token_offsets
        packed_weights[packed_indices[:, :-1][output_mask]] = action_weights[output_mask]

    cp_size = 1 if cp_group is None else torch.distributed.get_world_size(cp_group)
    if cp_size > 1:
        cp_rank = torch.distributed.get_rank(cp_group)
        _, _, seq_indices, seq_offsets, seq_lens_padded = _packed_sequence_indices(
            cu_seqlens_padded, packed_weights.shape[0], device
        )
        cp_rank_for_token, local_indices = _packed_cp_rank_and_local_indices(
            cu_seqlens_padded, seq_indices, seq_offsets, seq_lens_padded, cp_size
        )
        local_weights = torch.zeros((int(vocab_parallel_logits.shape[-2]),), dtype=dtype, device=device)
        current_rank_mask = cp_rank_for_token == cp_rank
        local_weights[local_indices[current_rank_mask]] = packed_weights[current_rank_mask]
    else:
        local_weights = packed_weights

    local_entropy_sum = vocab_parallel_entropy_weighted_sum(
        vocab_parallel_logits,
        local_weights,
        chunk_size=chunk_size,
        chunk_memory_mb=chunk_memory_mb,
    )
    local_count = local_weights.sum()
    global_count = local_count.detach().clone()
    global_entropy_sum = local_entropy_sum.detach().clone()
    if cp_size > 1:
        torch.distributed.all_reduce(global_count, group=cp_group)
        torch.distributed.all_reduce(global_entropy_sum, group=cp_group)
    global_count = global_count.clamp(min=1.0)

    entropy = global_entropy_sum / global_count
    entropy_for_loss = local_entropy_sum / global_count
    return entropy, entropy_for_loss


class AllGatherPackedCPTensor(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tensor: torch.Tensor, cu_seqlens_padded: torch.Tensor, cp_group: torch.distributed.ProcessGroup):
        cp_size = torch.distributed.get_world_size(cp_group)
        cp_rank_chunks = [torch.empty_like(tensor) for _ in range(cp_size)]
        torch.distributed.all_gather(tensor_list=cp_rank_chunks, tensor=tensor, group=cp_group)

        total_tokens = tensor.shape[0] * cp_size
        cu_seqlens_padded, _, seq_indices, seq_offsets, seq_lens_padded = _packed_sequence_indices(
            cu_seqlens_padded, total_tokens, tensor.device
        )
        cp_rank_for_token, local_indices = _packed_cp_rank_and_local_indices(
            cu_seqlens_padded, seq_indices, seq_offsets, seq_lens_padded, cp_size
        )

        gathered = torch.stack(cp_rank_chunks, dim=0)
        output = gathered[cp_rank_for_token, local_indices]

        ctx.cp_group = cp_group
        ctx.save_for_backward(cu_seqlens_padded)
        ctx.local_tokens = tensor.shape[0]
        return output

    @staticmethod
    def backward(ctx, grad_output):
        cp_size = torch.distributed.get_world_size(ctx.cp_group)
        cp_rank = torch.distributed.get_rank(ctx.cp_group)
        (cu_seqlens_padded,) = ctx.saved_tensors

        cu_seqlens_padded, _, seq_indices, seq_offsets, seq_lens_padded = _packed_sequence_indices(
            cu_seqlens_padded, grad_output.shape[0], grad_output.device
        )
        cp_rank_for_token, local_indices = _packed_cp_rank_and_local_indices(
            cu_seqlens_padded, seq_indices, seq_offsets, seq_lens_padded, cp_size
        )

        local_rank_mask = cp_rank_for_token == cp_rank
        grad_input = torch.zeros(ctx.local_tokens, dtype=grad_output.dtype, device=grad_output.device)
        grad_input[local_indices[local_rank_mask]] = grad_output[local_rank_mask]
        return grad_input, None, None


class AllGatherCPTensor(torch.autograd.Function):
    def forward(
        ctx, tensor, cp_group: torch.distributed.ProcessGroup, seq_dim=1
    ):  # , unpadded_seqlen: Optional[int] = None):
        cp_size = torch.distributed.get_world_size(cp_group)
        cp_rank_chunks = []
        for _ in range(cp_size):
            cp_rank_chunks.append(torch.empty_like(tensor))

        torch.distributed.all_gather(tensor_list=cp_rank_chunks, tensor=tensor, group=cp_group)

        # undo the CP load balancing chunking
        tensor_chunks = []
        for logit_chunk in cp_rank_chunks:
            tensor_chunks.extend(torch.chunk(logit_chunk, chunks=2, dim=seq_dim))

        chunk_indices = []
        for cp_rank in range(cp_size):
            chunk_indices.append(cp_rank)
            chunk_indices.append(2 * cp_size - cp_rank - 1)

        chunks_and_indices = list(zip(tensor_chunks, chunk_indices))
        chunks_and_indices = sorted(chunks_and_indices, key=lambda tup: tup[1])
        ret_tensor = [chunk for chunk, _ in chunks_and_indices]
        ret_tensor = torch.cat(ret_tensor, dim=seq_dim)

        ctx.seq_dim = seq_dim
        ctx.cp_group = cp_group
        # ctx.unpadded_seqlen = unpadded_seqlen

        return ret_tensor

    def backward(ctx, grad_output):
        cp_size = torch.distributed.get_world_size(ctx.cp_group)
        cp_rank = torch.distributed.get_rank(ctx.cp_group)
        torch.distributed.all_reduce(grad_output, group=ctx.cp_group)

        # chunk the seqdim in 2*cp chunks, and select with a CP load balanced indexing
        seq_dim = ctx.seq_dim
        # if ctx.unpadded_seqlen is not None:
        # # Zero out grad_output along the seq_dim after unpadded_seqlen
        # slicer = [slice(None)] * grad_output.dim()
        # slicer[seq_dim] = slice(ctx.unpadded_seqlen, None)
        #     grad_output[tuple(slicer)] = 0

        grad_output = grad_output.view(
            *grad_output.shape[0:seq_dim],
            2 * cp_size,
            grad_output.shape[seq_dim] // (2 * cp_size),
            *grad_output.shape[(seq_dim + 1) :],
        )

        index = torch.tensor([cp_rank, (2 * cp_size - cp_rank - 1)], device="cpu", pin_memory=True).cuda(
            non_blocking=True
        )

        grad_input = grad_output.index_select(seq_dim, index)
        grad_input = grad_input.view(*grad_input.shape[0:seq_dim], -1, *grad_input.shape[(seq_dim + 2) :])

        return grad_input, None, None  # , None


def _entropy_shift(logits: torch.Tensor, maximum: torch.Tensor) -> torch.Tensor:
    """``logits - max`` in ``maximum``'s dtype; -inf logits become a finite value with no mass."""
    return (logits.to(maximum.dtype) - maximum).clamp_(min=torch.finfo(maximum.dtype).min)


def _entropy_row_stats(logits: torch.Tensor, maximum: torch.Tensor) -> torch.Tensor:
    """Per-row fp64 ``[tail, count, weighted]`` for ``s = logits - max``: ``tail = sum_{s<0} e^s``,
    ``count = #{s = 0}``, ``weighted = sum e^s * -s``. All terms are non-negative; fp64 accumulation keeps
    the row sums, and so the gradient's shared ``E_p[-s]`` offset, at elementwise precision."""
    shifted = _entropy_shift(logits, maximum)
    exp = shifted.exp()
    leading = shifted == 0
    tail = exp.masked_fill(leading, 0.0).sum(dim=-1, dtype=torch.float64)
    count = leading.sum(dim=-1, dtype=torch.float64)
    weighted = exp.mul_(shifted).sum(dim=-1, dtype=torch.float64).neg_()
    return torch.stack((tail, count, weighted), dim=-1)


def _entropy_grad(
    logits: torch.Tensor, maximum: torch.Tensor, mean_gap: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    """``scale * e^s * (s + mean_gap)`` in ``logits``' dtype; exact zero offset at the maximum."""
    shifted = _entropy_shift(logits, maximum)
    exp = shifted.exp()
    return shifted.add_(mean_gap).mul_(exp).mul_(scale).to(logits.dtype)


@cache
def _compiled(fn):
    return torch.compile(fn, dynamic=True)


def _fused(fn, logits: torch.Tensor):
    """On GPU, fuse ``fn`` so it materializes no vocabulary-sized temporaries."""
    return _compiled(fn) if logits.is_cuda else fn


class _VocabParallelEntropy(torch.autograd.Function):
    """Entropy of the softmax over tensor-parallel vocabulary shards, without cancellation.

    With ``s = z - max`` and ``Z = count + tail`` (the max-tied ``e^0`` terms kept out of the tail),
    ``H = log Z + E_p[-s]`` and ``dH/dz = -p * (s + E_p[-s])``: the entropy sums non-negative terms and
    the gradient at the maximum is ``-p * E_p[-s]``, so near-certain rows keep their relative accuracy.
    Computes in fp32 (fp64 for fp64 logits) with fp64 row sums; saves only the logits and per-row statistics.
    """

    @staticmethod
    def forward(ctx, vocab_parallel_logits: torch.Tensor) -> torch.Tensor:
        group = mpu.get_tensor_model_parallel_group()
        dtype = torch.promote_types(vocab_parallel_logits.dtype, torch.float32)
        maximum = vocab_parallel_logits.amax(dim=-1, keepdim=True).to(dtype)
        dist.all_reduce(maximum, op=dist.ReduceOp.MAX, group=group)
        stats = _fused(_entropy_row_stats, vocab_parallel_logits)(vocab_parallel_logits, maximum)
        dist.all_reduce(stats, group=group)
        tail, count, weighted = stats.unbind(dim=-1)
        normalizer = count + tail
        mean_gap = weighted / normalizer
        entropy = count.log() + torch.log1p(tail / count) + mean_gap
        ctx.save_for_backward(vocab_parallel_logits, maximum, mean_gap.to(dtype), normalizer)
        return entropy.to(dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        # Reads the logits without mutating them: ChunkedDistributedLogprob may save the same tensor.
        logits, maximum, mean_gap, normalizer = ctx.saved_tensors
        scale = (grad_output / normalizer).neg_().to(maximum.dtype).unsqueeze(-1)
        return _fused(_entropy_grad, logits)(logits, maximum, mean_gap.unsqueeze(-1), scale)


def _floor_power_of_two(value: int) -> int:
    return 1 << (value.bit_length() - 1)


def _resolve_vocab_entropy_chunk_size(
    vocab_parallel_logits: torch.Tensor,
    chunk_size: Optional[int],
    chunk_memory_mb: int,
    peak_factor: int = 4,
) -> Optional[int]:
    """Resolve the sequence chunk size for vocab entropy.

    ``None`` disables chunking. ``0`` uses the runtime vocab shard and dtype to
    choose a size. Positive values specify the number of tokens per chunk.
    """
    if chunk_size is None:
        return None
    if chunk_size < 0:
        raise ValueError(f"chunk_size must be non-negative or None, got {chunk_size}")
    if chunk_memory_mb <= 0:
        raise ValueError(f"chunk_memory_mb must be positive, got {chunk_memory_mb}")
    seq_len = int(vocab_parallel_logits.shape[-2])
    if seq_len <= 0:
        return None
    if chunk_size > 0:
        return chunk_size if chunk_size < seq_len else None

    budget_bytes = int(chunk_memory_mb) * 1024 * 1024
    leading_elements = prod(vocab_parallel_logits.shape[:-2])
    bytes_per_token = (
        leading_elements * int(vocab_parallel_logits.shape[-1]) * vocab_parallel_logits.element_size() * peak_factor
    )
    if bytes_per_token <= 0:
        return None

    auto_chunk = max(1, min(seq_len, budget_bytes // bytes_per_token))
    auto_chunk = _floor_power_of_two(auto_chunk)
    return auto_chunk if auto_chunk < seq_len else None


def vocab_parallel_entropy(
    vocab_parallel_logits: torch.Tensor,
    chunk_size: Optional[int] = None,
    chunk_memory_mb: int = 512,
) -> torch.Tensor:
    """Compute entropy when the logits are sharded in tp ranks

    Args:
        vocab_parallel_logits: (total_nnz, vocab_size // tp_size)

    Returns: (total_nnz,)

    """
    resolved_chunk_size = _resolve_vocab_entropy_chunk_size(vocab_parallel_logits, chunk_size, chunk_memory_mb)
    if resolved_chunk_size is None:
        return _VocabParallelEntropy.apply(vocab_parallel_logits)

    entropy_chunks = []
    seq_len = int(vocab_parallel_logits.shape[-2])
    for start in range(0, seq_len, resolved_chunk_size):
        end = min(start + resolved_chunk_size, seq_len)
        entropy_chunks.append(_VocabParallelEntropy.apply(vocab_parallel_logits[..., start:end, :]))
    return torch.cat(entropy_chunks, dim=-1)


def vocab_parallel_entropy_weighted_sum(
    vocab_parallel_logits: torch.Tensor,
    weights: torch.Tensor,
    chunk_size: Optional[int] = None,
    chunk_memory_mb: int = 512,
) -> torch.Tensor:
    """Compute ``sum(entropy * weights)`` with bounded temporary memory."""
    resolved_chunk_size = _resolve_vocab_entropy_chunk_size(vocab_parallel_logits, chunk_size, chunk_memory_mb)
    if resolved_chunk_size is None:
        entropy_tokens = _VocabParallelEntropy.apply(vocab_parallel_logits)
        return (entropy_tokens * weights).sum()

    # Keep an autograd edge even when every chunk is masked out.
    local_entropy_sum = vocab_parallel_logits[..., :0, :].sum()
    seq_len = int(vocab_parallel_logits.shape[-2])
    for start in range(0, seq_len, resolved_chunk_size):
        end = min(start + resolved_chunk_size, seq_len)
        weight_chunk = weights[start:end]
        if torch.count_nonzero(weight_chunk).item() == 0:
            continue
        entropy_chunk = _VocabParallelEntropy.apply(vocab_parallel_logits[..., start:end, :])
        local_entropy_sum = local_entropy_sum + (entropy_chunk * weight_chunk).sum()
    return local_entropy_sum
