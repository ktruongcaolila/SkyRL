# ==============================================================================
# Vendored Triton fused linear-cross-entropy / log-prob kernel.
#
# Triton kernels are vendored from:
#
#     volcengine/verl  @ commit 29ffe75
#       verl/utils/kernel/kernels.py
#
# Original Apache-2.0 attribution is reproduced below.
#
# Changes from upstream:
#   * Replaced ``verl.utils.device`` with local torch.cuda helpers.
#   * Added SkyRL's TP-aware ``FusedLinearLogprobTriton`` adapter.
#   * Autotune all reachable kernels with cached, bucketed token-shape keys;
#     exact token counts remain runtime values to avoid recompilation churn.
#   * Compile out entropy-only work in SkyRL's log-prob-only adapter path.
#   * Optionally return masked entropy from the same LM-head projection and
#     include its gradient in the fused backward for RL entropy bonuses.
#   * Made epilogue outputs distinct from inputs so repeated tuning runs cannot
#     corrupt reductions.
#   * Added optional loss-mask row-tile skipping and ordered-span dHidden GEMMs
#     without sorting, gathering, or copying hidden rows.
#   * Use the true row maximum as the epilogue log-sum-exp shift, including
#     ``-inf`` padding, so strongly negative logits remain finite.
#   * Release the oversized d-logits staging buffer before final partial-vocab
#     backward projections.
#   * Removed unused VERL wrappers, reductions, and backward strategies.
#   * Keep one maximal exp(0) out of the accumulated tail (ties counted across
#     splits and TP ranks), center entropy moments on the maximum, and use the
#     saved target log-prob in backward to avoid cancellation.
#   * Optional soft target (``SOFT_TARGET``): a second dot with teacher hidden
#     rows gives E_p[log q] and the teacher's entropy in the same pass, their
#     stats stacked as extra rows for the unchanged epilogues; backward uses q - p.
#     Its label and student-entropy work compiles out.
#
# Preserve verl's #2656 OOB-vocab masking lines (search ``vocab_bound`` /
# ``logits_for_lse``); they are required for TP correctness.
# ==============================================================================
#
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Copyright 2024 Bytedance Ltd. and/or its affiliates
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
"""Triton fused LM-head log-prob backend for SkyRL.

This module requires Triton and is imported only when the Triton backend is selected.
"""

import typing
from typing import Any

import torch
import torch.distributed as dist
import triton
import triton.language as tl
from triton.language.extra import libdevice

from skyrl.backends.skyrl_train.utils.numerics import LOGPROB_DTYPE

# Local replacements for verl.utils.device.
is_cuda_available = torch.cuda.is_available()


def get_device_name() -> str:
    return "cuda" if is_cuda_available else "cpu"


def get_torch_device():
    return torch.cuda if is_cuda_available else torch.cpu


def get_device_capability(device_id: int = 0):
    if is_cuda_available:
        return torch.cuda.get_device_capability(device_id)
    return (None, None)


SUPPORT_CUDA_TMA = (
    is_cuda_available
    and get_device_capability()[0] is not None
    and get_device_capability()[0] >= 9
    and hasattr(tl, "make_tensor_descriptor")
)

if SUPPORT_CUDA_TMA:
    # TMA descriptors require a global memory allocation.
    def alloc_fn(size: int, alignment: int, stream: typing.Optional[int]):
        return torch.empty(size, device=get_device_name(), dtype=torch.int8)

    # https://github.com/triton-lang/triton/commit/43625fc968b693ab51884ca95adbcf3e43483fd0
    # Triton 3.5.0 stores allocators in ContextVar; values do not propagate to new
    # threads by default. Set a ContextVar *default* to avoid falling back to
    # NullAllocator in worker threads.
    try:
        import contextvars

        import triton.runtime._allocation as _triton_allocation

        if isinstance(getattr(_triton_allocation, "_allocator", None), contextvars.ContextVar):
            _triton_allocation._allocator = contextvars.ContextVar(
                _triton_allocation._allocator.name,
                default=alloc_fn,
            )
    except (ImportError, AttributeError):
        pass

    triton.set_allocator(alloc_fn)


# ======================================================================================
# Below: adapted from verl/utils/kernel/kernels.py @ 29ffe75 (Apache-2.0).
# ======================================================================================


_AUTOTUNE_MIN_TOKEN_BUCKET = 128
# This saturates only the autotune cache key. Kernels still receive and launch
# over the exact num_tokens, so larger batches are neither truncated nor padded.
_AUTOTUNE_MAX_TOKEN_BUCKET = 1048576

# Matmul specs adapt Triton 3.6's CUDA matmul set (tile sizes, stages, warps):
# https://github.com/triton-lang/triton/blob/v3.6.0/python/tutorials/03-matrix-multiplication.py#L164-L199
_FORWARD_MAINLOOP_CONFIG_SPECS = (
    (128, 256, 32, 2, 8),
    (128, 256, 32, 3, 8),
    (128, 256, 32, 4, 8),
    (128, 256, 32, 5, 8),
    (128, 256, 64, 3, 8),
    (64, 256, 32, 4, 4),
    (128, 128, 32, 4, 4),
    (128, 64, 32, 4, 4),
    (64, 128, 32, 4, 4),
    (64, 64, 32, 3, 4),
    (128, 32, 32, 4, 4),
    (64, 32, 32, 5, 2),
    (32, 64, 32, 5, 2),
    (32, 32, 32, 2, 4),
)

# Reduction tiles follow PyTorch Inductor's max-autotune reduction candidates:
# https://github.com/pytorch/pytorch/blob/v2.11.0/torch/_inductor/runtime/triton_heuristics.py#L3240-L3253
# Specs are (BLOCK_M, BLOCK_N, warps); update specs are (BLOCK_M, warps).
_EPILOGUE_CONFIG_SPECS = (
    (16, 32, 2),
    (16, 64, 4),
    (32, 32, 4),
    (32, 64, 4),
    (32, 128, 4),
    (64, 32, 4),
    (64, 64, 4),
    (64, 128, 8),
    (128, 32, 4),
    (128, 64, 8),
)
_EPILOGUE_UPDATE_CONFIG_SPECS = ((16, 4), (32, 4), (64, 4), (128, 4), (256, 8), (512, 8))

# Backward reuses the Triton matmul ranges above and tunes its grouped ordering;
# specs are (BLOCK_M, BLOCK_N, BLOCK_K, GROUP_M, stages, warps).
_BACKWARD_CONFIG_SPECS = (
    (128, 128, 32, 16, 2, 8),
    (128, 128, 32, 16, 3, 8),
    (128, 128, 32, 16, 4, 8),
    (128, 128, 32, 16, 5, 8),
    (128, 256, 32, 16, 3, 8),
    (128, 128, 64, 8, 3, 8),
    (64, 256, 32, 8, 4, 4),
    (64, 128, 32, 8, 4, 4),
    (128, 64, 32, 8, 4, 4),
    (64, 64, 32, 8, 3, 4),
    (32, 64, 32, 8, 5, 2),
)


def _autotune_token_bucket(num_tokens: int) -> int:
    """Bucket dynamic counts; shapes above 1M share a tuning decision."""
    if num_tokens <= 0:
        raise ValueError(f"num_tokens must be positive, got {num_tokens}")
    power_of_two = 1 << (num_tokens - 1).bit_length()
    return min(_AUTOTUNE_MAX_TOKEN_BUCKET, max(_AUTOTUNE_MIN_TOKEN_BUCKET, power_of_two))


def _matmul_autotune_configs(specs):
    return [
        triton.Config(
            {"BLOCK_SIZE_M": block_m, "BLOCK_SIZE_N": block_n, "BLOCK_SIZE_K": block_k},
            num_stages=num_stages,
            num_warps=num_warps,
        )
        for block_m, block_n, block_k, num_stages, num_warps in specs
    ]


def _epilogue_autotune_configs():
    return [
        triton.Config({"BLOCK_SIZE_M": block_m, "BLOCK_SIZE_N": block_n}, num_warps=num_warps)
        for block_m, block_n, num_warps in _EPILOGUE_CONFIG_SPECS
    ]


def _epilogue_update_autotune_configs():
    return [
        triton.Config({"BLOCK_SIZE_M": block_m}, num_warps=num_warps)
        for block_m, num_warps in _EPILOGUE_UPDATE_CONFIG_SPECS
    ]


def _backward_autotune_configs():
    return [
        triton.Config(
            {
                "BLOCK_SIZE_M": block_m,
                "BLOCK_SIZE_N": block_n,
                "BLOCK_SIZE_K": block_k,
                "GROUP_SIZE_M": group_m,
            },
            num_stages=num_stages,
            num_warps=num_warps,
        )
        for block_m, block_n, block_k, group_m, num_stages, num_warps in _BACKWARD_CONFIG_SPECS
    ]


@triton.autotune(
    configs=_matmul_autotune_configs(_FORWARD_MAINLOOP_CONFIG_SPECS),
    key=["num_tokens_bucket", "hidden_size", "vocab_size", "HAS_ACTIVE_MASK", "COMPUTE_ENTROPY", "SOFT_TARGET"],
    cache_results=True,
)
@triton.jit(do_not_specialize=["num_tokens", "num_tokens_bucket", "rank"])
def efficient_entropy_kernel_general_mainloop(
    rank,
    hidden_ptr,
    weight_ptr,
    labels_ptr,
    active_mask_ptr,
    num_tokens,
    num_tokens_bucket,
    hidden_size,
    vocab_size,
    vocab_per_split,
    stride_hidden_m: tl.int64,
    stride_hidden_k: tl.int64,
    stride_weight_n: tl.int64,
    stride_weight_k: tl.int64,
    max_ptr,
    stride_max_m: tl.int64,
    stride_max_n: tl.int64,
    accu_ptr,
    stride_accu_m: tl.int64,
    stride_accu_n: tl.int64,
    entropy_b_ptr,
    stride_entropy_b_m: tl.int64,
    stride_entropy_b_n: tl.int64,
    global_logprobs_ptr,
    stride_global_logprobs: tl.int64,
    rcp_temperature: tl.float32,
    teacher_hidden_ptr,
    # Meta-parameters
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    USE_TMA: tl.constexpr,
    HAS_ACTIVE_MASK: tl.constexpr,
    COMPUTE_ENTROPY: tl.constexpr,
    SOFT_TARGET: tl.constexpr,
    # Tests can force IEEE fp32; production uses Triton's fast default precision.
    INPUT_PRECISION: tl.constexpr,
):
    """forward mainloop

    With ``SOFT_TARGET`` the teacher's hidden rows (``hidden``'s layout) go through the same weight tile. Besides
    the rows above it stores, at rows ``num_tokens + i`` and ``2 * num_tokens + i``, the teacher's max and tail,
    each with one sum centered on the teacher's max. First the p·t sum (``_p_dot_t_sum``), Σ exp(t - m_t)·(t - m_t),
    the teacher-weighted sum of the teacher's own logits; then the p·s sum (``_p_dot_s_sum``),
    Σ exp(t - m_t)·(s - m_t), the teacher-weighted sum of the student's logits. With S_t = Σ exp(t - m_t),
    p·t = p·t sum / S_t + m_t and p·s = p·s sum / S_t + m_t. The epilogues combine them like any row, giving the
    teacher's log-normalizer and entropy, and E_p[s] - m_t."""
    pid = tl.program_id(axis=0)
    num_splits = (vocab_size + vocab_per_split - 1) // vocab_per_split
    num_pid_m = tl.cdiv(num_tokens, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(vocab_per_split, BLOCK_SIZE_N)
    pid_m = pid % num_pid_m
    pid_n = pid // num_pid_m

    # create pointers for the first blocks of hidden
    start_offs_am = pid_m * BLOCK_SIZE_M
    offs_am = start_offs_am + tl.arange(0, BLOCK_SIZE_M)
    offs_k = tl.arange(0, BLOCK_SIZE_K)

    if HAS_ACTIVE_MASK:
        row_active = tl.load(active_mask_ptr + offs_am, mask=offs_am < num_tokens, other=0).to(tl.int1)
        block_active = tl.reduce_or(row_active, axis=0)
    else:
        row_active = offs_am < num_tokens
        block_active = True

    if USE_TMA:
        # using TMA and device-side descriptor creation
        hidden_desc = tl.make_tensor_descriptor(
            hidden_ptr,
            shape=[num_tokens, hidden_size],
            strides=[stride_hidden_m, 1],
            block_shape=[BLOCK_SIZE_M, BLOCK_SIZE_K],
        )

        weight_desc = tl.make_tensor_descriptor(
            weight_ptr,
            shape=[vocab_size, hidden_size],
            strides=[stride_weight_n, 1],
            block_shape=[BLOCK_SIZE_N, BLOCK_SIZE_K],
        )
        if SOFT_TARGET:
            teacher_desc = tl.make_tensor_descriptor(
                teacher_hidden_ptr,
                shape=[num_tokens, hidden_size],
                strides=[stride_hidden_m, 1],
                block_shape=[BLOCK_SIZE_M, BLOCK_SIZE_K],
            )

    else:
        hidden_ptrs = hidden_ptr + (offs_am[:, None] * stride_hidden_m + offs_k[None, :] * stride_hidden_k)
        if SOFT_TARGET:
            teacher_ptrs = teacher_hidden_ptr + (offs_am[:, None] * stride_hidden_m + offs_k[None, :] * stride_hidden_k)

    # A soft target has no label (its sentinel matches no column) and needs only this row's max and normalizer
    # (m_s, log Z_s): its label gather and log-prob store, and the moment its student row would carry, compile out.
    if not SOFT_TARGET:
        # load labels for this block
        labels = tl.load(labels_ptr + offs_am, mask=offs_am < num_tokens, other=0)

    # traverse over N dimension
    # _max = tl.zeros((BLOCK_SIZE_M,), dtype=tl.float32)
    _max = tl.full((BLOCK_SIZE_M,), -float("inf"), dtype=tl.float32)
    _accu = tl.zeros((BLOCK_SIZE_M,), dtype=tl.float32)
    if COMPUTE_ENTROPY:
        # A soft target stores 0 here: its student row's moment is unused.
        _entropy_b = tl.zeros((BLOCK_SIZE_M,), dtype=tl.float32)
    if not SOFT_TARGET:
        _logprobs = tl.zeros((BLOCK_SIZE_M,), dtype=tl.float32)
    if SOFT_TARGET:
        _max_t = tl.full((BLOCK_SIZE_M,), -float("inf"), dtype=tl.float32)
        _accu_t = tl.zeros((BLOCK_SIZE_M,), dtype=tl.float32)
        # The p·t sum, Σ e^(t - m_t)·(t - m_t): p·t = p·t sum / S_t + m_t, with S_t = 1 + _accu_t. Gives H(p).
        _p_dot_t_sum = tl.zeros((BLOCK_SIZE_M,), dtype=tl.float32)
        # The p·s sum, Σ e^(t - m_t)·(s - m_t): p·s = p·s sum / S_t + m_t. Gives E_p[log q].
        _p_dot_s_sum = tl.zeros((BLOCK_SIZE_M,), dtype=tl.float32)

    # Fully inactive M tiles bypass both projection GEMMs and softmax work.
    if block_active:
        vocab_bound = min((pid_n + 1) * vocab_per_split, vocab_size)
        for n in range(0, num_pid_n):
            start_offs_bn = pid_n * vocab_per_split + n * BLOCK_SIZE_N
            offs_bn = start_offs_bn + tl.arange(0, BLOCK_SIZE_N)

            logits = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
            if SOFT_TARGET:
                teacher_logits = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
            if not USE_TMA:
                # weight_ptrs = weight_ptr + (offs_k[:, None] * stride_weight_k + offs_bn[None, :] * stride_weight_n)
                weight_ptrs = weight_ptr + (offs_bn[:, None] * stride_weight_n + offs_k[None, :] * stride_weight_k)

            # iterate over K dimension
            for k in range(0, tl.cdiv(hidden_size, BLOCK_SIZE_K)):
                if USE_TMA:
                    # load the next block of hidden and weight
                    start_offs_k = k * BLOCK_SIZE_K
                    _hidden = hidden_desc.load([start_offs_am, start_offs_k])
                    _weight = weight_desc.load([start_offs_bn, start_offs_k])
                    if SOFT_TARGET:
                        _teacher = teacher_desc.load([start_offs_am, start_offs_k])
                else:
                    # load the next block of hidden and weight
                    _hidden = tl.load(
                        hidden_ptrs,
                        mask=(offs_k[None, :] < hidden_size - k * BLOCK_SIZE_K) & (offs_am[:, None] < num_tokens),
                        other=0.0,
                    )

                    _weight = tl.load(
                        weight_ptrs,
                        mask=(offs_k[None, :] < hidden_size - k * BLOCK_SIZE_K) & (offs_bn[:, None] < vocab_bound),
                        other=0.0,
                    )
                    if SOFT_TARGET:
                        _teacher = tl.load(
                            teacher_ptrs,
                            mask=(offs_k[None, :] < hidden_size - k * BLOCK_SIZE_K) & (offs_am[:, None] < num_tokens),
                            other=0.0,
                        )
                        teacher_ptrs += BLOCK_SIZE_K * stride_hidden_k

                    # advance the ptrs to the next K block
                    hidden_ptrs += BLOCK_SIZE_K * stride_hidden_k
                    weight_ptrs += BLOCK_SIZE_K * stride_weight_k

                # GEMM
                logits = tl.dot(_hidden, _weight.trans(), logits, input_precision=INPUT_PRECISION)
                if SOFT_TARGET:
                    teacher_logits = tl.dot(_teacher, _weight.trans(), teacher_logits, input_precision=INPUT_PRECISION)

            if not USE_TMA:
                # reset hidden_ptrs for next iteration
                hidden_ptrs -= hidden_size * stride_hidden_k
                if SOFT_TARGET:
                    teacher_ptrs -= hidden_size * stride_hidden_k

            # scale logits by temperature
            logits *= rcp_temperature

            # #2656 OOB-vocab fix: mask out-of-bounds vocab columns to -inf for the LSE
            # (max / exp / denominator) only. The unmasked ``logits`` are retained below for
            # the entropy accumulator and the label-logit gather.
            logits_for_lse = tl.where(offs_bn[None, :] < vocab_bound, logits, float("-inf"))

            # update global maximum
            _max_old = _max
            m_pid_n = tl.max(logits_for_lse, axis=1)
            _max = tl.maximum(_max_old, m_pid_n)

            # ``_accu`` is the normalizer minus one maximal exp(0) = 1, so the
            # tail is never rounded against that unit. Entries tied at the new
            # max enter as (count - 1); a superseded max re-enters as coeff.
            shifted_logits = logits_for_lse - _max[:, None]
            exp_logits = tl.exp(shifted_logits)
            at_max = shifted_logits == 0.0
            coeff = tl.exp(_max_old - _max)
            if COMPUTE_ENTROPY:
                if not SOFT_TARGET:
                    old_shift = tl.where(_max_old == -float("inf"), 0.0, _max_old - _max)
                    # Clamping keeps -inf OOB columns at 0 * finite.
                    moment = tl.maximum(shifted_logits, -3.0e38) * exp_logits
                    _entropy_b = coeff * (_entropy_b + old_shift * (1.0 + _accu)) + tl.sum(moment, axis=1)
            # exp(0) is exactly 1, so subtracting the indicator drops maximal entries exactly.
            at_max_f = at_max.to(tl.float32)
            num_at_max = tl.sum(at_max_f, axis=1)
            _accu = coeff * _accu + tl.sum(exp_logits - at_max_f, axis=1) + ((num_at_max - 1.0) + coeff)
            if not SOFT_TARGET:
                if COMPUTE_ENTROPY:
                    label_mask = (offs_bn + rank * vocab_size)[None, :] == labels[:, None]
                    _logprobs += tl.sum(tl.where(label_mask, logits, 0.0), axis=1)
                else:
                    # Without entropy work, skipping label-free tiles is measurably faster;
                    # with it, the branch costs more than the gather.
                    tile_start = start_offs_bn + rank * vocab_size
                    if tl.reduce_or((labels >= tile_start) & (labels < tile_start + BLOCK_SIZE_N), axis=0):
                        label_mask = (offs_bn + rank * vocab_size)[None, :] == labels[:, None]
                        _logprobs += tl.sum(tl.where(label_mask, logits, 0.0), axis=1)
            if SOFT_TARGET:
                # The same online update for the teacher's logits t, carrying the p·t sum and the p·s sum.
                teacher_logits *= rcp_temperature
                teacher_for_lse = tl.where(offs_bn[None, :] < vocab_bound, teacher_logits, float("-inf"))
                _max_t_old = _max_t
                _max_t = tl.maximum(_max_t_old, tl.max(teacher_for_lse, axis=1))
                shifted_t = teacher_for_lse - _max_t[:, None]
                exp_t = tl.exp(shifted_t)
                coeff_t = tl.exp(_max_t_old - _max_t)
                recenter_t = tl.where(_max_t_old == -float("inf"), 0.0, _max_t_old - _max_t) * (1.0 + _accu_t)
                _p_dot_t_sum = coeff_t * (_p_dot_t_sum + recenter_t) + tl.sum(
                    tl.maximum(shifted_t, -3.0e38) * exp_t, axis=1
                )
                _p_dot_s_sum = coeff_t * (_p_dot_s_sum + recenter_t) + tl.sum(
                    (logits - _max_t[:, None]) * exp_t, axis=1
                )
                at_max_t = (shifted_t == 0.0).to(tl.float32)
                num_at_max_t = tl.sum(at_max_t, axis=1)
                _accu_t = coeff_t * _accu_t + tl.sum(exp_t - at_max_t, axis=1) + ((num_at_max_t - 1.0) + coeff_t)

    if HAS_ACTIVE_MASK:
        # Partially active tiles still compute every row, so explicitly give
        # inactive rows neutral reduction values before the shared epilogue.
        # (A 0 max, not -inf: a row -inf in every split would make the
        # epilogue's exp(max - global_max) NaN.)
        _max = tl.where(row_active, _max, 0.0)
        _accu = tl.where(row_active, _accu, 0.0)
        if not SOFT_TARGET:
            if COMPUTE_ENTROPY:
                _entropy_b = tl.where(row_active, _entropy_b, 0.0)
            _logprobs = tl.where(row_active, _logprobs, 0.0)
        if SOFT_TARGET:
            # The same for the teacher's two rows.
            _max_t = tl.where(row_active, _max_t, 0.0)
            _accu_t = tl.where(row_active, _accu_t, 0.0)
            _p_dot_t_sum = tl.where(row_active, _p_dot_t_sum, 0.0)
            _p_dot_s_sum = tl.where(row_active, _p_dot_s_sum, 0.0)

    # store maximum
    offs_max_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_max_n = pid_n
    maximum_ptrs = max_ptr + offs_max_n * stride_max_n + offs_max_m * stride_max_m
    tl.store(maximum_ptrs, _max, mask=(offs_max_m < num_tokens) & (offs_max_n < num_splits))

    # store entropy
    accu_ptrs = accu_ptr + offs_max_n * stride_accu_n + offs_max_m * stride_accu_m
    tl.store(accu_ptrs, _accu, mask=(offs_max_m < num_tokens) & (offs_max_n[None] < num_splits))
    if COMPUTE_ENTROPY:
        entropy_b_ptrs = entropy_b_ptr + offs_max_n * stride_entropy_b_n + offs_max_m * stride_entropy_b_m
        tl.store(entropy_b_ptrs, _entropy_b, mask=(offs_max_m < num_tokens) & (offs_max_n < num_splits))
    if SOFT_TARGET:
        # The teacher's two rows: with the p·t sum at num_tokens + i, with the p·s sum at 2 * num_tokens + i.
        rows_mask = (offs_max_m < num_tokens) & (offs_max_n < num_splits)
        for block in tl.static_range(1, 3):
            rows = offs_max_m + block * num_tokens
            tl.store(max_ptr + offs_max_n * stride_max_n + rows * stride_max_m, _max_t, mask=rows_mask)
            tl.store(accu_ptr + offs_max_n * stride_accu_n + rows * stride_accu_m, _accu_t, mask=rows_mask)
        p_dot_t_ptrs = entropy_b_ptr + offs_max_n * stride_entropy_b_n + (offs_max_m + num_tokens) * stride_entropy_b_m
        tl.store(p_dot_t_ptrs, _p_dot_t_sum, mask=rows_mask)
        tl.store(p_dot_t_ptrs + num_tokens * stride_entropy_b_m, _p_dot_s_sum, mask=rows_mask)
    if not SOFT_TARGET:
        # store logprobs
        vocab_left_idx = pid_n * vocab_per_split + rank * vocab_size
        vocab_right_idx = min((pid_n + 1) * vocab_per_split, vocab_size) + rank * vocab_size
        mask = (labels >= vocab_left_idx) & (labels < vocab_right_idx)
        mask &= offs_am < num_tokens
        if HAS_ACTIVE_MASK:
            mask &= row_active
        global_logprobs_ptrs = global_logprobs_ptr + offs_am * stride_global_logprobs
        # tl.atomic_add(global_logprobs_ptrs, _logprobs, mask=mask)
        tl.store(global_logprobs_ptrs, _logprobs, mask=mask)


@triton.autotune(
    configs=_epilogue_autotune_configs(),
    key=["num_tokens_bucket", "num_splits", "HAS_ACTIVE_MASK", "COMPUTE_ENTROPY"],
    cache_results=True,
)
@triton.jit(do_not_specialize=["num_tokens", "num_tokens_bucket"])
def efficient_entropy_triton_kernel_epilogue(
    max_ptr,
    stride_max_m: tl.int64,
    stride_max_n: tl.int64,
    num_tokens,
    num_tokens_bucket,
    num_splits,
    global_max_ptr,
    stride_global_max: tl.int64,
    accu_ptr,
    stride_accu_m: tl.int64,
    stride_accu_n: tl.int64,
    global_accu_ptr,
    stride_global_accu: tl.int64,
    entropy_b_ptr,
    stride_entropy_b_m: tl.int64,
    stride_entropy_b_n: tl.int64,
    global_entropy_b_ptr,
    stride_global_entropy_b: tl.int64,
    global_entropy_ptr,
    stride_global_entropy: tl.int64,
    global_logprobs_ptr,
    stride_global_logprobs: tl.int64,
    active_mask_ptr,
    result_logprobs_ptr,
    stride_result_logprobs: tl.int64,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    HAS_ACTIVE_MASK: tl.constexpr,
    COMPUTE_ENTROPY: tl.constexpr,
):
    """foward epilogue"""
    pid_m = tl.program_id(axis=0)

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    # -inf, not 0: a 0 init clamps the softmax shift to max(0, true_max), so a token
    # whose logits are all strongly negative underflows exp() and yields log(0).
    global_max = tl.full((BLOCK_SIZE_M,), -float("inf"), dtype=tl.float32)
    global_accu = tl.zeros((BLOCK_SIZE_M,), dtype=tl.float32)
    if COMPUTE_ENTROPY:
        global_entropy_b = tl.zeros((BLOCK_SIZE_M,), dtype=tl.float32)
    for pid_n in range(0, tl.cdiv(num_splits, BLOCK_SIZE_N)):
        offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
        max_ptrs = max_ptr + offs_m[:, None] * stride_max_m + offs_n[None, :] * stride_max_n

        # -inf padding: with a negative global_max, a 0.0 pad would make
        # exp(0 - global_max) overflow and 0*inf produce NaN.
        _max = tl.load(
            max_ptrs,
            mask=(offs_m[:, None] < num_tokens) & (offs_n[None, :] < num_splits),
            other=-float("inf"),
        )

        accu_ptrs = accu_ptr + offs_m[:, None] * stride_accu_m + offs_n[None, :] * stride_accu_n
        _accu = tl.load(accu_ptrs, mask=(offs_m[:, None] < num_tokens) & (offs_n[None, :] < num_splits), other=0.0)

        if COMPUTE_ENTROPY:
            entropy_b_ptrs = entropy_b_ptr + offs_m[:, None] * stride_entropy_b_m + offs_n[None, :] * stride_entropy_b_n
            _entropy_b = tl.load(
                entropy_b_ptrs, mask=(offs_m[:, None] < num_tokens) & (offs_n[None, :] < num_splits), other=0.0
            )

        # local reduction
        _max_old = global_max
        _local_max = tl.max(_max, axis=1)
        global_max = tl.maximum(global_max, _local_max)

        _scale = tl.exp(_max - global_max[:, None])
        _coeff = tl.exp(_max_old - global_max)
        if COMPUTE_ENTROPY:
            old_shift = tl.where(_max_old == -float("inf"), 0.0, _max_old - global_max)
            local_shift = tl.where(_max == -float("inf"), 0.0, _max - global_max[:, None])
            global_entropy_b = _coeff * (global_entropy_b + old_shift * (1.0 + global_accu)) + tl.sum(
                _scale * (_entropy_b + local_shift * (1.0 + _accu)), axis=1
            )
        # Same one-excluded-unit merge as the mainloop, over split maxima.
        split_at_max = _max == global_max[:, None]
        num_at_max = tl.sum(split_at_max.to(tl.float32), axis=1)
        global_accu = (
            _coeff * global_accu
            + tl.sum(tl.where(split_at_max, _accu, _scale * (1.0 + _accu)), axis=1)
            + ((num_at_max - 1.0) + _coeff)
        )

    # store
    maximum_ptrs = global_max_ptr + offs_m * stride_global_max
    tl.store(maximum_ptrs, global_max, mask=offs_m < num_tokens)

    target = tl.load(global_logprobs_ptr + offs_m * stride_global_logprobs, mask=offs_m < num_tokens, other=0.0)
    target_shift = target - global_max
    log_denominator = libdevice.log1p(global_accu)
    # Backward consumes log(normalizer), preserving the tiny target log-prob.
    tl.store(global_accu_ptr + offs_m * stride_global_accu, log_denominator, mask=offs_m < num_tokens)
    if HAS_ACTIVE_MASK:
        row_active = tl.load(active_mask_ptr + offs_m, mask=offs_m < num_tokens, other=0).to(tl.int1)
    if COMPUTE_ENTROPY:
        global_entropy_b = tl.fdiv(global_entropy_b, 1.0 + global_accu)
        global_entropy = log_denominator - global_entropy_b
        if HAS_ACTIVE_MASK:
            global_entropy_b = tl.where(row_active, global_entropy_b, 0.0)
            global_entropy = tl.where(row_active, global_entropy, 0.0)
        tl.store(global_entropy_b_ptr + offs_m * stride_global_entropy_b, global_entropy_b, mask=offs_m < num_tokens)
        tl.store(global_entropy_ptr + offs_m * stride_global_entropy, global_entropy, mask=offs_m < num_tokens)
    global_logprobs = target_shift - log_denominator
    if HAS_ACTIVE_MASK:
        global_logprobs = tl.where(row_active, global_logprobs, 0.0)
    tl.store(result_logprobs_ptr + offs_m * stride_result_logprobs, global_logprobs, mask=offs_m < num_tokens)


@triton.autotune(
    configs=_epilogue_autotune_configs(),
    key=["num_tokens_bucket", "num_splits", "COMPUTE_ENTROPY"],
    cache_results=True,
)
@triton.jit(do_not_specialize=["num_tokens", "num_tokens_bucket"])
def efficient_entropy_triton_kernel_epilogue_tp(
    num_tokens,
    num_tokens_bucket,
    num_splits,
    reduced_max_ptr,
    stride_reduced_max_m: tl.int64,
    stride_reduced_max_n: tl.int64,
    original_max_ptr,
    stride_original_max_m: tl.int64,
    stride_original_max_n: tl.int64,
    accu_ptr,
    stride_accu_m: tl.int64,
    stride_accu_n: tl.int64,
    entropy_b_ptr,
    stride_entropy_b_m: tl.int64,
    stride_entropy_b_n: tl.int64,
    global_max_ptr,
    stride_global_max: tl.int64,
    global_accu_ptr,
    stride_global_accu: tl.int64,
    global_count_ptr,
    global_entropy_b_ptr,
    stride_global_entropy_b: tl.int64,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    COMPUTE_ENTROPY: tl.constexpr,
):
    """Per-rank partial sums; the maximal units are counted, not summed, so
    ranks can be added without one of them subtracting its leading unit."""
    pid_m = tl.program_id(axis=0)

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)

    # See the local epilogue: -inf init, and -inf padding on both max operands.
    global_max = tl.full((BLOCK_SIZE_M,), -float("inf"), dtype=tl.float32)
    # Normalizer = global_count + global_accu (shifted by global_max).
    global_accu = tl.zeros((BLOCK_SIZE_M,), dtype=tl.float32)
    global_count = tl.zeros((BLOCK_SIZE_M,), dtype=tl.float32)
    if COMPUTE_ENTROPY:
        global_entropy_b = tl.zeros((BLOCK_SIZE_M,), dtype=tl.float32)
    for pid_n in range(0, tl.cdiv(num_splits, BLOCK_SIZE_N)):
        offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)

        _reduced_max = tl.load(
            reduced_max_ptr + offs_m[:, None] * stride_reduced_max_m + offs_n[None, :] * stride_reduced_max_n,
            mask=(offs_m[:, None] < num_tokens) & (offs_n[None, :] < num_splits),
            other=-float("inf"),
        )
        _original_max = tl.load(
            original_max_ptr + offs_m[:, None] * stride_original_max_m + offs_n[None, :] * stride_original_max_n,
            mask=(offs_m[:, None] < num_tokens) & (offs_n[None, :] < num_splits),
            other=-float("inf"),
        )
        _accu = tl.load(
            accu_ptr + offs_m[:, None] * stride_accu_m + offs_n[None, :] * stride_accu_n,
            mask=(offs_m[:, None] < num_tokens) & (offs_n[None, :] < num_splits),
            other=0.0,
        )

        # local reduce-max
        _max_old = global_max
        _local_max = tl.max(_reduced_max, axis=1)
        global_max = tl.maximum(global_max, _local_max)

        # update accumulate; split totals are 1 + _accu
        _coeff = tl.exp(_max_old - global_max)
        _scale = tl.exp(_original_max - global_max[:, None])
        previous_total = global_count + global_accu
        max_moved = global_max > _max_old
        split_at_max = _original_max == global_max[:, None]
        global_accu = _coeff * (global_accu + tl.where(max_moved, global_count, 0.0)) + tl.sum(
            tl.where(split_at_max, _accu, _scale * (1.0 + _accu)), axis=1
        )
        global_count = tl.where(max_moved, 0.0, global_count) + tl.sum(split_at_max.to(tl.float32), axis=1)

        if COMPUTE_ENTROPY:
            _entropy_b = tl.load(
                entropy_b_ptr + offs_m[:, None] * stride_entropy_b_m + offs_n[None, :] * stride_entropy_b_n,
                mask=(offs_m[:, None] < num_tokens) & (offs_n[None, :] < num_splits),
                other=0.0,
            )
            old_shift = tl.where(_max_old == -float("inf"), 0.0, _max_old - global_max)
            local_shift = tl.where(_original_max == -float("inf"), 0.0, _original_max - global_max[:, None])
            global_entropy_b = _coeff * (global_entropy_b + old_shift * previous_total) + tl.sum(
                _scale * (_entropy_b + local_shift * (1.0 + _accu)), axis=1
            )

    # store
    tl.store(global_max_ptr + offs_m * stride_global_max, global_max, mask=offs_m < num_tokens)
    tl.store(global_accu_ptr + offs_m * stride_global_accu, global_accu, mask=offs_m < num_tokens)
    tl.store(global_count_ptr + offs_m, global_count, mask=offs_m < num_tokens)
    if COMPUTE_ENTROPY:
        tl.store(global_entropy_b_ptr + offs_m * stride_global_entropy_b, global_entropy_b, mask=offs_m < num_tokens)


@triton.autotune(
    configs=_epilogue_update_autotune_configs(),
    key=["num_tokens_bucket", "HAS_ACTIVE_MASK", "COMPUTE_ENTROPY"],
    cache_results=True,
)
@triton.jit(do_not_specialize=["num_tokens", "num_tokens_bucket"])
def efficient_entropy_triton_epilogue_tp_update(
    num_tokens,
    num_tokens_bucket,
    active_mask_ptr,
    logprobs_ptr,
    stride_logprobs: tl.int64,
    maximum_ptr,
    stride_maximum: tl.int64,
    accumulate_ptr,
    stride_accumulate: tl.int64,
    count_ptr,
    result_normalizer_ptr,
    entropy_b_ptr,
    stride_entropy_b: tl.int64,
    result_entropy_b_ptr,
    stride_result_entropy_b: tl.int64,
    entropy_ptr,
    stride_entropy: tl.int64,
    result_logprobs_ptr,
    stride_result_logprobs: tl.int64,
    BLOCK_SIZE_M: tl.constexpr,
    HAS_ACTIVE_MASK: tl.constexpr,
    COMPUTE_ENTROPY: tl.constexpr,
):
    pid_m = tl.program_id(axis=0)

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)

    maximum = tl.load(maximum_ptr + offs_m * stride_maximum, mask=offs_m < num_tokens)
    accumulate = tl.load(accumulate_ptr + offs_m * stride_accumulate, mask=offs_m < num_tokens)
    count = tl.load(count_ptr + offs_m, mask=offs_m < num_tokens, other=1.0)
    # Every row has at least one maximal unit across ranks; exclude one.
    tail = (count - 1.0) + accumulate

    target = tl.load(logprobs_ptr + offs_m * stride_logprobs, mask=offs_m < num_tokens, other=0.0)
    target_shift = target - maximum
    log_denominator = libdevice.log1p(tail)
    tl.store(result_normalizer_ptr + offs_m, log_denominator, mask=offs_m < num_tokens)
    if HAS_ACTIVE_MASK:
        row_active = tl.load(active_mask_ptr + offs_m, mask=offs_m < num_tokens, other=0).to(tl.int1)
    if COMPUTE_ENTROPY:
        entropy_b = tl.load(entropy_b_ptr + offs_m * stride_entropy_b, mask=offs_m < num_tokens)
        entropy_b = tl.fdiv(entropy_b, 1.0 + tail)
        entropy = log_denominator - entropy_b
        if HAS_ACTIVE_MASK:
            entropy_b = tl.where(row_active, entropy_b, 0.0)
            entropy = tl.where(row_active, entropy, 0.0)
        tl.store(result_entropy_b_ptr + offs_m * stride_result_entropy_b, entropy_b, mask=offs_m < num_tokens)
        tl.store(entropy_ptr + offs_m * stride_entropy, entropy, mask=offs_m < num_tokens)
    logprobs = target_shift - log_denominator
    if HAS_ACTIVE_MASK:
        logprobs = tl.where(row_active, logprobs, 0.0)
    tl.store(result_logprobs_ptr + offs_m * stride_result_logprobs, logprobs, mask=offs_m < num_tokens)


_dedicated_stream, _dedicated_events = None, None


# Tests set this for tight fp32 parity; production keeps the fast path.
FORCE_FP32_IEEE_PRECISION = False


def _dot_input_precision(hidden: torch.Tensor):
    """Choose ``tl.dot`` input precision; accumulation remains fp32."""
    if FORCE_FP32_IEEE_PRECISION and hidden.dtype == torch.float32:
        return "ieee"
    return "tf32"


def _is_integer_or_bool(tensor: torch.Tensor) -> bool:
    return tensor.dtype == torch.bool or (not tensor.dtype.is_floating_point and not tensor.dtype.is_complex)


def efficient_entropy_forward(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    temperature: typing.Optional[float] = 1.0,
    dist_process_group: typing.Optional[dist.ProcessGroup] = None,
    active_mask: typing.Optional[torch.Tensor] = None,
    compute_entropy: bool = True,
    teacher_hidden: typing.Optional[torch.Tensor] = None,
    max_shard_vocab_size: typing.Optional[int] = None,
) -> tuple:
    """Return logprobs, entropy, maximum, log-normalizer, and mean shifted logit.

    The log-probs are fp64 (see ``numerics.selected_log_softmax``); the other outputs are fp32.
    ``compute_entropy=False`` skips the entropy outputs and their work. A ``dist_process_group`` of
    one rank runs the single-device path: no collective, the same numbers as ``None``.

    ``teacher_hidden`` (``hidden``'s shape and dtype, through the same ``weight``) is a soft target:
    ``labels`` must then match no column, and the log-probs are E_p[log q] (p the teacher's softmax, q
    this one's) and the entropy the teacher's, both 0 on ``active_mask``'s inactive rows. The other
    outputs keep the epilogues' three rows per token (this one's, then the teacher's two), which
    backward takes as they are. Under TP its shards may differ in width (unpadded vocab tails), so
    every rank reduces the widest shard's splits: ``max_shard_vocab_size`` is that static width, the
    same on every rank (rank 0's, which holds the widest unpadded shard; the padded shard width is an
    upper bound), so no collective agrees on it.
    """
    assert hidden.is_cuda and weight.is_cuda and labels.is_cuda
    assert weight.device == hidden.device and labels.device == hidden.device
    assert hidden.dim() == 2 and weight.dim() == 2 and labels.dim() == 1
    assert hidden.is_contiguous() and weight.is_contiguous() and labels.is_contiguous()

    assert hidden.shape[0] == labels.shape[0] and hidden.shape[1] == weight.shape[1]
    soft_target = teacher_hidden is not None
    if soft_target:
        assert teacher_hidden.shape == hidden.shape and teacher_hidden.dtype == hidden.dtype
        assert teacher_hidden.device == hidden.device and teacher_hidden.is_contiguous()
        assert compute_entropy
    if active_mask is not None:
        assert active_mask.is_cuda and active_mask.device == hidden.device
        assert _is_integer_or_bool(active_mask)
        assert active_mask.shape == labels.shape and active_mask.is_contiguous()
        active_mask_ptr = active_mask
        has_active_mask = True
    else:
        active_mask_ptr = labels
        has_active_mask = False
    # The epilogues mask their rows: a soft target's three per token, so its mask repeats per block.
    epilogue_active_mask_ptr = active_mask.repeat(3) if soft_target and has_active_mask else active_mask_ptr

    _rank = 0 if dist_process_group is None else dist.get_rank(dist_process_group)
    _world_size = 1 if dist_process_group is None else dist.get_world_size(dist_process_group)
    # A one-rank group (TP = 1 under Megatron) has nothing to reduce: take the single-device epilogue,
    # without the TP path's collectives, buffer copies and extra kernels.
    is_tp = _world_size > 1

    if is_tp and not hasattr(efficient_entropy_forward, "_initialized"):
        global _dedicated_stream, _dedicated_events
        _dedicated_stream = get_torch_device().Stream(hidden.device)
        _dedicated_events = [get_torch_device().Event() for _ in range(2)]
        efficient_entropy_forward._initialized = True

    num_tokens, hidden_size = hidden.shape
    # The epilogues' rows: a soft target's mainloop stacks the teacher's two rows after the tokens'.
    num_tokens = labels.shape[0] * (3 if soft_target else 1)
    vocab_size, hidden_size = weight.shape
    assert hidden_size % 128 == 0

    logprobs = torch.empty((num_tokens,), device=hidden.device, dtype=torch.float32)

    maximum = torch.empty((num_tokens,), device=hidden.device, dtype=torch.float32)
    log_normalizer = torch.empty_like(maximum)
    entropy = torch.empty_like(maximum) if compute_entropy else None
    # TP all-reduces [tail, maximal-unit count, entropy moment] in one call.
    reduction_storage = torch.empty(
        (num_tokens * (1 + int(is_tp) + int(compute_entropy)),),
        device=hidden.device,
        dtype=torch.float32,
    )
    reduction_storage_view = reduction_storage.view(-1, num_tokens)
    accumulate = reduction_storage_view[0, :]
    max_count = reduction_storage_view[1, :] if is_tp else accumulate
    reduced_entropy_b = reduction_storage_view[-1, :] if compute_entropy else accumulate
    entropy_b = torch.empty_like(maximum) if compute_entropy else None
    # Entropy arguments remain valid pointers even when their uses compile out.
    entropy_output = entropy if entropy is not None else accumulate
    entropy_b_output = entropy_b if entropy_b is not None else accumulate
    assert logprobs.is_contiguous() and maximum.is_contiguous()
    assert accumulate.is_contiguous() and reduced_entropy_b.is_contiguous()

    vocab_per_split = 1024
    assert vocab_per_split % 128 == 0
    num_splits = (vocab_size + vocab_per_split - 1) // vocab_per_split
    shard_splits = num_splits
    if soft_target and is_tp:
        # A soft target's shards may differ in width (unpadded vocab tails): reduce the widest shard's
        # splits, those this shard lacks neutral (-inf max, zero sums). That width is a static model
        # constant the caller passes, so agreeing on it takes no all-reduce or GPU->CPU sync.
        if max_shard_vocab_size is None or max_shard_vocab_size < vocab_size:
            raise ValueError(f"a TP soft target needs max_shard_vocab_size >= {vocab_size}, got {max_shard_vocab_size}")
        num_splits = (max_shard_vocab_size + vocab_per_split - 1) // vocab_per_split

    _max = torch.empty((num_tokens, num_splits), device=hidden.device, dtype=torch.float32)
    _accu = torch.empty((num_tokens, num_splits), device=hidden.device, dtype=torch.float32)
    _entropy_b = (
        torch.empty((num_tokens, num_splits), device=hidden.device, dtype=torch.float32) if compute_entropy else _accu
    )
    if num_splits > shard_splits:
        _max[:, shard_splits:] = -float("inf")
        _accu[:, shard_splits:] = 0.0
        _entropy_b[:, shard_splits:] = 0.0

    # Keep raw target logits separate: autotuned epilogues execute repeatedly.
    _logprobs = torch.zeros((num_tokens,), device=hidden.device, dtype=torch.float32)

    assert _accu.is_contiguous() and _entropy_b.is_contiguous() and _max.is_contiguous()
    assert _accu.is_cuda and _entropy_b.is_cuda and _max.is_cuda

    # 1D kernel launch, then split the tile
    def mainloop_grid(meta):
        return (triton.cdiv(labels.shape[0], meta["BLOCK_SIZE_M"]) * shard_splits,)

    efficient_entropy_kernel_general_mainloop[mainloop_grid](
        _rank,
        hidden,
        weight,
        labels,
        active_mask_ptr,
        labels.shape[0],
        _autotune_token_bucket(labels.shape[0]),
        hidden_size,
        vocab_size,
        vocab_per_split,
        hidden.stride(0),
        hidden.stride(1),
        weight.stride(0),
        weight.stride(1),
        _max,
        _max.stride(0),
        _max.stride(1),
        _accu,
        _accu.stride(0),
        _accu.stride(1),
        _entropy_b,
        _entropy_b.stride(0),
        _entropy_b.stride(1),
        _logprobs,
        _logprobs.stride(0),
        1.0 / temperature,
        teacher_hidden if soft_target else hidden,
        USE_TMA=SUPPORT_CUDA_TMA and hidden.stride(1) == 1 and weight.stride(1) == 1,
        HAS_ACTIVE_MASK=has_active_mask,
        COMPUTE_ENTROPY=compute_entropy,
        SOFT_TARGET=soft_target,
        INPUT_PRECISION=_dot_input_precision(hidden),
    )

    # reduction on maximum and maximum_indices
    def epilogue_grid(meta):
        return (triton.cdiv(num_tokens, meta["BLOCK_SIZE_M"]),)

    if not is_tp:
        efficient_entropy_triton_kernel_epilogue[epilogue_grid](
            _max,
            _max.stride(0),
            _max.stride(1),
            num_tokens,
            _autotune_token_bucket(num_tokens),
            num_splits,
            maximum,
            maximum.stride(0),
            _accu,
            _accu.stride(0),
            _accu.stride(1),
            log_normalizer,
            log_normalizer.stride(0),
            _entropy_b,
            _entropy_b.stride(0),
            _entropy_b.stride(1),
            entropy_b_output,
            entropy_b_output.stride(0),
            entropy_output,
            entropy_output.stride(0),
            _logprobs,
            _logprobs.stride(0),
            epilogue_active_mask_ptr,
            logprobs,
            logprobs.stride(0),
            HAS_ACTIVE_MASK=has_active_mask,
            COMPUTE_ENTROPY=compute_entropy,
        )
    else:
        # tensor-parallel
        _max_backup = _max.clone()
        dist.all_reduce(_max, op=dist.ReduceOp.MAX, group=dist_process_group)

        if not soft_target:
            # A soft target's target logits are all 0 (no label): nothing to sum.
            get_torch_device().current_stream().record_event(_dedicated_events[0])
            with get_torch_device().stream(_dedicated_stream):
                _dedicated_stream.wait_event(_dedicated_events[0])
                dist.all_reduce(_logprobs, op=dist.ReduceOp.SUM, group=dist_process_group)
                _dedicated_stream.record_event(_dedicated_events[1])

        efficient_entropy_triton_kernel_epilogue_tp[epilogue_grid](
            num_tokens,
            _autotune_token_bucket(num_tokens),
            num_splits,
            _max,
            _max.stride(0),
            _max.stride(1),
            _max_backup,
            _max_backup.stride(0),
            _max_backup.stride(1),
            _accu,
            _accu.stride(0),
            _accu.stride(1),
            _entropy_b,
            _entropy_b.stride(0),
            _entropy_b.stride(1),
            maximum,
            maximum.stride(0),
            accumulate,
            accumulate.stride(0),
            max_count,
            reduced_entropy_b,
            reduced_entropy_b.stride(0),
            COMPUTE_ENTROPY=compute_entropy,
        )
        if not soft_target:
            get_torch_device().current_stream().wait_event(_dedicated_events[1])

        dist.all_reduce(reduction_storage, op=dist.ReduceOp.SUM, group=dist_process_group)

        # update logprobs & entropy
        efficient_entropy_triton_epilogue_tp_update[epilogue_grid](
            num_tokens,
            _autotune_token_bucket(num_tokens),
            epilogue_active_mask_ptr,
            _logprobs,
            _logprobs.stride(0),
            maximum,
            maximum.stride(0),
            accumulate,
            accumulate.stride(0),
            max_count,
            log_normalizer,
            reduced_entropy_b,
            reduced_entropy_b.stride(0),
            entropy_b_output,
            entropy_b_output.stride(0),
            entropy_output,
            entropy_output.stride(0),
            logprobs,
            logprobs.stride(0),
            HAS_ACTIVE_MASK=has_active_mask,
            COMPUTE_ENTROPY=compute_entropy,
        )

    if soft_target:
        # E_p[log q] = E_p[s - m_t] + m_t - m_s - log Z_s, finished in fp64 like a token's: the p·s sum's rows
        # normalize to p·s sum / S_t = E_p[s - m_t].
        (m_s, m_t, _), (log_z_s, _, _), (_, _, shifted_expected_s) = (
            t.view(3, -1).to(LOGPROB_DTYPE) for t in (maximum, log_normalizer, entropy_b)
        )
        expected_log_q = shifted_expected_s + m_t - m_s - log_z_s
        if has_active_mask:
            # The epilogues already zero an inactive row's entropy and E_p[s - m_t]; not its log-normalizer.
            expected_log_q.masked_fill_(~active_mask.to(torch.bool), 0.0)
        return (expected_log_q, entropy.view(3, -1)[1], maximum, log_normalizer, entropy_b)
    # The epilogues round z_a - max - log_normalizer to fp32 at |log p|. Finish it in fp64 from the
    # same terms (numerics.selected_log_softmax); ``_logprobs`` holds the TP-summed target logit.
    logprobs = _logprobs.to(LOGPROB_DTYPE).sub_(maximum.to(LOGPROB_DTYPE)).sub_(log_normalizer.to(LOGPROB_DTYPE))
    if has_active_mask:
        logprobs.masked_fill_(~active_mask.to(torch.bool), 0.0)
    return (logprobs, entropy, maximum, log_normalizer, entropy_b)


@triton.autotune(
    configs=_backward_autotune_configs(),
    key=[
        "num_tokens_bucket",
        "split_width_bucket",
        "hidden_size",
        "vocab_size",
        "HAS_ACTIVE_MASK",
        "COMPUTE_ENTROPY",
        "SOFT_TARGET",
    ],
    cache_results=True,
)
@triton.jit(
    do_not_specialize=[
        "split_idx",
        "num_tokens",
        "num_tokens_bucket",
        "rank",
        "split_width",
        "split_width_bucket",
    ]
)
def efficient_entropy_backward_kernel_general_d_logits_split_N(
    split_idx: int,
    num_tokens: int,
    num_tokens_bucket: int,
    hidden_size: int,
    vocab_size: int,
    vocab_per_split: int,
    split_width: int,
    split_width_bucket: int,
    rank: int,
    hidden_ptr,
    stride_hidden_m: tl.int64,
    stride_hidden_k: tl.int64,
    weight_ptr,
    stride_weight_n: tl.int64,
    stride_weight_k: tl.int64,
    labels_ptr,
    stride_labels: tl.int64,
    active_mask_ptr,
    maximum_ptr,
    stride_maximum: tl.int64,
    accu_ptr,
    stride_accu: tl.int64,
    selected_logprobs_ptr,
    d_entropy_ptr,
    stride_d_entropy: tl.int64,
    d_logprobs_ptr,
    stride_d_logprobs: tl.int64,
    entropy_b_ptr,
    stride_entropy_b,
    d_logits_ptr,
    stride_d_logits_m: tl.int64,
    stride_d_logits_n: tl.int64,
    rcp_temperature: tl.float32,
    teacher_hidden_ptr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    USE_TMA: tl.constexpr,
    HAS_ACTIVE_MASK: tl.constexpr,
    COMPUTE_ENTROPY: tl.constexpr,
    SOFT_TARGET: tl.constexpr,
    INPUT_PRECISION: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(num_tokens, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(split_width, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    start_offs_am = pid_m * BLOCK_SIZE_M
    offs_am = start_offs_am + tl.arange(0, BLOCK_SIZE_M)
    start_offs_bn = split_idx * vocab_per_split + pid_n * BLOCK_SIZE_N
    offs_bn = start_offs_bn + tl.arange(0, BLOCK_SIZE_N)
    offs_k = tl.arange(0, BLOCK_SIZE_K)

    if HAS_ACTIVE_MASK:
        row_active = tl.load(active_mask_ptr + offs_am, mask=offs_am < num_tokens, other=0).to(tl.int1)
        block_active = tl.reduce_or(row_active, axis=0)
    else:
        row_active = offs_am < num_tokens
        block_active = True

    if USE_TMA:
        # using TMA and device-side descriptor creation
        hidden_desc = tl.make_tensor_descriptor(
            hidden_ptr,
            shape=[num_tokens, hidden_size],
            strides=[stride_hidden_m, 1],
            block_shape=[BLOCK_SIZE_M, BLOCK_SIZE_K],
        )
        weight_desc = tl.make_tensor_descriptor(
            weight_ptr,
            shape=[vocab_size, hidden_size],
            strides=[stride_weight_n, 1],
            block_shape=[BLOCK_SIZE_N, BLOCK_SIZE_K],
        )
        if SOFT_TARGET:
            teacher_desc = tl.make_tensor_descriptor(
                teacher_hidden_ptr,
                shape=[num_tokens, hidden_size],
                strides=[stride_hidden_m, 1],
                block_shape=[BLOCK_SIZE_M, BLOCK_SIZE_K],
            )
    else:
        hidden_ptrs = hidden_ptr + (offs_am[:, None] * stride_hidden_m + offs_k[None, :] * stride_hidden_k)
        weight_ptrs = weight_ptr + (offs_bn[:, None] * stride_weight_n + offs_k[None, :] * stride_weight_k)
        vocab_right_bound = min((split_idx + 1) * vocab_per_split, vocab_size)
        if SOFT_TARGET:
            teacher_ptrs = teacher_hidden_ptr + (offs_am[:, None] * stride_hidden_m + offs_k[None, :] * stride_hidden_k)

    logits = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    d_logits = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    if SOFT_TARGET:
        teacher_logits = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    if block_active:
        maximum = tl.load(maximum_ptr + offs_am * stride_maximum, mask=offs_am < num_tokens, other=0.0)
        accu = tl.load(accu_ptr + offs_am * stride_accu, mask=offs_am < num_tokens, other=1e-6)
        if not SOFT_TARGET:
            # A soft target has no label, so no selected log-prob either.
            selected_logprobs = tl.load(selected_logprobs_ptr + offs_am, mask=offs_am < num_tokens, other=0.0)
        if COMPUTE_ENTROPY:
            d_entropy = tl.load(
                d_entropy_ptr + offs_am * stride_d_entropy,
                mask=offs_am < num_tokens,
                other=0.0,
            )
        d_logprobs = tl.load(
            d_logprobs_ptr + offs_am * stride_d_logprobs,
            mask=offs_am < num_tokens,
            other=0.0,
        )
        d_logprobs = -1 * d_logprobs
        if COMPUTE_ENTROPY:
            entropy_b = tl.load(
                entropy_b_ptr + offs_am * stride_entropy_b,
                mask=offs_am < num_tokens,
                other=0.0,
            )
        if not SOFT_TARGET:
            labels = tl.load(labels_ptr + offs_am * stride_labels, mask=offs_am < num_tokens, other=0)

        for k in range(0, tl.cdiv(hidden_size, BLOCK_SIZE_K)):
            if USE_TMA:
                start_offs_k = k * BLOCK_SIZE_K
                _hidden = hidden_desc.load([start_offs_am, start_offs_k])
                _weight = weight_desc.load([start_offs_bn, start_offs_k])
                if SOFT_TARGET:
                    _teacher = teacher_desc.load([start_offs_am, start_offs_k])
            else:
                _hidden = tl.load(
                    hidden_ptrs,
                    mask=(offs_k[None, :] < hidden_size - k * BLOCK_SIZE_K) & (offs_am[:, None] < num_tokens),
                    other=0.0,
                )
                _weight = tl.load(
                    weight_ptrs,
                    mask=(offs_k[None, :] < hidden_size - k * BLOCK_SIZE_K) & (offs_bn[:, None] < vocab_right_bound),
                    other=0.0,
                )
                if SOFT_TARGET:
                    _teacher = tl.load(
                        teacher_ptrs,
                        mask=(offs_k[None, :] < hidden_size - k * BLOCK_SIZE_K) & (offs_am[:, None] < num_tokens),
                        other=0.0,
                    )
                    teacher_ptrs += BLOCK_SIZE_K * stride_hidden_k
                hidden_ptrs += BLOCK_SIZE_K * stride_hidden_k
                weight_ptrs += BLOCK_SIZE_K * stride_weight_k
            logits = tl.dot(_hidden, _weight.T, logits, input_precision=INPUT_PRECISION)
            if SOFT_TARGET:
                teacher_logits = tl.dot(_teacher, _weight.T, teacher_logits, input_precision=INPUT_PRECISION)

        logits *= rcp_temperature
        log_probability = (logits - maximum[:, None]) - accu[:, None]
        if SOFT_TARGET:
            # No label matches a soft target's sentinel, so d_logits = -grad·(q - p): p from the teacher's
            # forward rows num_tokens + i. (The host refuses COMPUTE_ENTROPY with it: its entropy is the
            # teacher's, a constant.)
            d_logits = d_logprobs[:, None] * tl.exp(log_probability)
            teacher_rows = offs_am + num_tokens
            teacher_max = tl.load(maximum_ptr + teacher_rows * stride_maximum, mask=offs_am < num_tokens, other=0.0)
            teacher_accu = tl.load(accu_ptr + teacher_rows * stride_accu, mask=offs_am < num_tokens, other=0.0)
            teacher_log_p = (teacher_logits * rcp_temperature - teacher_max[:, None]) - teacher_accu[:, None]
            d_logits -= d_logprobs[:, None] * tl.exp(teacher_log_p)
        else:
            label_mask = (offs_bn + rank * vocab_size)[None, :] == labels[:, None]
            probabilities = tl.exp(tl.where(label_mask, selected_logprobs[:, None], log_probability))
            d_logits = d_logprobs[:, None] * tl.where(
                label_mask, libdevice.expm1(selected_logprobs[:, None]), probabilities
            )
            if COMPUTE_ENTROPY:
                shifted_logits = tl.where(
                    label_mask, selected_logprobs[:, None] + accu[:, None], logits - maximum[:, None]
                )
                d_logits += d_entropy[:, None] * (-probabilities) * (shifted_logits - entropy_b[:, None])

        d_logits *= rcp_temperature
        if HAS_ACTIVE_MASK:
            d_logits = tl.where(row_active[:, None], d_logits, 0.0)

    # filter d_logits with mask
    result_offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    mask = (offs_am[:, None] < num_tokens) & (result_offs_n[None, :] < split_width)

    tl.store(
        d_logits_ptr + offs_am[:, None] * stride_d_logits_m + result_offs_n[None, :] * stride_d_logits_n,
        d_logits,
        mask,
    )


def efficient_entropy_backward(
    dlogprobs: torch.Tensor,
    dentropy: typing.Optional[torch.Tensor],
    hidden: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    maximum: torch.Tensor,
    acc: torch.Tensor,
    selected_logprobs: torch.Tensor,
    entropy_b: typing.Optional[torch.Tensor],
    should_return_fp32_grad: bool = False,
    temperature: typing.Optional[float] = 1.0,
    dist_process_group: typing.Optional[dist.ProcessGroup] = None,
    active_mask: typing.Optional[torch.Tensor] = None,
    active_spans: typing.Optional[tuple[tuple[int, int], ...]] = None,
    narrow_dlogits_tail: bool = True,
    compute_entropy: bool = True,
    compute_weight_grad: bool = True,
    teacher_hidden: typing.Optional[torch.Tensor] = None,
) -> list:
    """Backward host function; returns shard-local ``d_hidden`` without TP all-reduce.

    ``compute_weight_grad=False`` (frozen output layer, e.g. LoRA) skips the per-split
    ``[vocab, H]`` weight-grad GEMM and returns ``None`` for ``d_weight``. With a soft target's
    ``teacher_hidden``, ``maximum`` and ``acc`` are the forward's stacked rows.
    """
    assert hidden.is_cuda and weight.is_cuda and labels.is_cuda
    assert weight.device == hidden.device and labels.device == hidden.device
    assert hidden.dim() == 2 and weight.dim() == 2 and labels.dim() == 1
    assert hidden.is_contiguous() and weight.is_contiguous() and labels.is_contiguous()
    assert hidden.shape[0] == labels.shape[0] and hidden.shape[1] == weight.shape[1]
    if active_mask is not None:
        assert active_mask.is_cuda and active_mask.device == hidden.device
        assert _is_integer_or_bool(active_mask)
        assert active_mask.shape == labels.shape and active_mask.is_contiguous()
        active_mask_ptr = active_mask
        has_active_mask = True
    else:
        active_mask_ptr = labels
        has_active_mask = False
    if active_spans is not None:
        assert has_active_mask
        assert all(0 <= start < end <= hidden.shape[0] for start, end in active_spans)
        spans = active_spans
        has_active_spans = True
    else:
        spans = ()
        has_active_spans = False

    rank = 0 if dist_process_group is None else dist.get_rank(dist_process_group)
    num_tokens, hidden_size = hidden.shape
    vocab_size = weight.shape[0]
    assert hidden_size % 128 == 0

    assert dlogprobs.shape == (num_tokens,)
    assert dlogprobs.is_contiguous() and dlogprobs.is_cuda
    assert dlogprobs.device == hidden.device
    if compute_entropy:
        assert dentropy is not None and entropy_b is not None
        assert dentropy.is_contiguous() and dentropy.is_cuda
        assert dlogprobs.device == dentropy.device
        assert dentropy.shape == (num_tokens,)

    grad_dtype = torch.float32 if should_return_fp32_grad else hidden.dtype
    d_hidden = (
        torch.zeros_like(hidden, dtype=grad_dtype) if has_active_spans else torch.empty_like(hidden, dtype=grad_dtype)
    )
    d_weight = torch.empty_like(weight, dtype=grad_dtype) if compute_weight_grad else None
    soft_target = teacher_hidden is not None
    assert not soft_target or (teacher_hidden.shape == hidden.shape and teacher_hidden.is_contiguous())
    # A soft target's entropy output is the teacher's, which has no gradient.
    assert not (soft_target and compute_entropy)
    assert maximum.shape == acc.shape == (num_tokens * (3 if soft_target else 1),)
    assert selected_logprobs.shape == labels.shape and selected_logprobs.is_contiguous()
    # The forward's log-probs are fp64; the kernels read them per row in fp32.
    selected_logprobs = selected_logprobs.to(torch.float32)
    assert maximum.is_contiguous() and acc.is_contiguous()
    if compute_entropy:
        assert entropy_b is not None and entropy_b.shape == labels.shape and entropy_b.is_contiguous()
    d_entropy_input = dentropy if dentropy is not None else dlogprobs
    entropy_b_input = entropy_b if entropy_b is not None else acc

    vocab_per_split = 9504
    num_splits = (vocab_size + vocab_per_split - 1) // vocab_per_split
    initial_staging_width = min(vocab_size, vocab_per_split) if narrow_dlogits_tail else vocab_per_split
    d_logits = torch.empty((num_tokens, initial_staging_width), device=hidden.device, dtype=hidden.dtype)

    for split_idx in range(num_splits):
        right_bound = min((split_idx + 1) * vocab_per_split, vocab_size)
        split_width = right_bound - split_idx * vocab_per_split
        staging_width = split_width if narrow_dlogits_tail else vocab_per_split
        if d_logits.shape[1] != staging_width:
            d_logits = None
            d_logits = torch.empty(
                (num_tokens, staging_width),
                device=hidden.device,
                dtype=hidden.dtype,
            )

        def d_logits_grid(meta):
            return (triton.cdiv(num_tokens, meta["BLOCK_SIZE_M"]) * triton.cdiv(staging_width, meta["BLOCK_SIZE_N"]),)

        efficient_entropy_backward_kernel_general_d_logits_split_N[d_logits_grid](
            split_idx,
            num_tokens,
            _autotune_token_bucket(num_tokens),
            hidden_size,
            vocab_size,
            vocab_per_split,
            staging_width,
            _autotune_token_bucket(staging_width),
            rank,
            hidden,
            hidden.stride(0),
            hidden.stride(1),
            weight,
            weight.stride(0),
            weight.stride(1),
            labels,
            labels.stride(0),
            active_mask_ptr,
            maximum,
            maximum.stride(0),
            acc,
            acc.stride(0),
            selected_logprobs,
            d_entropy_input,
            d_entropy_input.stride(0),
            dlogprobs,
            dlogprobs.stride(0),
            entropy_b_input,
            entropy_b_input.stride(0),
            d_logits,
            d_logits.stride(0),
            d_logits.stride(1),
            1.0 / temperature,
            teacher_hidden if soft_target else hidden,
            USE_TMA=SUPPORT_CUDA_TMA and hidden.stride(1) == 1 and weight.stride(1) == 1,
            HAS_ACTIVE_MASK=has_active_mask,
            COMPUTE_ENTROPY=compute_entropy,
            SOFT_TARGET=soft_target,
            INPUT_PRECISION=_dot_input_precision(hidden),
        )

        if split_width == staging_width:
            # Whole staging buffer is live vocabulary; slicing would copy nothing.
            split_d_logits = d_logits
        else:
            # Only the final split can be narrower than the staging buffer, so
            # nothing launches into ``d_logits`` after this. Pack the live columns
            # and release the [M, vocab_per_split] buffer before the projections,
            # otherwise it stays resident across the [M, H] temporary that
            # ``d_hidden += torch.matmul(...)`` allocates below.
            assert split_idx == num_splits - 1
            split_d_logits = d_logits[:, :split_width].contiguous()
            d_logits = None
        split_weight = weight[split_idx * vocab_per_split : right_bound]
        if has_active_spans:
            for start, end in spans:
                span_d_hidden = d_hidden[start:end]
                span_d_logits = split_d_logits[start:end]
                if split_idx == 0:
                    torch.matmul(span_d_logits, split_weight, out=span_d_hidden)
                else:
                    torch.addmm(
                        span_d_hidden,
                        span_d_logits,
                        split_weight,
                        out=span_d_hidden,
                    )
        elif split_idx == 0:
            torch.matmul(split_d_logits, split_weight, out=d_hidden)
        else:
            d_hidden += torch.matmul(split_d_logits, split_weight)
        if compute_weight_grad:
            torch.matmul(
                split_d_logits.T,
                hidden,
                out=d_weight[split_idx * vocab_per_split : right_bound],
            )
        # Do not retain the previous full-width buffer while allocating a narrow
        # final split on the next iteration.
        split_d_logits = None
        if has_active_spans:
            span_d_logits = None

    return d_hidden, d_weight


# ======================================================================================
# SkyRL adapter. Matches FusedLinearChunkedDistributedLogprob's contract.
# ======================================================================================

# Guaranteed not to match ``local_col + rank * local_vocab``.
_OOV_LABEL_SENTINEL = torch.iinfo(torch.int64).max


class FusedLinearLogprobTriton(torch.autograd.Function):
    """Triton fused LM-head + vocab-parallel log-prob of the target token.

    Uses the same ``apply`` signature and grad contract as
    ``FusedLinearChunkedDistributedLogprob``. Targets are already shifted by the
    caller; outputs are TP-combined fp64 ``[B, S]`` log-probs.

    SkyRL re-keys shard-local targets into verl's ``rank * local_vocab`` frame.
    Targets outside this shard get a sentinel that matches no column. Fully OOV
    targets are forced to log-prob 0 in forward, but their backward path is left
    unchanged to match the stock and torch fused references.

    ``active_mask`` is an optional TP-replicated ``[B, S]`` bool/integer mask.
    Inactive rows return zero and contribute no gradient. Contiguous all-inactive
    row tiles bypass forward and d-logits projection GEMMs; optional ordered spans
    restrict the d-hidden projection to active regions. ``compute_entropy`` can
    return the same active rows' entropy without a second LM-head pass;
    ``entropy_requires_grad`` includes its contribution in the fused backward.

    A floating ``target`` is a soft target: a detached teacher's ``[B, S, H]`` hidden
    states through the same weight (vocab bounds unused). It returns E_p[log q] and
    the teacher's entropy (``compute_entropy=True``), 0 on inactive rows, which get no
    gradient, as with a hard label; only ``hidden`` and ``weight`` get gradients.
    Under TP (a ``tp_group`` of several ranks) it needs ``max_shard_vocab_size``, the
    widest shard's vocab width (see ``efficient_entropy_forward``).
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
        active_mask: typing.Optional[torch.Tensor] = None,
        active_spans: typing.Optional[tuple[tuple[int, int], ...]] = None,
        compute_entropy: bool = False,
        entropy_requires_grad: bool = False,
        max_shard_vocab_size: typing.Optional[int] = None,
    ) -> typing.Union[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        if not hidden.is_cuda:
            raise RuntimeError("Triton fused LM-head projection requires CUDA tensors")
        if entropy_requires_grad and not compute_entropy:
            raise ValueError("entropy_requires_grad=True requires compute_entropy=True")
        if entropy_requires_grad and inference_only:
            raise ValueError("entropy gradients are unavailable with inference_only=True")

        B, S, H = hidden.shape
        if active_mask is not None:
            if active_mask.device != hidden.device:
                raise ValueError("active_mask must be on the same device as hidden")
            if not _is_integer_or_bool(active_mask):
                raise TypeError("active_mask must have bool or integer dtype")
            if active_mask.shape != (B, S):
                raise ValueError(f"active_mask must have shape {(B, S)}, got {tuple(active_mask.shape)}")
            active_mask_flat = active_mask.reshape(-1).contiguous()
            has_active_mask = True
        else:
            active_mask_flat = None
            has_active_mask = False
        if active_spans is not None:
            if not has_active_mask:
                raise ValueError("active_spans requires active_mask")
            if any(start < 0 or start >= end or end > B * S for start, end in active_spans):
                raise ValueError("active_spans must contain ordered in-bounds [start, end) pairs")
            if any(left[1] > right[0] for left, right in zip(active_spans, active_spans[1:])):
                raise ValueError("active_spans must be sorted and non-overlapping")
        local_vocab = int(weight.shape[0])
        rank = 0 if tp_group is None else dist.get_rank(tp_group)

        soft_target = target.is_floating_point()
        if soft_target:
            if target.shape != hidden.shape or entropy_requires_grad or not compute_entropy:
                raise ValueError("a soft target is [B, S, H] hidden states; it returns the teacher's entropy")
            labels_verl = torch.full((B, S), _OOV_LABEL_SENTINEL, dtype=torch.int64, device=hidden.device)
            teacher_2d = target.detach().reshape(B * S, H).to(weight.dtype).contiguous()
        else:
            # Targets not owned by this shard receive a no-match sentinel.
            target_mask = (target < vocab_start_index) | (target >= vocab_end_index)
            labels_verl = (target - vocab_start_index) + rank * local_vocab
            labels_verl = torch.where(target_mask, _OOV_LABEL_SENTINEL, labels_verl).to(torch.int64).contiguous()
            teacher_2d = None

        # The kernel needs 2D contiguous operands with matching dtypes; restore
        # the original hidden dtype on the returned grad.
        ctx_hidden_dtype = hidden.dtype
        hidden_2d = hidden.reshape(B * S, H).to(weight.dtype).contiguous()
        weight_c = weight.contiguous()

        # The caller folds temperature in before dispatch.
        logprobs_flat, entropy_flat, _maximum, _accumulate, _entropy_b = efficient_entropy_forward(
            hidden_2d,
            weight_c,
            labels_verl.reshape(-1),
            1.0,
            tp_group,
            active_mask_flat,
            compute_entropy=compute_entropy,
            teacher_hidden=teacher_2d,
            max_shard_vocab_size=max_shard_vocab_size,
        )
        assert (_entropy_b is not None) == compute_entropy
        log_probs = logprobs_flat.reshape(B, S)
        if not soft_target:
            # Fully-OOV targets have no label-logit contribution, so verl returns
            # LSE; match the stock path by forcing those log-probs to 0.
            owned_here = (~target_mask).to(torch.int32)
            owned_anywhere = owned_here.clone()
            if tp_group is not None and dist.get_world_size(tp_group) > 1:
                dist.all_reduce(owned_anywhere, op=dist.ReduceOp.SUM, group=tp_group)
            fully_oov = owned_anywhere == 0  # [B, S] bool, identical on all ranks
            log_probs = log_probs.masked_fill(fully_oov, 0.0)

        if not inference_only:
            saved_tensors = [
                hidden_2d,
                weight_c,
                labels_verl.reshape(-1),
                _maximum,
                _accumulate,
                logprobs_flat,
            ]
            if entropy_requires_grad:
                assert _entropy_b is not None
                saved_tensors.append(_entropy_b)
            if has_active_mask:
                assert active_mask_flat is not None
                saved_tensors.append(active_mask_flat)
            if soft_target:
                saved_tensors.append(teacher_2d)
            ctx.save_for_backward(*saved_tensors)
            ctx.soft_target = soft_target
            ctx.B, ctx.S, ctx.H = B, S, H
            ctx.tp_group = tp_group
            ctx.hidden_dtype = ctx_hidden_dtype
            ctx.has_active_mask = has_active_mask
            ctx.active_spans = active_spans
            ctx.entropy_requires_grad = entropy_requires_grad

        if not compute_entropy:
            assert entropy_flat is None
            return log_probs

        assert entropy_flat is not None
        entropy = entropy_flat.reshape(B, S).to(torch.float32)
        if not entropy_requires_grad:
            ctx.mark_non_differentiable(entropy)
        return log_probs, entropy

    @staticmethod
    def backward(ctx: Any, *grad_outputs: torch.Tensor) -> tuple:
        grad_output = grad_outputs[0]  # [B, S], grad of full-vocab logprob
        hidden_2d, weight_c, labels_verl, _maximum, _accumulate, selected_logprobs, *optional_tensors = (
            ctx.saved_tensors
        )
        optional_idx = 0
        if ctx.entropy_requires_grad:
            _entropy_b = optional_tensors[optional_idx]
            optional_idx += 1
        else:
            _entropy_b = None
        active_mask_flat = optional_tensors[optional_idx] if ctx.has_active_mask else None
        teacher_2d = optional_tensors[-1] if ctx.soft_target else None
        B, S, H = ctx.B, ctx.S, ctx.H
        tp_group = ctx.tp_group

        # Do not zero fully-OOV rows in backward: the reference still emits
        # -softmax * grad_output because no shard owns the one-hot column.
        # If log-probs are unused downstream, treat a missing grad as zero.
        if grad_output is None:
            dlogprobs = torch.zeros(B * S, dtype=torch.float32, device=hidden_2d.device)
        else:
            dlogprobs = grad_output.reshape(-1).to(torch.float32).contiguous()
        grad_entropy = grad_outputs[1] if ctx.entropy_requires_grad else None
        if ctx.entropy_requires_grad:
            dentropy = (
                torch.zeros_like(dlogprobs)
                if grad_entropy is None
                else grad_entropy.reshape(-1).to(torch.float32).contiguous()
            )
        else:
            dentropy = None

        d_hidden_2d, d_weight = efficient_entropy_backward(
            dlogprobs,
            dentropy,
            hidden_2d,
            weight_c,
            labels_verl,
            _maximum,
            _accumulate,
            selected_logprobs,
            _entropy_b,
            False,  # should_return_fp32_grad
            1.0,  # temperature (pre-baked into hidden by the caller)
            tp_group,
            active_mask_flat,
            ctx.active_spans,
            compute_entropy=ctx.entropy_requires_grad,
            # A frozen output layer (LoRA) needs no weight gradient.
            compute_weight_grad=ctx.needs_input_grad[1],
            teacher_hidden=teacher_2d,
        )

        # d_hidden is this rank's partial; SP gather backward performs TP reduction.
        d_hidden = d_hidden_2d.reshape(B, S, H).to(ctx.hidden_dtype)

        # Optional arguments omitted from ``apply`` do not appear in
        # ``needs_input_grad``; match the exact arity used by the caller.
        grads = (d_hidden, d_weight, None, None, None, None, None, None, None, None, None, None, None)
        return grads[: len(ctx.needs_input_grad)]
