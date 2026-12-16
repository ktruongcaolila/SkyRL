import math
from contextlib import contextmanager, nullcontext
from dataclasses import asdict
from functools import partial
from typing import Any, Callable, Dict, List, Optional

import megatron.core.parallel_state as mpu
import torch
import torch.nn as nn
from megatron.bridge.peft.utils import (
    enable_expert_parallel_grad_sync_in_finalize,
    finalize_model_grads_with_expert_adapter_sync,
)
from megatron.core.pipeline_parallel import get_forward_backward_func
from megatron.core.utils import unwrap_model
from omegaconf import OmegaConf

from skyrl.backends.skyrl_train.distributed.megatron.fused_lm_head import (
    call_model_with_fused_lm_head,
    fused_lm_head_output_processor,
)
from skyrl.backends.skyrl_train.distributed.megatron.megatron_utils import (
    get_model_config,
    make_batch_generator,
    model_owns_vlm_packing,
)
from skyrl.backends.skyrl_train.distributed.megatron.model_utils import (
    from_parallel_hidden_to_logprobs,
    from_parallel_hidden_to_logprobs_packed_sequences,
    from_parallel_logits_to_logprobs,
    from_parallel_logits_to_logprobs_packed_sequences,
    vocab_parallel_entropy,
    vocab_parallel_entropy_packed_sequences,
)
from skyrl.backends.skyrl_train.distributed.megatron.quantization_utils import (
    is_fp8_enabled,
)
from skyrl.backends.skyrl_train.distributed.megatron.rank_microbatch import (
    HostMicrobatch,
    LossInputs,
    MicrobatchFeatures,
    RankView,
    build_rank_microbatch,
    recover_canonical_layout,
)
from skyrl.backends.skyrl_train.mtp.adapter import project_mtp_hidden_to_logits
from skyrl.backends.skyrl_train.mtp.draft_loss import (
    combine_depth_losses,
    distribution_valid_mask,
    mtp_draft_mask,
    mtp_draft_token_counts,
    mtp_hard_label_depth_losses,
    segment_real_lengths,
)
from skyrl.backends.skyrl_train.mtp.hidden_capture import (
    maybe_capture_mtp_hidden,
    native_mtp_disabled,
    num_draft_depths,
)
from skyrl.backends.skyrl_train.mtp.soft_ce import (
    build_teacher_logits,
    draft_soft_ce,
    draft_soft_ce_fused,
    draft_soft_ce_topk,
    rolled_draft_teacher_entropy,
    unpadded_vocab_shard_width,
)
from skyrl.backends.skyrl_train.utils.ppo_utils import (
    PolicyLossRegistry,
    PolicyLossType,
    compute_approx_kl,
    score_centering_weight,
)
from skyrl.backends.skyrl_train.utils.replay_utils import (
    install_replay_forward,
    router_replay_schedule,
    setup_per_microbatch_replay_backward,
)
from skyrl.backends.skyrl_train.utils.sample_support_replay import (
    score_centering_loss_inputs,
    score_centering_metrics,
    score_prepared_sample_support,
)
from skyrl.backends.skyrl_train.utils.torch_utils import masked_mean
from skyrl.backends.skyrl_train.workers.worker_utils import (
    compute_minibatch_rollout_logprob_diff_metrics,
)
from skyrl.train.config import TrainerConfig
from skyrl.train.config.config import MTPLossType
from skyrl.train.fused_lm_head import FusedLmHeadBackend

_MTP_STUDENT_LOGITS_KEY = "mtp_student_logits"
_MTP_STUDENT_HIDDEN_KEY = "mtp_student_hidden"
# loss_func runs on the last pipeline stage, which holds the MTP block, so the heads' outputs are there whenever
# MTP trains; without them the draft loss would silently drop out.
_MTP_OUTPUTS_MISSING = (
    "the MTP block's outputs were not captured on the last pipeline stage (its forward was skipped or the "
    "capture hook did not fire)"
)


def _mtp_depth_metrics(depth_losses: torch.Tensor) -> dict:
    """``mtp_d<j>_loss``: draft depth ``j``'s share of the mini-batch token mean, like ``mtp_loss`` (a ``_loss``
    metric, so the microbatches' shares sum)."""
    return {f"mtp_d{depth}_loss": value for depth, value in enumerate(depth_losses.detach().float().tolist(), 1)}


class MegatronModelWrapper:
    def __init__(
        self,
        config: TrainerConfig,
        actor_module: List[nn.Module],
        actor_optimizer: Optional[torch.optim.Optimizer] = None,
        policy_loss_fn: Optional[Callable] = None,
        is_vlm: bool = False,
    ):
        self.cfg = config
        self.actor_module = actor_module
        self.actor_optimizer = actor_optimizer
        self.policy_loss_fn = policy_loss_fn
        self.remove_microbatch_padding = self.cfg.remove_microbatch_padding
        self.is_vlm = is_vlm
        # Sample packing for VLMs needs a model that computes mRoPE positions from the packed
        # stream itself; other VLMs only run unpacked (see _assert_vlm_supported).
        self.model_owns_vlm_packing = is_vlm and model_owns_vlm_packing(self.actor_module)
        # Fuse the LM-head projection into the chunked log-prob/entropy via the
        # GPTModel output_processor hook (avoids materializing the full
        # [B, S, vocab//TP] logits + its fp32 grad). See model_utils.
        self._fused_lm_head = self.cfg.fused_lm_head_logprob
        self._fused_lm_head_backend = self.cfg.fused_lm_head_logprob_backend
        self._fused_lm_head_block_sparse = self._fused_lm_head_backend == FusedLmHeadBackend.TRITON_BLOCK_SPARSE
        # Pending grad-sync request recorded by `_defer_finalize_model_grads`, replayed
        # by `run_pending_grad_sync`. See those methods for why the sync is deferred.
        self._pending_grad_sync: Optional[dict] = None

        config = get_model_config(self.actor_module[0])
        # The fused path computes log-probs from the hidden states and the head weight, bypassing
        # the output layer's forward, so it applies the model's final logit softcap (Beam) itself.
        self._logit_softcap = getattr(config, "final_logit_softcapping", None) or None
        self.fp8_enabled = is_fp8_enabled(config.fp8)
        self.fp8_recipe = config.fp8_recipe
        # megatron-core's mlp_chunks_for_training splits the sequence with Tensor.chunk(n), which yields fewer
        # than n pieces unless n divides the length. Each MoE call is a set of expert-parallel collectives, so
        # a per-rank piece count hangs the EP group. Pad the unpacked length (the model inputs and the replay
        # routes share one TokenLayout) so every rank gets n pieces: with sequence parallelism the MLP sees the
        # length divided by TP, so pad to a multiple of n * TP. The packed path is not covered.
        mlp_chunks = getattr(config, "mlp_chunks_for_training", 1) or 1
        sp_size = (
            mpu.get_tensor_model_parallel_world_size()
            if mlp_chunks > 1 and getattr(config, "sequence_parallel", False)
            else 1
        )
        self._seq_align = mlp_chunks * sp_size if mlp_chunks > 1 else 1
        # megatron-core's DeepSeek-V4 compressed sparse attention raises on any explicit mask. On the
        # unpacked path TokenLayout left-aligns every row, so the implicit causal mask
        # already keeps real tokens off the trailing padding; the mask is still used for logprobs.
        self._implicit_causal_mask_only = getattr(config, "experimental_attention_variant", None) == "dsv4_hybrid"
        if self._implicit_causal_mask_only:
            # Its compressed attention (and cuDNN's indexer) also needs seqlen_q <= seqlen_k * ratio, i.e. the
            # unpacked length padded to a multiple of every layer's compression ratio as well (ratio 0 is a
            # sliding-window-only layer). Trailing pad only completes the last compressed block, which only pad
            # positions can attend to under the causal mask.
            ratios = [r for r in (getattr(config, "csa_compress_ratios", None) or []) if r > 0]
            self._seq_align = math.lcm(self._seq_align, *ratios)
        # Megatron-Bridge's Qwen-VL providers force calculate_per_token_loss when CP > 1 (VLM CP).
        self._per_token_loss = bool(getattr(config, "calculate_per_token_loss", False))
        if self._per_token_loss and any(
            getattr(getattr(chunk, "ddp_config", None), "overlap_grad_reduce", False) for chunk in self.actor_module
        ):
            # _per_token_grad_scaling rescales the grad buffers between calls, which would race
            # with reductions still in flight.
            raise ValueError("calculate_per_token_loss (VLM context parallelism) requires overlap_grad_reduce=false")
        # This is set to None by default: https://github.com/NVIDIA/Megatron-LM/blob/07b22a05136a3cb08ece05f7de38cf6aeeb165fb/megatron/core/model_parallel_config.py#L95
        # use the built-in finalize_model_grads function to all reduce gradients across
        # parallelism dimensions -- but deferred to optim_step rather than run per
        # forward_backward. See `_defer_finalize_model_grads`.
        config.finalize_model_grads_func = self._defer_finalize_model_grads
        # Shared expert LoRA weights are replicated across EP; `run_pending_grad_sync`
        # sums their grads over EP once per step, so drop Bridge's per-microbatch
        # fallback hooks (which also miss grads under gradient_accumulation_fusion).
        enable_expert_parallel_grad_sync_in_finalize(self.actor_module)
        # Wire up the optimizer's loss scaler so Megatron's pipeline schedule can scale
        # the loss before backward (critical for fp16 dynamic loss scaling, MoE aux loss
        # scaling, and any explicit loss_scale configuration).
        if actor_optimizer is not None:
            config.grad_scale_func = actor_optimizer.scale_loss

    def _defer_finalize_model_grads(self, model, num_tokens=None, **kwargs) -> None:
        """Record Megatron's end-of-schedule grad sync instead of running it.

        Megatron's pipeline schedules call ``finalize_model_grads_func`` at the end of
        every ``forward_backward_func``, which is correct when one call == one optimizer
        step. SkyRL lets a logical batch span several ``forward_backward`` calls (Tinker
        splits large batches into multiple requests; callers may accumulate), and the
        sync is *not* idempotent: the DP reduce-scatter writes the reduced result into
        this rank's own shard of ``grad_data`` while leaving peer regions holding
        un-reduced local values, so reducing a second time folds already-reduced
        gradients back in. The layernorm/embedding all-reduces double-count the same way.

        So we record the request here and replay it exactly once from
        :meth:`run_pending_grad_sync`, called by the worker's ``optim_step``.

        ``num_tokens`` is only non-None under ``calculate_per_token_loss``. The schedule passes the
        call's token count, ``finalize_model_grads`` all-reduces it and divides every gradient by it,
        and Bridge's finalize wrapper passes it through:
        https://github.com/NVIDIA/Megatron-LM/blob/d476c21be396dc666d2e04fa8c199c3851a1551f/megatron/core/pipeline_parallel/schedules.py#L863-L870
        https://github.com/NVIDIA/Megatron-LM/blob/d476c21be396dc666d2e04fa8c199c3851a1551f/megatron/core/distributed/finalize_model_grads.py#L694-L713
        https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/8e7077c6826d17eb4d4d54e6eb15c5a581eda4c0/src/megatron/bridge/peft/utils.py#L1095-L1114
        We drop it and replay with ``num_tokens=None``, because one division at the end would average
        several ``forward_backward`` calls instead of adding them. Each call's gradients are divided by
        its own count instead; see :meth:`_per_token_grad_scaling` for details.
        """
        del model, num_tokens, kwargs  # replayed against self.actor_module with default process groups
        self._pending_grad_sync = {"num_tokens": None}

    @contextmanager
    def _per_token_grad_scaling(self, num_tokens_global: int):
        """Apply ``calculate_per_token_loss``'s division by the token count to this call's gradients only.

        ``loss_func`` multiplies each call's loss by that call's global token count N, so the
        buffer gets N·g from the call. Megatron would divide once at finalize, by the counts summed
        over every call before the optimizer step. With three calls of N = 100, 200, 300:

            buffer = 100·g1 + 200·g2 + 300·g3, divided by 600
                   = 1/6·g1 + 1/3·g2 + 1/2·g3        (wrong: a weighted average)

        Instead, scale the buffer by N before the call and by 1/N after it:

            call  enter (×N)      + backward   exit (÷N)   buffer
            1     0               + 100·g1     ÷100        g1
            2     200·g1          + 200·g2     ÷200        g1 + g2
            3     300·(g1+g2)     + 300·g3     ÷300        g1 + g2 + g3

        The finalize replay then runs with ``num_tokens=None`` and doesn't divide, so the result is
        g1 + g2 + g3. With a single call the enter scaling is a no-op (the buffer is zero).

        Gradients are still local here (the DP/CP reduction runs once, from
        ``run_pending_grad_sync``), and ``scale_gradients`` is the per-chunk method finalize
        uses for that division, so it covers the same buffers and needs no collective.
        """
        num_tokens_global = max(1, int(num_tokens_global))
        # megatron-core's scale_gradients takes a tensor (it reads ``.is_cuda``), as finalize passes:
        # https://github.com/NVIDIA/Megatron-LM/blob/73c11cf61773a94581dfdf74d4a0f511c48e2b4b/megatron/core/distributed/param_and_grad_buffer.py#L1630-L1639
        scale = torch.tensor(float(num_tokens_global), device=torch.cuda.current_device())
        for chunk in self.actor_module:
            chunk.scale_gradients(scale)
        try:
            yield
        finally:
            for chunk in self.actor_module:
                chunk.scale_gradients(1.0 / scale)

    def run_pending_grad_sync(self) -> None:
        """Reduce gradients across DP/TP/PP exactly once for the accumulated window.

        Always runs the collective, even when this rank recorded nothing: a DP rank
        whose ``forward_backward`` got no microbatches never reaches the schedule's
        finalize hook, and skipping the reduce here would hang the ranks that do run it.
        """
        pending = self._pending_grad_sync
        self._pending_grad_sync = None
        finalize_model_grads_with_expert_adapter_sync(self.actor_module, pending["num_tokens"] if pending else None)

    def train(self):
        [module.train() for module in self.actor_module]

    def eval(self):
        [module.eval() for module in self.actor_module]

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def _assert_vlm_supported(self):
        """Guard the VLM parallelism constraints.

        With ``remove_microbatch_padding`` the model receives a [1, T] THD stream and
        Megatron-Bridge's Qwen3-VL model rebuilds 3D mRoPE positions per packed
        sub-sequence from ``packed_seq_params`` (``rope.get_rope_index``), without
        re-packing the stream (NVIDIA-NeMo/Megatron-Bridge#4532). Other VLMs only run
        unpacked (``model_owns_vlm_packing``).

        Context parallelism: for those models the full packed stream goes to every CP rank
        (``RankView.shard_for_cp=False``) and the model computes mRoPE,
        places image features and applies the CP split itself. Its rank-local logits are
        expected in the same 2*CP zigzag layout SkyRL's packed log-prob gather uses
        (test_megatron_vlm_cp_vs_no_cp checks this).
        """
        if self.remove_microbatch_padding and not self.model_owns_vlm_packing:
            model_cls = type(unwrap_model(self.actor_module[0])).__name__
            raise ValueError(
                "trainer.remove_microbatch_padding=true (sample packing) is supported for VLMs only on "
                "Megatron-Bridge's Qwen3VLModel (Qwen3-VL, Qwen3.5-VL), which rebuilds mRoPE positions per "
                f"packed sample; got {model_cls}. Set trainer.remove_microbatch_padding=false."
            )
        # CP needs packing (validate_megatron_cfg), so the check above also limits VLM CP to models that
        # apply the CP split themselves (shard_for_cp=False below relies on it).
        assert (
            mpu.get_tensor_model_parallel_world_size() == 1 or self.cfg.policy.sequence_parallel_size == 1
        ), "VLM + sequence parallelism unsupported"

    def _rank_view(self, model) -> RankView:
        """Describe this rank for one model chunk, as ``build_rank_microbatch`` consumes it."""
        return RankView.for_model(
            model,
            is_vlm=self.is_vlm,
            # Qwen3VLModel needs the full stream on every CP rank to compute mRoPE and place
            # image features, then applies the CP split itself (see RankView.shard_for_cp).
            # Other models get SkyRL's per-rank split, which GPTModel requires.
            shard_for_cp=not self.model_owns_vlm_packing,
        )

    def _features(
        self, *, block_sparse: bool = False, mtp: bool = False, mtp_hard_label: bool = False
    ) -> MicrobatchFeatures:
        """The training features ``build_rank_microbatch`` lays a microbatch out for."""
        return MicrobatchFeatures(
            packed=self.remove_microbatch_padding,
            sample_support=self.cfg.algorithm.enable_sample_support_replay,
            # Recorded sample support already supplies the sparsity, so no row mask or spans are built.
            block_sparse=block_sparse and not self.cfg.algorithm.enable_sample_support_replay,
            mtp=mtp,
            mtp_hard_label=mtp_hard_label,
            fp8_enabled=self.fp8_enabled,
            fp8_recipe=self.fp8_recipe,
            seq_align=self._seq_align,
            implicit_causal_mask=self._implicit_causal_mask_only,
        )

    def forward(
        self,
        micro_batches: List[HostMicrobatch],
        seq_len: int,
        micro_batch_size: int,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        """
        Forward-only inference to compute log-probs over a full mini-batch consisting of multiple micro-batches.

        Args:
            micro_batches: The host microbatches.
            seq_len: Padded sequence length per sample.
            micro_batch_size: Per-micro-batch size.
            temperature: Optional temperature scaling for logits.

        Returns:
            torch.Tensor of concatenated log-probs across micro-batches (valid on pipeline last stage only).
        """
        if self.is_vlm:
            self._assert_vlm_supported()
        forward_backward_func = get_forward_backward_func()

        def collection_func(logits, *, loss_inputs: LossInputs, state: dict):
            tp_grp = mpu.get_tensor_model_parallel_group()
            tp_rank = mpu.get_tensor_model_parallel_rank()

            # Fused LM-head: `logits` is actually decoder hidden states [B, S, H]
            # (the output_processor skipped the projection); fold the LM-head into
            # the chunked log-prob so this forward-only pass never materializes the
            # full [B, S, vocab//TP] logits (which would OOM at long context).
            lm_head_weight = state.get("lm_head_weight")
            fused_lm_head = self._fused_lm_head and lm_head_weight is not None
            if fused_lm_head:
                _v_local = int(lm_head_weight.shape[0])
                fused_vocab_start, fused_vocab_end = tp_rank * _v_local, (tp_rank + 1) * _v_local

            # temperature normalization (the fused path applies it inside the op)
            if temperature != 1.0 and not fused_lm_head:
                logits.div_(temperature)

            shard_vocab_size = lm_head_weight.shape[0] if fused_lm_head else logits.shape[-1]
            if self.cfg.algorithm.enable_sample_support_replay:
                token_logprobs = score_prepared_sample_support(
                    logits,
                    loss_inputs.sample_support,
                    vocab_start_index=tp_rank * shard_vocab_size,
                    vocab_end_index=(tp_rank + 1) * shard_vocab_size,
                    tp_group=tp_grp,
                    lm_head_weight=lm_head_weight if fused_lm_head else None,
                    temperature=temperature,
                    chunk_size=self.cfg.logprobs_chunk_size,
                    compute_entropy=False,
                    entropy_requires_grad=False,
                    fused_backend=self._fused_lm_head_backend,
                ).logprobs
            elif fused_lm_head and loss_inputs.packed_targets is not None:
                token_logprobs = from_parallel_hidden_to_logprobs_packed_sequences(
                    logits,  # decoder hidden states [1, T, H]
                    lm_head_weight,
                    loss_inputs.packed_targets,
                    loss_inputs.cu_seqlens_padded,
                    loss_inputs.seq_len,
                    vocab_start_index=fused_vocab_start,
                    vocab_end_index=fused_vocab_end,
                    group=tp_grp,
                    inference_only=True,
                    cp_group=mpu.get_context_parallel_group(),
                    chunk_size=self.cfg.logprobs_chunk_size,
                    attention_mask=loss_inputs.attention_mask,
                    sub_seq_lengths=loss_inputs.sub_seq_lengths,
                    temperature=temperature,
                    fused_backend=self._fused_lm_head_backend,
                    softcap=self._logit_softcap,
                    active_mask=loss_inputs.active_mask,
                    targets_rolled=True,
                )
            elif fused_lm_head:
                token_logprobs = from_parallel_hidden_to_logprobs(
                    logits,  # decoder hidden states [B, S, H]
                    lm_head_weight,
                    loss_inputs.sequences,
                    vocab_start_index=fused_vocab_start,
                    vocab_end_index=fused_vocab_end,
                    tp_group=tp_grp,
                    inference_only=True,
                    cp_group=None,
                    chunk_size=self.cfg.logprobs_chunk_size,
                    temperature=temperature,
                    fused_backend=self._fused_lm_head_backend,
                    softcap=self._logit_softcap,
                    active_mask=loss_inputs.active_mask,
                )
            elif loss_inputs.packed_targets is not None:
                token_logprobs = from_parallel_logits_to_logprobs_packed_sequences(
                    logits,
                    loss_inputs.packed_targets,
                    loss_inputs.cu_seqlens_padded,
                    loss_inputs.seq_len,
                    vocab_start_index=tp_rank * logits.shape[-1],
                    vocab_end_index=(tp_rank + 1) * logits.shape[-1],
                    group=tp_grp,
                    inference_only=True,
                    cp_group=mpu.get_context_parallel_group(),
                    chunk_size=self.cfg.logprobs_chunk_size,
                    attention_mask=loss_inputs.attention_mask,
                    sub_seq_lengths=loss_inputs.sub_seq_lengths,
                    targets_rolled=True,
                )
            else:
                token_logprobs = from_parallel_logits_to_logprobs(
                    logits,
                    loss_inputs.sequences,
                    vocab_start_index=tp_rank * logits.shape[-1],
                    vocab_end_index=(tp_rank + 1) * logits.shape[-1],
                    tp_group=tp_grp,
                    inference_only=True,
                    cp_group=None,
                    chunk_size=self.cfg.logprobs_chunk_size,  # chunk seq dim to bound peak memory
                )
            return torch.tensor(0.0, device=token_logprobs.device), {"log_probs": token_logprobs}

        def forward_step(batch_iter, model):
            # Microbatches are held on the host; derive this rank's share there and upload it
            # in one copy just before its forward step.
            features = self._features(
                block_sparse=self._fused_lm_head_block_sparse and self.cfg.fused_lm_head_block_sparse_forward_only
            )
            microbatch = build_rank_microbatch(next(batch_iter), self._rank_view(model), features).to(
                torch.cuda.current_device()
            )
            model_inputs = microbatch.model_inputs

            if microbatch.replay_routes is not None:
                install_replay_forward(microbatch.replay_routes)

            state: dict = {}
            with native_mtp_disabled(model):
                if self._fused_lm_head:
                    # Fused LM-head inference: the output_processor returns decoder
                    # hidden states (not logits) and stashes the LM-head weight, so
                    # collection_func can fold the projection into the chunked
                    # log-prob op. Without this, a forward-only ref/old-logprob pass
                    # (e.g. PPO reference logprobs) at long context would still
                    # materialize the full [B, S, vocab//TP] logits and OOM.
                    _op_ctx: dict = {}
                    outputs = call_model_with_fused_lm_head(
                        model,
                        model_inputs.input_ids,
                        model_inputs.position_ids,
                        model_inputs.attention_mask,
                        output_processor=fused_lm_head_output_processor,
                        output_processor_context=_op_ctx,
                        **model_inputs.model_kwargs(),
                    )
                    state["lm_head_weight"] = _op_ctx.get("lm_head_weight")
                else:
                    outputs = model(
                        model_inputs.input_ids,
                        model_inputs.position_ids,
                        model_inputs.attention_mask,
                        **model_inputs.model_kwargs(),
                    )

            if microbatch.loss_inputs is not None and microbatch.loss_inputs.recover is not None:
                outputs = recover_canonical_layout(outputs, microbatch.loss_inputs)

            return outputs, partial(collection_func, loss_inputs=microbatch.loss_inputs, state=state)

        batch_generator = make_batch_generator(micro_batches, vpp_size=len(self.actor_module))

        replay_enabled = any(batch.rollout_expert_indices is not None for batch in micro_batches)
        with router_replay_schedule(replay_enabled):
            output = forward_backward_func(
                forward_step_func=forward_step,
                data_iterator=batch_generator,
                model=self.actor_module,
                num_microbatches=len(micro_batches),
                seq_length=seq_len,
                micro_batch_size=micro_batch_size,
                forward_only=True,
            )

        if mpu.is_pipeline_last_stage(ignore_virtual=True):
            log_probs = [o["log_probs"] for o in output]
            log_probs = torch.cat(log_probs, dim=0)
            # take last num_actions tokens per micro; concatenate later
            # Assume all micros have same num_actions
            num_actions = micro_batches[0].num_actions
            log_probs = log_probs[:, -num_actions:]
        else:
            # return dummy tensor for non-last pp stages
            device = micro_batches[0].sequences.device
            log_probs = torch.zeros(size=(1, 1), dtype=torch.bfloat16, device=device)
        return log_probs

    def forward_backward_mini_batch(
        self,
        micro_batches: List[HostMicrobatch],
        seq_len: int,
        micro_batch_size: int,
        temperature: float = 1.0,
        loss_fn: Optional[str] = None,
        loss_fn_config: Optional[Dict[str, Any]] = None,
        forward_only: bool = False,
        return_per_token_outputs: bool = True,
    ) -> List[dict]:
        """
        Run forward-backward over a full mini-batch consisting of multiple micro-batches.

        Args:
            micro_batches: The host microbatches, with their loss tensors.
            seq_len: Sequence length (tokens) per sample (assumed same across micros after padding).
            micro_batch_size: Micro-batch size per forward pass.
            temperature: Optional temperature for logits scaling.
            loss_fn: Optional loss function name (e.g., "cross_entropy", "ppo").
                     If provided, overrides the config's policy_loss_type.
            loss_fn_config: Optional config overrides for the loss function.
            forward_only: If True, run the forward pass without backward (no gradients).
                          Useful for evaluation / loss-only inference paths (e.g., SFT
                          ``forward(loss_fn=...)`` codepath).
            return_per_token_outputs: When False, skip building per-token
                ``loss_fn_outputs`` when callers read only ``metrics``.

        Returns:
            List[dict]: one metrics dict per micro-batch in order.
        """
        if self.is_vlm:
            self._assert_vlm_supported()
        forward_backward_func = get_forward_backward_func()

        # Multi-Token Prediction (MTP): if the model was built with native MTP heads, train them with
        # an explicit decoupled loss instead of Megatron's in-forward process_mtp_loss path. The heads
        # still run inside the forward (so we reuse their rotary embeddings); the native process_mtp_loss
        # is disabled at its call sites (see mtp/native_loss_patch.py, applied at config time) so no
        # native MTP gradient couples onto the trunk. A forward hook captures the heads' hidden states
        # (with the trunk input detached) for us to score. Training only.
        model_config = get_model_config(self.actor_module[0])
        mtp_enabled = (not forward_only) and bool(getattr(model_config, "mtp_num_layers", None))
        per_token_loss = self._per_token_loss
        # Defaults live on the MegatronConfig dataclass (config.py) -- read the fields directly
        # rather than restating them in getattr fallbacks that could drift.
        mcfg = self.cfg.policy.megatron_config
        mtp_loss_weight = float(mcfg.mtp_loss_weight)
        mtp_loss_chunk_size = mcfg.mtp_loss_chunk_size
        mtp_loss_topk = mcfg.mtp_loss_topk
        # "hard_label": cross-entropy on the generated tokens through the packed / CP / fused-LM-head log-prob
        # path; "distribution": soft CE against the policy's own distribution. Both run under CP, PP and the fused
        # LM head.
        mtp_hard_label = mtp_enabled and mcfg.mtp_loss_type == MTPLossType.HARD_LABEL
        if mtp_enabled and not mtp_hard_label and self._fused_lm_head and self._logit_softcap:
            # The fused soft-target kernel scores hidden @ weight without the model's final logit softcap.
            raise ValueError(
                "The fused-LM-head MTP distribution draft loss does not apply a final logit softcap. Set "
                "trainer.fused_lm_head_logprob=false or trainer.mtp.loss_type='hard_label'."
            )
        # The draft loss is a token mean over the step's trained positions (every microbatch and DP rank; one call
        # is one optimizer step), as the policy loss's reduction is: each microbatch scores its share against these
        # per-depth counts. Both loss types train the same positions (mtp_draft_mask).
        mtp_token_counts = (
            mtp_draft_token_counts(
                micro_batches,
                num_draft_depths(model_config.mtp_num_layers, self.cfg.mtp.train_depths),
                generations_only=mcfg.mtp_train_on_generations_only,
            )
            if mtp_enabled
            else None
        )

        if mtp_enabled:
            # The decoupled draft training records the MTP block's inputs with a forward pre-hook
            # and replays the block afterwards; module hooks do not fire inside CUDA-graph replay,
            # so the capture would silently see nothing and the draft loss would vanish.
            assert (
                not getattr(model_config, "enable_cuda_graph", False)
                and not getattr(model_config, "external_cuda_graph", False)
                and getattr(model_config, "cuda_graph_impl", "none") in (None, "none")
            ), "MTP draft training uses forward hooks and cannot be combined with Megatron CUDA graphs"

        # Resolve loss function
        resolved_loss_name = loss_fn if loss_fn is not None else self.cfg.algorithm.policy_loss_type
        if self._fused_lm_head_block_sparse and resolved_loss_name == PolicyLossType.CROSS_ENTROPY:
            if return_per_token_outputs:
                raise ValueError("The triton_block_sparse fused LM-head backend does not support per-token outputs")
        if loss_fn is not None:
            current_loss_fn = PolicyLossRegistry.get(loss_fn)
        else:
            current_loss_fn = self.policy_loss_fn

        # Build config for loss function, applying any overrides
        loss_config = self.cfg.algorithm
        if loss_fn_config:
            new_loss_config = OmegaConf.merge(OmegaConf.create(asdict(loss_config)), OmegaConf.create(loss_fn_config))
            # NOTE: users can provide a custom loss config class, so we need to use the same class after applying overrides
            loss_config = type(loss_config).from_dict_config(new_loss_config)
        centering_weight = (
            score_centering_weight(resolved_loss_name, loss_config)
            if self.cfg.algorithm.enable_score_centering and not forward_only
            else None
        )

        def loss_func(logits, *, loss_inputs: LossInputs, state: dict, packed_seq_params=None):
            packed_targets = loss_inputs.packed_targets
            num_actions = loss_inputs.num_actions
            old_action_log_probs = loss_inputs.old_action_log_probs
            base_action_log_probs = loss_inputs.base_action_log_probs
            advantages = loss_inputs.advantages
            loss_mask = loss_inputs.loss_mask
            rollout_action_logprobs = loss_inputs.rollout_action_logprobs
            response_mask = loss_inputs.response_mask
            num_microbatches = loss_inputs.num_microbatches
            normalization = loss_inputs.loss_normalization

            sparse_active_mask = loss_inputs.active_mask

            dp_size = mpu.get_data_parallel_world_size(with_context_parallel=False)
            tp_grp = mpu.get_tensor_model_parallel_group()
            tp_rank = mpu.get_tensor_model_parallel_rank()

            # Policy, KL, entropy and MTP losses are normalized over the optimizer step, so
            # undo Megatron's gradient averaging to sum their contributions across microbatches.
            if per_token_loss:
                # calculate_per_token_loss: the schedule leaves a 3-tuple loss unscaled, DDP sums over
                # DP x CP, and this call's gradients are divided by its global token count
                # (_per_token_grad_scaling). Multiply by that count (attached by the worker) so the
                # division cancels, as in verl's Megatron engine.
                # Forward-only loss passes have no gradient sync, so the counts default there.
                num_tokens_global = loss_inputs.num_tokens_global or 1
                grad_sum_correction_factor = num_tokens_global
            else:
                # Default: Megatron divides loss by num_microbatches
                # (https://github.com/NVIDIA/Megatron-LM/blob/core_v0.15.2/megatron/core/pipeline_parallel/schedules.py#L248)
                # and the data parallel all-reduce averages gradients across dp_size.
                # Megatron's schedule separately multiplies loss by the CP size for two-output loss funcs,
                # so CP ranks are not included in this correction factor.
                # (https://github.com/NVIDIA/Megatron-LM/blob/core_v0.15.2/megatron/core/distributed/distributed_data_parallel.py#L285)
                # so we multiply by both factors to recover the correct sum reduction.
                grad_sum_correction_factor = num_microbatches * dp_size

            def loss_output(loss, metrics):
                if per_token_loss:
                    num_tokens_local = loss_inputs.num_tokens_local or 0
                    return loss, torch.tensor(num_tokens_local, dtype=torch.int, device=loss.device), metrics
                return loss, metrics

            # Fused LM-head: `logits` is actually decoder hidden states [B, S, H]
            # (the output_processor skipped the projection); fold the LM-head into
            # the chunked log-prob/entropy so the full logits tensor + its fp32
            # grad are never materialized.
            lm_head_weight = state.get("lm_head_weight")
            fused_lm_head = self._fused_lm_head and lm_head_weight is not None
            if fused_lm_head:
                _v_local = int(lm_head_weight.shape[0])
                fused_vocab_start, fused_vocab_end = tp_rank * _v_local, (tp_rank + 1) * _v_local

            # temperature normalization (the fused path applies it inside the op)
            if temperature != 1.0 and not fused_lm_head:
                logits.div_(temperature)

            shard_vocab_size = lm_head_weight.shape[0] if fused_lm_head else logits.shape[-1]
            support_entropy = None
            support_scores = None
            fused_entropy_BS = None
            compute_fused_entropy = resolved_loss_name != PolicyLossType.CROSS_ENTROPY
            if self.cfg.algorithm.enable_sample_support_replay:
                # The SFT path takes no entropy term at all, so nothing there pays for the row.
                compute_support_entropy = resolved_loss_name != PolicyLossType.CROSS_ENTROPY
                support_scores = score_prepared_sample_support(
                    logits,
                    loss_inputs.sample_support,
                    vocab_start_index=tp_rank * shard_vocab_size,
                    vocab_end_index=(tp_rank + 1) * shard_vocab_size,
                    tp_group=tp_grp,
                    lm_head_weight=lm_head_weight if fused_lm_head else None,
                    temperature=temperature,
                    chunk_size=self.cfg.logprobs_chunk_size,
                    compute_entropy=compute_support_entropy,
                    entropy_requires_grad=compute_support_entropy and loss_config.use_entropy_loss,
                    centering_weight=centering_weight,
                    fused_backend=self._fused_lm_head_backend,
                )
                token_logprobs = support_scores.logprobs
                support_entropy = support_scores.entropy
            elif fused_lm_head and packed_targets is not None:
                fused_result = from_parallel_hidden_to_logprobs_packed_sequences(
                    logits,  # decoder hidden states [1, T, H]
                    lm_head_weight,
                    packed_targets,
                    loss_inputs.cu_seqlens_padded,
                    loss_inputs.seq_len,
                    vocab_start_index=fused_vocab_start,
                    vocab_end_index=fused_vocab_end,
                    group=tp_grp,
                    inference_only=False,
                    cp_group=mpu.get_context_parallel_group(),
                    chunk_size=self.cfg.logprobs_chunk_size,
                    attention_mask=loss_inputs.attention_mask,
                    sub_seq_lengths=loss_inputs.sub_seq_lengths,
                    temperature=temperature,
                    fused_backend=self._fused_lm_head_backend,
                    softcap=self._logit_softcap,
                    active_mask=sparse_active_mask,
                    active_spans=loss_inputs.active_spans,
                    return_entropy=compute_fused_entropy,
                    entropy_requires_grad=compute_fused_entropy and loss_config.use_entropy_loss,
                    targets_rolled=True,
                )
                if compute_fused_entropy:
                    token_logprobs, fused_entropy_BS = fused_result
                else:
                    token_logprobs = fused_result
            elif fused_lm_head:
                fused_result = from_parallel_hidden_to_logprobs(
                    logits,  # decoder hidden states [B, S, H]
                    lm_head_weight,
                    loss_inputs.sequences,
                    vocab_start_index=fused_vocab_start,
                    vocab_end_index=fused_vocab_end,
                    tp_group=tp_grp,
                    inference_only=False,
                    cp_group=None,
                    chunk_size=self.cfg.logprobs_chunk_size,
                    temperature=temperature,
                    fused_backend=self._fused_lm_head_backend,
                    softcap=self._logit_softcap,
                    active_mask=sparse_active_mask,
                    active_spans=loss_inputs.active_spans,
                    return_entropy=compute_fused_entropy,
                    entropy_requires_grad=compute_fused_entropy and loss_config.use_entropy_loss,
                )
                if compute_fused_entropy:
                    token_logprobs, fused_entropy_BS = fused_result
                else:
                    token_logprobs = fused_result
            elif packed_targets is not None:
                token_logprobs = from_parallel_logits_to_logprobs_packed_sequences(
                    logits,
                    packed_targets,
                    loss_inputs.cu_seqlens_padded,
                    loss_inputs.seq_len,
                    vocab_start_index=tp_rank * logits.shape[-1],
                    vocab_end_index=(tp_rank + 1) * logits.shape[-1],
                    group=tp_grp,
                    inference_only=False,
                    cp_group=mpu.get_context_parallel_group(),
                    chunk_size=self.cfg.logprobs_chunk_size,
                    attention_mask=loss_inputs.attention_mask,
                    sub_seq_lengths=loss_inputs.sub_seq_lengths,
                    targets_rolled=True,
                )
            else:
                token_logprobs = from_parallel_logits_to_logprobs(
                    logits,
                    loss_inputs.sequences,
                    vocab_start_index=tp_rank * logits.shape[-1],
                    vocab_end_index=(tp_rank + 1) * logits.shape[-1],
                    tp_group=tp_grp,
                    inference_only=False,
                    cp_group=None,
                    chunk_size=self.cfg.logprobs_chunk_size,  # chunk seq dim to bound peak memory
                )

            action_log_probs = token_logprobs[:, -num_actions:]
            if self._fused_lm_head_block_sparse and resolved_loss_name != PolicyLossType.CROSS_ENTROPY:
                # Several RL objectives form ratios before applying loss_mask.
                # Give inactive operands the same finite value so masked rows
                # cannot create overflow or NaN in those intermediates.
                inactive = loss_mask <= 0
                # The sparse scorer already guarantees zero action log-probs.
                if old_action_log_probs is not None:
                    old_action_log_probs = old_action_log_probs.masked_fill(inactive, 0.0)
                advantages = advantages.masked_fill(inactive, 0.0)
                if rollout_action_logprobs is not None:
                    rollout_action_logprobs = rollout_action_logprobs.masked_fill(inactive, 0.0)
                if base_action_log_probs is not None:
                    base_action_log_probs = base_action_log_probs.masked_fill(inactive, 0.0)

            # Megatron's canonical positions are next-token predictions, so actions are the last columns.
            action_positions = slice(-num_actions, None)
            centering_inputs = None
            loss_rollout_logprobs, score_centering_kwargs = rollout_action_logprobs, {}
            if centering_weight is not None:
                centering_inputs = score_centering_loss_inputs(
                    support_scores, action_positions, rollout_action_logprobs, advantages
                )
                loss_rollout_logprobs = centering_inputs.sampler_logprobs
                score_centering_kwargs = centering_inputs.loss_kwargs()
            # policy loss should be calculated based on the selected token logprobs
            policy_loss, loss_metrics = current_loss_fn(
                action_log_probs,
                old_action_log_probs,
                advantages,
                config=loss_config,
                loss_mask=loss_mask,
                rollout_logprobs=loss_rollout_logprobs,
                **score_centering_kwargs,
            )

            # Decoupled MTP / draft loss: hard-label CE on the sequence's tokens, or soft-CE distillation of the
            # detached-input MTP head against the policy's own next-token distribution (full-vocab, or top-k when
            # mtp_loss_topk is set), at the positions mtp_draft_mask trains (by default those whose target is a
            # generated token). Each depth's masked sum is normalized over the whole optimizer step by its trained
            # positions (mtp_draft_token_counts).
            draft_loss, draft_metrics = None, {}
            if mtp_hard_label:
                # forward_step stores the heads' hidden states for the fused LM head, their logits otherwise.
                student_outputs = state.pop(
                    _MTP_STUDENT_HIDDEN_KEY if self._fused_lm_head else _MTP_STUDENT_LOGITS_KEY, None
                )
                assert student_outputs, (
                    "MTP training is on but loss_func got no MTP head outputs for the hard-label draft loss: "
                    f"{_MTP_OUTPUTS_MISSING}."
                )
                depth_losses = mtp_hard_label_depth_losses(
                    student_outputs,
                    fused=self._fused_lm_head,
                    lm_head_weight=state.get("lm_head_weight"),
                    sequences=loss_inputs.sequences,
                    seq_len=loss_inputs.seq_len,
                    attention_mask=loss_inputs.attention_mask,
                    sub_seq_lengths=loss_inputs.sub_seq_lengths,
                    num_actions=num_actions,
                    loss_mask=loss_mask,
                    cu_seqlens_padded=loss_inputs.cu_seqlens_padded,
                    packed_sequences=loss_inputs.mtp_packed_sequences,
                    tp_grp=tp_grp,
                    tp_rank=tp_rank,
                    chunk_size=mtp_loss_chunk_size,
                    fused_backend=self._fused_lm_head_backend,
                    token_counts=mtp_token_counts,
                    softcap=self._logit_softcap,
                    generations_only=mcfg.mtp_train_on_generations_only,
                    real_sample_mask=loss_inputs.real_sample_mask,
                )
                draft_loss = combine_depth_losses(depth_losses, self.cfg.mtp.depth_loss_gamma)
                draft_metrics = _mtp_depth_metrics(depth_losses)
                student_outputs = None
            elif mtp_enabled:
                # The fused LM head hands over hidden states, the heads' and (as ``logits``) the policy's: its op scores
                # them through the detached output weight, the policy's as the soft target. Otherwise logits.
                fused = self._fused_lm_head
                student_outputs = state.pop(_MTP_STUDENT_HIDDEN_KEY if fused else _MTP_STUDENT_LOGITS_KEY, None)
                assert student_outputs, (
                    "MTP training is on but loss_func got no MTP head outputs for the distribution draft loss: "
                    f"{_MTP_OUTPUTS_MISSING}."
                )
                cp_group, cp_size = mpu.get_context_parallel_group(), mpu.get_context_parallel_world_size()
                # Under THD sample packing the teacher and student outputs are packed ([1, T / CP, X]); mask them
                # with the packed real-token mask, per segment from the real lengths and on generations only the
                # packed generated tokens (distribution_valid_mask), on this CP rank's shard. Otherwise
                # mtp_draft_mask's [batch, seq] layout aligns with the de-padded outputs.
                packed = loss_inputs.packed
                generations_only = mcfg.mtp_train_on_generations_only
                if packed:
                    draft_mask = loss_inputs.mtp_packed_mask.to(torch.float32)
                    segment_lengths = segment_real_lengths(loss_inputs.attention_mask, loss_inputs.sub_seq_lengths)
                weight = state["lm_head_weight"].detach() if fused else None
                vocab_size_tp = int(weight.shape[0]) if fused else logits.shape[-1]
                # Undo the in-place temperature scaling (the fused path's hidden states have none) so the teacher
                # is the true policy distribution. Detached: the draft losses require a detached teacher.
                teacher_src = (logits if fused or temperature == 1.0 else logits * temperature).detach()
                # Megatron may pad the vocab to divide across TP; padded rows are never trained, so slice
                # this rank's shard to its true width to keep them out of the teacher (a view; autograd
                # zero-fills the tail).
                true_shard_width = unpadded_vocab_shard_width(
                    getattr(model_config, "vocab_size", None), vocab_size_tp, tp_rank
                )
                if fused:
                    weight = weight[:true_shard_width]
                elif true_shard_width != vocab_size_tp:
                    teacher_src = teacher_src[..., :true_shard_width]

                per_layer_losses, kls = [], []
                # The unfused full-vocab loss logs its KL part, the soft CE minus the teacher's entropy. Every depth's
                # teacher is teacher_src rolled, so its per-token entropy is teacher_src's, rolled the same way: one
                # full-vocab pass for all depths (rolled_draft_teacher_entropy).
                teacher_entropy = None
                if not fused and not mtp_loss_topk:
                    with torch.no_grad():
                        teacher_entropy = vocab_parallel_entropy(teacher_src, chunk_size=mtp_loss_chunk_size)
                for layer_idx, student in enumerate(student_outputs):
                    if not fused and true_shard_width != vocab_size_tp:
                        student = student[..., :true_shard_width]
                    # The positions mtp_draft_token_counts counts (mtp_draft_mask): those whose target, layer_idx + 2
                    # tokens on, and so their teacher (see build_teacher_logits), is a real token of the same row or
                    # packed segment, and on generations only a generated token.
                    if packed:
                        layer_mask = draft_mask * distribution_valid_mask(
                            segment_lengths,
                            layer_idx,
                            loss_inputs.cu_seqlens_padded,
                            cp_size,
                            mpu.get_context_parallel_rank(),
                            loss_inputs.mtp_packed_generated if generations_only else None,
                        ).to(device=draft_mask.device, dtype=draft_mask.dtype)
                    else:
                        layer_mask = mtp_draft_mask(
                            layer_idx,
                            loss_inputs.attention_mask,
                            num_actions,
                            loss_mask,
                            generations_only=generations_only,
                            real_sample_mask=loss_inputs.real_sample_mask,
                        )
                    layer_mask = layer_mask.to(device=student.device, dtype=torch.float32)
                    num_layer_tokens = mtp_token_counts[layer_idx]
                    norm = dict(global_normalization_factor=num_layer_tokens, vocab_parallel_group=tp_grp)
                    if mtp_loss_topk and not fused:
                        # Top-k draft loss: O(seq*k) memory, no full-vocab softmax. At CP=1 top-k runs on the
                        # un-rolled policy logits and only the small [B, S, k] result is rolled, by the teacher's
                        # offset layer_idx + 1. Under CP that local roll would miss the positions held by other ranks,
                        # so roll_shift is 0 and build_teacher_logits rolls the teacher across the CP group first.
                        roll_shift = layer_idx + 1 if cp_size == 1 else 0
                        teacher = (
                            teacher_src
                            if roll_shift
                            else build_teacher_logits(teacher_src, layer_idx, packed_seq_params, cp_group)
                        )
                        per_layer_losses.append(
                            draft_soft_ce_topk(
                                student, teacher, layer_mask, k=mtp_loss_topk, roll_shift=roll_shift, **norm
                            )
                        )
                        continue
                    teacher = build_teacher_logits(teacher_src, layer_idx, packed_seq_params, cp_group)
                    if fused:
                        # vocab_size_tp, the padded shard width, bounds every rank's unpadded slice of the weight. The
                        # block-sparse backend scores only layer_mask's rows, as the policy's LM head its loss mask's.
                        loss, entropy = draft_soft_ce_fused(
                            student,
                            teacher,
                            weight,
                            layer_mask,
                            max_shard_vocab_size=vocab_size_tp,
                            block_sparse=self._fused_lm_head_block_sparse,
                            **norm,
                        )
                    else:
                        loss = draft_soft_ce(student, teacher, layer_mask, chunk_size=mtp_loss_chunk_size, **norm)
                        entropy = rolled_draft_teacher_entropy(
                            teacher_entropy,
                            layer_mask,
                            layer_idx,
                            packed_seq_params,
                            cp_group,
                            global_normalization_factor=num_layer_tokens,
                        )
                    per_layer_losses.append(loss)
                    kls.append(loss.detach() - entropy)
                depth_losses = torch.stack(per_layer_losses)
                draft_loss = combine_depth_losses(depth_losses, self.cfg.mtp.depth_loss_gamma)
                student_outputs = None
                # Under CP each rank scores only its own tokens (the gradient all-reduce sums the parts), so the
                # metrics are summed over the CP group: the draft loss, each depth's part, and the KL part combined
                # over the depths as the loss is. The top-k loss logs no KL.
                values = [draft_loss.detach()[None], depth_losses.detach()]
                if kls:
                    values.append(combine_depth_losses(torch.stack(kls), self.cfg.mtp.depth_loss_gamma)[None])
                values = torch.cat(values).float()
                if cp_size > 1:
                    torch.distributed.all_reduce(values, group=cp_group)
                draft_metrics = {"mtp_loss": values[0].item(), **_mtp_depth_metrics(values[1 : 1 + len(depth_losses)])}
                if kls:
                    draft_metrics["mtp_kl_loss"] = values[-1].item()

            # SFT objectives need no RL entropy/KL pass. Anchored objectives
            # already include their token-level KL in ``policy_loss``.
            if resolved_loss_name == PolicyLossType.CROSS_ENTROPY:
                # Policy loss masks are pre-scaled to achieve the correct reduction
                # when summing across the entire minibatch (see `DefaultCollator`).
                loss = policy_loss * grad_sum_correction_factor
                if draft_loss is not None:
                    loss = loss + mtp_loss_weight * draft_loss * grad_sum_correction_factor
                unscaled_loss = policy_loss

                # Only build per-token outputs for callers that consume them.
                if return_per_token_outputs:
                    # Build per-sequence loss_fn_outputs.
                    # Compute valid_lens vectorized on GPU, then move tensors to CPU
                    # exactly once before iterating in Python — avoids ~3N GPU->CPU
                    # syncs per micro-batch (item()/cpu()/tolist() inside the loop).
                    batch_size = action_log_probs.shape[0]
                    seq_len = action_log_probs.shape[1]
                    if response_mask is not None:
                        valid_lens_t = response_mask.sum(dim=-1).long()
                    elif loss_mask is not None:
                        valid_lens_t = (loss_mask > 0).sum(dim=-1).long()
                    else:
                        valid_lens_t = torch.full(
                            (batch_size,), seq_len, device=action_log_probs.device, dtype=torch.long
                        )

                    action_log_probs_cpu = action_log_probs.detach().cpu()
                    # Per-token output remains the selected-token NLL; aggregate
                    # SFT objectives may reweight it internally.
                    with torch.no_grad():
                        elementwise_loss = -action_log_probs
                        if loss_mask is not None:
                            elementwise_loss = elementwise_loss * loss_mask
                    elementwise_loss_cpu = elementwise_loss.detach().cpu()
                    valid_lens = valid_lens_t.cpu().tolist()

                    loss_fn_outputs = []
                    for i in range(batch_size):
                        valid_len = valid_lens[i]
                        output = {"logprobs": action_log_probs_cpu[i, -valid_len:].tolist() if valid_len > 0 else []}
                        output["elementwise_loss"] = (
                            elementwise_loss_cpu[i, -valid_len:].tolist() if valid_len > 0 else []
                        )
                        loss_fn_outputs.append(output)
                else:
                    loss_fn_outputs = [{} for _ in range(action_log_probs.shape[0])]

                metrics = {
                    "loss": unscaled_loss.detach().item(),
                    "response_length": num_actions,
                    "loss_fn_outputs": loss_fn_outputs,
                }
                for key, value in loss_metrics.items():
                    metrics["loss_metrics/" + key] = value
                if draft_loss is not None:
                    metrics["mtp_loss"] = draft_loss.detach().item()
                metrics.update(draft_metrics)
                return loss_output(loss, metrics)

            # RL path: add optional KL/entropy terms
            with torch.set_grad_enabled(loss_config.use_entropy_loss):
                if support_entropy is not None:
                    entropy = masked_mean(support_entropy[:, -num_actions:], loss_mask)
                    entropy_for_loss = entropy
                elif fused_entropy_BS is not None:
                    entropy = masked_mean(fused_entropy_BS[:, -num_actions:], loss_mask)
                    entropy_for_loss = entropy
                elif packed_targets is not None:
                    entropy, entropy_for_loss = vocab_parallel_entropy_packed_sequences(
                        logits,
                        loss_inputs.cu_seqlens_padded,
                        loss_inputs.seq_len,
                        num_actions,
                        loss_inputs.attention_mask,
                        loss_mask,
                        mpu.get_context_parallel_group(),
                        sub_seq_lengths=loss_inputs.sub_seq_lengths,
                        chunk_size=self.cfg.vocab_entropy_chunk_size,
                        chunk_memory_mb=self.cfg.vocab_entropy_chunk_memory_mb,
                    )
                else:
                    action_logits = logits[:, -num_actions - 1 : -1, :]
                    entropy_BS = vocab_parallel_entropy(
                        action_logits,
                        chunk_size=self.cfg.vocab_entropy_chunk_size,
                        chunk_memory_mb=self.cfg.vocab_entropy_chunk_memory_mb,
                    )
                    entropy = masked_mean(entropy_BS, loss_mask)
                    entropy_for_loss = entropy

            entropy = normalization.token_mean_contribution(entropy, loss_mask)
            entropy_for_loss = normalization.token_mean_contribution(entropy_for_loss, loss_mask)
            if loss_config.use_entropy_loss:
                entropy_loss_term = entropy_for_loss * loss_config.entropy_loss_coef
            else:
                entropy_loss_term = torch.tensor(0.0, device=logits.device)

            if loss_config.use_kl_loss:
                kl_loss = compute_approx_kl(
                    action_log_probs,
                    base_action_log_probs,
                    loss_mask=loss_mask,
                    kl_estimator_type=loss_config.kl_estimator_type,
                )
                kl_loss = normalization.sequence_mean_contribution(
                    masked_mean(kl_loss, loss_mask, dim=-1), loss_inputs.real_sample_mask
                )
            else:
                kl_loss = torch.tensor(0.0, device=logits.device)
            kl_loss_term = kl_loss * loss_config.kl_loss_coef

            # Policy losses are pre-scaled to achieve the correct loss_reduction
            # when summing across the entire minibatch (see `apply_loss_reduction_to_advantages_minibatch`).
            loss = (policy_loss + kl_loss_term - entropy_loss_term) * grad_sum_correction_factor
            # The decoupled MTP/draft loss is normalized over the optimizer step too, so it is scaled like the
            # policy loss. Its gradient only reaches the MTP-head parameters: the trunk hidden states, the
            # re-embedding, the output weight and the teacher distribution are all detached.
            if draft_loss is not None:
                loss = loss + mtp_loss_weight * draft_loss * grad_sum_correction_factor
            unscaled_loss = loss / grad_sum_correction_factor

            # Build per-sequence loss_fn_outputs with logprobs.
            batch_size = action_log_probs.shape[0]
            seq_len = action_log_probs.shape[1]

            if response_mask is not None:
                valid_lens = response_mask.sum(dim=1).int().tolist()
            elif loss_mask is not None:
                valid_lens = (loss_mask > 0).sum(dim=1).int().tolist()
            else:
                valid_lens = [seq_len] * batch_size

            detached_log_probs = action_log_probs.detach().cpu()
            loss_fn_outputs = []
            for i, valid_len in enumerate(valid_lens):
                loss_fn_outputs.append(
                    {
                        "logprobs": detached_log_probs[i, -valid_len:].tolist() if valid_len > 0 else [],
                    }
                )

            metrics = {
                "final_loss": unscaled_loss.detach().item(),
                "policy_loss": policy_loss.detach().item(),
                "policy_entropy": entropy.detach().item(),
                "policy_kl": kl_loss.detach().item(),
                "loss_fn_outputs": loss_fn_outputs,
            }
            if draft_loss is not None:
                metrics["mtp_loss"] = draft_loss.detach().item()
            metrics.update(draft_metrics)
            for k, v in loss_metrics.items():
                metrics["loss_metrics/" + k] = v
            if centering_inputs is not None:
                metrics.update(score_centering_metrics(support_scores, centering_inputs, action_positions, loss_mask))
            metrics.update(
                compute_minibatch_rollout_logprob_diff_metrics(action_log_probs, rollout_action_logprobs, loss_mask)
            )
            return loss_output(loss, metrics)

        def forward_step(batch_iter, model):
            # NOTE(Charlie): the token layout is padding-agnostic (left or right) as it uses
            # attention_mask to locate real tokens. Same thing for the canonical-layout recovery
            # and replay route selection. Especially relevant
            # after this PR https://github.com/NovaSky-AI/SkyRL/pull/1285.
            #
            # Microbatches are held on the host; derive this rank's share there and upload it
            # in one copy just before its forward step.
            features = self._features(
                block_sparse=self._fused_lm_head_block_sparse, mtp=mtp_enabled, mtp_hard_label=mtp_hard_label
            )
            microbatch = build_rank_microbatch(next(batch_iter), self._rank_view(model), features).to(
                torch.cuda.current_device()
            )
            model_inputs = microbatch.model_inputs

            # Exactly one forward setup per microbatch: each call appends this
            # microbatch's routes to the FIFO that activation-checkpoint
            # recomputation drains once during backward. A second call would
            # leave a stale entry, so backward replays the previous
            # microbatch's routes and Megatron's all-to-all split sizes stop
            # matching as soon as sequence lengths differ.
            if microbatch.replay_routes is not None:
                install_replay_forward(microbatch.replay_routes)

            # Run the policy forward; when MTP is active a pre-hook records the MTP block's arguments.
            state: dict = {}
            student_hidden = None
            student_model = None
            with maybe_capture_mtp_hidden(
                model, mtp_enabled, self.cfg.mtp.train_depths, self.cfg.mtp.depth_attention
            ) as capture:
                if self._fused_lm_head:
                    # output_processor returns decoder hidden states (not logits) and
                    # stashes the LM-head weight; loss_func then fuses the projection.
                    _op_ctx: dict = {}
                    outputs = call_model_with_fused_lm_head(
                        model,
                        model_inputs.input_ids,
                        model_inputs.position_ids,
                        model_inputs.attention_mask,
                        output_processor=fused_lm_head_output_processor,
                        output_processor_context=_op_ctx,
                        **model_inputs.model_kwargs(),
                    )
                    state["lm_head_weight"] = _op_ctx.get("lm_head_weight")
                else:
                    outputs = model(
                        model_inputs.input_ids,
                        model_inputs.position_ids,
                        model_inputs.attention_mask,
                        **model_inputs.model_kwargs(),
                    )
                # Replay the MTP block on *detached* trunk hidden states (decoupled draft forward)
                # while still inside the capture context (so the MTP block stays in eval mode).
                if mtp_enabled and capture is not None:
                    student_hidden = capture.compute_student_hidden_states()
                    student_model = capture.model

            # Recover [batch, seq_len, ...] from Megatron's internal (left-removed) layout. Only used
            # on the non-packed path: with sample packing (remove_microbatch_padding) the logits stay
            # packed ([1, T, vocab]) and loss_func consumes the packed targets instead. MTP draft
            # training keeps the student logits in whichever layout the teacher (main logits) uses —
            # de-padded [batch, seq, vocab] without packing, packed [1, T, vocab] with it — so the two
            # always align (see the packed-aware mask in loss_func / mtp/soft_ce.py).
            recover = microbatch.loss_inputs is not None and microbatch.loss_inputs.recover is not None
            if recover:
                outputs = recover_canonical_layout(outputs, microbatch.loss_inputs)

            # Project the MTP hidden states through the shared output layer so loss_func can score the
            # draft loss, in the teacher's layout.
            if student_hidden is not None and self._fused_lm_head:
                # Both draft losses score the heads' hidden states through the fused LM-head log-prob op
                # (the output weight is detached there). The policy's output processor gathers the
                # sequence-parallel shards, maps [seq, batch, hidden] -> [batch, seq, hidden] (packed
                # [1, T, H] or de-padded) and reduces the input grad across TP, as for the decoder output.
                student_hidden = [
                    fused_lm_head_output_processor(hidden_states=h, output_layer=student_model.output_layer)
                    for h in student_hidden
                ]
                if recover:
                    student_hidden = [recover_canonical_layout(h, microbatch.loss_inputs) for h in student_hidden]
                state[_MTP_STUDENT_HIDDEN_KEY] = student_hidden
            elif student_hidden is not None:
                student_logits = project_mtp_hidden_to_logits(student_hidden, student_model)
                if recover:
                    student_logits = [recover_canonical_layout(sl, microbatch.loss_inputs) for sl in student_logits]
                state[_MTP_STUDENT_LOGITS_KEY] = student_logits

            if microbatch.replay_routes is not None:
                setup_per_microbatch_replay_backward()

            # The distribution draft loss rolls its teacher across the CP ranks with the model's packed_seq_params.
            return outputs, partial(
                loss_func,
                loss_inputs=microbatch.loss_inputs,
                state=state,
                packed_seq_params=microbatch.model_inputs.packed_seq_params,
            )

        # batch should be a list of micro-batches
        batch_generator = make_batch_generator(micro_batches, vpp_size=len(self.actor_module))

        replay_enabled = any(batch.rollout_expert_indices is not None for batch in micro_batches)

        grad_scaling = (
            self._per_token_grad_scaling(micro_batches[0].loss.num_tokens_global)
            if per_token_loss and not forward_only
            else nullcontext()
        )
        with router_replay_schedule(replay_enabled), grad_scaling:
            metrics_list = forward_backward_func(
                forward_step_func=forward_step,
                data_iterator=batch_generator,
                model=self.actor_module,
                num_microbatches=len(micro_batches),
                seq_length=seq_len,
                micro_batch_size=micro_batch_size,
                forward_only=forward_only,
            )

        # The decoupled MTP/draft loss is computed and logged per-microbatch inside loss_func
        # (metric key "mtp_loss"); no MTPLossLoggingHelper plumbing is needed.

        # broadcast metrics to all pp ranks
        if not mpu.is_pipeline_last_stage(ignore_virtual=True):
            metrics_list = [None] * len(micro_batches)
        with torch.no_grad():
            torch.distributed.broadcast_object_list(
                metrics_list,
                src=mpu.get_pipeline_model_parallel_last_rank(),
                group=mpu.get_pipeline_model_parallel_group(),
            )

        return metrics_list
