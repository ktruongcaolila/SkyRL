# Decoupled capture of the trunk hidden states feeding the MTP/draft head (inspired by NeMo-RL,
# adapted for SkyRL's Megatron backend). Works for any Megatron model exposing ``self.mtp``.
# A forward pre-hook records the kwargs Megatron builds for ``self.mtp``; after the forward we
# re-invoke it with the trunk hidden states (and the shared re-embedding) detached, so the draft
# gradient reaches the head but no policy parameter. Reusing the captured kwargs avoids rebuilding
# rotary embeddings / masks. ``train_depths`` past a single-layer block's one depth unrolls that layer, its attention
# at depths 2.. by default what vLLM's draft steps compute (``FirstDepthAttention``).

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from typing import List, Optional

# ``trainer.mtp.depth_attention`` (see ``MTPConfig.depth_attention``).
FIRST_DEPTH_KV = "first_depth_kv"
UNROLLED = "unrolled"


def _unwrap_model(model):
    """Return the underlying Megatron model (GPTModel / MambaModel / ...) from a wrapper."""
    from megatron.core.utils import unwrap_model

    return unwrap_model(model)


def _resolve_mtp_host(model):
    """Return the submodule that owns the native MTP block (``.mtp``)."""
    cur, seen = model, set()
    while cur is not None and id(cur) not in seen:
        if getattr(cur, "mtp", None) is not None:
            return cur
        seen.add(id(cur))
        cur = getattr(cur, "language_model", None)
    return model


def _mtp_layer_offset(mtp_block) -> int:
    """Number of passthrough chunks ahead of this stage's MTP-depth chunks.

    ``MultiTokenPredictionBlock.forward`` chunks its input into ``1 + offset`` passthrough chunks
    (the trunk hidden states plus any MTP outputs forwarded from earlier pipeline/VP stages),
    appends one new chunk per MTP depth, and concatenates everything along dim 0. ``offset`` is 0 in
    the common single-stage case; we resolve it via megatron-core so the replay split below is also
    correct under PP/VPP. Fails loud if the helper is missing (megatron-core moved it) -- a silent 0
    would mis-split the hidden states under PP/VPP."""
    try:
        from megatron.core.transformer.multi_token_prediction import (
            get_mtp_layer_offset,
        )
    except ImportError as e:
        raise RuntimeError(
            "megatron-core no longer exposes get_mtp_layer_offset; the MTP replay chunk split "
            "cannot be resolved under PP/VPP. Update mtp/hidden_capture.py."
        ) from e
    return int(get_mtp_layer_offset(mtp_block.config, getattr(mtp_block, "vp_stage", None)))


# What an MTP layer returns and takes back at the next depth, in megatron-core's order.
_LAYER_CHAIN = ("hidden_states", "input_ids", "position_ids", "padding_mask", "mtp_input_mask")


class MTPHiddenCapture:
    """Record the MTP block's inputs during the forward, then replay it decoupled.

    Use as a context manager around the policy ``model(...)`` call. After the forward,
    :meth:`compute_student_hidden_states` returns one hidden-state tensor per MTP depth
    (``[seq, batch, hidden]`` in Megatron's internal layout), ready to be projected by the shared
    output layer. ``train_depths`` > 1 on a single-layer block appends depths 2..``train_depths``: the layer rerun on
    its own previous output (not detached) and the ids rolled once more. ``depth_attention`` sets what those depths'
    attention reads: depth 1's keys through depth 1's sparse top-k, as vLLM's draft steps (``FIRST_DEPTH_KV``, see
    ``FirstDepthAttention``), or their own keys, megatron-core's repeated-layer chain (``UNROLLED``).
    """

    def __init__(self, model, train_depths: int = 1, depth_attention: str = FIRST_DEPTH_KV):
        # The module that owns the MTP block is also what the caller projects through (output_layer /
        # shared weight), so they must match.
        self.model = _resolve_mtp_host(_unwrap_model(model))
        self.train_depths = train_depths
        if depth_attention not in (FIRST_DEPTH_KV, UNROLLED):
            raise ValueError(f"MTP depth_attention must be {FIRST_DEPTH_KV!r} or {UNROLLED!r}, got {depth_attention!r}")
        self.depth_attention = depth_attention
        self._args = None
        self._kwargs = None
        self._handles: list = []
        self._prev_training = None

    @property
    def mtp_num_layers(self) -> int:
        return int(getattr(self.model.config, "mtp_num_layers", 0) or 0)

    def _pre_hook(self, _module, args, kwargs):
        # Record (do not modify) the arguments Megatron built for the MTP block.
        self._args = args
        self._kwargs = dict(kwargs)
        return None

    @contextmanager
    def capture(self):
        mtp = getattr(self.model, "mtp", None)
        if mtp is None:
            # Model has no MTP heads on this rank/stage; nothing to capture.
            yield self
            return
        self._args = None
        self._kwargs = None
        # Run the MTP block in eval mode (forward + replay): Megatron's full-recompute path routes
        # through CheckpointFunction, which can't save the non-tensor PackedSeqParams for backward.
        # Eval skips it (gradients still flow) and MTP is one tiny layer. Correct ONLY while the
        # head has no dropout -- eval would silently drop it from training otherwise.
        mtp_config = getattr(mtp, "config", None)
        for attr in ("hidden_dropout", "attention_dropout"):
            dropout = getattr(mtp_config, attr, 0) or 0
            assert dropout == 0, (
                f"MTP capture runs the MTP block in eval mode (recompute/PackedSeqParams "
                f"workaround), which would silently disable {attr}={dropout}. Set it to 0 or "
                "rework the capture."
            )
        self._prev_training = mtp.training
        mtp.eval()
        self._handles.append(mtp.register_forward_pre_hook(self._pre_hook, with_kwargs=True))
        try:
            yield self
        finally:
            for h in self._handles:
                h.remove()
            self._handles.clear()
            if self._prev_training:
                mtp.train()

    def compute_student_hidden_states(self) -> Optional[List]:
        """Replay the MTP block on detached trunk hidden states and split per depth.

        Returns ``None`` if the block was never called (e.g. a non-post-process pipeline stage).
        """
        if self._kwargs is None:
            return None
        import torch

        kwargs = dict(self._kwargs)
        hidden = kwargs.get("hidden_states")
        # We only patch the keyword arg. Megatron passes hidden_states as a kwarg today; if a
        # future version passes it positionally the detach would silently no-op (re-coupling the
        # trunk), so fail loudly instead.
        assert hidden is not None, (
            "MTP capture: 'hidden_states' was not passed to the MTP block as a keyword argument "
            "(megatron-core call convention changed?); cannot detach the trunk for decoupled "
            "draft training."
        )
        kwargs["hidden_states"] = hidden.detach()

        # The block re-embeds the rolled ids: a second gradient path into the embedding weight (== the
        # lm_head on tied models) besides the output projection. Detach it too.
        if kwargs.get("embedding") is not None:
            orig_embedding = kwargs["embedding"]

            def _detached_embedding(*emb_args, **emb_kwargs):
                return orig_embedding(*emb_args, **emb_kwargs).detach()

            kwargs["embedding"] = _detached_embedding

        mtp = self.model.mtp
        num_layers = self.mtp_num_layers
        extra_depths = num_draft_depths(num_layers, self.train_depths) - num_layers
        # Record the kwargs the block calls its layer with, and what the layer returns, to unroll it; and, for
        # FIRST_DEPTH_KV, the layer's sparse attention inputs at depth 1, which the deeper depths attend through.
        calls, hooks, first_depth = [], [], None
        if extra_depths > 0:
            hooks.append(mtp.layers[0].register_forward_hook(lambda *call: calls.append(call[2:]), with_kwargs=True))
            if self.depth_attention == FIRST_DEPTH_KV:
                first_depth = FirstDepthAttention(mtp.layers[0])
        try:
            # MultiTokenPredictionBlock concatenates, along dim 0:
            #   [<1 + offset> passthrough chunks (trunk + earlier-stage MTP outputs)]
            #   + [<mtp_num_layers> new MTP-depth chunks produced on this stage].
            # We want this stage's new MTP-depth chunks (the last `num_layers`).
            with first_depth.record() if first_depth is not None else nullcontext():
                captured = mtp(*self._args, **kwargs)
        finally:
            for hook in hooks:
                hook.remove()
        total_chunks = 1 + _mtp_layer_offset(mtp) + num_layers
        chunks = list(torch.chunk(captured, total_chunks, dim=0))
        outputs = chunks[-num_layers:]
        if extra_depths > 0:
            assert num_layers == 1 and len(calls) == 1, "MTP train_depths > 1 unrolls a single MTP layer"
            (layer_kwargs, out), layer = calls[0], mtp.layers[0]
            assert layer_kwargs.get("decoder_input") is None and not getattr(
                layer, "mhc_enabled", False
            ), "MTP train_depths > 1 supports neither precomputed MTP embeddings nor hyper-connection MTP layers"
            for depth in range(num_layers + 1, num_layers + extra_depths + 1):
                # The layer rolls the ids (and position ids / masks) itself, CP- and packing-aware.
                out = _unroll_step(layer, layer_kwargs, out, depth, first_depth)
                outputs.append(out[0])
        return outputs


def _unroll_step(layer, layer_kwargs, out, depth: int, first_depth: Optional["FirstDepthAttention"] = None):
    """Run ``layer`` once more on its previous output ``out``, as draft depth ``depth`` (its attention through
    ``first_depth`` when given), recomputing it in the backward instead of keeping its activations.

    Reentrant, as megatron-core's own ``CheckpointFunction``: the forward runs without grad, and the backward reruns
    the layer with grad and backprops through that rerun. Megatron's selective recompute (``CheckpointWithoutOutput``,
    on whenever grad is) then hooks its rebuilds on the graph the backward runs. Non-reentrant checkpoint backprops
    through the forward's graph, its rerun only refilling saved tensors: there the selective recompute freed tensors
    the rerun had stashed and hooked their rebuild on a graph no backward runs, so the backward read freed storage.
    The MoE routers count each depth's tokens once, in the rerun, since they count only with grad enabled.
    """
    from torch.utils.checkpoint import checkpoint

    # Reentrant checkpoint takes positional tensors only, and backprops only into those: everything but the hidden
    # states and depth 1's keys (whose gradient must reach depth 1's graph) rides in the closure.
    chain_inputs = {**layer_kwargs, **dict(zip(_LAYER_CHAIN, out, strict=True))}
    shared = first_depth.shared_tensors() if first_depth is not None else ()
    rest = []

    def _run(hidden_states, *shared_tensors):
        replay = first_depth.replay(depth, shared_tensors) if first_depth is not None else nullcontext()
        with _eval_mode(layer), replay:  # eval as in the forward; the backward runs after capture() restored train
            res = layer(**{**chain_inputs, "hidden_states": hidden_states})
        if not rest:  # the rolled ids, position ids and masks: the forward's, not the rerun's
            rest.extend(res[1:])
        return res[0]

    hidden_states = checkpoint(_run, out[0], *shared, use_reentrant=True)
    return (hidden_states, *rest)


class FirstDepthAttention:
    """An unrolled depth ``j >= 2``'s attention as vLLM's MTP proposer computes draft step ``j`` (``FIRST_DEPTH_KV``).

    vLLM (``v1/spec_decode/llm_base_proposer.py``, ``propose``) keeps one KV cache for the MTP layer. Its first pass
    runs the layer over the verified tokens -- the target's hidden states and the real next tokens -- writing their
    (depth-1) entries, and its DSA indexer computes each query's top-k. With the checkpoint's
    ``index_share_for_mtp_iteration`` the later steps skip the indexer (``set_skip_topk(True)``) and reuse the
    anchor's step-1 row (``compact_topk_indices``). The sparse MLA kernel attends exactly the top-k's positions
    (``FlashMLASparseImpl.forward_mqa`` reads ``topk_indices_buffer``): depth-1 entries at positions up to the
    anchor ``p``. A step's own KV entry, written at its position ``p + j - 1``, is never read, nor are earlier
    steps'. What changes per step is the query: the previous step's (post-final-norm) output and its draft token,
    at RoPE position ``p + j - 1`` (``_update_positions_dependent_metadata``).

    So depth ``j`` at position ``s`` is depth ``j``'s query, at RoPE position ``s + j - 1``, attending to depth 1's
    keys and values through depth 1's top-k for row ``s``. :meth:`record` captures depth 1's sparse-attention inputs
    (megatron-core's ``dsa._run_sparse_attention``: the CP-gathered keys, the top-k, the masks) during the block's
    own forward. :meth:`replay` makes the layer's ``DSAttention`` run that attention with the depth's query -- no
    indexer, no key gather -- and shifts the attention's RoPE table by ``j - 1`` (RoPE scores depend only on the
    query-key position difference, so shifting the depth's own, unused, keys too is harmless). Depth 1's keys enter
    the unrolled depths' checkpoint as inputs, so the deeper depths' gradients reach the layer through them as well.
    """

    def __init__(self, layer):
        from megatron.core.transformer.experimental_attention_variant import (
            dsa,
            dsa_layout,
        )

        self._dsa, self._dsa_layout = dsa, dsa_layout
        cores = [m for m in layer.modules() if isinstance(m, dsa.DSAttention)]
        if len(cores) != 1:
            raise ValueError(
                f"trainer.mtp.depth_attention={FIRST_DEPTH_KV!r} reproduces vLLM's draft steps for an MTP layer with "
                f"one DSA attention (megatron-core DSAttention); this MTP layer has {len(cores)}. Use "
                f"depth_attention={UNROLLED!r} to rerun the whole layer at each depth."
            )
        self.core = cores[0]
        owners = [m for m in layer.modules() if getattr(m, "core_attention", None) is self.core]
        assert len(owners) == 1, f"expected one attention module owning the MTP layer's DSAttention, got {len(owners)}"
        self.rope = getattr(owners[0], "rotary_pos_emb", None)
        if self.rope is not None and getattr(owners[0].config, "apply_rope_fusion", False):
            raise NotImplementedError(
                f"trainer.mtp.depth_attention={FIRST_DEPTH_KV!r} shifts the MTP attention's RoPE table per depth, "
                "which the fused RoPE path (apply_rope_fusion=True) does not read; disable apply_rope_fusion."
            )
        self._recorded: Optional[dict] = None
        self._rows = None

    @contextmanager
    def record(self):
        """Record the inputs of the sparse attention the layer's DSAttention runs inside this context (depth 1)."""
        dsa, calls, inside = self._dsa, [], []
        original = dsa._run_sparse_attention

        def recording(**kwargs):
            if inside:
                calls.append(kwargs)
            return original(**kwargs)

        def enter(*_):
            inside.append(True)

        def leave(*_):
            inside.pop()  # a forward hook's return value would replace the output

        handles = (self.core.register_forward_pre_hook(enter), self.core.register_forward_hook(leave))
        dsa._run_sparse_attention = recording
        try:
            yield
        finally:
            dsa._run_sparse_attention = original
            for handle in handles:
                handle.remove()
        if len(calls) != 1:
            raise RuntimeError(
                f"MTP depth_attention={FIRST_DEPTH_KV!r}: the MTP layer's DSAttention ran dsa._run_sparse_attention "
                f"{len(calls)} times at depth 1, expected once. Its fused path (no top-k index sharing, "
                "dsa_indexer_topk_freq=1) computes the top-k inside the kernel, which the deeper depths cannot reuse."
            )
        recorded = dict(calls[0])
        self._rows = tuple(recorded.pop("query").shape[:2])
        recorded.pop("up_v_weight", None)  # each depth passes its own (the same weight, in that depth's graph)
        self._recorded = recorded

    def shared_tensors(self) -> tuple:
        """Depth 1's keys (and values, without absorbed MLA): the unrolled depths' checkpoint inputs."""
        assert self._recorded is not None, "FirstDepthAttention.record() did not run"
        return tuple(t for t in (self._recorded["key"], self._recorded.get("value")) if t is not None)

    @contextmanager
    def replay(self, depth: int, shared_tensors: tuple):
        """Inside this context the layer's attention is draft depth ``depth``'s: its query through depth 1's top-k to
        ``shared_tensors`` (:meth:`shared_tensors`, or the checkpoint's detached copies of them)."""
        dsa, dsa_layout, rows = self._dsa, self._dsa_layout, self._rows
        inputs = {**self._recorded, "key": shared_tensors[0]}
        if inputs.get("value") is not None:
            inputs["value"] = shared_tensors[1]

        def forward(
            query,
            key=None,
            value=None,
            attention_mask=None,
            x=None,
            qr=None,
            position_ids=None,
            attn_mask_type=None,
            attention_bias=None,
            packed_seq_params=None,
            up_v_weight=None,
        ):
            # This depth's keys, values, indexer inputs and masks are unused: depth 1's stand in for them.
            query, _ = dsa_layout.ensure_sbhd(query, "query")
            if tuple(query.shape[:2]) != rows:
                raise RuntimeError(f"MTP depth {depth} query rows {tuple(query.shape[:2])} != depth 1's {rows}")
            if up_v_weight is not None:  # as DSAttention.forward
                up_v_weight = up_v_weight.to(device=query.device, dtype=query.dtype).contiguous()
            output = dsa._run_sparse_attention(query=query, up_v_weight=up_v_weight, **inputs)
            return dsa._normalize_dsattention_output_rank(output, x.ndim)

        self.core.forward = forward
        try:
            with _rope_offset(self.rope, depth - 1):
                yield
        finally:
            del self.core.forward


@contextmanager
def _rope_offset(rope, offset: int):
    """Shift a megatron-core rotary embedding's positions by ``offset`` inside this context (its ``offset`` arg)."""
    if rope is None or offset == 0:
        yield
        return
    forward = type(rope).forward

    def shifted(max_seq_len, *args, **kwargs):
        if args:
            args = (args[0] + offset, *args[1:])
        else:
            kwargs["offset"] = kwargs.get("offset", 0) + offset
        return forward(rope, max_seq_len, *args, **kwargs)

    rope.forward = shifted
    try:
        yield
    finally:
        del rope.forward


@contextmanager
def _eval_mode(module):
    training = module.training
    module.eval()
    try:
        yield
    finally:
        module.train(training)


@contextmanager
def native_mtp_disabled(model):
    """Skip Megatron's in-forward MTP block for a forward that does not consume it.

    Megatron runs the block in every non-inference forward, gated only on ``mtp_process``.
    """
    from skyrl.backends.skyrl_train.mtp.native_loss_patch import mtp_block_skipped

    host = _resolve_mtp_host(_unwrap_model(model))
    if not getattr(host, "mtp_process", False):
        yield
        return
    with mtp_block_skipped():
        host.mtp_process = False
        try:
            yield
        finally:
            host.mtp_process = True


def validate_train_depths(mtp_num_layers: int, train_depths: int) -> None:
    """Raise unless the block can be unrolled to ``train_depths``: depths past 1 need a single MTP layer."""
    if train_depths > 1 and mtp_num_layers != 1:
        raise ValueError(f"trainer.mtp.train_depths={train_depths} needs a single MTP layer, not {mtp_num_layers}")


def validate_depth_attention(hf_config, train_depths: int, depth_attention: str) -> None:
    """Raise unless ``depth_attention`` describes what vLLM drafts with this checkpoint at depths 2..``train_depths``.

    ``FIRST_DEPTH_KV`` is vLLM's MTP proposer on a DSA layer whose checkpoint sets ``index_share_for_mtp_iteration``:
    without it vLLM reruns the indexer at each draft step, over the earlier steps' cache entries too.
    """
    if train_depths <= 1 or depth_attention != FIRST_DEPTH_KV:
        return
    configs = (hf_config, getattr(hf_config, "text_config", None))
    if not any(getattr(c, "index_share_for_mtp_iteration", False) for c in configs if c is not None):
        raise ValueError(
            f"trainer.mtp.depth_attention={FIRST_DEPTH_KV!r} (with train_depths={train_depths}) reproduces vLLM's MTP "
            "draft steps for a DSA checkpoint with index_share_for_mtp_iteration=true (GLM-5.x), which this one does "
            f"not set. Use trainer.mtp.depth_attention={UNROLLED!r} for megatron-core's repeated-layer chain."
        )


def num_draft_depths(mtp_num_layers: int, train_depths: int) -> int:
    """The depths the draft loss scores: the block's own layers, or ``train_depths`` unrolled from its single layer."""
    validate_train_depths(mtp_num_layers, train_depths)
    return train_depths if train_depths > 1 else int(mtp_num_layers)


@contextmanager
def maybe_capture_mtp_hidden(model, enabled: bool, train_depths: int = 1, depth_attention: str = FIRST_DEPTH_KV):
    """Context manager returning an ``MTPHiddenCapture`` (replaying the block's depths, a single-layer block unrolled
    to ``train_depths`` depths when > 1, their attention per ``depth_attention``) when ``enabled``, else ``None``.

    When disabled, the native MTP block is skipped: nothing would consume its output.
    """
    if not enabled:
        with native_mtp_disabled(model):
            yield None
        return
    capture = MTPHiddenCapture(model, train_depths, depth_attention)
    with capture.capture():
        yield capture
