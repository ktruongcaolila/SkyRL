"""The unrolled MTP depths' attention with ``trainer.mtp.depth_attention="first_depth_kv"`` is vLLM's MTP draft step's,
checked on CPU against an explicit-mask reference: a real megatron-core ``DSAttention`` (absorbed MLA, unfused) inside
a small MTP layer, without CP and with CP=2 (gloo, zigzag shards, all-gather keys).

Draft depth ``j`` at position ``s`` is depth ``j``'s query, at RoPE position ``s + j - 1``, attending to depth 1's keys
through depth 1's top-k for row ``s`` (``FirstDepthAttention``'s docstring derives it from vLLM's proposer).

uv run --isolated --extra megatron --extra dev pytest -m megatron tests/backends/skyrl_train/mtp/test_first_depth_attention.py
"""

import os
import socket
import types

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F

dsa = pytest.importorskip(
    "megatron.core.transformer.experimental_attention_variant.dsa", reason="requires the megatron extra"
)

# Runs in the CPU megatron job (`-m megatron`); without the marker that job deselects it.
pytestmark = pytest.mark.megatron

HIDDEN, HEADS, KV_LORA, ROPE, V_DIM, Q_LORA, TOPK = 16, 2, 8, 4, 6, 12, 3
SEQ, VOCAB, DEPTHS = 16, 11, 4


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _zigzag_rows(rank, cp):
    """The sequence rows of ``rank``'s zigzag CP shard: chunks ``rank`` and ``2 * cp - 1 - rank``."""
    chunk = SEQ // (2 * cp)
    return torch.cat([torch.arange(c * chunk, (c + 1) * chunk) for c in (rank, 2 * cp - 1 - rank)])


def _rotate(x, angles):
    """Interleaved RoPE of ``x``'s last dim by ``angles`` (``[..., ROPE / 2]``)."""
    x1, x2 = x[..., 0::2], x[..., 1::2]
    cos, sin = angles.cos(), angles.sin()
    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), -1).flatten(-2)


class _Rope(nn.Module):
    """megatron-core's ``RotaryEmbedding`` surface: the angles of positions ``offset .. offset + max_seq_len - 1``."""

    def __init__(self):
        super().__init__()
        self.register_buffer("inv_freq", 1.0 / (100.0 ** (torch.arange(0, ROPE, 2).float() / ROPE)))

    def forward(self, max_seq_len, offset=0, packed_seq=False):
        return (torch.arange(max_seq_len) + offset).float()[:, None] * self.inv_freq


class _Indexer(nn.Module):
    """A DSA indexer whose scores rank key ``t`` by ``softplus(x_t[0])`` for every query: a row's top-k is its ``TOPK``
    highest-scoring causal keys of the layer's input ``x`` -- which differs per depth, so reusing depth 1's shows."""

    def __init__(self, config, pg_collection=None):
        super().__init__()
        self._kpool_gate_score = None

    def forward_before_topk(self, x, qr, packed_seq_params):
        s, b = x.shape[:2]
        k = torch.zeros(s, b, 4)
        k[..., 0] = F.softplus(x[..., 0])
        return torch.ones(s, b, 2, 4), k, torch.ones(s, b, 2)


class _Attention(nn.Module):
    """``AbsorbedMLA``'s surface: computes the absorbed query and the latent key with RoPE from its ``rotary_pos_emb``,
    then calls its ``core_attention``."""

    def __init__(self, config, core, rows):
        super().__init__()
        self.config, self.core_attention, self.rotary_pos_emb, self.rows = config, core, _Rope(), rows
        self.q = nn.Linear(HIDDEN, HEADS * (KV_LORA + ROPE), bias=False)
        self.kv = nn.Linear(HIDDEN, KV_LORA + ROPE, bias=False)
        self.qr = nn.Linear(HIDDEN, Q_LORA, bias=False)
        self.up_v = nn.Parameter(torch.randn(HEADS, V_DIM, KV_LORA) * 0.3)
        self.proj = nn.Linear(HEADS * V_DIM, HIDDEN, bias=False)

    def forward(self, x):
        angles = self.rotary_pos_emb(SEQ)[self.rows][:, None, None]  # this CP rank's rows
        q = self.q(x).view(*x.shape[:2], HEADS, KV_LORA + ROPE)
        k = self.kv(x).view(*x.shape[:2], 1, KV_LORA + ROPE)
        q = torch.cat([q[..., :KV_LORA], _rotate(q[..., KV_LORA:], angles)], -1)
        k = torch.cat([k[..., :KV_LORA], _rotate(k[..., KV_LORA:], angles)], -1)
        out = self.core_attention(
            q,
            k,
            value=None,
            attention_mask=None,
            x=x,
            qr=self.qr(x),
            up_v_weight=self.up_v,
            attn_mask_type=dsa.AttnMaskType.causal,
        )
        return self.proj(out)


class _MTPLayer(nn.Module):
    """megatron-core's MTP layer surface: rolls the ids once, mixes the previous depth's hidden states with the next
    token's embedding, then one attention (with a residual)."""

    def __init__(self, config, core, rows):
        super().__init__()
        self.rows = rows
        self.eh = nn.Linear(2 * HIDDEN, HIDDEN, bias=False)
        self.attn = _Attention(config, core, rows)

    def forward(self, *, hidden_states, input_ids, position_ids, padding_mask, mtp_input_mask, embedding):
        input_ids = torch.roll(input_ids, -1, dims=-1)  # the whole sequence's ids; this rank embeds its rows
        x = self.eh(torch.cat([hidden_states, embedding(input_ids=input_ids)[self.rows]], -1))
        return x + self.attn(x), input_ids, position_ids, None, None


class _Block(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.num_layers = 1
        self.config = types.SimpleNamespace(
            mtp_num_layers=1, hidden_dropout=0.0, attention_dropout=0.0, pipeline_model_parallel_size=1
        )
        self.layers = nn.ModuleList([layer])

    def forward(self, hidden_states, input_ids, embedding):
        chain = dict(hidden_states=hidden_states, input_ids=input_ids, position_ids=None, padding_mask=None)
        return torch.cat([hidden_states, self.layers[0](**chain, mtp_input_mask=None, embedding=embedding)[0]])


class _Host(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.mtp, self.mtp_process = _Block(layer), True
        self.config = types.SimpleNamespace(mtp_num_layers=1)


def _reference(layer, trunk, ids, table, softmax_scale, depths, first_depth_kv=True):
    """The whole sequence's draft depths with explicit masks. Depth ``j``: its query at RoPE position ``s + j - 1``,
    attending to depth 1's keys at depth 1's top-k for row ``s`` (``first_depth_kv``); else the megatron-core chain's
    own keys at RoPE position ``s`` through its own top-k."""
    attn, pos = layer.attn, torch.arange(SEQ)
    inv_freq = attn.rotary_pos_emb.inv_freq
    causal = pos[None, :] <= pos[:, None]  # [query s, key t]
    hidden, outs, keys, allowed = trunk, [], None, None
    for depth in range(1, depths + 1):
        x = layer.eh(torch.cat([hidden, table[torch.roll(ids, -depth, dims=-1)].transpose(0, 1)], -1))
        shift = depth - 1 if first_depth_kv else 0
        q = attn.q(x).view(SEQ, 1, HEADS, KV_LORA + ROPE)
        q = torch.cat(
            [q[..., :KV_LORA], _rotate(q[..., KV_LORA:], ((pos + shift)[:, None] * inv_freq)[:, None, None])], -1
        )
        if depth == 1 or not first_depth_kv:
            k = attn.kv(x).view(SEQ, 1, KV_LORA + ROPE)
            keys = torch.cat([k[..., :KV_LORA], _rotate(k[..., KV_LORA:], (pos[:, None] * inv_freq)[:, None])], -1)
            score = F.softplus(x[:, 0, 0]).detach()
            allowed = torch.zeros(SEQ, SEQ, dtype=torch.bool)
            for s in range(SEQ):
                top = torch.where(causal[s], score, torch.tensor(-1.0)).topk(min(TOPK, s + 1)).indices
                allowed[s, top] = True
        logits = torch.einsum("shc,tc->hst", q[:, 0], keys[:, 0]) * softmax_scale
        probs = logits.masked_fill(~allowed, float("-inf")).softmax(-1)
        latent = torch.einsum("hst,tc->shc", probs, keys[:, 0, :KV_LORA])
        out = x + attn.proj(torch.einsum("shc,hdc->shd", latent, attn.up_v).reshape(SEQ, 1, HEADS * V_DIM))
        outs.append(out)
        hidden = out
    return outs


def _build(rank, cp):
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.core.transformer.enums import AttnBackend
    from megatron.core.transformer.spec_utils import ModuleSpec
    from megatron.core.transformer.transformer_config import MLATransformerConfig

    config = MLATransformerConfig(
        num_layers=2,
        hidden_size=HIDDEN,
        num_attention_heads=HEADS,
        kv_lora_rank=KV_LORA,
        qk_pos_emb_head_dim=ROPE,
        qk_head_dim=KV_LORA,
        v_head_dim=V_DIM,
        q_lora_rank=Q_LORA,
        dsa_indexer_topk=TOPK,
        dsa_indexer_topk_freq=2,  # index sharing, as GLM-5.x's index_topk_freq: the top-k feeds the sparse kernel
        dsa_indexer_n_heads=2,
        dsa_indexer_head_dim=4,
        dsa_indexer_loss_coeff=0.0,
        attention_backend=AttnBackend.unfused,
        experimental_attention_variant="dsa",
        add_bias_linear=False,
        use_cpu_initialization=True,
        context_parallel_size=cp,
        cp_comm_type="allgather",
    )
    tp = None
    for r in range(cp):  # every rank creates every group
        group = dist.new_group([r])
        tp = group if r == rank else tp
    cp_group = dist.new_group(list(range(cp)))
    core = dsa.DSAttention(
        config,
        dsa.DSAttentionSubmodules(indexer=ModuleSpec(module=_Indexer)),
        layer_number=1,
        attn_mask_type=dsa.AttnMaskType.causal,
        attention_type="self",
        pg_collection=ProcessGroupCollection(tp=tp, cp=cp_group),
        cp_comm_type="allgather",
    )
    torch.manual_seed(0)  # the same weights on every rank
    layer = _MTPLayer(config, core, _zigzag_rows(rank, cp))
    return layer, core, cp_group


def _worker(rank, cp, port, failures):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=cp)
    # megatron-core's CP key gather allocates on the current CUDA device; this spawned process has none.
    torch.cuda.current_device = lambda: "cpu"
    from skyrl.backends.skyrl_train.mtp.hidden_capture import MTPHiddenCapture

    errors = []

    def check(name, actual, expected, equal=True):
        close = torch.allclose(actual, expected, rtol=1e-5, atol=1e-5)
        if close != equal:
            errors.append(
                f"{name}: max diff {(actual - expected).abs().max().item():.3g} ({'expected equal' if equal else 'expected different'})"
            )

    layer, core, cp_group = _build(rank, cp)
    rows, params = layer.rows, dict(layer.named_parameters())
    gen = torch.Generator().manual_seed(1)
    trunk, ids = torch.randn(SEQ, 1, HIDDEN, generator=gen), torch.randint(VOCAB, (1, SEQ), generator=gen)
    table = torch.randn(VOCAB, HIDDEN, generator=gen)
    grad_out = [torch.randn(SEQ, 1, HIDDEN, generator=gen) for _ in range(DEPTHS)]

    def embedding(input_ids):
        return table[input_ids].transpose(0, 1)

    def run(train_depths, depth_attention):
        model = _Host(layer)
        capture = MTPHiddenCapture(model, train_depths=train_depths, depth_attention=depth_attention)
        with capture.capture():
            model.mtp(hidden_states=trunk[rows], input_ids=ids, embedding=embedding)
            return capture.compute_student_hidden_states()

    original_attention = dsa._run_sparse_attention
    for first_depth_kv in (True, False):
        mode = "first_depth_kv" if first_depth_kv else "unrolled"
        ref = _reference(layer, trunk, ids, table, core.softmax_scale, DEPTHS, first_depth_kv)
        # The indexer ignores its low-rank query, so attn.qr gets no gradient either way.
        ref_loss = sum((r * g).sum() for r, g in zip(ref, grad_out))
        ref_grads = torch.autograd.grad(ref_loss, list(params.values()), allow_unused=True)
        layer.zero_grad(set_to_none=True)
        outs = run(DEPTHS, mode)
        for depth, (out, expected) in enumerate(zip(outs, ref), start=1):
            check(f"{mode} depth {depth} output", out, expected[rows].detach())
        sum((out * g[rows]).sum() for out, g in zip(outs, grad_out)).backward()
        for (name, param), expected in zip(params.items(), ref_grads):
            if param.grad is None or expected is None:
                if (param.grad is None) != (expected is None):
                    errors.append(f"{mode} grad {name}: {param.grad is None=} but {expected is None=}")
                continue
            grad = param.grad.clone()
            dist.all_reduce(grad, group=cp_group)  # the CP ranks' shares of the whole sequence's gradient
            check(f"{mode} grad {name}", grad, expected)
        if first_depth_kv:  # the reference discriminates: depth 2 under the megatron-core chain is different
            chain = _reference(layer, trunk, ids, table, core.softmax_scale, 2, first_depth_kv=False)
            check("first_depth_kv depth 2 vs the chain's", outs[1], chain[1][rows].detach(), equal=False)
    if dsa._run_sparse_attention is not original_attention:
        errors.append("dsa._run_sparse_attention was not restored")
    if "forward" in vars(core) or "forward" in vars(layer.attn.rotary_pos_emb):
        errors.append("the depth replay left a forward override behind")
    # train_depths=1: the layer's own forward, untouched.
    (depth1,) = run(1, "first_depth_kv")
    plain = layer(
        hidden_states=trunk[rows],
        input_ids=ids,
        position_ids=None,
        padding_mask=None,
        mtp_input_mask=None,
        embedding=embedding,
    )[0]
    if not torch.equal(depth1, plain):
        errors.append("train_depths=1 differs from the layer's own forward")
    failures[rank] = errors
    dist.destroy_process_group()


@pytest.mark.parametrize("cp", [1, 2])
def test_first_depth_attention_matches_vllm_draft_steps(cp):
    with mp.Manager() as m:
        failures = m.dict()
        mp.spawn(_worker, args=(cp, _free_port(), failures), nprocs=cp, join=True)
        assert dict(failures) == {rank: [] for rank in range(cp)}
