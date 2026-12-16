"""``trainer.mtp.train_depths`` with ``depth_attention="unrolled"``: SkyRL's unrolled single MTP layer ==
megatron-core's repeated MTP layer. (``"first_depth_kv"``, vLLM's draft steps, is checked on CPU by
``tests/backends/skyrl_train/mtp/test_first_depth_attention.py``.)

Both models run at the same layout, so every rank compares its own shards: per-depth hidden states (CP-local,
sequence-parallel) and MTP-layer gradients. Layouts (TP, PP, CP): 1-1-1, TP=2 with sequence parallelism, CP=2,
PP=2 (the MTP block runs on the last stage; the other stage must capture nothing) and 2-2-2 on 8 GPUs. Inputs: packed
(THD), packed with the router padding mask (which the layer rolls and hands back), and de-padded (not under CP, which
needs packing). CP splits each sequence zigzag: megatron-core rejects ``attention_cp_layout="contiguous"`` for GPT.

Also under Megatron's selective recompute (``CheckpointWithoutOutput`` of the layernorms and the MoE activation) with
an MoE MTP layer: the unrolled depths' checkpoint must rerun them in the graph the backward runs, and the routers must
count each depth's tokens once, as megatron-core's repeated layer does.

Run (8 GPUs; ``-k tp1-pp1-cp1`` needs 1)::
    uv run --isolated --extra dev --extra megatron pytest -s \
      tests/backends/skyrl_train/gpu/gpu_ci/megatron/test_mtp_train_depths.py
"""

import functools
import os

import pytest
import torch
from megatron.core import parallel_state as mpu
from megatron.core.extensions.transformer_engine import TEDotProductAttention
from megatron.core.transformer.enums import AttnBackend

from skyrl.backends.skyrl_train.distributed.megatron.megatron_utils import (
    packed_seq_params_for,
    to_te_attention_mask,
)
from skyrl.backends.skyrl_train.distributed.megatron.token_metadata import TokenLayout
from skyrl.backends.skyrl_train.mtp.hidden_capture import maybe_capture_mtp_hidden
from skyrl.backends.skyrl_train.mtp.native_loss_patch import disable_native_mtp_loss
from tests.backends.skyrl_train.gpu.gpu_ci.megatron.test_mtp_draft_loss_tp_pp_cp import (
    _half_core_attention,
    _init_layout,
)
from tests.backends.skyrl_train.gpu.gpu_ci.megatron.test_mtp_hard_label_loss_vs_native import (
    HIDDEN,
    _build_tiny_mtp_gpt,
    _make_rl_batch,
    _param_group,
    run_on_one_node,
    teardown_megatron,
)

DEPTHS = 4
LAYOUTS = ((1, 1, 1), (2, 1, 1), (1, 1, 2), (1, 2, 1), (2, 2, 2))  # (TP, PP, CP)
INPUTS = ("packed", "packed_padding_mask", "unpacked")
# A routed MTP layer whose layernorms and expert activation Megatron recomputes in the backward.
SELECTIVE_RECOMPUTE = dict(
    recompute_granularity="selective",
    recompute_modules=["layernorm", "moe_act"],
    num_moe_experts=4,
    moe_router_topk=2,
    moe_ffn_hidden_size=64,
    moe_grouped_gemm=True,
    moe_token_dispatcher_type="alltoall",  # newer megatron-core refuses allgather with variable_seq_lengths
    moe_router_score_function="sigmoid",
    moe_router_enable_expert_bias=True,
    moe_router_load_balancing_type="none",  # no aux loss: it applies in train mode only (the repeated layer's)
)
RECOMPUTE_DEPTHS = 3


def _layout_id(layout) -> str:
    return "tp{}-pp{}-cp{}".format(*layout)


def _model_inputs(batch, case: str):
    """This rank's model inputs, as ``build_rank_microbatch`` lays them out."""
    tp = mpu.get_tensor_model_parallel_world_size()
    packed = case != "unpacked"
    tokens = TokenLayout.build(
        batch["attention_mask"].bool(),
        packed=packed,
        tp_size=tp,
        cp_size=mpu.get_context_parallel_world_size(),
        cp_rank=mpu.get_context_parallel_rank(),
    )
    kwargs = dict(packed_seq_params=packed_seq_params_for(tokens)) if packed else {}
    if case == "packed_padding_mask":
        mask = tokens.padding_mask
        if tp > 1 and not mpu.is_pipeline_first_stage():  # GPTModel scatters it to SP on the first stage only
            mask = mask.chunk(tp, dim=1)[mpu.get_tensor_model_parallel_rank()].contiguous()
        kwargs["padding_mask"] = mask
    mask = None if packed else to_te_attention_mask(~tokens.padding_mask)
    return (tokens.place(batch["sequences"], 0), tokens.place(batch["position_ids"], 0), mask), kwargs


def _stage_forward(model, inputs, kwargs):
    """This stage's forward, the trunk's hidden states handed from stage to stage."""
    ids = inputs[0]
    if not mpu.is_pipeline_first_stage():
        hidden = torch.empty(ids.shape[1] // mpu.get_tensor_model_parallel_world_size(), ids.shape[0], HIDDEN)
        hidden = hidden.to(ids.device)
        torch.distributed.recv(hidden, mpu.get_pipeline_model_parallel_prev_rank())
        model.set_input_tensor(hidden)
    out = model(*inputs, **kwargs)
    if not mpu.is_pipeline_last_stage():
        torch.distributed.send(out.detach().contiguous(), mpu.get_pipeline_model_parallel_next_rank())


def _mtp_token_counts(model) -> dict:
    """The MTP routers' expert-bias token counts (none without MoE)."""
    return {n: b for n, b in model.named_buffers() if n.startswith("mtp.") and n.endswith("local_tokens_per_expert")}


def _unrolled_vs_repeated(
    world_size: int, rank: int, init_method: str, *, layout, depths: int = DEPTHS, config: dict | None = None
) -> dict:
    """Per input case: this rank's per-depth MTP hidden states and the MTP-layer gradient of a random probe of them.
    With MoE (``config``), also the MTP routers' token counts after the backward."""
    tp, pp, cp = layout
    torch.cuda.set_device(0)
    torch.distributed.init_process_group("nccl", init_method=init_method, world_size=world_size, rank=rank)
    attention_backend = AttnBackend.unfused  # fp32
    if cp > 1:  # TE has no fp32 attention under CP: fp16 core attention on both sides, everything else fp32
        TEDotProductAttention.forward = _half_core_attention
        os.environ["NVTE_FUSED_ATTN"] = "1"  # this process only; the test env turns it off
        attention_backend = AttnBackend.fused
    _init_layout(tp, pp, cp, 1)
    disable_native_mtp_loss()  # as in production; the forwards then return the trunk's logits only
    try:
        device = torch.device("cuda")
        config = config or {}
        single = _build_tiny_mtp_gpt(device, attention_backend, **config)
        repeated = _build_tiny_mtp_gpt(device, attention_backend, mtp_num_layers=depths, repeated_mtp=True, **config)
        repeated.load_state_dict(single.state_dict())
        native = []
        owns_mtp = getattr(repeated, "mtp", None) is not None
        if owns_mtp:
            repeated.mtp.register_forward_hook(lambda _module, _args, out: native.append(out))
        batch = _make_rl_batch(device)
        out = dict(owns_mtp=owns_mtp)
        for case in INPUTS if cp == 1 else INPUTS[:2]:
            inputs, kwargs = _model_inputs(batch, case)
            native.clear()
            for count in _mtp_token_counts(repeated).values():
                count.zero_()
            _stage_forward(repeated, inputs, kwargs)
            # The megatron-core chain (its own keys per depth): what megatron-core's repeated layer computes.
            with maybe_capture_mtp_hidden(single, True, depths, depth_attention="unrolled") as capture:
                _stage_forward(single, inputs, kwargs)
                for count in _mtp_token_counts(single).values():  # count the replay's depths only
                    count.zero_()
                ours = capture.compute_student_hidden_states()
            r = dict(depths=0 if ours is None else len(ours))
            if owns_mtp:
                ref = torch.chunk(native[0], 1 + depths)[1:]
                probes = [torch.randn_like(h) for h in ref]
                grads = []
                for model, outputs in ((repeated, ref), (single, ours)):
                    sum((h * p).sum() for h, p in zip(outputs, probes)).backward()
                    grads.append({n: p.grad for n, p in model.named_parameters() if _param_group(n) == "mtp"})
                assert grads[0].keys() == grads[1].keys(), (grads[0].keys(), grads[1].keys())
                counts = [_mtp_token_counts(model) for model in (repeated, single)]
                r["token_counts_match"] = counts[0].keys() == counts[1].keys() and all(
                    torch.equal(c, counts[1][n]) for n, c in counts[0].items()
                )
                r["routed"] = bool(counts[0])
                r.update(
                    hidden_max_abs_diff=max(float((a - b).abs().max()) for a, b in zip(ours, ref)),
                    grad_max_rel_diff=max(
                        float((grads[1][n] - g).abs().max() / g.abs().max().clamp(min=1e-30))
                        for n, g in grads[0].items()
                    ),
                )
            r["only_mtp_grads"] = all(p.grad is None for n, p in single.named_parameters() if _param_group(n) != "mtp")
            out[case] = r
            single.zero_grad(set_to_none=True)
            repeated.zero_grad(set_to_none=True)
        return out
    finally:
        teardown_megatron()


@pytest.fixture(scope="module", params=LAYOUTS, ids=_layout_id)
def unrolled(request, module_scoped_ray_init_fixture):
    """``_unrolled_vs_repeated`` on every rank of one TP x PP x CP layout; one result per rank."""
    tp, pp, cp = layout = request.param
    results = run_on_one_node(functools.partial(_unrolled_vs_repeated, layout=layout), tp * pp * cp)
    for rank, res in enumerate(results):
        print(f"\n===== {_layout_id(layout)} rank {rank}: {res}")
    return layout, results


@pytest.fixture(scope="module")
def unrolled_selective_recompute(module_scoped_ray_init_fixture):
    """``_unrolled_vs_repeated`` with a routed MTP layer under selective recompute, on one GPU."""
    layout = (1, 1, 1)
    fn = functools.partial(_unrolled_vs_repeated, layout=layout, depths=RECOMPUTE_DEPTHS, config=SELECTIVE_RECOMPUTE)
    results = run_on_one_node(fn, 1)
    print(f"\n===== selective recompute {_layout_id(layout)}: {results[0]}")
    return layout, results


def _check_unrolled(layout, results, case, depths):
    tp, pp, cp = layout
    if cp > 1 and case == "unpacked":
        pytest.skip("context parallelism needs packed sequences")
    # The MTP block runs on the last stage only: there every rank of its TP x CP group unrolls all the depths.
    assert sum(res["owns_mtp"] for res in results) == tp * cp, results
    for rank, res in enumerate(results):
        r = res[case]
        assert r["only_mtp_grads"], (rank, r)
        assert r["depths"] == (depths if res["owns_mtp"] else 0), (rank, r)
        if res["owns_mtp"]:
            assert r["hidden_max_abs_diff"] < 1e-5 and r["grad_max_rel_diff"] < 1e-5, (rank, r)
            assert r["token_counts_match"], (rank, r)


@pytest.mark.megatron
@pytest.mark.parametrize("case", INPUTS)
def test_unrolled_mtp_depths_match_megatron_repeated_layer(unrolled, case):
    _check_unrolled(*unrolled, case, DEPTHS)


@pytest.mark.megatron
@pytest.mark.parametrize("case", INPUTS)
def test_unrolled_mtp_depths_under_selective_recompute(unrolled_selective_recompute, case):
    """Megatron discards the layernorm and expert-activation outputs and rebuilds them from a backward hook. The
    unrolled depths' recompute must run those hooks, or the backward reads freed storage."""
    layout, results = unrolled_selective_recompute
    assert results[0][case]["routed"], results
    _check_unrolled(layout, results, case, RECOMPUTE_DEPTHS)
