"""Full activation recompute of GLM-5.3-Flash's mHC layers gives the gradients of no recompute.

``HyperConnectionTransformerLayer`` (``mcore_ext/mhc_transformer_layer.py``) runs under megatron-core's
whole-layer checkpointing (``recompute_granularity="full"``). The model is a 4-layer GLM-5.3-Flash built
through the bridge with random weights: KDA, DSA, KDA, DSA attention, a dense MLP then three MoE layers (16
of the checkpoint's 288 experts), 4 mHC residual streams. One forward and backward runs over two packed
sequences, with MoE chunking, with and without routing replay (R3).

Each recompute mode's parameter gradients are compared with a no-recompute baseline. A second no-recompute
pass gives the noise floor: the bf16 kernels (FLA's KDA, grouped GEMM, the routers' near ties without
replay) are not deterministic, so two identical passes differ by about 1-3% in relative L2.

Run with:
uv run --isolated --extra dev --extra megatron pytest -s tests/backends/skyrl_train/gpu/gpu_ci/patches/megatron/mcore_ext/test_mhc_full_recompute.py
"""

import json
import os

import pytest
import ray
import torch

pytestmark = pytest.mark.megatron

MODEL = "eatang/GLM-5.3-Flash-4layer"
TOKENS = 4096
SEQS = (2560, 1536)
NUM_EXPERTS = 16
# 4096 tokens pool to 1024 k-pool keys (index_kpool 4); a top-k below that keeps the DSA selection sparse.
INDEX_TOPK = 512
MODES = {
    "none": dict(recompute_granularity=None, recompute_method=None, recompute_num_layers=None, recompute_modules=None),
    "full": dict(
        recompute_granularity="full", recompute_method="uniform", recompute_num_layers=1, recompute_modules=None
    ),
    # Two layers per checkpoint: the n-stream residual crosses a layer boundary inside the recomputed region.
    "full_uniform2": dict(
        recompute_granularity="full", recompute_method="uniform", recompute_num_layers=2, recompute_modules=None
    ),
    "full_block2": dict(
        recompute_granularity="full", recompute_method="block", recompute_num_layers=2, recompute_modules=None
    ),
    "selective": dict(
        recompute_granularity="selective",
        recompute_method=None,
        recompute_num_layers=None,
        recompute_modules=["core_attn", "moe_act"],
    ),
}


def _tiny_config_dir(path):
    from huggingface_hub import hf_hub_download

    with open(hf_hub_download(MODEL, "config.json")) as f:
        config = json.load(f)
    text = config.get("text_config", config)
    text["n_routed_experts"] = NUM_EXPERTS
    text["index_topk"] = INDEX_TOPK
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump(config, f)
    return text


@ray.remote(num_gpus=1, max_calls=1)
def _gradients_by_mode(replay: bool, config_dir: str) -> dict:
    import torch.distributed as dist
    from megatron.bridge import AutoBridge
    from megatron.core import parallel_state as mpu
    from megatron.core.packed_seq_params import PackedSeqParams
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
    from megatron.core.transformer.moe.router_replay import RouterReplay

    import skyrl.backends.skyrl_train.workers.megatron.megatron_worker  # noqa: F401  (registers the bridges)
    from skyrl.backends.skyrl_train.utils.replay_utils import (
        clear_router_replay,
        install_replay_forward,
        setup_per_microbatch_replay_backward,
    )

    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29519")
    dist.init_process_group(backend="nccl", world_size=1, rank=0)
    torch.cuda.set_device(0)
    mpu.initialize_model_parallel(tensor_model_parallel_size=1, expert_model_parallel_size=1)

    text = _tiny_config_dir(config_dir)
    bridge = AutoBridge.from_hf_pretrained(config_dir, trust_remote_code=True)

    def build(mode):
        RouterReplay.global_router_replay_instances.clear()  # one model's routers at a time
        provider = bridge.to_megatron_provider(load_weights=False)
        provider.pipeline_dtype = torch.bfloat16
        # As MegatronPolicyWorker does; megatron-core checks it against NVTE_FUSED_ATTN (0 under ray_init_for_tests).
        provider.attention_backend = "flash"
        for key, value in {
            **MODES[mode],
            "moe_token_dispatcher_type": "alltoall",
            "moe_router_dtype": "fp32",
            "moe_aux_loss_coeff": 0.0,
            "moe_router_bias_update_rate": 0.0,
            "moe_enable_routing_replay": replay,
            "mlp_chunks_for_training": 4,
            "variable_seq_lengths": True,
            "gradient_accumulation_fusion": False,
            "bias_activation_fusion": False,
        }.items():
            setattr(provider, key, value)
        provider.finalize()
        torch.manual_seed(1234)
        model_parallel_cuda_manual_seed(1234)
        return provider.provide_distributed_model(wrap_with_ddp=False, bf16=True)[0]

    gen = torch.Generator().manual_seed(7)
    input_ids = torch.randint(0, text["vocab_size"], (1, TOKENS), generator=gen).cuda()
    labels = torch.randint(0, text["vocab_size"], (1, TOKENS), generator=gen).cuda()
    position_ids = torch.cat([torch.arange(n) for n in SEQS]).unsqueeze(0).cuda()
    cu = torch.tensor([0, SEQS[0], TOKENS], dtype=torch.int32).cuda()
    packed = PackedSeqParams(
        qkv_format="thd",
        cu_seqlens_q=cu,
        cu_seqlens_kv=cu,
        cu_seqlens_q_padded=cu,
        cu_seqlens_kv_padded=cu,
        max_seqlen_q=max(SEQS),
        max_seqlen_kv=max(SEQS),
    )
    num_moe_layers = sum(t == "sparse" for t in text["mlp_layer_types"])
    topk = text["num_experts_per_tok"]
    routes = torch.stack(
        [
            torch.stack([torch.randperm(NUM_EXPERTS, generator=gen)[:topk] for _ in range(TOKENS)])
            for _ in range(num_moe_layers)
        ]
    )

    def forward_backward(model):
        model.train()
        model.zero_grad(set_to_none=True)
        clear_router_replay()
        if replay:
            install_replay_forward(routes)
        torch.cuda.reset_peak_memory_stats()
        loss = model(input_ids, position_ids, None, packed_seq_params=packed, labels=labels).float().mean()
        if replay:
            setup_per_microbatch_replay_backward()
        loss.backward()
        clear_router_replay()
        grads = {n: p.grad.float().cpu() for n, p in model.named_parameters() if p.grad is not None}
        return loss.item(), grads, torch.cuda.max_memory_allocated() / 2**30

    def rel_l2(ref, other):
        assert ref.keys() == other.keys()
        num = sum((other[n] - ref[n]).norm().item() ** 2 for n in ref)
        den = sum(ref[n].norm().item() ** 2 for n in ref)
        return (num / den) ** 0.5

    baseline = build("none")
    weights = {k: v.detach().clone() for k, v in baseline.state_dict().items() if isinstance(v, torch.Tensor)}
    loss, ref, peak = forward_backward(baseline)
    loss2, ref2, _ = forward_backward(baseline)
    out = {"none": {"loss": loss, "peak_gib": peak, "n_grads": len(ref)}}
    out["noise"] = {"loss": loss2, "rel_l2": rel_l2(ref, ref2)}
    del baseline, ref2
    for mode in [m for m in MODES if m != "none"]:
        model = build(mode)
        model.load_state_dict(weights, strict=False)
        for k, v in model.state_dict().items():
            if isinstance(v, torch.Tensor) and not k.endswith("_extra_state"):
                assert torch.equal(v, weights[k]), k
        mode_loss, grads, mode_peak = forward_backward(model)
        out[mode] = {"loss": mode_loss, "peak_gib": mode_peak, "rel_l2": rel_l2(ref, grads)}
        del model, grads
        torch.cuda.empty_cache()
    dist.destroy_process_group()
    return out


@pytest.mark.parametrize("replay", [True, False], ids=["routing_replay", "no_replay"])
def test_full_recompute_matches_no_recompute(ray_init_fixture, tmp_path, replay):
    out = ray.get(_gradients_by_mode.remote(replay, str(tmp_path / "glm53_flash_4layer_16experts")))
    print(f"gradients vs no recompute (replay={replay}): {json.dumps(out, indent=1)}")
    # A gradient bug in recompute (a stale residual stream, a re-routed MoE) is O(1); kernel noise is ~1-3%.
    bound = max(3 * out["noise"]["rel_l2"], 0.03)
    for mode in [m for m in MODES if m != "none"]:
        assert out[mode]["rel_l2"] < bound, (mode, out)
        assert abs(out[mode]["loss"] - out["none"]["loss"]) < 1e-3 * abs(out["none"]["loss"]), (mode, out)
    # Whole-layer checkpointing keeps only each layer's input; without it, this fell back to no recompute.
    assert out["full"]["peak_gib"] < 0.9 * out["none"]["peak_gib"], out
