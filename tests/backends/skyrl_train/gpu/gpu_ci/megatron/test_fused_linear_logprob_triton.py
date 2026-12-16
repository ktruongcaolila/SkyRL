"""GPU parity tests for ``FusedLinearLogprobTriton``.

The tests drive the autograd Function directly and compare it with the
materialized-logits reference for log-probs and both grads across TP1/2, OOV
targets, fp32, and bf16.

fp32 cases force IEEE precision for tight tolerances; bf16 uses the production
TF32 path with looser tolerances.

    uv run --isolated --extra dev --extra megatron -- pytest -s \
        tests/backends/skyrl_train/gpu/gpu_ci/megatron/test_fused_linear_logprob_triton.py
"""

import ast
import os
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import triton

from skyrl.backends.skyrl_train.distributed.megatron import fused_linear_logprob_triton
from skyrl.backends.skyrl_train.distributed.megatron.fused_linear_logprob_triton import (
    FusedLinearLogprobTriton,
)

# Selected by the megatron GPU CI job; skip when the Triton kernel cannot run.
pytestmark = [
    pytest.mark.megatron,
    pytest.mark.skipif(
        not torch.cuda.is_available(),
        reason="Triton fused LM-head log-prob requires a CUDA device and triton",
    ),
]


def _kernel_source() -> str:
    return Path(fused_linear_logprob_triton.__file__).read_text()


@pytest.mark.parametrize("with_entropy", [False, True])
@pytest.mark.parametrize("with_active_mask", [False, True])
def test_confident_fused_logits_preserve_small_gradients(with_entropy, with_active_mask):
    from skyrl.backends.skyrl_train.utils.numerics import log_softmax

    hidden = torch.zeros(1, 17, 128, device="cuda")
    hidden[..., 0] = 1.0
    hidden.requires_grad_(True)
    weight = torch.zeros(2051, 128, device="cuda")
    weight[1:, 0] = -80.0
    weight.requires_grad_(True)
    target = torch.zeros(1, 17, device="cuda", dtype=torch.long)
    active = torch.arange(17, device="cuda").reshape(1, -1) % 2 == 0 if with_active_mask else None
    output = FusedLinearLogprobTriton.apply(
        hidden, weight, target, 0, weight.shape[0], 17, None, False, active, None, with_entropy, with_entropy
    )
    if with_entropy:
        logprobs, entropy = output
        loss = logprobs.sum() + 0.2 * entropy.sum()
    else:
        logprobs = output
        loss = logprobs.sum()
    loss.backward()

    ref_hidden = hidden.detach().double().requires_grad_(True)
    ref_weight = weight.detach().double().requires_grad_(True)
    log_p = log_softmax(ref_hidden @ ref_weight.T)
    expected = log_p[..., 0]
    if active is not None:
        expected = expected.masked_fill(~active, 0.0)
    ref_loss = expected.sum()
    if with_entropy:
        ref_entropy = -(log_p.exp() * log_p).sum(-1)
        if active is not None:
            ref_entropy = ref_entropy.masked_fill(~active, 0.0)
        ref_loss = ref_loss + 0.2 * ref_entropy.sum()
        torch.testing.assert_close(entropy.double(), ref_entropy, rtol=2e-4, atol=0)
    ref_loss.backward()
    torch.testing.assert_close(logprobs.double(), expected, rtol=2e-4, atol=0)
    torch.testing.assert_close(hidden.grad.double(), ref_hidden.grad, rtol=2e-4, atol=0)
    torch.testing.assert_close(weight.grad.double(), ref_weight.grad, rtol=2e-4, atol=0)


def _load_schedule_symbols() -> dict[str, object]:
    module = ast.parse(_kernel_source())
    wanted = {
        "_AUTOTUNE_MIN_TOKEN_BUCKET",
        "_AUTOTUNE_MAX_TOKEN_BUCKET",
        "_FORWARD_MAINLOOP_CONFIG_SPECS",
        "_EPILOGUE_CONFIG_SPECS",
        "_EPILOGUE_UPDATE_CONFIG_SPECS",
        "_BACKWARD_CONFIG_SPECS",
        "_autotune_token_bucket",
    }
    nodes = [
        node
        for node in module.body
        if (isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id in wanted)
        or (isinstance(node, ast.FunctionDef) and node.name in wanted)
    ]
    namespace: dict[str, object] = {}
    exec(
        compile(ast.Module(nodes, type_ignores=[]), filename="<schedule>", mode="exec"),
        namespace,
    )
    return namespace


_SCHEDULE_SYMBOLS = _load_schedule_symbols()
_FORWARD_MAINLOOP_CONFIG_SPECS = _SCHEDULE_SYMBOLS["_FORWARD_MAINLOOP_CONFIG_SPECS"]
_EPILOGUE_CONFIG_SPECS = _SCHEDULE_SYMBOLS["_EPILOGUE_CONFIG_SPECS"]
_EPILOGUE_UPDATE_CONFIG_SPECS = _SCHEDULE_SYMBOLS["_EPILOGUE_UPDATE_CONFIG_SPECS"]
_BACKWARD_CONFIG_SPECS = _SCHEDULE_SYMBOLS["_BACKWARD_CONFIG_SPECS"]
_autotune_token_bucket = _SCHEDULE_SYMBOLS["_autotune_token_bucket"]


@pytest.mark.parametrize("dtype", [torch.bool, torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64])
def test_active_mask_accepts_bool_and_integer_dtypes(dtype) -> None:
    assert fused_linear_logprob_triton._is_integer_or_bool(torch.ones(1, dtype=dtype))


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.complex64])
def test_active_mask_rejects_non_integer_dtypes(dtype) -> None:
    assert not fused_linear_logprob_triton._is_integer_or_bool(torch.ones(1, dtype=dtype))


def test_autotune_schedules_include_incumbents_and_variants() -> None:
    assert (128, 256, 32, 5, 8) in _FORWARD_MAINLOOP_CONFIG_SPECS
    assert (128, 256, 32, 3, 8) in _FORWARD_MAINLOOP_CONFIG_SPECS
    assert (16, 64, 4) in _EPILOGUE_CONFIG_SPECS
    assert (16, 4) in _EPILOGUE_UPDATE_CONFIG_SPECS
    assert (128, 256, 32, 16, 3, 8) in _BACKWARD_CONFIG_SPECS
    for specs in (
        _FORWARD_MAINLOOP_CONFIG_SPECS,
        _EPILOGUE_CONFIG_SPECS,
        _EPILOGUE_UPDATE_CONFIG_SPECS,
        _BACKWARD_CONFIG_SPECS,
    ):
        assert len(specs) == len(set(specs))


def test_all_triton_entrypoints_use_bucketed_cached_autotune() -> None:
    module = ast.parse(_kernel_source())
    autotune_decorators = {}
    jit_decorators = {}
    for node in module.body:
        if not isinstance(node, ast.FunctionDef):
            continue
        for decorator in node.decorator_list:
            if (
                isinstance(decorator, ast.Call)
                and isinstance(decorator.func, ast.Attribute)
                and decorator.func.attr == "autotune"
            ):
                autotune_decorators[node.name] = decorator
            if (
                isinstance(decorator, ast.Call)
                and isinstance(decorator.func, ast.Attribute)
                and decorator.func.attr == "jit"
            ):
                jit_decorators[node.name] = decorator
    assert len(autotune_decorators) == 5
    for decorator in autotune_decorators.values():
        keywords = {keyword.arg: keyword.value for keyword in decorator.keywords}
        assert ast.literal_eval(keywords["cache_results"]) is True
        keys = ast.literal_eval(keywords["key"])
        assert "num_tokens_bucket" in keys
        assert "COMPUTE_ENTROPY" in keys
    for name in {
        "efficient_entropy_kernel_general_mainloop",
        "efficient_entropy_triton_kernel_epilogue",
        "efficient_entropy_triton_epilogue_tp_update",
        "efficient_entropy_backward_kernel_general_d_logits_split_N",
    }:
        keywords = {keyword.arg: keyword.value for keyword in autotune_decorators[name].keywords}
        assert "HAS_ACTIVE_MASK" in ast.literal_eval(keywords["key"])
    for name in autotune_decorators:
        keywords = {keyword.arg: keyword.value for keyword in jit_decorators[name].keywords}
        assert "num_tokens" in ast.literal_eval(keywords["do_not_specialize"])
    backward_jit = jit_decorators["efficient_entropy_backward_kernel_general_d_logits_split_N"]
    backward_keywords = {keyword.arg: keyword.value for keyword in backward_jit.keywords}
    backward_runtime_values = ast.literal_eval(backward_keywords["do_not_specialize"])
    assert {"split_width", "split_width_bucket"} <= set(backward_runtime_values)


def test_skyrl_adapter_gates_entropy_work() -> None:
    module = ast.parse(_kernel_source())
    adapter = next(
        node for node in module.body if isinstance(node, ast.ClassDef) and node.name == "FusedLinearLogprobTriton"
    )
    methods = {node.name: node for node in adapter.body if isinstance(node, ast.FunctionDef)}
    expected_calls = {"forward": "efficient_entropy_forward", "backward": "efficient_entropy_backward"}
    for method_name, call_name in expected_calls.items():
        calls = [
            node
            for node in ast.walk(methods[method_name])
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == call_name
        ]
        assert len(calls) == 1
        keywords = {keyword.arg: keyword.value for keyword in calls[0].keywords}
        gate = keywords["compute_entropy"]
        if method_name == "forward":
            assert isinstance(gate, ast.Name) and gate.id == "compute_entropy"
        else:
            assert isinstance(gate, ast.Attribute) and gate.attr == "entropy_requires_grad"


def test_autotuned_epilogues_do_not_overwrite_inputs() -> None:
    module = ast.parse(_kernel_source())
    expected_output_arguments = {
        "efficient_entropy_triton_kernel_epilogue": {"result_logprobs_ptr"},
        "efficient_entropy_triton_epilogue_tp_update": {
            "result_entropy_b_ptr",
            "result_logprobs_ptr",
        },
    }
    for node in module.body:
        if not isinstance(node, ast.FunctionDef) or node.name not in expected_output_arguments:
            continue
        argument_names = {argument.arg for argument in node.args.args}
        assert expected_output_arguments[node.name] <= argument_names


def test_benchmark_autotune_sweep_launches_the_mainloop() -> None:
    """``bench_fused_linear_logprob.py --autotune-sweep`` launches the forward mainloop itself, autotuned and with each
    schedule, so its arguments must track the kernel's signature. One tiny shape through the sweep: every schedule
    launches (the sweep records a failing one instead of raising) and the autotuned call picks one of them."""
    import importlib.util
    import sys

    path = Path(fused_linear_logprob_triton.__file__).parents[4] / "benchmarks/bench_fused_linear_logprob.py"
    spec = importlib.util.spec_from_file_location("skyrl_bench_fused_linear_logprob_test", path)
    bench = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = bench
    spec.loader.exec_module(bench)
    module = bench._load_kernel_module()
    shape = bench.AutotuneLocalShape("tiny", hidden_size=128, vocab_size=2048, num_tokens=256)
    result = bench._benchmark_autotune_shape(module, shape, torch.device("cuda"), repetitions=1)
    assert result["failures"] == {}, result["failures"]
    assert len(result["all_config_ms"]) == len(module._FORWARD_MAINLOOP_CONFIG_SPECS)
    assert tuple(result["selected_config"].values()) in module._FORWARD_MAINLOOP_CONFIG_SPECS


@pytest.mark.parametrize(
    ("num_tokens", "expected_bucket"),
    [
        (1, 128),
        (128, 128),
        (129, 256),
        (16384, 16384),
        (20000, 32768),
        (262144, 262144),
        (262145, 524288),
        (524288, 524288),
        (1048576, 1048576),
    ],
)
def test_autotune_token_bucket(num_tokens: int, expected_bucket: int) -> None:
    assert _autotune_token_bucket(num_tokens) == expected_bucket


def test_autotune_token_bucket_rejects_empty_input() -> None:
    with pytest.raises(ValueError, match="must be positive"):
        _autotune_token_bucket(0)


def _direct_fused_logprobs(
    hidden,
    weight_shard,
    target_shifted,
    vstart,
    vend,
    chunk_size,
    grad_seed,
    active_mask=None,
    active_spans=None,
):
    """Run the Triton Function on already-shifted targets."""
    leaf_h = hidden.detach().clone().requires_grad_(True)
    leaf_w = weight_shard.detach().clone().requires_grad_(True)
    args = (
        leaf_h,
        leaf_w,
        target_shifted,
        vstart,
        vend,
        chunk_size,
        dist.group.WORLD,
        False,
    )
    if active_spans is not None:
        lp = FusedLinearLogprobTriton.apply(*args, active_mask, active_spans)
    elif active_mask is not None:
        lp = FusedLinearLogprobTriton.apply(*args, active_mask)
    else:
        lp = FusedLinearLogprobTriton.apply(*args)
    lp.backward(grad_seed.clone())
    return lp.detach(), leaf_h.grad.detach(), leaf_w.grad.detach()


def _stock_shifted(hidden, weight_shard, target_shifted, vstart, vend, chunk_size, active_mask=None):
    """Materialized-logits reference on already-shifted targets."""
    from skyrl.backends.skyrl_train.distributed.megatron.model_utils import (
        ChunkedDistributedLogprob,
        DistributedLogprob,
    )

    leaf_h = hidden.detach().clone().requires_grad_(True)
    leaf_w = weight_shard.detach().clone().requires_grad_(True)
    logits = leaf_h @ leaf_w.t()
    seq_len = logits.shape[1]
    if chunk_size is not None and chunk_size < seq_len:
        lp = ChunkedDistributedLogprob.apply(logits, target_shifted, vstart, vend, chunk_size, dist.group.WORLD, False)
    else:
        lp = DistributedLogprob.apply(logits, target_shifted, vstart, vend, dist.group.WORLD, False)
    if active_mask is not None:
        lp = lp.masked_fill(~active_mask, 0.0)
    grad_seed = torch.linspace(0.5, 1.5, steps=lp.numel(), device=lp.device, dtype=lp.dtype).reshape(lp.shape)
    lp.backward(grad_seed)
    return lp.detach(), leaf_h.grad.detach(), leaf_w.grad.detach(), grad_seed


def _tol_for_dtype(dtype):
    # bf16 uses production TF32; fp32 forces IEEE precision.
    if dtype == torch.bfloat16:
        return dict(atol=2e-2, rtol=2e-2)
    return dict(atol=1e-4, rtol=1e-4)


def _worker(rank, world_size, port, chunk_size, with_oov, dtype_str, with_active_mask, ret_dict):
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    # Only tiny label-logit / softmax-stat tensors cross ranks, so gloo is enough.
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    # mp.spawn starts a fresh interpreter, so set precision in each worker.
    _prev_force_ieee = fused_linear_logprob_triton.FORCE_FP32_IEEE_PRECISION
    fused_linear_logprob_triton.FORCE_FP32_IEEE_PRECISION = dtype_str == "fp32"
    try:
        torch.cuda.set_device(0)
        # L4/Ada cap per-block shared memory at ~99KB; the default 128x256 fp32 logits
        # tile needs 128KB. Fall back to a 128x128 tile only when the GPU can't fit the
        # production config, so A100/H100 CI still exercises the real tile.
        _smem = torch.cuda.get_device_properties(0).shared_memory_per_block_optin
        if _smem < 128 * 256 * 4:
            fused_linear_logprob_triton.efficient_entropy_kernel_general_mainloop.configs = [
                triton.Config(
                    {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 32},
                    num_stages=2,
                    num_warps=4,
                )
            ]
        device = torch.device("cuda")
        dtype = torch.bfloat16 if dtype_str == "bf16" else torch.float32
        torch.manual_seed(0)  # identical across ranks => identical hidden/weight/target

        # verl requires hidden_size % 128 == 0.
        batch_size, seq_len, hidden_size, vocab_size = (
            3,
            (192 if with_active_mask else 24),
            128,
            256,
        )
        hidden = (torch.randn(batch_size, seq_len, hidden_size, device=device) * 0.5).to(dtype)
        weight_full = (torch.randn(vocab_size, hidden_size, device=device) * 0.1).to(dtype)
        target_high = vocab_size + 50 if with_oov else vocab_size
        target = torch.randint(0, target_high, (batch_size, seq_len), device=device, dtype=torch.long)

        assert vocab_size % world_size == 0
        shard = vocab_size // world_size
        vstart, vend = rank * shard, (rank + 1) * shard
        weight_shard = weight_full[vstart:vend].contiguous()

        # Keep target shifting out of the kernel-under-test.
        target_shifted = target.roll(shifts=-1, dims=-1)
        active_mask = None
        active_spans = None
        if with_active_mask:
            # Covers two fully inactive BLOCK_M=128 tiles, a partial tile, and
            # dense active tiles for every production forward schedule.
            active_mask = torch.ones((batch_size, seq_len), dtype=torch.bool, device=device)
            active_mask.reshape(-1)[:256] = False
            active_mask.reshape(-1)[300:332] = False
            # The 32-row inactive gap is deliberately retained inside the
            # production gap-128 span; its dlogits must keep dHidden at zero.
            active_spans = ((256, batch_size * seq_len),)

        lp_ref, gh_ref, gw_ref, grad_seed = _stock_shifted(
            hidden, weight_shard, target_shifted, vstart, vend, chunk_size, active_mask
        )
        lp_fused, gh_fused, gw_fused = _direct_fused_logprobs(
            hidden,
            weight_shard,
            target_shifted,
            vstart,
            vend,
            chunk_size,
            grad_seed,
            active_mask,
            active_spans,
        )

        tol = _tol_for_dtype(dtype)
        fwd_ok = torch.allclose(lp_fused.float(), lp_ref.float(), **tol)
        gh_ok = torch.allclose(gh_fused.float(), gh_ref.float(), **tol)
        gw_ok = torch.allclose(gw_fused.float(), gw_ref.float(), **tol)

        ret_dict[rank] = {
            "fwd_ok": bool(fwd_ok),
            "gh_ok": bool(gh_ok),
            "gw_ok": bool(gw_ok),
            "lp_dtype": str(lp_fused.dtype),
            "fwd_max_abs": float((lp_fused.float() - lp_ref.float()).abs().max()),
            "gh_max_abs": float((gh_fused.float() - gh_ref.float()).abs().max()),
            "gw_max_abs": float((gw_fused.float() - gw_ref.float()).abs().max()),
            "inactive_lp_zero": active_mask is None or bool(torch.count_nonzero(lp_fused[~active_mask]) == 0),
            "inactive_gh_zero": active_mask is None or bool(torch.count_nonzero(gh_fused[~active_mask]) == 0),
        }
    finally:
        # Reliably reset the precision flag so a True never leaks into a later (e.g. bf16) run that
        # happens to reuse this interpreter; then tear down the process group.
        fused_linear_logprob_triton.FORCE_FP32_IEEE_PRECISION = _prev_force_ieee
        dist.destroy_process_group()


def _run(world_size, chunk_size, with_oov, dtype_str, with_active_mask=False):
    ctx = mp.get_context("spawn")
    manager = ctx.Manager()
    ret = manager.dict()
    import socket

    with socket.socket() as s:
        s.bind(("", 0))
        port = s.getsockname()[1]
    mp.spawn(
        _worker,
        args=(world_size, port, chunk_size, with_oov, dtype_str, with_active_mask, ret),
        nprocs=world_size,
        join=True,
    )
    return dict(ret)


@pytest.mark.parametrize("dtype_str", ["fp32", "bf16"])
@pytest.mark.parametrize("world_size", [1, 2])
@pytest.mark.parametrize("chunk_size", [8, 1000])  # 1000 > seq_len => single-chunk path
@pytest.mark.parametrize("with_oov", [False, True])
def test_fused_triton_matches_stock_logits_path(dtype_str, world_size, chunk_size, with_oov):
    """Triton fused hidden->logprob matches the stock materialized-logits path (fwd + both grads).

    TP2 covers vocab-parallel reductions and shard/OOV masking; fp32 uses tight
    IEEE tolerances, bf16 uses production precision.
    """
    if world_size > 1 and torch.cuda.device_count() < world_size:
        pytest.skip(
            f"need >= {world_size} CUDA devices for TP={world_size}; only "
            f"{torch.cuda.device_count()} present (all ranks share device 0 via gloo, "
            f"but multi-process CUDA contexts on one GPU can be flaky)"
        )
    results = _run(world_size, chunk_size, with_oov, dtype_str)
    assert len(results) == world_size
    for rank, r in results.items():
        # The adapter forces fp64 log-probs regardless of input dtype (matches the pure-torch contract).
        assert r["lp_dtype"] == "torch.float64", r
        assert r["fwd_ok"], f"forward mismatch rank={rank}: {r}"
        assert r["gh_ok"], f"grad-hidden mismatch rank={rank}: {r}"
        assert r["gw_ok"], f"grad-weight mismatch rank={rank}: {r}"


@pytest.mark.parametrize("world_size", [1, 2])
@pytest.mark.parametrize("dtype_str", ["fp32", "bf16"])
@pytest.mark.parametrize("with_oov", [False, True])
def test_active_mask_matches_explicit_masked_reference(world_size, dtype_str, with_oov):
    if world_size > 1 and torch.cuda.device_count() < world_size:
        pytest.skip(f"need >= {world_size} CUDA devices")
    results = _run(world_size, 1000, with_oov, dtype_str, with_active_mask=True)
    assert len(results) == world_size
    for rank, result in results.items():
        assert result["fwd_ok"], f"forward mismatch rank={rank}: {result}"
        assert result["gh_ok"], f"grad-hidden mismatch rank={rank}: {result}"
        assert result["gw_ok"], f"grad-weight mismatch rank={rank}: {result}"
        assert result["inactive_lp_zero"], result
        assert result["inactive_gh_zero"], result


@pytest.mark.parametrize("with_active_mask", [False, True])
def test_adapter_reuses_projection_for_no_grad_entropy(with_active_mask) -> None:
    device = torch.device("cuda")
    num_tokens, hidden_size, vocab_size = 257, 128, 2048
    generator = torch.Generator(device=device).manual_seed(122)
    hidden = torch.randn(1, num_tokens, hidden_size, dtype=torch.bfloat16, device=device, generator=generator)
    weight = (
        torch.randn(vocab_size, hidden_size, dtype=torch.bfloat16, device=device, generator=generator)
        * hidden_size**-0.5
    )
    target = torch.randint(0, vocab_size, (1, num_tokens), device=device, generator=generator)
    active_mask = None
    if with_active_mask:
        rows = torch.arange(num_tokens, device=device)
        active_mask = ((rows >= 37) & (rows < 151) | (rows >= 219)).unsqueeze(0)

    baseline_hidden = hidden.clone().requires_grad_(True)
    baseline_weight = weight.clone().requires_grad_(True)
    baseline_logprobs = FusedLinearLogprobTriton.apply(
        baseline_hidden,
        baseline_weight,
        target,
        0,
        vocab_size,
        num_tokens,
        None,
        False,
        active_mask,
    )
    (-baseline_logprobs.sum()).backward()

    leaf_hidden = hidden.clone().requires_grad_(True)
    leaf_weight = weight.clone().requires_grad_(True)
    logprobs, entropy = FusedLinearLogprobTriton.apply(
        leaf_hidden,
        leaf_weight,
        target,
        0,
        vocab_size,
        num_tokens,
        None,
        False,
        active_mask,
        None,
        True,
    )
    # Use an independent fp64 materialization so this catches shared precision
    # or reduction mistakes in the fused log-prob and entropy outputs.
    logits = hidden.double() @ weight.double().T
    reference_log_probs = torch.log_softmax(logits, dim=-1)
    expected_logprobs = reference_log_probs.gather(-1, target.unsqueeze(-1)).squeeze(-1).float()
    expected_entropy = (-(reference_log_probs.exp() * reference_log_probs).sum(dim=-1)).float()
    if active_mask is not None:
        expected_logprobs = expected_logprobs.masked_fill(~active_mask, 0.0)
        expected_entropy = expected_entropy.masked_fill(~active_mask, 0.0)

    assert not entropy.requires_grad
    # Entropy specialization may change fp32 reduction order by one rounding step.
    torch.testing.assert_close(logprobs, baseline_logprobs, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(logprobs.float(), expected_logprobs, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(entropy, expected_entropy, atol=2e-2, rtol=2e-2)
    (-logprobs.sum()).backward()
    # The backward rebuilds q from the saved max and log-normalizer, so it inherits that possible one-step difference:
    # a d_logit can round to bf16 one step apart. Hence one bf16 step (2^-7 relative), and near zero a few d_logit
    # steps: one at 1 / vocab (2^-7 / 2048 ≈ 3.8e-6) through a typical weight (|W| ≈ 0.09) moves dHidden by 3.4e-7.
    torch.testing.assert_close(leaf_hidden.grad, baseline_hidden.grad, atol=1e-6, rtol=2**-7)
    torch.testing.assert_close(leaf_weight.grad, baseline_weight.grad, atol=2e-4, rtol=2e-3)
    if active_mask is not None:
        assert torch.count_nonzero(logprobs[~active_mask]) == 0
        assert torch.count_nonzero(entropy[~active_mask]) == 0
        assert torch.count_nonzero(leaf_hidden.grad[~active_mask]) == 0


@pytest.mark.parametrize("with_active_mask", [False, True])
def test_adapter_entropy_loss_gradients_match_materialized_reference(with_active_mask) -> None:
    device = torch.device("cuda")
    num_tokens, hidden_size, vocab_size = 257, 128, 2048
    generator = torch.Generator(device=device).manual_seed(123)
    hidden = torch.randn(1, num_tokens, hidden_size, dtype=torch.float32, device=device, generator=generator)
    weight = (
        torch.randn(vocab_size, hidden_size, dtype=torch.float32, device=device, generator=generator)
        * hidden_size**-0.5
    )
    target = torch.randint(0, vocab_size, (1, num_tokens), device=device, generator=generator)
    active_mask = None
    active_spans = None
    if with_active_mask:
        rows = torch.arange(num_tokens, device=device)
        active_mask = ((rows >= 37) & (rows < 151) | (rows >= 219)).unsqueeze(0)
        active_spans = ((37, 151), (219, num_tokens))

    leaf_hidden = hidden.clone().requires_grad_(True)
    leaf_weight = weight.clone().requires_grad_(True)
    logprobs, entropy = FusedLinearLogprobTriton.apply(
        leaf_hidden,
        leaf_weight,
        target,
        0,
        vocab_size,
        num_tokens,
        None,
        False,
        active_mask,
        active_spans,
        True,
        True,
    )
    logprob_seed = torch.linspace(0.5, 1.5, num_tokens, device=device).unsqueeze(0)
    entropy_seed = torch.linspace(-0.25, 0.75, num_tokens, device=device).unsqueeze(0)
    ((logprobs * logprob_seed).sum() + (entropy * entropy_seed).sum()).backward()

    reference_hidden = hidden.clone().requires_grad_(True)
    reference_weight = weight.clone().requires_grad_(True)
    reference_logits = reference_hidden @ reference_weight.T
    reference_log_probs = torch.log_softmax(reference_logits, dim=-1)
    reference_selected = reference_log_probs.gather(-1, target.unsqueeze(-1)).squeeze(-1)
    reference_entropy = -(reference_log_probs.exp() * reference_log_probs).sum(dim=-1)
    if active_mask is not None:
        reference_selected = reference_selected.masked_fill(~active_mask, 0.0)
        reference_entropy = reference_entropy.masked_fill(~active_mask, 0.0)
    ((reference_selected * logprob_seed).sum() + (reference_entropy * entropy_seed).sum()).backward()

    assert entropy.requires_grad
    torch.testing.assert_close(logprobs.float(), reference_selected, atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(entropy, reference_entropy, atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(leaf_hidden.grad, reference_hidden.grad, atol=3e-3, rtol=3e-3)
    torch.testing.assert_close(leaf_weight.grad, reference_weight.grad, atol=3e-3, rtol=3e-3)
    if active_mask is not None:
        assert torch.count_nonzero(leaf_hidden.grad[~active_mask]) == 0


@pytest.mark.parametrize("logit_offset", [-20.0, -120.0])
@pytest.mark.parametrize("with_active_mask", [False, True])
def test_epilogue_handles_strongly_negative_logits(logit_offset, with_active_mask) -> None:
    """The epilogue's log-sum-exp shift must be the true row max, not max(0, max).

    A zero-initialised ``global_max`` leaves the shift at 0 whenever every logit for
    a token is negative, so ``exp(logit - 0)`` underflows to 0, ``log(accu)`` becomes
    -inf, and the log-prob comes back +inf with NaN grads. -20 is the control (it
    passes either way); -120 reproduces the failure.
    """
    device = torch.device("cuda")
    previous = fused_linear_logprob_triton.FORCE_FP32_IEEE_PRECISION
    fused_linear_logprob_triton.FORCE_FP32_IEEE_PRECISION = True
    try:
        num_tokens, hidden_size, vocab_size = 64, 128, 2048  # 2 forward splits
        gen = torch.Generator(device=device).manual_seed(0)
        hidden = torch.rand(num_tokens, hidden_size, device=device, generator=gen) + 0.5
        weight = torch.randn(vocab_size, hidden_size, device=device, generator=gen) * (hidden_size**-0.5)
        # Shift every logit of every token below zero (hidden is strictly positive).
        weight += logit_offset / hidden.sum(-1).min()
        labels = torch.randint(0, vocab_size, (num_tokens,), device=device, generator=gen)
        grad_logprobs = torch.linspace(0.5, 1.5, num_tokens, device=device)
        active_mask = None
        if with_active_mask:
            active_mask = torch.arange(num_tokens, device=device) >= num_tokens // 2

        logits = hidden.double() @ weight.double().T
        assert logits.max().item() < 0.0, "setup must drive every logit negative"
        expected = logits.gather(1, labels[:, None]).squeeze(1) - torch.logsumexp(logits, dim=-1)
        if active_mask is not None:
            expected = expected.masked_fill(~active_mask, 0.0)

        logprobs, entropy, maximum, accumulate, entropy_b = fused_linear_logprob_triton.efficient_entropy_forward(
            hidden, weight, labels, 1.0, None, active_mask
        )
        d_hidden, d_weight = fused_linear_logprob_triton.efficient_entropy_backward(
            grad_logprobs,
            torch.zeros_like(grad_logprobs),
            hidden,
            weight,
            labels,
            maximum,
            accumulate,
            logprobs,
            entropy_b,
            False,
            1.0,
            None,
            active_mask,
        )

        assert torch.isfinite(logprobs).all(), f"non-finite log-probs at max logit {logits.max().item():.1f}"
        assert torch.isfinite(entropy).all(), "non-finite entropy"
        assert torch.isfinite(d_hidden).all() and torch.isfinite(d_weight).all(), "non-finite grads"
        torch.testing.assert_close(logprobs.double(), expected, rtol=1e-3, atol=1e-3)
        if active_mask is not None:
            assert torch.count_nonzero(logprobs[~active_mask]) == 0
            assert torch.count_nonzero(d_hidden[~active_mask]) == 0
    finally:
        fused_linear_logprob_triton.FORCE_FP32_IEEE_PRECISION = previous


def test_frozen_weight_skips_weight_grad(monkeypatch) -> None:
    """A frozen output layer (LoRA) makes the backward skip ``d_weight``; log-probs and ``d_hidden`` are
    unchanged. A trainable-weight run is the control."""
    device = torch.device("cuda")
    num_tokens, hidden_size, vocab_size = 257, 128, 2048
    generator = torch.Generator(device=device).manual_seed(7)
    hidden = torch.randn(1, num_tokens, hidden_size, dtype=torch.bfloat16, device=device, generator=generator)
    weight = (
        torch.randn(vocab_size, hidden_size, dtype=torch.bfloat16, device=device, generator=generator)
        * hidden_size**-0.5
    )
    target = torch.randint(0, vocab_size, (1, num_tokens), device=device, generator=generator)
    seed = torch.linspace(0.5, 1.5, num_tokens, device=device).unsqueeze(0)

    # Record what the backward host function returns for d_weight in each run.
    returned_d_weight = []
    real_backward = fused_linear_logprob_triton.efficient_entropy_backward

    def recording_backward(*args, **kwargs):
        d_hidden, d_weight = real_backward(*args, **kwargs)
        returned_d_weight.append(d_weight)
        return d_hidden, d_weight

    monkeypatch.setattr(fused_linear_logprob_triton, "efficient_entropy_backward", recording_backward)

    ref_h = hidden.clone().requires_grad_(True)
    ref_w = weight.clone().requires_grad_(True)
    ref_lp = FusedLinearLogprobTriton.apply(ref_h, ref_w, target, 0, vocab_size, num_tokens, None, False)
    ref_lp.backward(seed)

    h = hidden.clone().requires_grad_(True)
    w = weight.clone()  # frozen
    lp = FusedLinearLogprobTriton.apply(h, w, target, 0, vocab_size, num_tokens, None, False)
    lp.backward(seed)

    assert len(returned_d_weight) == 2
    assert returned_d_weight[0] is not None and ref_w.grad is not None
    assert returned_d_weight[1] is None and w.grad is None
    torch.testing.assert_close(lp.detach(), ref_lp.detach())
    torch.testing.assert_close(h.grad, ref_h.grad)


SOFT_TARGET_CASES = ("random", "all_masked", "large_logits", "one_hot_teacher", "student_is_teacher")


def _soft_target_inputs(case, dtype, true_vocab):
    """Student hidden, teacher hidden, weight and upstream per-token grad for one soft-target ``case``, the same on
    every rank. Zero row grads stand in for a loss mask: 30% of the rows, or every row for ``all_masked``.
    ``large_logits`` scales each row's largest |logit| to 50 (50 / τ after the temperature); ``one_hot_teacher``
    points each teacher row along one weight row, a logit 40 over the rest's ~N(0, 2.5²)."""
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(0)
    num_tokens, hidden_size = 2 * 67, 256
    hidden = torch.randn(num_tokens, hidden_size, device=device, generator=generator)
    teacher = hidden + 0.5 * torch.randn(num_tokens, hidden_size, device=device, generator=generator)
    weight = torch.randn(true_vocab, hidden_size, device=device, generator=generator) * 0.15
    grad = torch.randn(num_tokens, device=device, generator=generator)
    grad[torch.rand(num_tokens, device=device, generator=generator) < 0.3] = 0.0
    if case == "all_masked":
        grad.zero_()
    elif case == "large_logits":
        hidden = hidden * (50.0 / (hidden @ weight.t()).abs().amax(-1, keepdim=True))
        teacher = teacher * (50.0 / (teacher @ weight.t()).abs().amax(-1, keepdim=True))
    elif case == "one_hot_teacher":
        rows = weight[torch.randint(0, true_vocab, (num_tokens,), device=device, generator=generator)]
        teacher = 40.0 * rows / rows.pow(2).sum(-1, keepdim=True)
    elif case == "student_is_teacher":
        teacher = hidden.clone()
    else:
        assert case == "random", case
    return hidden.to(dtype), teacher.to(dtype), weight.to(dtype), grad


def _soft_target_run(group, hidden, teacher, weight, grad, temperature, max_shard_vocab_size=None):
    """The host functions on a soft target: E_p[log q], the teacher's entropy, dHidden summed over ``group`` (fp64)
    and this shard's dW. Under TP, ``max_shard_vocab_size`` is the widest shard's width."""
    labels = torch.full((hidden.shape[0],), fused_linear_logprob_triton._OOV_LABEL_SENTINEL, device=hidden.device)
    lp, entropy, maximum, log_normalizer, _ = fused_linear_logprob_triton.efficient_entropy_forward(
        hidden,
        weight,
        labels,
        temperature,
        group,
        compute_entropy=True,
        teacher_hidden=teacher,
        max_shard_vocab_size=max_shard_vocab_size,
    )
    saved = (hidden, weight, labels, maximum, log_normalizer, lp, None, False, temperature, group)
    d_hidden, d_weight = fused_linear_logprob_triton.efficient_entropy_backward(
        grad, None, *saved, compute_entropy=False, teacher_hidden=teacher
    )
    d_hidden = d_hidden.double()
    if group is not None:
        dist.all_reduce(d_hidden, group=group)
    return lp, entropy, d_hidden, d_weight


def _soft_target_check(rank, group, dtype, true_vocab, shard_width, temperature, case="random") -> dict:
    """A soft target through the host functions, against fp64 autograd on materialized logits: E_p[log q] and the
    teacher's entropy, and the student's dHidden (summed over TP) and dW shard (p is a constant). Rank r holds the
    vocab rows [r * shard_width, ...) of ``true_vocab``. Under TP, also against the TP = 1 kernel on the whole
    vocab: the split must not change the loss, H(p) or the summed dHidden."""
    hidden, teacher, weight, grad = _soft_target_inputs(case, dtype, true_vocab)
    start = rank * shard_width
    shard = weight[start : start + shard_width].contiguous()
    lp, entropy, d_hidden, d_weight = _soft_target_run(group, hidden, teacher, shard, grad, temperature, shard_width)

    ref_hidden = hidden.double().requires_grad_(True)
    ref_weight = weight.double().requires_grad_(True)
    student_logits = ref_hidden @ ref_weight.t() / temperature
    log_q = torch.log_softmax(student_logits, dim=-1)
    log_p = torch.log_softmax(teacher.double() @ ref_weight.detach().t() / temperature, dim=-1)
    ref_lp = (log_p.exp() * log_q).sum(-1)
    (ref_lp * grad.double()).sum().backward()
    tol = _tol_for_dtype(dtype)
    ref_d_weight = ref_weight.grad[start : start + shard_width]
    if case == "large_logits":
        # dW's entries that cancel to near zero carry the rounding of their large terms: fp32's at |logit| ~ 83
        # (torch's own fp32 materialized dW misses fp64 there by as much) and bf16's at |dW| ~ 85. Compare the
        # shard as a whole.
        d_weight_rel_l2 = float((d_weight.double() - ref_d_weight).norm() / ref_d_weight.norm())
        d_weight_ok = d_weight_rel_l2 < (5e-5 if dtype == torch.float32 else 1e-2)
    else:
        d_weight_ok = torch.allclose(d_weight.double(), ref_d_weight, **tol)
    result = {
        "lp_dtype": str(lp.dtype),
        "finite": all(bool(torch.isfinite(t).all()) for t in (lp, entropy, d_hidden, d_weight)),
        "lp": torch.allclose(lp, ref_lp.detach(), **tol),
        "entropy": torch.allclose(entropy.double(), -(log_p.exp() * log_p).sum(-1), **tol),
        "d_hidden": torch.allclose(d_hidden, ref_hidden.grad, **tol),
        "d_weight": d_weight_ok,
        "masked_rows_get_no_grad": bool((d_hidden[grad == 0] == 0).all()),
        "lp_max_abs": float((lp - ref_lp).abs().max()),
        "d_hidden_max_abs": float((d_hidden - ref_hidden.grad).abs().max()),
        # What the edge cases set up, and E_p[log q] + H(p) = -KL(p || q).
        "logit_abs_max": float(student_logits.detach().abs().max()),
        "teacher_top_p_min": float(log_p.exp().amax(-1).min()),
        "kl_max_abs": float((lp + entropy.double()).abs().max()),
        "d_hidden_abs_max": float(d_hidden.abs().max()),
        "d_weight_abs_max": float(d_weight.abs().max()),
    }
    if group is not None:
        tp1_lp, tp1_entropy, tp1_d_hidden, _ = _soft_target_run(None, hidden, teacher, weight, grad, temperature)
        result |= {
            "tp1_lp_max_abs": float((lp - tp1_lp).abs().max()),
            "tp1_entropy_max_abs": float((entropy - tp1_entropy).abs().max()),
            "tp1_d_hidden_max_abs": float((d_hidden - tp1_d_hidden).abs().max()),
        }
    return result


def _soft_target_worker(rank, world_size, port, dtype_str, true_vocab, shard_width, temperature, ret_dict):
    os.environ.update(MASTER_ADDR="localhost", MASTER_PORT=str(port), RANK=str(rank), WORLD_SIZE=str(world_size))
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    fused_linear_logprob_triton.FORCE_FP32_IEEE_PRECISION = dtype_str == "fp32"
    try:
        torch.cuda.set_device(0)
        dtype = torch.float32 if dtype_str == "fp32" else torch.bfloat16
        ret_dict[rank] = _soft_target_check(rank, dist.group.WORLD, dtype, true_vocab, shard_width, temperature)
    finally:
        dist.destroy_process_group()


def _assert_soft_target_ok(result) -> None:
    assert result["lp_dtype"] == "torch.float64", result
    for key in ("finite", "lp", "entropy", "d_hidden", "d_weight", "masked_rows_get_no_grad"):
        assert result[key], (key, result)


# Ragged vocabs: one partial split, a partial last split, and a prime vocab past the backward's 9504-wide split.
@pytest.mark.parametrize("vocab", [1000, 2500, 10007])
@pytest.mark.parametrize("temperature", [1.0, 0.6])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_soft_target_matches_materialized_reference(monkeypatch, vocab, temperature, dtype) -> None:
    monkeypatch.setattr(fused_linear_logprob_triton, "FORCE_FP32_IEEE_PRECISION", dtype == torch.float32)
    _assert_soft_target_ok(_soft_target_check(0, None, dtype, vocab, vocab, temperature))


@pytest.mark.parametrize("case", [c for c in SOFT_TARGET_CASES if c != "random"])
@pytest.mark.parametrize("vocab", [2500, 10007])  # a short last forward split; several, and two backward splits
@pytest.mark.parametrize("temperature", [1.0, 0.6])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_soft_target_edge_cases_match_materialized_reference(monkeypatch, case, vocab, temperature, dtype) -> None:
    """Every row masked (no gradient anywhere, nothing NaN), logits of ±50 / τ, a nearly one-hot teacher, and a
    teacher equal to the student (KL = 0, so the gradient is 0), each against the fp64 reference."""
    monkeypatch.setattr(fused_linear_logprob_triton, "FORCE_FP32_IEEE_PRECISION", dtype == torch.float32)
    result = _soft_target_check(0, None, dtype, vocab, vocab, temperature, case)
    _assert_soft_target_ok(result)
    zero_tol = 1e-5 if dtype == torch.float32 else 1e-3
    if case == "all_masked":
        assert result["d_hidden_abs_max"] == 0.0 and result["d_weight_abs_max"] == 0.0, result
    elif case == "large_logits":
        assert abs(result["logit_abs_max"] - 50.0 / temperature) < 1.0, result
    elif case == "one_hot_teacher":
        assert result["teacher_top_p_min"] > 1.0 - 1e-6, result
    else:
        assert result["kl_max_abs"] < zero_tol and result["d_hidden_abs_max"] < zero_tol, result


@pytest.mark.parametrize("temperature", [1.0, 0.6])
def test_soft_target_d_hidden_matches_finite_differences(monkeypatch, temperature) -> None:
    """The backward's dHidden against central differences of the forward's own E_p[log q], on 3 tokens, hidden 128
    and a vocab of two forward splits (the second short). The forward scores rows independently, so every
    (token, coordinate, ±) perturbation is one row of a single call."""
    monkeypatch.setattr(fused_linear_logprob_triton, "FORCE_FP32_IEEE_PRECISION", True)
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(3)
    num_tokens, hidden_size, vocab, eps = 3, 128, 1100, 3e-2
    hidden = torch.randn(num_tokens, hidden_size, device=device, generator=generator)
    teacher = hidden + 0.5 * torch.randn(num_tokens, hidden_size, device=device, generator=generator)
    weight = torch.randn(vocab, hidden_size, device=device, generator=generator) * 0.15
    grad = torch.randn(num_tokens, device=device, generator=generator)
    _, _, d_hidden, _ = _soft_target_run(None, hidden, teacher, weight, grad, temperature)

    step = eps * torch.eye(hidden_size, device=device)
    perturbed = (hidden[:, None, None, :] + torch.stack([step, -step])[None]).reshape(-1, hidden_size)
    teachers = teacher[:, None, None, :].expand(num_tokens, 2, hidden_size, hidden_size).reshape(-1, hidden_size)
    labels = torch.full((perturbed.shape[0],), fused_linear_logprob_triton._OOV_LABEL_SENTINEL, device=device)
    lp = fused_linear_logprob_triton.efficient_entropy_forward(
        perturbed.contiguous(), weight, labels, temperature, None, teacher_hidden=teachers.contiguous()
    )[0].view(num_tokens, 2, hidden_size)
    finite_differences = grad.double()[:, None] * (lp[:, 0] - lp[:, 1]) / (2 * eps)
    # Measured: within 3.1e-5 of entries whose median is ~1e-2 (τ = 1) and ~3e-2 (τ = 0.6).
    torch.testing.assert_close(d_hidden, finite_differences, atol=1e-4, rtol=1e-3)


# TP = 2 and 4, with equal shards and with an unpadded last shard narrower by a whole forward split (2 splits vs 1).
@pytest.mark.parametrize(
    ("world_size", "true_vocab", "shard_width"),
    [(2, 2200, 1100), (2, 2260, 1280), (4, 4400, 1100), (4, 4100, 1152)],
)
@pytest.mark.parametrize("dtype_str", ["fp32", "bf16"])
def test_soft_target_tp_matches_materialized_reference(world_size, true_vocab, shard_width, dtype_str) -> None:
    ctx = mp.get_context("spawn")
    ret = ctx.Manager().dict()
    import socket

    with socket.socket() as s:
        s.bind(("", 0))
        port = s.getsockname()[1]
    args = (world_size, port, dtype_str, true_vocab, shard_width, 0.6, ret)
    mp.spawn(_soft_target_worker, args=args, nprocs=world_size, join=True)
    assert len(ret) == world_size
    # Against the TP = 1 kernel: fp32 differs only in reduction order; bf16 also rounds each rank's dHidden part to
    # bf16, so its bound is relative to the gradient's size.
    d_hidden_rtol = 5e-6 if dtype_str == "fp32" else 2e-2
    for result in ret.values():
        _assert_soft_target_ok(result)
        assert result["tp1_lp_max_abs"] < 1e-5 and result["tp1_entropy_max_abs"] < 1e-5, result
        assert result["tp1_d_hidden_max_abs"] < d_hidden_rtol * result["d_hidden_abs_max"], result


# One schedule per kernel, so the dense and the masked runs tile every row alike: an active row's arithmetic is then
# the same in both, and only the masking can tell them apart.
_PINNED_SCHEDULES = {
    "efficient_entropy_kernel_general_mainloop": (64, 64, 32, 3, 4),
    "efficient_entropy_backward_kernel_general_d_logits_split_N": (64, 64, 32, 8, 3, 4),
    "efficient_entropy_triton_kernel_epilogue": (32, 32, 4),
    "efficient_entropy_triton_kernel_epilogue_tp": (32, 32, 4),
    "efficient_entropy_triton_epilogue_tp_update": (32, 4),
}


def _pin_schedules(monkeypatch) -> None:
    for name, spec in _PINNED_SCHEDULES.items():
        autotuner = getattr(fused_linear_logprob_triton, name)
        if len(spec) == 6:
            block_m, block_n, block_k, group_m, stages, warps = spec
            meta = dict(BLOCK_SIZE_M=block_m, BLOCK_SIZE_N=block_n, BLOCK_SIZE_K=block_k, GROUP_SIZE_M=group_m)
            config = triton.Config(meta, num_stages=stages, num_warps=warps)
        elif len(spec) == 5:
            block_m, block_n, block_k, stages, warps = spec
            meta = dict(BLOCK_SIZE_M=block_m, BLOCK_SIZE_N=block_n, BLOCK_SIZE_K=block_k)
            config = triton.Config(meta, num_stages=stages, num_warps=warps)
        elif len(spec) == 3:
            config = triton.Config(dict(BLOCK_SIZE_M=spec[0], BLOCK_SIZE_N=spec[1]), num_warps=spec[2])
        else:
            config = triton.Config(dict(BLOCK_SIZE_M=spec[0]), num_warps=spec[1])
        monkeypatch.setattr(autotuner, "configs", [config])
        monkeypatch.setattr(autotuner, "cache", {})


ACTIVE_PATTERNS = ("runs", "all_active", "all_inactive")


def _active_pattern(pattern: str, batch: int, seq: int, device) -> torch.Tensor:
    """``runs``: a short active head, a whole inactive 64-row tile and more, then active runs that start and end
    mid-tile (a [batch, seq] mask read row-major, as the kernel's rows are)."""
    mask = torch.zeros(batch * seq, dtype=torch.bool, device=device)
    if pattern == "runs":
        mask[:20] = True
        mask[200:260] = True
        mask[333:451] = True
        mask[batch * seq - 57 :] = True
    elif pattern == "all_active":
        mask[:] = True
    else:
        assert pattern == "all_inactive", pattern
    return mask.reshape(batch, seq)


def _soft_target_active_check(group, rank, shard_width, true_vocab, dtype, pattern, with_spans) -> dict:
    """A soft target through the adapter with ``active_mask`` (and its spans), against the same call without one:
    inactive rows return exactly 0 and get exactly no gradient, even with a nonzero upstream gradient there, and
    active rows return the dense run's values. Rank ``rank`` holds vocab rows ``[rank * shard_width, ...)``."""
    from skyrl.backends.skyrl_train.distributed.megatron.active_spans import (
        build_row_active_metadata,
    )

    device = torch.device("cuda")
    batch, seq = 2, 300
    generator = torch.Generator(device=device).manual_seed(5)
    hidden = torch.randn(batch, seq, 256, device=device, generator=generator)
    teacher = hidden + 0.5 * torch.randn(batch, seq, 256, device=device, generator=generator)
    weight = torch.randn(true_vocab, 256, device=device, generator=generator) * 0.15
    weight = weight[rank * shard_width : (rank + 1) * shard_width].contiguous()
    upstream = torch.randn(batch, seq, device=device, generator=generator)
    hidden, teacher, weight = hidden.to(dtype), teacher.to(dtype), weight.to(dtype)
    active = build_row_active_metadata(_active_pattern(pattern, batch, seq, device))
    tp = group is not None and dist.get_world_size(group) > 1

    def run(active_mask, active_spans, grad):
        student = hidden.clone().requires_grad_(True)
        args = (student, weight, teacher, 0, 0, 0, group, False, active_mask, active_spans, True, False)
        lp, entropy = FusedLinearLogprobTriton.apply(*args, shard_width if tp else None)
        lp.backward(grad.to(lp.dtype))
        return lp.detach(), entropy, student.grad

    mask = active.active_mask
    # Dense, with the upstream gradient masked as a loss mask would; masked, with it unmasked.
    dense = run(None, None, upstream * mask)
    masked = run(mask, active.active_spans if with_spans else None, upstream)
    inactive = ~mask
    return {
        "spans": active.active_spans,
        "inactive_zero": [bool((t[inactive] == 0).all()) for t in masked],
        "finite": [bool(torch.isfinite(t).all()) for t in masked],
        # Forward: the same tiles on the active rows, so the same values.
        "active_equal": [torch.equal(m[mask], d[mask]) for m, d in zip(masked[:2], dense[:2])],
        "grad_max_abs_diff": (
            float((masked[2][mask].double() - dense[2][mask].double()).abs().max()) if bool(mask.any()) else 0.0
        ),
        "grad_abs_max": float(dense[2].abs().max()),
    }


def _assert_soft_target_active_ok(result, dtype, with_spans) -> None:
    assert all(result["inactive_zero"]) and all(result["finite"]), result
    assert all(result["active_equal"]), result
    # Without spans the d-hidden GEMMs see the same d-logits; spans run them on fewer rows, which may round
    # differently (by a bf16 ulp in the bf16 gradient).
    bound = 0.0 if not with_spans else (1e-6 if dtype == torch.float32 else 1e-2) * result["grad_abs_max"]
    assert result["grad_max_abs_diff"] <= bound, result


@pytest.mark.parametrize("with_spans", [False, True], ids=["mask", "mask_and_spans"])
@pytest.mark.parametrize("pattern", ACTIVE_PATTERNS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_soft_target_active_mask_matches_dense_on_active_rows(monkeypatch, dtype, pattern, with_spans) -> None:
    """The block-sparse path of the soft target (the distribution draft loss under ``triton_block_sparse``): rows
    off the mask score 0 and get no gradient, tiles without an active row are skipped, and the active rows match the
    dense call, over a vocab of several forward splits and two backward ones."""
    monkeypatch.setattr(fused_linear_logprob_triton, "FORCE_FP32_IEEE_PRECISION", dtype == torch.float32)
    _pin_schedules(monkeypatch)
    result = _soft_target_active_check(None, 0, 10007, 10007, dtype, pattern, with_spans)
    _assert_soft_target_active_ok(result, dtype, with_spans)
    if pattern == "all_inactive":
        assert result["spans"] == ()


def _soft_target_active_worker(rank, world_size, port, dtype_str, true_vocab, shard_width, with_spans, ret_dict):
    os.environ.update(MASTER_ADDR="localhost", MASTER_PORT=str(port), RANK=str(rank), WORLD_SIZE=str(world_size))
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    fused_linear_logprob_triton.FORCE_FP32_IEEE_PRECISION = dtype_str == "fp32"
    try:
        torch.cuda.set_device(0)
        dtype = torch.float32 if dtype_str == "fp32" else torch.bfloat16
        with pytest.MonkeyPatch.context() as monkeypatch:
            _pin_schedules(monkeypatch)
            ret_dict[rank] = _soft_target_active_check(
                dist.group.WORLD, rank, shard_width, true_vocab, dtype, "runs", with_spans
            )
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("with_spans", [False, True], ids=["mask", "mask_and_spans"])
@pytest.mark.parametrize("dtype_str", ["fp32", "bf16"])
def test_soft_target_active_mask_matches_dense_under_tp(dtype_str, with_spans) -> None:
    """The same at TP = 2, with an unpadded last shard narrower by a whole forward split: the TP epilogues mask the
    stacked teacher rows too."""
    import socket

    with socket.socket() as s:
        s.bind(("", 0))
        port = s.getsockname()[1]
    ret = mp.get_context("spawn").Manager().dict()
    args = (2, port, dtype_str, 2260, 1280, with_spans, ret)
    mp.spawn(_soft_target_active_worker, args=args, nprocs=2, join=True)
    dtype = torch.float32 if dtype_str == "fp32" else torch.bfloat16
    for result in ret.values():
        _assert_soft_target_active_ok(result, dtype, with_spans)


_COLLECTIVES = ("all_reduce", "all_gather", "all_gather_into_tensor", "reduce_scatter_tensor", "broadcast")


def _one_rank_group_worker(rank, port, ret_dict):
    """The draft loss's soft target and the policy's hard label, each forward and backward, with no group and with a
    one-rank group (Megatron's TP group at TP = 1): the group's run must make no collective and no GPU->CPU sync, and
    match the ungrouped run bit for bit."""
    os.environ.update(MASTER_ADDR="localhost", MASTER_PORT=str(port), RANK="0", WORLD_SIZE="1")
    dist.init_process_group(backend="gloo", rank=0, world_size=1)
    try:
        torch.cuda.set_device(0)
        from skyrl.backends.skyrl_train.mtp.soft_ce import draft_soft_ce_fused

        hidden, teacher, weight, _ = _soft_target_inputs("random", torch.bfloat16, 2500)
        batch, seq = 2, 67
        student, teacher = hidden.reshape(batch, seq, -1), teacher.reshape(batch, seq, -1)
        generator = torch.Generator(device="cuda").manual_seed(2)
        mask = (torch.rand(batch, seq, device="cuda", generator=generator) > 0.3).float()
        target = torch.randint(0, weight.shape[0], (batch, seq), device="cuda", generator=generator)

        def run(group):
            soft_hidden = student.detach().clone().requires_grad_(True)
            loss, entropy = draft_soft_ce_fused(soft_hidden, teacher, weight, mask, None, group)
            loss.backward()
            hard_hidden = student.detach().clone().requires_grad_(True)
            hard_weight = weight.detach().clone().requires_grad_(True)
            lp, lp_entropy = FusedLinearLogprobTriton.apply(
                hard_hidden, hard_weight, target, 0, weight.shape[0], seq, group, False, None, None, True, True
            )
            ((lp * mask).sum() + 0.1 * lp_entropy.sum()).backward()
            return loss, entropy, soft_hidden.grad, lp, lp_entropy, hard_hidden.grad, hard_weight.grad

        reference = run(None)  # also fills the autotune caches: their benchmarking synchronizes
        calls = []
        originals = {name: getattr(dist, name) for name in _COLLECTIVES}

        def counting(name):
            def collective(*args, **kwargs):
                calls.append(name)
                return originals[name](*args, **kwargs)

            return collective

        for name in _COLLECTIVES:
            setattr(dist, name, counting(name))
        torch.cuda.set_sync_debug_mode("error")
        try:
            grouped = run(dist.group.WORLD)
        except RuntimeError as e:
            ret_dict["error"] = str(e)
            grouped = None
        finally:
            torch.cuda.set_sync_debug_mode("default")
            for name, fn in originals.items():
                setattr(dist, name, fn)
        ret_dict["calls"] = calls
        ret_dict["equal"] = None if grouped is None else [torch.equal(a, b) for a, b in zip(reference, grouped)]
    finally:
        dist.destroy_process_group()


def test_one_rank_tp_group_makes_no_collective_or_sync() -> None:
    """At TP = 1 Megatron's TP group is a real one-rank group, not ``None``: the kernel must take its single-device
    path there, for the draft loss's soft target (which once all-reduced its widest shard and read it back with
    ``int()`` every call) and for the policy's hard label, with results identical to passing no group."""
    import socket

    with socket.socket() as s:
        s.bind(("", 0))
        port = s.getsockname()[1]
    ret = mp.get_context("spawn").Manager().dict()
    mp.spawn(_one_rank_group_worker, args=(port, ret), nprocs=1, join=True)
    assert "error" not in ret, ret.get("error")
    assert ret["calls"] == [], ret["calls"]
    assert ret["equal"] == [True] * 7, ret["equal"]


@pytest.mark.parametrize("block_sparse", [False, True], ids=["dense", "block_sparse"])
@pytest.mark.parametrize("mask_kind", ["partial", "all_masked"])
@pytest.mark.parametrize("case", [c for c in SOFT_TARGET_CASES if c != "all_masked"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_draft_soft_ce_fused_matches_materialized_draft_loss(monkeypatch, dtype, case, mask_kind, block_sparse) -> None:
    """The MTP distribution draft loss through the adapter equals ``draft_soft_ce`` / ``draft_teacher_entropy`` of
    the materialized fp64 logits, with the student's gradient: none on masked rows, and an all-masked microbatch
    (normalized by the mini-batch's count, as padding microbatches are) scores 0 without NaN. The weight gets no
    gradient, and a teacher equal to the student has zero KL and zero gradient. The same with ``block_sparse``,
    which scores only the mask's rows."""
    from skyrl.backends.skyrl_train.mtp.soft_ce import (
        draft_soft_ce,
        draft_soft_ce_fused,
        draft_teacher_entropy,
    )

    monkeypatch.setattr(fused_linear_logprob_triton, "FORCE_FP32_IEEE_PRECISION", dtype == torch.float32)
    device = torch.device("cuda")
    batch, seq, vocab = 2, 67, 2500
    hidden, teacher, weight, _ = _soft_target_inputs(case, dtype, vocab)
    student = hidden.reshape(batch, seq, -1).requires_grad_(True)
    teacher = teacher.reshape(batch, seq, -1)
    weight = weight.requires_grad_(True)
    if mask_kind == "partial":
        generator = torch.Generator(device=device).manual_seed(1)
        mask = (torch.rand(batch, seq, device=device, generator=generator) > 0.3).float()
        norm, denom = None, float(mask.sum())
    else:
        mask = torch.zeros(batch, seq, device=device)
        norm = torch.tensor(50.0, device=device)
        denom = 50.0

    loss, entropy = draft_soft_ce_fused(student, teacher, weight, mask, norm, block_sparse=block_sparse)
    loss.backward()
    assert weight.grad is None and not entropy.requires_grad
    assert torch.isfinite(loss) and torch.isfinite(entropy) and torch.isfinite(student.grad).all()
    assert torch.count_nonzero(student.grad[mask == 0]) == 0

    ref_student = student.detach().double().requires_grad_(True)
    w = weight.detach().double()
    teacher_logits = teacher.double() @ w.t()
    ref_loss = draft_soft_ce(ref_student @ w.t(), teacher_logits, mask, norm)
    ref_loss.backward()
    tol = _tol_for_dtype(dtype)
    torch.testing.assert_close(loss.double(), ref_loss, **tol)
    torch.testing.assert_close(entropy.double(), draft_teacher_entropy(teacher_logits, mask, norm).double(), **tol)
    # Per token: scale the mean's 1 / count out, so the tolerance is not looser than the gradient itself.
    torch.testing.assert_close(student.grad.double() * denom, ref_student.grad * denom, **tol)
    if mask_kind == "all_masked":
        assert float(loss) == 0.0 and float(entropy) == 0.0
    if case == "student_is_teacher":
        zero_tol = 1e-5 if dtype == torch.float32 else 1e-3
        assert abs(float(loss - entropy)) < zero_tol
        assert float(student.grad.abs().max()) * denom < zero_tol


def test_soft_target_teacher_gets_no_gradient() -> None:
    """The teacher's hidden states are a constant of the op, which detaches them: even when they require a gradient
    they get none, while the student and the weight (the op's own inputs) do. ``draft_soft_ce_fused`` refuses an
    attached teacher outright."""
    from skyrl.backends.skyrl_train.mtp.soft_ce import draft_soft_ce_fused

    hidden, teacher, weight, _ = _soft_target_inputs("random", torch.float32, 2500)
    student = hidden.reshape(2, 67, -1).requires_grad_(True)
    teacher = teacher.reshape(2, 67, -1).requires_grad_(True)
    weight = weight.requires_grad_(True)
    expected_log_q, _ = FusedLinearLogprobTriton.apply(student, weight, teacher, 0, 0, 0, None, False, None, None, True)
    expected_log_q.sum().backward()
    assert teacher.grad is None
    assert student.grad is not None and weight.grad is not None
    with pytest.raises(AssertionError, match="teacher_logits must be detached"):
        draft_soft_ce_fused(student, teacher, weight, torch.ones(2, 67, device=student.device))


def _rl_rows(device, seq=24, num_actions=12):
    """Left-padded prompts and right-padded responses: an interior masked response token, a 1-token prompt (shorter
    than any MTP shift) and a masked last token, as ``test_mtp_hard_label_loss_vs_native._make_rl_batch``."""
    rows = [(0, 12, [5]), (4, 9, []), (11, 12, []), (2, 3, [2])]  # first real column, response tokens, masked ones
    attention = torch.zeros(len(rows), seq, dtype=torch.bool, device=device)
    loss_mask = torch.zeros(len(rows), num_actions, device=device)
    for row, (start, responses, masked) in enumerate(rows):
        attention[row, start : seq - num_actions + responses] = True
        loss_mask[row, :responses] = 1.0
        loss_mask[row, masked] = 0.0
    return attention, loss_mask


def _packing(attention, multiple=4):
    """Pack ``[batch, seq, X]`` into ``[1, T, X]`` as the policy does: each row's real tokens, padded to a multiple."""
    lengths = attention.sum(-1)
    cu = torch.cat([lengths.new_zeros(1), ((lengths + multiple - 1) // multiple * multiple).cumsum(0)])
    rows = torch.full((int(cu[-1]),), -1, dtype=torch.long, device=attention.device)
    cols = torch.zeros_like(rows)
    for row in range(attention.shape[0]):
        real = attention[row].nonzero().squeeze(1)
        rows[cu[row] : cu[row] + len(real)], cols[cu[row] : cu[row] + len(real)] = row, real
    held = rows >= 0

    def pack(x):
        out = x.new_zeros(1, rows.shape[0], x.shape[-1])
        out[0, held] = x[rows[held], cols[held]]
        return out

    return cu, pack


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("head", ["logits", "fused_triton"])
def test_generations_only_distribution_loss_scores_only_the_hard_label_positions(monkeypatch, head, packed) -> None:
    """With ``train_on_generations_only`` the distribution draft loss, on either MTP output path and packed or not,
    is the fp64 soft CE at the hard-label loss's positions only: those whose target ``depth + 2`` tokens on is a
    loss-mask token, normalized by the hard-label count. The teacher elsewhere (the prompt's, the padding's) leaves
    the loss bitwise unchanged and the head gets exactly no gradient there; on every token it would not."""
    from skyrl.backends.skyrl_train.mtp.draft_loss import (
        distribution_valid_mask,
        generated_token_mask,
        mtp_draft_mask,
        segment_real_lengths,
    )
    from skyrl.backends.skyrl_train.mtp.soft_ce import (
        build_teacher_logits,
        draft_soft_ce,
        draft_soft_ce_fused,
    )

    monkeypatch.setattr(fused_linear_logprob_triton, "FORCE_FP32_IEEE_PRECISION", True)
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(5)
    seq, num_actions, hidden_size, vocab = 24, 12, 128, 300
    attention, loss_mask = _rl_rows(device, seq, num_actions)
    weight = torch.randn(vocab, hidden_size, device=device, generator=generator) * 0.15
    policy = torch.randn(attention.shape[0], seq, hidden_size, device=device, generator=generator)
    cu, pack = _packing(attention) if packed else (None, lambda x: x)

    for depth in range(2):
        shift = depth + 2
        # The hard-label positions, enumerated as (row, head column); the policy predicts their targets depth + 1 on.
        heads = [
            (row, seq - num_actions + j - shift)
            for row in range(attention.shape[0])
            for j in range(num_actions)
            if loss_mask[row, j] > 0
            and seq - num_actions + j - shift >= 0
            and attention[row, seq - num_actions + j - shift]
        ]
        count = mtp_draft_mask(depth, attention, num_actions, loss_mask).sum().float()
        assert len(heads) == int(count) > 0

        def draft_loss(policy_hidden, student_hidden, generations_only=True):
            # The loss's mask as loss_func builds it: packed, from the packed generated tokens.
            if packed:
                generated = pack(generated_token_mask(loss_mask, num_actions, seq).unsqueeze(-1))[..., 0]
                mask = distribution_valid_mask(
                    segment_real_lengths(attention), depth, cu, generated=generated if generations_only else None
                )
            else:
                mask = mtp_draft_mask(depth, attention, num_actions, loss_mask, generations_only=generations_only)
            mask = mask.float()
            student, policy_x = pack(student_hidden), pack(policy_hidden)
            norm = count if generations_only else mask.sum()
            if head == "logits":
                teacher = build_teacher_logits(policy_x @ weight.t(), depth)
                return draft_soft_ce(student @ weight.t(), teacher, mask, global_normalization_factor=norm)
            return draft_soft_ce_fused(student, build_teacher_logits(policy_x, depth), weight, mask, norm)[0]

        student = torch.randn(policy.shape, device=device, generator=generator).requires_grad_(True)
        loss = draft_loss(policy, student)
        loss.backward()

        ref_student = student.detach().double().requires_grad_(True)
        w = weight.double()
        ref_loss = sum(
            -(
                torch.softmax(policy[row, col + depth + 1].double() @ w.t(), -1)
                * torch.log_softmax(ref_student[row, col] @ w.t(), -1)
            ).sum()
            for row, col in heads
        ) / len(heads)
        ref_loss.backward()
        tol = dict(atol=1e-5, rtol=1e-5) if head == "logits" else _tol_for_dtype(torch.float32)
        torch.testing.assert_close(loss.double(), ref_loss, **tol)
        torch.testing.assert_close(student.grad.double() * count, ref_student.grad * count, **tol)
        scored = torch.zeros(attention.shape, dtype=torch.bool, device=device)
        scored[tuple(torch.tensor(heads, device=device).t())] = True
        assert torch.count_nonzero(student.grad[~scored]) == 0

        # The policy at every column that is no scored head's teacher (the prompt's, padding): no effect at all.
        teachers = torch.zeros_like(scored)
        teachers[tuple((torch.tensor(heads, device=device) + torch.tensor([0, depth + 1], device=device)).t())] = True
        noise = 10.0 * torch.randn(policy.shape, device=device, generator=generator) * (~teachers).unsqueeze(-1)
        with torch.no_grad():
            assert torch.equal(draft_loss(policy + noise, student), loss.detach())
            # On every token the prompt's teacher counts, so the same change moves the loss.
            assert not torch.equal(draft_loss(policy + noise, student, False), draft_loss(policy, student, False))
