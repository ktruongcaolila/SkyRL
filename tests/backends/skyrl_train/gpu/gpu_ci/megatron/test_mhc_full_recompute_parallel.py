"""GLM-5.3-Flash trains under full activation recompute at every parallelism, through SkyRL's policy worker.

``init_configs`` used to downgrade full recompute to selective for mHC models; the worker now builds what the config
asks for. This runs SkyRL's training step (``forward_backward``, then ``optim_step``) on a 4-layer GLM-5.3-Flash with
random weights (``SKYRL_MEGATRON_RANDOM_INIT``): KDA, DSA, KDA, DSA attention, a dense MLP then three MoE layers with
16 of the checkpoint's 288 experts, and mHC on every block.

Layouts: each of DP, TP (with sequence parallelism), PP, CP and EP at 2 on 2 GPUs, then TP2 x PP2 x CP2 x EP2 on 8.
At each layout the same batch trains twice from the same weights: with full recompute (SkyRL's default) and without
recompute. The worker must have built full recompute, and the policy loss and grad norm must agree.

The per-parameter gradient comparison, with and without routing replay, is
``gpu_ci/patches/megatron/mcore_ext/test_mhc_full_recompute.py``.

Run with:
uv run --isolated --extra dev --extra megatron pytest -m h100 -s tests/backends/skyrl_train/gpu/gpu_ci/megatron/test_mhc_full_recompute_parallel.py
"""

import json
import shutil

import pytest
import ray

from skyrl.backends.skyrl_train.workers.megatron.megatron_worker import (
    MegatronPolicyWorkerBase,
)
from tests.backends.skyrl_train.gpu.gpu_ci.conftest import ray_init
from tests.backends.skyrl_train.gpu.gpu_ci.megatron.test_megatron_worker import (
    get_test_actor_config,
    get_test_training_batch,
)
from tests.backends.skyrl_train.gpu.utils import init_worker_with_type

pytestmark = [pytest.mark.megatron, pytest.mark.h100]

MODEL = "eatang/GLM-5.3-Flash-4layer"
NUM_EXPERTS = 16
BATCH = 8
FULL = {"recompute_granularity": "full", "recompute_method": "uniform", "recompute_num_layers": 1}
NO_RECOMPUTE = {"recompute_granularity": None, "recompute_method": None, "recompute_num_layers": None}


class _RecomputeReportingPolicyWorker(MegatronPolicyWorkerBase):
    def skyrl_built_recompute(self) -> dict:
        provider = self.provider
        return {
            "recompute_granularity": provider.recompute_granularity,
            "recompute_method": provider.recompute_method,
            "recompute_num_layers": provider.recompute_num_layers,
        }


_WORKER = ray.remote(num_gpus=1)(_RecomputeReportingPolicyWorker)


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    """The 4-layer slice's config with 16 routed experts, and its tokenizer; no weights."""
    from huggingface_hub import hf_hub_download

    path = tmp_path_factory.mktemp("glm53_flash_4layer_16experts")
    for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        shutil.copy(hf_hub_download(MODEL, name), path / name)
    with open(hf_hub_download(MODEL, "config.json")) as f:
        config = json.load(f)
    config.get("text_config", config)["n_routed_experts"] = NUM_EXPERTS
    with open(path / "config.json", "w") as f:
        json.dump(config, f)
    return str(path)


def _train_step(model_dir, gpus, tp, pp, cp, ep, recompute):
    cfg = get_test_actor_config(model_name=model_dir)
    cfg.trainer.strategy = "megatron"
    cfg.trainer.placement.policy_num_gpus_per_node = gpus
    mc = cfg.trainer.policy.megatron_config
    mc.tensor_model_parallel_size = tp
    mc.pipeline_model_parallel_size = pp
    mc.context_parallel_size = cp
    mc.expert_model_parallel_size = ep
    mc.expert_tensor_parallel_size = 1
    # megatron-core's DSAttention supports context parallelism only with allgather.
    mc.transformer_config_kwargs = {**(mc.transformer_config_kwargs or {}), **recompute, "cp_comm_type": "allgather"}
    # As test_megatron_models.py runs GLM-5.3-Flash: a VL checkpoint, of which SkyRL bridges the language model, on
    # the packed (THD) path that KDA and CP need.
    cfg.trainer.remove_microbatch_padding = True
    cfg.trainer.policy.language_model_only = True
    cfg.trainer.ref.language_model_only = True
    cfg.generator.inference_engine.language_model_only = True
    cfg.trainer.algorithm.use_kl_loss = False
    cfg.trainer.train_batch_size = BATCH
    cfg.trainer.policy_mini_batch_size = BATCH
    cfg.trainer.micro_train_batch_size_per_gpu = 2
    cfg.generator.n_samples_per_prompt = 1

    group = init_worker_with_type("policy", num_gpus_per_node=gpus, cfg=cfg, worker_cls=_WORKER)
    built = ray.get(group.async_run_ray_method("pass_through", "skyrl_built_recompute"))
    batch = get_test_training_batch(BATCH)
    batch.metadata["global_step"] = 0
    results = ray.get(group.async_run_ray_method("mesh", "forward_backward", batch))
    # The grad norm after the DDP all-reduce, so every rank reports the same value.
    grad_norms = ray.get(group.async_run_ray_method("pass_through", "optim_step"))
    return {"built": built[0], "policy_loss": results[0].metrics["policy_loss"], "grad_norm": grad_norms[0]}


@pytest.mark.parametrize(
    "gpus,tp,pp,cp,ep",
    [
        pytest.param(2, 1, 1, 1, 1, id="dp2"),
        pytest.param(2, 2, 1, 1, 1, id="tp2"),
        pytest.param(2, 1, 2, 1, 1, id="pp2"),
        pytest.param(2, 1, 1, 2, 1, id="cp2"),
        pytest.param(2, 1, 1, 1, 2, id="ep2"),
        pytest.param(8, 2, 2, 2, 2, id="tp2_pp2_cp2_ep2"),
    ],
)
def test_full_recompute_trains_like_no_recompute(model_dir, gpus, tp, pp, cp, ep):
    runs = {}
    for name, recompute in (("full", FULL), ("none", NO_RECOMPUTE)):
        with ray_init({"SKYRL_MEGATRON_RANDOM_INIT": "1"}):
            runs[name] = _train_step(model_dir, gpus, tp, pp, cp, ep, recompute)
    print(f"gpus={gpus} tp={tp} pp={pp} cp={cp} ep={ep}: {json.dumps(runs, indent=1)}")

    assert runs["full"]["built"] == FULL, runs["full"]["built"]
    assert runs["none"]["built"]["recompute_granularity"] is None, runs["none"]["built"]
    full, none = runs["full"], runs["none"]
    assert none["grad_norm"] > 0, runs
    # Two runs differ by the nondeterministic bf16 kernels (FLA's KDA, grouped GEMM, routers' near ties).
    assert abs(full["policy_loss"] - none["policy_loss"]) <= 1e-2 * max(abs(none["policy_loss"]), 1e-2), runs
    assert abs(full["grad_norm"] - none["grad_norm"]) / none["grad_norm"] < 0.05, runs
