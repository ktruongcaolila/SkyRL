"""CPU unit tests for the MTP config knobs.

uv run --isolated --extra dev pytest tests/train/test_mtp_config.py
"""

import re

import pytest
from loguru import logger
from omegaconf import OmegaConf

from skyrl.train.config import (
    InferenceEngineConfig,
    MegatronConfig,
    MTPConfig,
    SkyRLTrainConfig,
    get_config_as_yaml_str,
)
from skyrl.train.config.config import MTPLossType, build_nested_dataclass
from skyrl.train.utils.utils import (
    _apply_mtp_config,
    _validate_draft_weight_sync_cfg,
    validate_cfg,
    validate_megatron_cfg,
)
from tests.train.util import example_dummy_config


def test_megatron_config_mtp_defaults():
    cfg = MegatronConfig()
    # None => honor the model's own num_nextn_predict_layers (no SkyRL override).
    assert cfg.mtp_num_layers is None
    # Decoupled draft-training defaults. The decoupling itself is unconditional (no knob): the draft
    # loss trains only the MTP-head parameters -- trunk, teacher, output projection and the MTP
    # block's re-embedding are all detached (see mtp/hidden_capture.py, mtp/adapter.py).
    assert cfg.mtp_loss_weight == 0.1
    assert cfg.mtp_loss_topk is None


def test_megatron_config_mtp_overrides_parse():
    cfg = build_nested_dataclass(MegatronConfig, {"mtp_num_layers": 2, "mtp_loss_weight": 0.3, "mtp_loss_topk": 64})
    assert cfg.mtp_num_layers == 2
    assert cfg.mtp_loss_weight == 0.3
    assert cfg.mtp_loss_topk == 64


def test_megatron_config_mtp_force_disable():
    # An explicit 0 is how a user force-disables MTP even on an MTP-capable model.
    cfg = build_nested_dataclass(MegatronConfig, {"mtp_num_layers": 0})
    assert cfg.mtp_num_layers == 0


def test_inference_engine_speculative_config_default_none():
    cfg = InferenceEngineConfig()
    assert cfg.speculative_config is None


def test_inference_engine_speculative_config_parses_mtp_dict():
    spec = {"method": "mtp", "num_speculative_tokens": 1}
    cfg = build_nested_dataclass(InferenceEngineConfig, {"speculative_config": spec})
    assert cfg.speculative_config == spec


def test_mtp_config_defaults():
    cfg = MTPConfig()
    assert cfg.enabled is False
    assert cfg.num_speculative_tokens == 1
    assert cfg.loss_weight == 0.1


def test_apply_mtp_config_enabled_propagates_to_training_and_inference():
    cfg = SkyRLTrainConfig()
    cfg.trainer.mtp.enabled = True
    cfg.trainer.mtp.num_speculative_tokens = 2
    cfg.trainer.mtp.loss_weight = 0.25
    _apply_mtp_config(cfg)
    # Draft depth is inference-only: the trained head count stays None (=> the bridge infers it
    # from the checkpoint), so num_speculative_tokens > 1 reuses the single head autoregressively
    # in vLLM instead of force-building extra randomly-initialized Megatron heads.
    assert cfg.trainer.policy.megatron_config.mtp_num_layers is None
    assert cfg.trainer.policy.megatron_config.mtp_loss_weight == 0.25
    assert cfg.generator.inference_engine.speculative_config == {
        "method": "mtp",
        "num_speculative_tokens": 2,
    }


def test_apply_mtp_config_keeps_explicit_head_override():
    # A user can still pin the trained head count (e.g. force-build fresh heads on a model that
    # ships without them); the draft depth stays independent.
    cfg = SkyRLTrainConfig()
    cfg.trainer.mtp.enabled = True
    cfg.trainer.mtp.num_speculative_tokens = 3
    cfg.trainer.policy.megatron_config.mtp_num_layers = 1
    _apply_mtp_config(cfg)
    assert cfg.trainer.policy.megatron_config.mtp_num_layers == 1
    assert cfg.generator.inference_engine.speculative_config["num_speculative_tokens"] == 3


def test_apply_mtp_config_rejects_enabled_with_zero_heads():
    # mtp_num_layers=0 means "force-disable MTP" — contradicts trainer.mtp.enabled=true.

    cfg = SkyRLTrainConfig()
    cfg.trainer.mtp.enabled = True
    cfg.trainer.policy.megatron_config.mtp_num_layers = 0
    with pytest.raises(ValueError, match="mtp_num_layers=0"):
        _apply_mtp_config(cfg)


def test_apply_mtp_config_disabled_force_disables_heads():
    cfg = SkyRLTrainConfig()
    _apply_mtp_config(cfg)
    assert cfg.trainer.policy.megatron_config.mtp_num_layers == 0
    assert cfg.generator.inference_engine.speculative_config is None


def test_apply_mtp_config_does_not_clobber_explicit_speculative_config():
    cfg = SkyRLTrainConfig()
    cfg.trainer.mtp.enabled = True
    cfg.generator.inference_engine.speculative_config = {"method": "mtp", "num_speculative_tokens": 5}
    _apply_mtp_config(cfg)
    assert cfg.generator.inference_engine.speculative_config["num_speculative_tokens"] == 5


def _spec_cfg(strategy="megatron", weight_sync_backend="nccl", colocate_all=False):
    cfg = SkyRLTrainConfig()
    cfg.trainer.strategy = strategy
    cfg.trainer.mtp.enabled = True
    cfg.trainer.placement.colocate_all = colocate_all
    cfg.generator.inference_engine.weight_sync_backend = weight_sync_backend
    _apply_mtp_config(cfg)
    assert cfg.generator.inference_engine.speculative_config["method"] == "mtp"
    return cfg


@pytest.mark.parametrize(
    ("weight_sync_backend", "colocate_all"),
    [("nccl", False), ("nccl", True), ("delta", False), ("sharded_rdt", False), ("rdt", False)],
)
def test_draft_weight_sync_cfg_accepts_megatron_full_weight_backends(weight_sync_backend, colocate_all):
    _validate_draft_weight_sync_cfg(_spec_cfg(weight_sync_backend=weight_sync_backend, colocate_all=colocate_all))


def test_draft_weight_sync_cfg_noop_without_spec_decode():
    cfg = SkyRLTrainConfig()
    cfg.trainer.strategy = "fsdp"
    cfg.generator.inference_engine.weight_sync_backend = "sharded_rdt"
    _validate_draft_weight_sync_cfg(cfg)


def test_draft_weight_sync_cfg_rejects_fsdp():
    with pytest.raises(ValueError, match="requires trainer.strategy='megatron'"):
        _validate_draft_weight_sync_cfg(_spec_cfg(strategy="fsdp"))


def test_draft_weight_sync_cfg_rejects_fp8_weight_sync():
    cfg = _spec_cfg()
    cfg.generator.inference_engine.fp8_weight_sync_mode = "blockwise"
    with pytest.raises(ValueError, match="fp8_weight_sync_mode='blockwise'"):
        _validate_draft_weight_sync_cfg(cfg)


def test_draft_weight_sync_cfg_rejects_adapter_only_lora():
    from skyrl.train.config import SkyRLLoraConfig

    cfg = _spec_cfg()
    cfg.trainer.policy.model.lora = SkyRLLoraConfig(rank=16, alpha=16)
    cfg.trainer.policy.megatron_config.lora_config.merge_lora = False
    with pytest.raises(ValueError, match="full-weight sync"):
        _validate_draft_weight_sync_cfg(cfg)
    cfg.trainer.policy.megatron_config.lora_config.merge_lora = True
    _validate_draft_weight_sync_cfg(cfg)


def test_mtp_loss_type_defaults_to_hard_label_and_propagates():
    assert MTPConfig().loss_type == MegatronConfig().mtp_loss_type == MTPLossType.HARD_LABEL
    cfg = SkyRLTrainConfig()
    cfg.trainer.mtp.enabled = True
    cfg.trainer.mtp.loss_type = "distribution"
    _apply_mtp_config(cfg)
    assert cfg.trainer.policy.megatron_config.mtp_loss_type == "distribution"


def test_mtp_loss_type_parses_from_yaml_and_cli():
    # YAML and CLI overrides arrive as plain strings and stay strings, so these fields dump as plain YAML.
    yaml_cfg = OmegaConf.create("enabled: true\nloss_type: distribution")
    assert MTPConfig.from_dict_config(yaml_cfg).loss_type == MTPLossType.DISTRIBUTION
    cfg = SkyRLTrainConfig.from_cli_overrides(["trainer.mtp.enabled=true", "trainer.mtp.loss_type=distribution"])
    _apply_mtp_config(cfg)
    assert cfg.trainer.policy.megatron_config.mtp_loss_type == MTPLossType.DISTRIBUTION
    dumped = [line.strip() for line in get_config_as_yaml_str(cfg).splitlines()]
    assert "loss_type: distribution" in dumped and "mtp_loss_type: distribution" in dumped
    with pytest.raises(ValueError, match="trainer.mtp.loss_type must be one of"):
        SkyRLTrainConfig.from_cli_overrides(["trainer.mtp.loss_type=hard-label"])


def test_mtp_train_on_generations_only_defaults_to_true_and_propagates():
    assert MTPConfig().train_on_generations_only is MegatronConfig().mtp_train_on_generations_only is True
    cfg = SkyRLTrainConfig.from_cli_overrides(
        [
            "trainer.mtp.enabled=true",
            "trainer.mtp.loss_type=distribution",
            "trainer.mtp.train_on_generations_only=false",
        ]
    )
    _apply_mtp_config(cfg)
    assert cfg.trainer.policy.megatron_config.mtp_train_on_generations_only is False
    assert "train_on_generations_only: false" in [line.strip() for line in get_config_as_yaml_str(cfg).splitlines()]


def test_mtp_train_on_every_token_is_accepted_for_both_losses():
    """``false`` trains either loss on the prompt too, from YAML, the CLI or the dataclass; the distribution loss
    still needs MTP on."""
    assert not MTPConfig(loss_type="hard_label", train_on_generations_only=False).train_on_generations_only
    assert not MTPConfig.from_dict_config(
        OmegaConf.create("train_on_generations_only: false")
    ).train_on_generations_only
    cfg = SkyRLTrainConfig.from_cli_overrides(
        ["trainer.mtp.enabled=true", "trainer.mtp.train_on_generations_only=false"]
    )
    assert cfg.trainer.mtp.loss_type == "hard_label"
    _apply_mtp_config(cfg)
    assert cfg.trainer.policy.megatron_config.mtp_train_on_generations_only is False
    assert MTPConfig(enabled=True, loss_type="distribution", train_on_generations_only=False).enabled
    with pytest.raises(ValueError, match="trainer.mtp.loss_type='distribution' needs trainer.mtp.enabled=true"):
        MTPConfig(loss_type="distribution", train_on_generations_only=False)


def _mtp_config_from(source: str, **fields) -> MTPConfig:
    """``trainer.mtp`` built from ``fields`` through one config entry point: the dataclass, YAML or CLI overrides."""
    if source == "dataclass":
        return MTPConfig(**fields)
    values = {name: str(value).lower() for name, value in fields.items()}  # as written in YAML or on the CLI
    if source == "yaml":
        return MTPConfig.from_dict_config(OmegaConf.create("\n".join(f"{n}: {v}" for n, v in values.items()) or "{}"))
    return SkyRLTrainConfig.from_cli_overrides([f"trainer.mtp.{n}={v}" for n, v in values.items()]).trainer.mtp


_MTP_ENTRY_POINTS = ["dataclass", "yaml", "cli"]


@pytest.mark.parametrize("source", _MTP_ENTRY_POINTS)
@pytest.mark.parametrize("fields", [{"loss_type": "distribution"}, {"enabled": False, "loss_type": "distribution"}])
def test_mtp_config_rejects_distribution_loss_with_mtp_disabled(source, fields):
    with pytest.raises(ValueError, match=r"trainer.mtp.loss_type='distribution' needs trainer.mtp.enabled=true"):
        _mtp_config_from(source, **fields)


@pytest.mark.parametrize("source", _MTP_ENTRY_POINTS)
@pytest.mark.parametrize(
    ("fields", "loss_type"),
    [
        ({}, MTPLossType.HARD_LABEL),  # a config that never mentions MTP
        ({"enabled": False, "loss_type": "hard_label"}, MTPLossType.HARD_LABEL),
        ({"enabled": True, "loss_type": "hard_label"}, MTPLossType.HARD_LABEL),
        ({"enabled": True, "loss_type": "distribution"}, MTPLossType.DISTRIBUTION),
    ],
)
def test_mtp_config_accepts_loss_type(source, fields, loss_type):
    assert _mtp_config_from(source, **fields).loss_type == loss_type


def _validated_megatron_cfg():
    cfg = example_dummy_config()
    cfg.trainer.policy_mini_batch_size = cfg.trainer.train_batch_size
    cfg.trainer.critic_mini_batch_size = cfg.trainer.train_batch_size
    cfg.trainer.strategy = "megatron"
    cfg.generator.inference_engine.weight_sync_backend = "nccl"
    return cfg


@pytest.mark.parametrize(
    ("config", "field"),
    [
        ("mtp", "loss_type"),
        ("policy.megatron_config", "mtp_loss_type"),
    ],
)
def test_validate_cfg_rejects_distribution_loss_set_with_mtp_disabled(config, field):
    # Assigned after construction, so only validate_cfg sees it: MTPConfig.__post_init__ has run, and MegatronConfig
    # does not see trainer.mtp.
    cfg = _validated_megatron_cfg()
    owner = cfg.trainer
    for name in config.split("."):
        owner = getattr(owner, name)
    setattr(owner, field, "distribution")
    with pytest.raises(
        ValueError, match=re.escape(f"trainer.{config}.{field}='distribution' needs trainer.mtp.enabled")
    ):
        validate_cfg(cfg)


def test_apply_mtp_config_rejects_distribution_megatron_loss_type_from_cli_with_mtp_disabled():
    cfg = SkyRLTrainConfig.from_cli_overrides(["trainer.policy.megatron_config.mtp_loss_type=distribution"])
    with pytest.raises(ValueError, match="mtp_loss_type='distribution' needs trainer.mtp.enabled=true"):
        _apply_mtp_config(cfg)


@pytest.mark.parametrize(
    ("enabled", "loss_type"),
    [(False, MTPLossType.HARD_LABEL), (True, MTPLossType.HARD_LABEL), (True, MTPLossType.DISTRIBUTION)],
)
def test_validate_cfg_accepts_mtp_loss_type(enabled, loss_type):
    cfg = _validated_megatron_cfg()
    cfg.trainer.mtp.enabled = enabled
    cfg.trainer.mtp.loss_type = loss_type
    validate_cfg(cfg)
    assert cfg.trainer.policy.megatron_config.mtp_loss_type == loss_type


@pytest.mark.parametrize(
    ("enabled", "loss_type", "topk", "fused", "outcome"),
    [
        (True, "hard_label", 256, False, "raises"),
        (True, "hard_label", 256, True, "raises"),
        (True, "hard_label", None, False, None),
        (True, "distribution", 256, False, None),
        (True, "distribution", 256, True, "warns"),
        (False, "hard_label", 256, False, "warns"),
        (False, "hard_label", None, False, None),
    ],
)
def test_apply_mtp_config_topk(enabled, loss_type, topk, fused, outcome):
    # hard_label refuses a set mtp_loss_topk; the fused distribution loss and MTP off ignore it, with a warning.
    cfg = SkyRLTrainConfig()
    cfg.trainer.fused_lm_head_logprob = fused
    cfg.trainer.mtp.enabled = enabled
    cfg.trainer.mtp.loss_type = loss_type
    cfg.trainer.policy.megatron_config.mtp_loss_topk = topk
    if outcome == "raises":
        with pytest.raises(ValueError, match="mtp_loss_topk=256 has no effect"):
            _apply_mtp_config(cfg)
        return
    messages = []
    handler_id = logger.add(messages.append, level="WARNING")
    try:
        _apply_mtp_config(cfg)
    finally:
        logger.remove(handler_id)
    assert any("mtp_loss_topk is ignored" in m for m in messages) is (outcome == "warns")


def _megatron_mtp_cfg(loss_type, *, cp=1, pp=1, fused_lm_head=False, backend="triton"):
    cfg = SkyRLTrainConfig()
    cfg.trainer.strategy = "megatron"
    cfg.trainer.fused_lm_head_logprob = fused_lm_head
    cfg.trainer.fused_lm_head_logprob_backend = backend
    cfg.trainer.mtp.enabled = True
    cfg.trainer.mtp.loss_type = loss_type
    cfg.trainer.policy.megatron_config.context_parallel_size = cp
    cfg.trainer.policy.megatron_config.pipeline_model_parallel_size = pp
    cfg.generator.inference_engine.weight_sync_backend = "nccl"
    return cfg


@pytest.mark.parametrize(
    ("loss_type", "cp", "pp", "fused_lm_head"),
    [
        ("hard_label", 2, 1, False),
        ("hard_label", 1, 2, False),
        ("hard_label", 1, 1, True),
        ("hard_label", 2, 2, True),
        ("distribution", 1, 1, False),
        ("distribution", 2, 1, False),
        ("distribution", 1, 2, False),
        ("distribution", 2, 2, True),
    ],
)
def test_validate_megatron_cfg_accepts_supported_mtp_parallelism(loss_type, cp, pp, fused_lm_head):
    cfg = _megatron_mtp_cfg(loss_type, cp=cp, pp=pp, fused_lm_head=fused_lm_head)
    _apply_mtp_config(cfg)
    validate_megatron_cfg(cfg)


def test_validate_megatron_cfg_refuses_fused_distribution_mtp_on_the_torch_backend():
    cfg = _megatron_mtp_cfg(MTPLossType.DISTRIBUTION, fused_lm_head=True, backend="torch")
    with pytest.raises(ValueError, match="'distribution' with trainer.fused_lm_head_logprob=true needs"):
        validate_megatron_cfg(cfg)


def test_validate_megatron_cfg_refuses_hard_label_mtp_cp_without_packing():
    cfg = _megatron_mtp_cfg(MTPLossType.HARD_LABEL, cp=2)
    cfg.trainer.remove_microbatch_padding = False
    with pytest.raises(AssertionError, match="context parallel is only supported with remove_microbatch_padding"):
        validate_megatron_cfg(cfg)


def test_validate_cfg_accepts_hard_label_mtp_with_cp():
    # validate_cfg checks the Megatron config before _apply_mtp_config copies trainer.mtp.loss_type into it.
    cfg = example_dummy_config()
    cfg.trainer.policy_mini_batch_size = cfg.trainer.train_batch_size
    cfg.trainer.critic_mini_batch_size = cfg.trainer.train_batch_size
    cfg.trainer.strategy = "megatron"
    cfg.trainer.remove_microbatch_padding = True
    cfg.trainer.mtp.enabled = True
    cfg.trainer.mtp.loss_type = MTPLossType.HARD_LABEL
    cfg.trainer.policy.megatron_config.context_parallel_size = 2
    # CP=2 needs two policy GPUs; colocate_all pairs them with two rollout GPUs.
    cfg.trainer.placement.policy_num_gpus_per_node = 2
    cfg.generator.inference_engine.num_engines = 2
    cfg.generator.inference_engine.weight_sync_backend = "nccl"
    validate_cfg(cfg)
    assert cfg.trainer.policy.megatron_config.mtp_loss_type == MTPLossType.HARD_LABEL


def test_mtp_lr_validation():
    def apply(enabled, lr):
        cfg = SkyRLTrainConfig()
        cfg.trainer.mtp.enabled, cfg.trainer.mtp.lr = enabled, lr
        cfg.trainer.mtp.loss_type = "hard_label"
        messages = []
        handler_id = logger.add(messages.append, level="WARNING")
        try:
            _apply_mtp_config(cfg)
        finally:
            logger.remove(handler_id)
        return messages

    # MTP off: the lr is ignored, with a warning.
    assert any("ignored" in m for m in apply(False, 1e-5))
    # No lr: the heads train at the policy's, with a warning.
    assert any("policy's learning rate" in m for m in apply(True, None))
    assert not apply(True, 1e-5)
    # A non-positive lr is rejected when the config is built, whether or not MTP is enabled.
    for enabled in (True, False):
        with pytest.raises(ValueError, match="must be > 0"):
            MTPConfig(enabled=enabled, lr=0.0)


def test_mtp_lr_warmup_steps_needs_an_own_lr():
    cfg = SkyRLTrainConfig.from_cli_overrides(["trainer.mtp.lr=1e-4", "trainer.mtp.lr_warmup_steps=10"])
    assert cfg.trainer.mtp.lr_warmup_steps == 10
    for bad in (["trainer.mtp.lr_warmup_steps=10"], ["trainer.mtp.lr=1e-4", "trainer.mtp.lr_warmup_steps=-1"]):
        with pytest.raises(ValueError, match="trainer.mtp.lr_warmup_steps must be >= 0 and needs trainer.mtp.lr"):
            SkyRLTrainConfig.from_cli_overrides(bad)


def test_mtp_depth_attention_and_depth_loss_gamma():
    cfg = SkyRLTrainConfig.from_cli_overrides([])
    assert (cfg.trainer.mtp.depth_attention, cfg.trainer.mtp.depth_loss_gamma) == ("first_depth_kv", None)
    cfg = SkyRLTrainConfig.from_cli_overrides(
        ["trainer.mtp.depth_attention=unrolled", "trainer.mtp.depth_loss_gamma=2"]
    )
    assert (cfg.trainer.mtp.depth_attention, cfg.trainer.mtp.depth_loss_gamma) == ("unrolled", 2.0)
    with pytest.raises(ValueError, match="trainer.mtp.depth_attention must be one of"):
        SkyRLTrainConfig.from_cli_overrides(["trainer.mtp.depth_attention=chain"])
    with pytest.raises(ValueError, match="trainer.mtp.depth_loss_gamma must be > 0"):
        SkyRLTrainConfig.from_cli_overrides(["trainer.mtp.depth_loss_gamma=0"])
