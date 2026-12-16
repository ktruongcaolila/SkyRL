# Utils ported from Verl
# https://github.com/volcengine/verl/blob/e1603dc97f3c20c58feed1f5be34acd5c72a830c/verl/utils/megatron/optimizer.py#L4
# The original copyright is reproduced below:

# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.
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
from typing import Optional, Union

import torch
from megatron.core.optimizer import OptimizerConfig, get_standard_config_overrides
from megatron.core.optimizer import (
    get_megatron_optimizer as get_megatron_optimizer_native,
)
from megatron.core.optimizer.optimizer_config import ParamKey, ParamWithNamePredicate
from megatron.core.optimizer_param_scheduler import (
    OptimizerParamScheduler,
    ParamGroupOverride,
)
from omegaconf import DictConfig
from transformers import SchedulerType

from skyrl.backends.skyrl_train.distributed.megatron.optimizer_dtype import (
    coerce_optimizer_dtype_kwargs,
)
from skyrl.backends.skyrl_train.distributed.megatron.optimizer_offload_to_disk import (
    build_optimizer_offloaded_to_disk,
)
from skyrl.backends.skyrl_train.mtp.grad_clip import is_mtp_param_name
from skyrl.train.config import OptimizerConfig as SkyRLOptimizerConfig
from skyrl.train.config.config import MegatronOptimizerOffloadToDiskConfig


def init_megatron_optim_config(
    optim_config: Union[SkyRLOptimizerConfig, DictConfig], optimizer_config_kwargs: dict
) -> OptimizerConfig:
    # The Tinker server rewrites lr/betas/eps/weight_decay and the per-step clip before every
    # step (set_optimizer_hparams in the workers), so whatever this bakes in is only what runs
    # until the first AdamParams-bearing optim_step arrives.
    adam_betas = getattr(optim_config, "adam_betas", (0.9, 0.999))
    optim_args = {
        "optimizer": getattr(optim_config, "optimizer", "adam"),
        "lr": getattr(optim_config, "lr", 1e-6),
        "min_lr": getattr(optim_config, "min_lr", 0.0),
        "clip_grad": getattr(optim_config, "max_grad_norm", 1.0),
        "weight_decay": getattr(optim_config, "weight_decay", 1e-2),
        "adam_beta1": float(adam_betas[0]),
        "adam_beta2": float(adam_betas[1]),
        "bf16": True,
        "params_dtype": torch.bfloat16,
        "use_distributed_optimizer": True,
    }
    # YAML dtype overrides arrive as strings; Megatron expects torch.dtype.
    optim_args.update(coerce_optimizer_dtype_kwargs(optimizer_config_kwargs))

    config = OptimizerConfig(**optim_args)
    return config


def mtp_lr_config_overrides(config: OptimizerConfig, mtp_lr: float) -> dict:
    """Megatron's standard per-parameter overrides, plus an own learning rate for the MTP heads.

    The heads' group runs the policy's schedule between ``mtp_lr`` and a ``min_lr`` at the policy's
    ``min_lr / lr`` ratio. Matched by name (``is_mtp_param_name``), like the heads' separate grad clip.
    The ``skyrl_mtp_heads`` key tags the heads' groups for ``mtp_heads_lr``: Megatron copies an override's
    keys into the param group, and the ``max_lr`` alone can match other groups (the policy's lr, ``decoupled_lr``).
    """
    overrides = get_standard_config_overrides(config)
    heads = ParamKey(
        with_name_predicate=ParamWithNamePredicate(name="mtp_heads", fn=lambda param, name: is_mtp_param_name(name))
    )
    min_lr = mtp_lr * config.min_lr / config.lr if config.lr else 0.0
    overrides[heads] = ParamGroupOverride(max_lr=mtp_lr, min_lr=min_lr, skyrl_mtp_heads=True)
    return overrides


def mtp_heads_lr(optimizer, mtp_lr: Optional[float]) -> float:
    """The MTP heads' current learning rate: their own groups' (found by the ``skyrl_mtp_heads`` tag their override
    sets) when ``mtp_lr`` is set, else the policy's ``param_groups[0]``, which then holds them. Megatron aligns the
    param groups across ranks, so a rank without heads (a PP stage without the MTP layer) still has their groups,
    empty, tagged and scheduled. The heads can span several groups (weight decay, expert parallel), all on one
    schedule."""
    groups = optimizer.param_groups
    if mtp_lr is None:
        return groups[0]["lr"]
    heads = [g["lr"] for g in groups if g.get("skyrl_mtp_heads")]
    assert heads, f"no optimizer param group has the MTP heads' skyrl_mtp_heads tag (trainer.mtp.lr={mtp_lr})"
    return heads[0]


class MTPHeadWarmupParamScheduler(OptimizerParamScheduler):
    """Megatron's scheduler, plus a linear lr warmup of the MTP heads' own param groups: over their first
    ``mtp_lr_warmup_steps`` steps (``trainer.mtp.lr_warmup_steps``), step ``n`` sets the heads' lr to
    ``mtp_max_lr * n / mtp_lr_warmup_steps`` (``trainer.mtp.lr``); after it, they follow the policy's schedule.
    Resumes continue the warmup from ``num_steps``."""

    def __init__(self, optimizer, *args, mtp_max_lr: Optional[float] = None, mtp_lr_warmup_steps: int = 0, **kwargs):
        # Set before the base __init__ calls step(0). Positions: a checkpoint load replaces the group dicts.
        self.mtp_max_lr = mtp_max_lr
        self.mtp_lr_warmup_steps = mtp_lr_warmup_steps
        self.mtp_groups = [i for i, g in enumerate(optimizer.param_groups) if g.get("skyrl_mtp_heads")]
        if mtp_lr_warmup_steps:
            assert mtp_max_lr is not None and self.mtp_groups, "trainer.mtp.lr_warmup_steps needs trainer.mtp.lr"
        super().__init__(optimizer, *args, **kwargs)

    def step(self, increment: int) -> None:
        super().step(increment)
        if self.num_steps < self.mtp_lr_warmup_steps:
            # Set from the target max lr, not by scaling the lr the base scheduler just set: the result does not
            # depend on that lr (the policy's own warmup or decay), and a repeated step cannot compound it.
            lr = self.mtp_max_lr * self.num_steps / self.mtp_lr_warmup_steps
            for i in self.mtp_groups:
                group = self.optimizer.param_groups[i]
                # As the base step: a tensor lr is filled in place (optimizers may hold a reference to it).
                if isinstance(group.get("lr"), torch.Tensor):
                    group["lr"].fill_(lr)
                else:
                    group["lr"] = lr


def get_megatron_optimizer(
    model,
    config: OptimizerConfig,
    offload_to_disk: Optional[MegatronOptimizerOffloadToDiskConfig] = None,
    mtp_lr: Optional[float] = None,
):
    """Build Megatron's optimizer; with ``offload_to_disk`` its state lives on node-local disk, and ``mtp_lr`` gives
    the MTP heads their own learning rate."""
    if offload_to_disk is not None:
        # The disk-offloaded optimizer builds Megatron's standard param groups, without the heads' own group.
        if mtp_lr is not None:
            raise ValueError("optimizer_offload_to_disk does not support trainer.mtp.lr")
        return build_optimizer_offloaded_to_disk(model, config, offload_to_disk)
    # Only an own MTP-head lr adds overrides; otherwise Megatron applies its standard ones itself.
    native_kwargs = {} if mtp_lr is None else {"config_overrides": mtp_lr_config_overrides(config, mtp_lr)}
    return get_megatron_optimizer_native(config=config, model_chunks=model, **native_kwargs)


# ``optimizer_config.scheduler`` (a ``transformers.SchedulerType``) -> Megatron ``lr_decay_style``.
# TODO(kevin85421): Support other schedules (e.g. linear, inverse_sqrt, WSD, min_lr). transformers and Megatron
# differ in naming and warmup behaviour, so the config API needs careful design first.
_MEGATRON_LR_DECAY_STYLES = {
    SchedulerType.CONSTANT_WITH_WARMUP.value: "constant",
    SchedulerType.COSINE.value: "cosine",
}


def _megatron_lr_decay_style(scheduler: str) -> str:
    if scheduler not in _MEGATRON_LR_DECAY_STYLES:
        raise ValueError(
            f"optimizer_config.scheduler={scheduler!r} is not supported by the Megatron backend; "
            f"supported: {sorted(_MEGATRON_LR_DECAY_STYLES)}"
        )
    return _MEGATRON_LR_DECAY_STYLES[scheduler]


def get_megatron_optimizer_param_scheduler(
    optimizer,
    config: Union[SkyRLOptimizerConfig, DictConfig],
    num_training_steps: int = 1e9,  # default to a large number for constant lr/wd
    mtp_max_lr: Optional[float] = None,
    mtp_lr_warmup_steps: int = 0,
):
    """
    Get the optimizer parameter scheduler for Megatron: ``MTPHeadWarmupParamScheduler`` when the MTP heads warm up
    (``mtp_lr_warmup_steps > 0``), otherwise Megatron's ``OptimizerParamScheduler``.
    """
    scheduler = getattr(config, "scheduler", "constant_with_warmup")
    lr_decay_style = _megatron_lr_decay_style(scheduler)
    if num_training_steps is None:
        # The trainer passes None when it cannot count the run's steps (e.g. SFT by epochs).
        if lr_decay_style != "constant":
            raise ValueError(
                f"optimizer_config.scheduler={scheduler!r} decays over the run's training steps, "
                "but the number of training steps is unknown; set it (e.g. num_steps / max_training_steps)"
            )
        num_training_steps = 1e9

    lr_decay_steps = getattr(config, "lr_decay_steps", None)
    if lr_decay_steps is None:
        lr_decay_steps = num_training_steps
    lr_warmup_steps = config.num_warmup_steps
    if getattr(config, "lr_warmup_steps_ratio", None) is not None and (
        getattr(config, "lr_warmup_steps", None) is None or getattr(config, "lr_warmup_steps", None) <= 0
    ):
        lr_warmup_steps = int(config.lr_warmup_steps_ratio * lr_decay_steps)
    if lr_warmup_steps >= lr_decay_steps:
        raise ValueError(
            f"optimizer_config.num_warmup_steps ({lr_warmup_steps}) must be less than the number of "
            f"training steps the learning rate decays over ({lr_decay_steps})"
        )

    if mtp_lr_warmup_steps:
        scheduler_cls = MTPHeadWarmupParamScheduler
        mtp_kwargs = dict(mtp_max_lr=mtp_max_lr, mtp_lr_warmup_steps=mtp_lr_warmup_steps)
    else:
        scheduler_cls, mtp_kwargs = OptimizerParamScheduler, {}
    opt_param_scheduler = scheduler_cls(
        optimizer,
        **mtp_kwargs,
        init_lr=getattr(config, "lr_warmup_init", 0.0),
        max_lr=getattr(config, "lr", 1e-6),
        min_lr=getattr(config, "min_lr", 0.0),
        lr_warmup_steps=lr_warmup_steps,
        lr_decay_steps=lr_decay_steps,
        lr_decay_style=lr_decay_style,
        start_wd=config.weight_decay,
        end_wd=config.weight_decay,
        wd_incr_steps=num_training_steps,
        wd_incr_style="constant",
        use_checkpoint_opt_param_scheduler=False,
        override_opt_param_scheduler=True,
        wsd_decay_steps=None,
        lr_wsd_decay_style="exponential",
    )

    return opt_param_scheduler


def get_megatron_last_lr(optimizer):
    """
    Get the last learning rate from the optimizer parameter scheduler.
    """
    return optimizer.param_groups[0]["lr"]
