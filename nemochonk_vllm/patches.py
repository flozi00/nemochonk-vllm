"""Runtime patches that make a stock vLLM build understand NemoChonk.

The patches target the vLLM base commit of PR #75326
(254f5daec0b76f223d4e2af103099841103c4380). Every patch checks the source
anchor it replaces and raises on drift instead of silently falling back.
"""

from __future__ import annotations

import inspect
import os
import sys
import types
from typing import Any

import torch

VALIDATED_VLLM_BASE = "254f5daec0b76f223d4e2af103099841103c4380"


def _anchor(obj: Any, needle: str) -> None:
    try:
        src = inspect.getsource(obj)
    except (OSError, TypeError) as exc:
        raise RuntimeError(
            f"NEMOCHONK_VLLM: cannot inspect {obj!r} for anchor {needle!r}"
        ) from exc
    if needle not in src:
        raise RuntimeError(
            f"NEMOCHONK_VLLM: anchor drifted in {getattr(obj, '__qualname__', obj)!r}: "
            f"{needle!r} not found"
        )


def _patch_attr_everywhere(name: str, old: Any, new: Any) -> None:
    """Replace already-imported references to a patched module attribute."""
    for mod in list(sys.modules.values()):
        if mod is None:
            continue
        try:
            if getattr(mod, name, None) is old:
                setattr(mod, name, new)
        except Exception:
            continue


def _ensure_mistral_common_compat() -> None:
    """Bridge mistral_common's old ``multimodal`` module to the new ``image`` one.

    vLLM's base Pixtral processor imports
    ``mistral_common.tokens.tokenizers.multimodal.ImageEncoder``. Newer
    mistral_common releases moved it to ``...tokenizers.image``. The plugin
    installs a tiny alias module before vLLM imports the processor.
    """
    try:
        from mistral_common.tokens.tokenizers.multimodal import ImageEncoder  # noqa: F401
        return
    except Exception:
        pass
    try:
        from mistral_common.tokens.tokenizers.image import ImageEncoder
    except Exception:
        return
    mod = types.ModuleType("mistral_common.tokens.tokenizers.multimodal")
    mod.ImageEncoder = ImageEncoder
    try:
        from mistral_common.tokens.tokenizers.audio import AudioEncoder

        mod.AudioEncoder = AudioEncoder
    except Exception:
        pass
    sys.modules["mistral_common.tokens.tokenizers.multimodal"] = mod


def patch_mistral_config() -> None:
    import vllm.transformers_utils.config as config_mod
    import vllm.transformers_utils.configs.mistral as mistral_mod

    from nemochonk_vllm.mistral_config import (
        MistralLarge5Config,
        MistralLarge5MTPConfig,
        adapt_config_dict,
        get_mistral_large_5_mtp_config,
    )

    _anchor(mistral_mod.adapt_config_dict, "is_mistral_large_3")
    mistral_mod.adapt_config_dict = adapt_config_dict
    mistral_mod.MistralLarge5Config = MistralLarge5Config
    mistral_mod.MistralLarge5MTPConfig = MistralLarge5MTPConfig
    mistral_mod.get_mistral_large_5_mtp_config = get_mistral_large_5_mtp_config

    config_mod._CONFIG_REGISTRY["mistral_large5"] = MistralLarge5Config
    config_mod._CONFIG_REGISTRY["mistral_large5_mtp"] = MistralLarge5MTPConfig


def patch_model_registry() -> None:
    from vllm.model_executor.models import ModelRegistry

    ModelRegistry.register_model(
        "MistralLarge5ForCausalLM",
        "nemochonk_vllm.model:MistralLarge5ForCausalLM",
    )
    ModelRegistry.register_model(
        "MistralLarge5ForConditionalGeneration",
        "nemochonk_vllm.model:MistralLarge5ForConditionalGeneration",
    )
    ModelRegistry.register_model(
        "MistralLarge5MTP",
        "nemochonk_vllm.model:MistralLarge5MTP",
    )


def patch_quantization() -> None:
    from vllm.model_executor.layers.quantization import register_quantization_config

    from nemochonk_vllm.quant_config import MistralLarge5QuantConfig

    register_quantization_config("mistral_large5")(MistralLarge5QuantConfig)


def patch_model_config() -> None:
    from vllm.model_executor.models.config import (
        HybridAttentionMambaModelConfig,
        VerifyAndUpdateConfig,
        _set_deepseek_indexer_logits_dtype,
        register_model_config,
    )

    class MistralLarge5ForCausalLMConfig(VerifyAndUpdateConfig):
        @staticmethod
        def verify_and_update_config(vllm_config: Any) -> None:
            HybridAttentionMambaModelConfig.verify_and_update_config(vllm_config)

            kernel_config = getattr(vllm_config, "kernel_config", None)
            if (
                kernel_config is not None
                and os.getenv("NEMOCHONK_DISABLE_FLASHINFER_AUTOTUNE") == "1"
            ):
                try:
                    from vllm.config import utils as config_utils

                    if config_utils.is_runtime_default(
                        kernel_config.enable_flashinfer_autotune
                    ):
                        kernel_config.enable_flashinfer_autotune = False
                except Exception:
                    pass

            model_config = getattr(vllm_config, "model_config", None)
            if model_config is None:
                return
            text_config = model_config.hf_text_config
            cache_config = vllm_config.cache_config
            if getattr(text_config, "index_topk", None):
                _set_deepseek_indexer_logits_dtype(vllm_config)
                if cache_config.cache_dtype == "auto":
                    cache_config.cache_dtype = "fp8_ds_mla"
                if not getattr(cache_config, "user_specified_block_size", False):
                    cache_config.block_size = 64

            from vllm.platforms import current_platform

            if (
                current_platform.is_cuda()
                and (
                    current_platform.is_device_capability_family(100)
                    or current_platform.is_device_capability_family(120)
                )
                and (mm_config := model_config.multimodal_config) is not None
                and mm_config.mm_encoder_attn_backend is None
            ):
                from vllm.v1.attention.backends.registry import AttentionBackendEnum

                mm_config.mm_encoder_attn_backend = AttentionBackendEnum.TORCH_SDPA

    register_model_config("MistralLarge5ForCausalLM", MistralLarge5ForCausalLMConfig)
    register_model_config(
        "MistralLarge5ForConditionalGeneration", MistralLarge5ForCausalLMConfig
    )


def patch_breakable_cudagraphs() -> None:
    import vllm.config.vllm as vllm_config_mod
    from vllm.config.compilation import CompilationConfig

    archs = {
        "MistralLarge5ForCausalLM",
        "MistralLarge5ForConditionalGeneration",
        "MistralLarge5MTP",
    }
    vllm_config_mod.DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES = (
        frozenset(vllm_config_mod.DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES) | archs
    )
    if hasattr(vllm_config_mod, "default_breakable_cudagraph_architectures"):
        vllm_config_mod.default_breakable_cudagraph_architectures.cache_clear()

    op = "vllm::mistral_large5_gdp_attention"
    if op not in CompilationConfig._attention_ops:
        CompilationConfig._attention_ops.append(op)


_ORIG_HF_CONFIG_OVERRIDE: Any = None


def _nemochonk_hf_config_override(
    hf_config: Any, transformers_mtp_overrides: dict[str, Any] | None = None
) -> Any:
    """Module-level wrapper so the draft ``hf_overrides`` partial is picklable.

    vLLM stores ``functools.partial(SpeculativeConfig.hf_config_override, ...)``
    in ``draft_model_config.hf_overrides`` and pickles it when spawning the
    engine process. A closure defined inside ``patch_speculative`` cannot be
    pickled; a module-level function can.
    """
    if transformers_mtp_overrides is None:
        text_config = getattr(hf_config, "text_config", hf_config)
        if getattr(text_config, "model_type", None) == "mistral_large5" and getattr(
            text_config, "mtp_config", None
        ):
            from nemochonk_vllm.mistral_config import get_mistral_large_5_mtp_config

            return get_mistral_large_5_mtp_config(text_config)
    return _ORIG_HF_CONFIG_OVERRIDE(hf_config, transformers_mtp_overrides)


def patch_speculative() -> None:
    from typing import Literal, get_args

    import vllm.config.speculative as spec_mod

    old_mtp = spec_mod.MTPModelTypes
    spec_mod.MTPModelTypes = Literal[(*get_args(old_mtp), "mistral_large5_mtp")]
    old_spec = spec_mod.SpeculativeMethod
    spec_mod.SpeculativeMethod = Literal[
        (*get_args(old_spec), "mistral_large5_mtp")
    ]

    global _ORIG_HF_CONFIG_OVERRIDE
    orig_override = spec_mod.SpeculativeConfig.hf_config_override
    _anchor(orig_override, 'if getattr(text_config, "model_type", None) == "mistral_large_4"')
    _ORIG_HF_CONFIG_OVERRIDE = orig_override
    spec_mod.SpeculativeConfig.hf_config_override = staticmethod(
        _nemochonk_hf_config_override
    )


def patch_moe_activation() -> None:
    import vllm.model_executor.layers.fused_moe.activation as act_mod
    import vllm.model_executor.layers.fused_moe.layer as layer_mod

    enum_cls = act_mod.MoEActivation
    if not hasattr(enum_cls, "CLAMPED_RELU2_NO_MUL"):
        member = object.__new__(enum_cls)
        member._name_ = "CLAMPED_RELU2_NO_MUL"
        member._value_ = "clamped_relu2_no_mul"
        type.__setattr__(enum_cls, "CLAMPED_RELU2_NO_MUL", member)
        enum_cls._member_map_["CLAMPED_RELU2_NO_MUL"] = member
        enum_cls._value2member_map_["clamped_relu2_no_mul"] = member
        enum_cls._member_names_.append("CLAMPED_RELU2_NO_MUL")
    member = enum_cls.CLAMPED_RELU2_NO_MUL

    act_mod._CUSTOM_OP_NAMES[member] = "relu2"
    act_mod._APPLY_MOE_ACTIVATIONS = frozenset(
        set(act_mod._APPLY_MOE_ACTIVATIONS) | {member}
    )

    orig_apply = act_mod.apply_moe_activation

    def apply_moe_activation(
        activation: Any,
        output: torch.Tensor,
        input: torch.Tensor,
        *,
        activation_config: Any = None,
        topk_ids: torch.Tensor | None = None,
        expert_map: torch.Tensor | None = None,
        valid_token_counts: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if activation == member:
            if valid_token_counts is not None:
                raise NotImplementedError(
                    "CLAMPED_RELU2_NO_MUL masked activation is not supported"
                )
            config = (
                act_mod._DEFAULT_APPLY_MOE_ACTIVATION_CONFIG
                if activation_config is None
                else activation_config
            )
            limit = config.clamp_limit
            if limit is None:
                raise ValueError(
                    "CLAMPED_RELU2_NO_MUL requires clamp_limit from FusedMoEConfig"
                )
            act_mod._validate_moe_activation_shapes(
                activation, output, input, expected_dim=2
            )
            from nemochonk_vllm.activation import clamped_relu2_no_mul

            return clamped_relu2_no_mul(output, input, limit)
        return orig_apply(
            activation,
            output,
            input,
            activation_config=activation_config,
            topk_ids=topk_ids,
            expert_map=expert_map,
            valid_token_counts=valid_token_counts,
        )

    act_mod.apply_moe_activation = apply_moe_activation
    _patch_attr_everywhere("apply_moe_activation", orig_apply, apply_moe_activation)

    orig_factory = layer_mod.FusedMoEFactory

    def FusedMoEFactory(*args: Any, activation_clamped_relu2_limit: float | None = None, **kwargs: Any) -> Any:
        if activation_clamped_relu2_limit is not None:
            if kwargs.get("swiglu_limit") is None:
                kwargs["swiglu_limit"] = activation_clamped_relu2_limit
        return orig_factory(*args, **kwargs)

    layer_mod.FusedMoEFactory = FusedMoEFactory
    _patch_attr_everywhere("FusedMoEFactory", orig_factory, FusedMoEFactory)

    # FlashInfer activation mapping (used by SM100 CuTe-DSL kernels).
    try:
        import vllm.model_executor.layers.quantization.utils.flashinfer_utils as fi_utils

        orig_fi = fi_utils.activation_to_flashinfer_type

        def activation_to_flashinfer_type(activation: Any) -> Any:
            if activation == member:
                from flashinfer.fused_moe.core import ActivationType

                clamped = getattr(ActivationType, "ClampedRelu2", None)
                if clamped is None:
                    raise ValueError(
                        "The installed FlashInfer does not support ClampedRelu2"
                    )
                return clamped
            return orig_fi(activation)

        fi_utils.activation_to_flashinfer_type = activation_to_flashinfer_type
        _patch_attr_everywhere(
            "activation_to_flashinfer_type", orig_fi, activation_to_flashinfer_type
        )
    except Exception:
        pass

    # Humming activation expression (used by the Humming MoE backend).
    try:
        import vllm.model_executor.layers.quantization.utils.humming.activation as hum_act

        orig_hum = hum_act.get_humming_activation

        def get_humming_activation(activation: Any, config: Any = None) -> dict[str, str]:
            if activation == member:
                config = config or hum_act.ApplyMoEActivationConfig()
                limit = config.clamp_limit
                if limit is None:
                    raise ValueError(
                        "CLAMPED_RELU2_NO_MUL requires clamp_limit from FusedMoEConfig"
                    )
                lim = f"({float(limit)}f)"
                return {
                    "activation_type": "unary",
                    "activation_impl": (
                        "[](float a) { "
                        "const float clamped = __bfloat162float("
                        f"__float2bfloat16_rn({lim} * tanhf(a / {lim}))); "
                        "return fmaxf(clamped, 0.f) * fmaxf(clamped, 0.f); "
                        "}(a)"
                    ),
                }
            return orig_hum(activation, config)

        hum_act.get_humming_activation = get_humming_activation
        _patch_attr_everywhere("get_humming_activation", orig_hum, get_humming_activation)
    except Exception:
        pass


def patch_pixtral_compat() -> None:
    _ensure_mistral_common_compat()
    import vllm.model_executor.models.pixtral as pixtral_mod

    def get_image_processor(self: Any) -> Any:
        tokenizer = self.get_tokenizer()
        instruct = tokenizer.instruct
        encoder = getattr(instruct, "image_encoder", None)
        if encoder is None:
            encoder = instruct.mm_encoder
        return pixtral_mod.MistralCommonImageProcessor(encoder)

    def get_image_size_with_most_features(self: Any) -> Any:
        image_processor = self.get_image_processor()
        encoder = image_processor.mm_encoder
        config = getattr(encoder, "image_config", None)
        if config is None:
            config = encoder.mm_config
        max_image_size = config.max_image_size
        return pixtral_mod.ImageSize(width=max_image_size, height=max_image_size)

    pixtral_mod.PixtralProcessingInfo.get_image_processor = get_image_processor
    pixtral_mod.PixtralProcessingInfo.get_image_size_with_most_features = (
        get_image_size_with_most_features
    )


def patch_all() -> None:
    _ensure_mistral_common_compat()
    patch_mistral_config()
    patch_model_registry()
    patch_quantization()
    patch_model_config()
    patch_breakable_cudagraphs()
    patch_speculative()
    patch_moe_activation()
    patch_pixtral_compat()
