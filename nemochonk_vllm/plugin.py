"""vLLM general plugin entry point for NemoChonk (Mistral Large 5)."""

from __future__ import annotations

import os

from nemochonk_vllm.patches import VALIDATED_VLLM_BASE, patch_all


def register() -> None:
    if os.getenv("NEMOCHONK_VLLM_DISABLE") == "1":
        return
    patch_all()
    print(
        "NEMOCHONK_VLLM REGISTERED MistralLarge5ForCausalLM/"
        "MistralLarge5ForConditionalGeneration/MistralLarge5MTP "
        f"(vLLM base {VALIDATED_VLLM_BASE})",
        flush=True,
    )
