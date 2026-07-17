# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm import ModelRegistry


def register() -> None:
    import vllm._C  # noqa: F401

    models = {
        "MegaQwen3ForCausalLM": "megaqwen_vllm.model:MegaQwen3ForCausalLM",
        "MegaQwenV1ForCausalLM": "megaqwen_vllm.model:MegaQwenV1ForCausalLM",
        "MegaQwenV2ForCausalLM": "megaqwen_vllm.model:MegaQwenV2ForCausalLM",
    }
    supported_archs = ModelRegistry.get_supported_archs()
    for name, target in models.items():
        if name not in supported_archs:
            ModelRegistry.register_model(name, target)
