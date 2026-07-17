# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Iterable

import torch

from vllm.config import VllmConfig
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM
from vllm.sequence import IntermediateTensors

from .ops import MegaQwenBody
from .ops_v2 import QwenMegakernelBody


class _BaseMegaQwenForCausalLM(Qwen3ForCausalLM):
    """Qwen3-0.6B wrapper that uses MegaQwen for the model body.

    This proof-of-concept intentionally supports only BF16, TP=1, eager,
    single-sequence decode with MegaQwen's private contiguous KV cache.
    vLLM's inherited LM head and sampler remain in use.
    """

    body_cls = MegaQwenBody
    label = "MegaQwen"

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self._mega_body: MegaQwenBody | QwenMegakernelBody | None = None
        self._validate_megaqwen_config()

    def _validate_megaqwen_config(self) -> None:
        config = self.config
        if get_tensor_model_parallel_world_size() != 1:
            raise RuntimeError(f"{self.label} proof-of-concept requires TP=1")
        if self.quant_config is not None:
            raise RuntimeError(
                f"{self.label} proof-of-concept does not support quantization"
            )

        expected = {
            "hidden_size": 1024,
            "intermediate_size": 3072,
            "num_hidden_layers": 28,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
        }
        for name, value in expected.items():
            if getattr(config, name) != value:
                raise RuntimeError(
                    f"{self.label} proof-of-concept only supports Qwen3-0.6B; "
                    f"expected {name}={value}, got {getattr(config, name)}"
                )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loaded = super().load_weights(weights)
        self._mega_body = self.body_cls.from_vllm_qwen3(self)
        return loaded

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        if intermediate_tensors is not None or inputs_embeds is not None:
            raise RuntimeError(
                f"{self.label} proof-of-concept does not support pipeline "
                "intermediate tensors or input embeddings"
            )
        if input_ids is None:
            raise RuntimeError(f"{self.label} proof-of-concept requires input_ids")
        if self._mega_body is None:
            self._mega_body = self.body_cls.from_vllm_qwen3(self)
        return self._mega_body.forward(input_ids, positions)


class MegaQwenV1ForCausalLM(_BaseMegaQwenForCausalLM):
    body_cls = MegaQwenBody
    label = "MegaQwen v1"


class MegaQwenV2ForCausalLM(_BaseMegaQwenForCausalLM):
    body_cls = QwenMegakernelBody
    label = "MegaQwen v2"


class MegaQwen3ForCausalLM(MegaQwenV1ForCausalLM):
    """Backward-compatible alias for the original v1 adapter."""
