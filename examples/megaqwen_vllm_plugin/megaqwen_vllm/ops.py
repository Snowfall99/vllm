# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch.utils.cpp_extension import load_inline

if TYPE_CHECKING:
    from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM


MEGAQWEN_PATH = Path(
    os.environ.get("MEGAQWEN_PATH", "/home/zixuan/dev/zixuan/MegaQwen")
)
HIDDEN_SIZE = 1024
INTERMEDIATE_SIZE = 3072
NUM_LAYERS = 28
NUM_Q_HEADS = 16
NUM_KV_HEADS = 8
HEAD_DIM = 128
Q_SIZE = NUM_Q_HEADS * HEAD_DIM
KV_SIZE = NUM_KV_HEADS * HEAD_DIM

_EXTENSION = None


def _ensure_build_path() -> None:
    python_bin = Path(sys.executable).parent
    os.environ["PATH"] = f"{python_bin}{os.pathsep}{os.environ.get('PATH', '')}"
    os.environ.setdefault(
        "TORCH_EXTENSIONS_DIR",
        str(Path("/tmp") / "megaqwen_vllm_torch_extensions"),
    )


def _load_megaqwen_decode_source() -> str:
    source_path = MEGAQWEN_PATH / "csrc" / "megakernel" / "fused_decode_ldg.cu"
    if not source_path.exists():
        raise FileNotFoundError(
            f"Could not find MegaQwen decode kernel at {source_path}. "
            "Set MEGAQWEN_PATH to the MegaQwen checkout."
        )

    source = source_path.read_text()
    launch_marker = "// " + "=" * 77 + "\n// Launch function"
    source = source[: source.index(launch_marker)]
    source = source.replace(
        "ldg_decode_kernel(\n"
        "    int input_token_id,\n",
        "ldg_decode_body_kernel(\n"
        "    const int* __restrict__ input_token_ids,\n"
        "    const int* __restrict__ positions,\n"
        "    int token_offset,\n",
        1,
    )
    source = source.replace(
        "    int position,\n"
        "    int cache_len,\n"
        "    int max_seq_len,\n",
        "    int max_seq_len,\n",
        1,
    )
    source = source.replace(
        "    cg::grid_group grid = cg::this_grid();\n"
        "    int block_id = blockIdx.x;\n"
        "    int num_blocks = gridDim.x;\n",
        "    cg::grid_group grid = cg::this_grid();\n"
        "    int block_id = blockIdx.x;\n"
        "    int num_blocks = gridDim.x;\n"
        "    int input_token_id = input_token_ids[token_offset];\n"
        "    int position = positions[token_offset];\n"
        "    int cache_len = position + 1;\n",
        1,
    )
    return source + _body_launcher_source()


def _body_launcher_source() -> str:
    return r"""

__global__ void maybe_reset_megaqwen_cache(
    const int* __restrict__ positions,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    int total_elements
) {
    if (positions[0] != 0) {
        return;
    }
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for (int i = idx; i < total_elements; i += stride) {
        k_cache[i] = __float2bfloat16(0.0f);
        v_cache[i] = __float2bfloat16(0.0f);
    }
}

__global__ void copy_final_hidden_bf16(
    const float* __restrict__ normalized,
    __nv_bfloat16* __restrict__ output,
    int token_offset
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    for (int i = idx; i < HIDDEN_SIZE; i += blockDim.x * gridDim.x) {
        output[token_offset * HIDDEN_SIZE + i] = __float2bfloat16(normalized[i]);
    }
}

extern "C" void launch_megaqwen_body(
    const int* input_token_ids,
    const int* positions,
    __nv_bfloat16* output_hidden,
    const void* embed_weight,
    const LDGLayerWeights* layer_weights,
    const void* final_norm_weight,
    const void* cos_table,
    const void* sin_table,
    void* k_cache,
    void* v_cache,
    void* hidden_buffer,
    void* g_activations,
    void* g_residual,
    void* g_q,
    void* g_k,
    void* g_v,
    void* g_attn_out,
    void* g_mlp_intermediate,
    void* g_normalized,
    int num_tokens,
    int num_layers,
    int max_seq_len,
    float attn_scale,
    cudaStream_t stream
) {
    int cache_elements = num_layers * NUM_KV_HEADS * max_seq_len * HEAD_DIM;
    int reset_blocks = min(1024, (cache_elements + 255) / 256);
    maybe_reset_megaqwen_cache<<<reset_blocks, 256, 0, stream>>>(
        positions,
        (__nv_bfloat16*)k_cache,
        (__nv_bfloat16*)v_cache,
        cache_elements
    );

    for (int token_offset = 0; token_offset < num_tokens; ++token_offset) {
        void* kernel_args[] = {
            (void*)&input_token_ids,
            (void*)&positions,
            (void*)&token_offset,
            (void*)&embed_weight,
            (void*)&layer_weights,
            (void*)&final_norm_weight,
            (void*)&cos_table,
            (void*)&sin_table,
            (void*)&k_cache,
            (void*)&v_cache,
            (void*)&hidden_buffer,
            (void*)&g_activations,
            (void*)&g_residual,
            (void*)&g_q,
            (void*)&g_k,
            (void*)&g_v,
            (void*)&g_attn_out,
            (void*)&g_mlp_intermediate,
            (void*)&g_normalized,
            (void*)&num_layers,
            (void*)&max_seq_len,
            (void*)&attn_scale
        };

        cudaLaunchCooperativeKernel(
            (void*)ldg_decode_body_kernel,
            dim3(LDG_NUM_BLOCKS),
            dim3(LDG_BLOCK_SIZE),
            kernel_args,
            0,
            stream
        );

        copy_final_hidden_bf16<<<4, 256, 0, stream>>>(
            (const float*)g_normalized,
            output_hidden,
            token_offset
        );
    }
}
"""


def _compile_extension():
    global _EXTENSION
    if _EXTENSION is not None:
        return _EXTENSION

    _ensure_build_path()
    kernel_dir = MEGAQWEN_PATH / "csrc" / "megakernel"
    major, minor = torch.cuda.get_device_capability()
    cuda_arch = f"-arch=sm_{major}{minor}"
    cuda_src = _load_megaqwen_decode_source()
    cpp_src = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>

struct LDGLayerWeights {
    const void* input_layernorm_weight;
    const void* q_proj_weight;
    const void* k_proj_weight;
    const void* v_proj_weight;
    const void* q_norm_weight;
    const void* k_norm_weight;
    const void* o_proj_weight;
    const void* post_attn_layernorm_weight;
    const void* gate_proj_weight;
    const void* up_proj_weight;
    const void* down_proj_weight;
};

extern "C" void launch_megaqwen_body(
    const int* input_token_ids,
    const int* positions,
    void* output_hidden,
    const void* embed_weight,
    const LDGLayerWeights* layer_weights,
    const void* final_norm_weight,
    const void* cos_table,
    const void* sin_table,
    void* k_cache,
    void* v_cache,
    void* hidden_buffer,
    void* g_activations,
    void* g_residual,
    void* g_q,
    void* g_k,
    void* g_v,
    void* g_attn_out,
    void* g_mlp_intermediate,
    void* g_normalized,
    int num_tokens,
    int num_layers,
    int max_seq_len,
    float attn_scale,
    cudaStream_t stream
);

class MegaQwenBody {
public:
    MegaQwenBody(
        torch::Tensor embed_weight,
        std::vector<torch::Tensor> layer_weights_flat,
        torch::Tensor final_norm_weight,
        torch::Tensor cos_table,
        torch::Tensor sin_table,
        int num_layers,
        int max_seq_len
    ) : num_layers_(num_layers), max_seq_len_(max_seq_len) {
        embed_weight_ = embed_weight;
        final_norm_weight_ = final_norm_weight;
        cos_table_ = cos_table;
        sin_table_ = sin_table;
        layer_weights_tensors_ = layer_weights_flat;

        layer_weights_.resize(num_layers);
        for (int i = 0; i < num_layers; ++i) {
            layer_weights_[i].input_layernorm_weight =
                layer_weights_flat[i * 11 + 0].data_ptr();
            layer_weights_[i].q_proj_weight =
                layer_weights_flat[i * 11 + 1].data_ptr();
            layer_weights_[i].k_proj_weight =
                layer_weights_flat[i * 11 + 2].data_ptr();
            layer_weights_[i].v_proj_weight =
                layer_weights_flat[i * 11 + 3].data_ptr();
            layer_weights_[i].q_norm_weight =
                layer_weights_flat[i * 11 + 4].data_ptr();
            layer_weights_[i].k_norm_weight =
                layer_weights_flat[i * 11 + 5].data_ptr();
            layer_weights_[i].o_proj_weight =
                layer_weights_flat[i * 11 + 6].data_ptr();
            layer_weights_[i].post_attn_layernorm_weight =
                layer_weights_flat[i * 11 + 7].data_ptr();
            layer_weights_[i].gate_proj_weight =
                layer_weights_flat[i * 11 + 8].data_ptr();
            layer_weights_[i].up_proj_weight =
                layer_weights_flat[i * 11 + 9].data_ptr();
            layer_weights_[i].down_proj_weight =
                layer_weights_flat[i * 11 + 10].data_ptr();
        }

        d_layer_weights_ = torch::empty(
            {num_layers * (int)sizeof(LDGLayerWeights)},
            torch::dtype(torch::kUInt8).device(torch::kCUDA));
        cudaMemcpy(d_layer_weights_.data_ptr(), layer_weights_.data(),
                   num_layers * sizeof(LDGLayerWeights),
                   cudaMemcpyHostToDevice);

        k_cache_ = torch::zeros(
            {num_layers, 8, max_seq_len, 128},
            torch::dtype(torch::kBFloat16).device(torch::kCUDA));
        v_cache_ = torch::zeros(
            {num_layers, 8, max_seq_len, 128},
            torch::dtype(torch::kBFloat16).device(torch::kCUDA));
        hidden_buffer_ = torch::empty({1024},
            torch::dtype(torch::kBFloat16).device(torch::kCUDA));
        g_activations_ = torch::empty({1024},
            torch::dtype(torch::kFloat32).device(torch::kCUDA));
        g_residual_ = torch::empty({1024},
                                   torch::dtype(torch::kFloat32).device(torch::kCUDA));
        g_q_ = torch::empty({2048},
                            torch::dtype(torch::kFloat32).device(torch::kCUDA));
        g_k_ = torch::empty({1024},
                            torch::dtype(torch::kFloat32).device(torch::kCUDA));
        g_v_ = torch::empty({1024},
                            torch::dtype(torch::kFloat32).device(torch::kCUDA));
        g_attn_out_ = torch::empty({2048},
                                   torch::dtype(torch::kFloat32).device(torch::kCUDA));
        g_mlp_intermediate_ = torch::empty(
            {3072}, torch::dtype(torch::kFloat32).device(torch::kCUDA));
        g_normalized_ = torch::empty({1024},
            torch::dtype(torch::kFloat32).device(torch::kCUDA));
        attn_scale_ = 1.0f / sqrtf(128.0f);
    }

    torch::Tensor forward(torch::Tensor input_ids, torch::Tensor positions) {
        TORCH_CHECK(input_ids.is_cuda(), "input_ids must be CUDA");
        TORCH_CHECK(positions.is_cuda(), "positions must be CUDA");
        TORCH_CHECK(input_ids.dim() == 1, "input_ids must be 1D");
        TORCH_CHECK(positions.dim() == 1, "positions must be 1D");
        TORCH_CHECK(input_ids.size(0) == positions.size(0),
                    "input_ids and positions must have the same length");

        auto input_i32 = input_ids.to(torch::kInt32).contiguous();
        auto positions_i32 = positions.to(torch::kInt32).contiguous();
        auto output = torch::empty({input_ids.size(0), 1024},
                                   torch::dtype(torch::kBFloat16)
                                       .device(input_ids.device()));
        cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

        launch_megaqwen_body(
            input_i32.data_ptr<int>(),
            positions_i32.data_ptr<int>(),
            output.data_ptr(),
            embed_weight_.data_ptr(),
            (const LDGLayerWeights*)d_layer_weights_.data_ptr(),
            final_norm_weight_.data_ptr(),
            cos_table_.data_ptr(),
            sin_table_.data_ptr(),
            k_cache_.data_ptr(),
            v_cache_.data_ptr(),
            hidden_buffer_.data_ptr(),
            g_activations_.data_ptr(),
            g_residual_.data_ptr(),
            g_q_.data_ptr(),
            g_k_.data_ptr(),
            g_v_.data_ptr(),
            g_attn_out_.data_ptr(),
            g_mlp_intermediate_.data_ptr(),
            g_normalized_.data_ptr(),
            input_ids.size(0),
            num_layers_,
            max_seq_len_,
            attn_scale_,
            stream);
        return output;
    }

private:
    int num_layers_;
    int max_seq_len_;
    float attn_scale_;
    torch::Tensor embed_weight_;
    torch::Tensor final_norm_weight_;
    torch::Tensor cos_table_;
    torch::Tensor sin_table_;
    torch::Tensor d_layer_weights_;
    std::vector<torch::Tensor> layer_weights_tensors_;
    std::vector<LDGLayerWeights> layer_weights_;
    torch::Tensor k_cache_;
    torch::Tensor v_cache_;
    torch::Tensor hidden_buffer_;
    torch::Tensor g_activations_;
    torch::Tensor g_residual_;
    torch::Tensor g_q_;
    torch::Tensor g_k_;
    torch::Tensor g_v_;
    torch::Tensor g_attn_out_;
    torch::Tensor g_mlp_intermediate_;
    torch::Tensor g_normalized_;
};

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    py::class_<MegaQwenBody>(m, "MegaQwenBody")
        .def(py::init<torch::Tensor, std::vector<torch::Tensor>, torch::Tensor,
                      torch::Tensor, torch::Tensor, int, int>())
        .def("forward", &MegaQwenBody::forward);
}
"""

    _EXTENSION = load_inline(
        name="megaqwen_vllm_body",
        cpp_sources=[cpp_src],
        cuda_sources=[cuda_src],
        extra_cuda_cflags=[
            "-O3",
            "--use_fast_math",
            "-std=c++17",
            cuda_arch,
            "--expt-relaxed-constexpr",
            "-I" + str(kernel_dir),
        ],
        verbose=False,
    )
    return _EXTENSION


def _rope_tables(
    max_seq_len: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (
        1000000.0
        ** (torch.arange(0, HEAD_DIM, 2, device=device, dtype=torch.float32) / HEAD_DIM)
    )
    positions = torch.arange(max_seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)
    cos = torch.cos(freqs).repeat(1, 2).to(torch.bfloat16).contiguous()
    sin = torch.sin(freqs).repeat(1, 2).to(torch.bfloat16).contiguous()
    return cos, sin


def _require_bf16_cuda(name: str, tensor: torch.Tensor) -> torch.Tensor:
    if not tensor.is_cuda or tensor.dtype != torch.bfloat16:
        raise RuntimeError(f"{name} must be a CUDA BF16 tensor")
    if not tensor.is_contiguous():
        raise RuntimeError(f"{name} must be contiguous")
    return tensor


def _split_qkv(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    q = weight.narrow(0, 0, Q_SIZE)
    k = weight.narrow(0, Q_SIZE, KV_SIZE)
    v = weight.narrow(0, Q_SIZE + KV_SIZE, KV_SIZE)
    return q, k, v


def _split_gate_up(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    gate = weight.narrow(0, 0, INTERMEDIATE_SIZE)
    up = weight.narrow(0, INTERMEDIATE_SIZE, INTERMEDIATE_SIZE)
    return gate, up


class MegaQwenBody:
    def __init__(
        self,
        embed_weight: torch.Tensor,
        layer_weights: list[torch.Tensor],
        final_norm_weight: torch.Tensor,
        max_seq_len: int,
    ) -> None:
        ext = _compile_extension()
        device = embed_weight.device
        cos, sin = _rope_tables(max_seq_len, device)
        self._body = ext.MegaQwenBody(
            embed_weight,
            layer_weights,
            final_norm_weight,
            cos,
            sin,
            NUM_LAYERS,
            max_seq_len,
        )

    @classmethod
    def from_vllm_qwen3(cls, model: Qwen3ForCausalLM) -> "MegaQwenBody":
        max_seq_len = model.vllm_config.model_config.max_model_len
        embed_weight = _require_bf16_cuda(
            "embed_tokens.weight", model.model.embed_tokens.weight
        )
        final_norm_weight = _require_bf16_cuda(
            "model.norm.weight", model.model.norm.weight
        )

        layer_weights: list[torch.Tensor] = []
        for idx, layer in enumerate(model.model.layers):
            prefix = f"model.layers.{idx}"
            q, k, v = _split_qkv(layer.self_attn.qkv_proj.weight)
            gate, up = _split_gate_up(layer.mlp.gate_up_proj.weight)
            layer_weights.extend(
                [
                    _require_bf16_cuda(
                        f"{prefix}.input_layernorm.weight",
                        layer.input_layernorm.weight,
                    ),
                    _require_bf16_cuda(f"{prefix}.self_attn.q_proj.weight", q),
                    _require_bf16_cuda(f"{prefix}.self_attn.k_proj.weight", k),
                    _require_bf16_cuda(f"{prefix}.self_attn.v_proj.weight", v),
                    _require_bf16_cuda(
                        f"{prefix}.self_attn.q_norm.weight",
                        layer.self_attn.q_norm.weight,
                    ),
                    _require_bf16_cuda(
                        f"{prefix}.self_attn.k_norm.weight",
                        layer.self_attn.k_norm.weight,
                    ),
                    _require_bf16_cuda(
                        f"{prefix}.self_attn.o_proj.weight",
                        layer.self_attn.o_proj.weight,
                    ),
                    _require_bf16_cuda(
                        f"{prefix}.post_attention_layernorm.weight",
                        layer.post_attention_layernorm.weight,
                    ),
                    _require_bf16_cuda(f"{prefix}.mlp.gate_proj.weight", gate),
                    _require_bf16_cuda(f"{prefix}.mlp.up_proj.weight", up),
                    _require_bf16_cuda(
                        f"{prefix}.mlp.down_proj.weight",
                        layer.mlp.down_proj.weight,
                    ),
                ]
            )

        return cls(embed_weight, layer_weights, final_norm_weight, max_seq_len)

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        return self._body.forward(input_ids, positions)
