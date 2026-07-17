# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import math
import os
import struct
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch.utils.cpp_extension import load_inline

if TYPE_CHECKING:
    from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM


QWEN_MEGAKERNEL_PATH = Path(
    os.environ.get(
        "QWEN_MEGAKERNEL_PATH",
        "/home/zixuan/dev/zixuan/qwen_megakernel",
    )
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


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    return int(value) if value is not None else default


def _ensure_build_path() -> None:
    python_bin = Path(sys.executable).parent
    os.environ["PATH"] = f"{python_bin}{os.pathsep}{os.environ.get('PATH', '')}"
    os.environ.setdefault(
        "TORCH_EXTENSIONS_DIR",
        str(Path("/tmp") / "megaqwen_vllm_torch_extensions"),
    )


def _cuda_arch_flag() -> str:
    arch = os.getenv("QWEN_MEGAKERNEL_CUDA_ARCH")
    if arch:
        return f"-arch={arch}"
    major, minor = torch.cuda.get_device_capability()
    suffix = "a" if major >= 12 else ""
    return f"-arch=sm_{major}{minor}{suffix}"


def _load_v2_cuda_source() -> str:
    source_path = QWEN_MEGAKERNEL_PATH / "csrc" / "kernel.cu"
    if not source_path.exists():
        raise FileNotFoundError(
            f"Could not find qwen_megakernel kernel at {source_path}. "
            "Set QWEN_MEGAKERNEL_PATH to the optimized checkout."
        )
    return source_path.read_text() + _body_launcher_source()


def _body_launcher_source() -> str:
    return r"""

__global__ void maybe_reset_qwen_megakernel_cache(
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

__global__ void copy_qwen_megakernel_hidden_bf16(
    const float* __restrict__ normalized,
    __nv_bfloat16* __restrict__ output,
    int token_offset
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    for (int i = idx; i < HIDDEN_SIZE; i += blockDim.x * gridDim.x) {
        output[token_offset * HIDDEN_SIZE + i] = __float2bfloat16(normalized[i]);
    }
}

__global__ void set_qwen_megakernel_step(
    const int* __restrict__ input_token_ids,
    const int* __restrict__ positions,
    int token_offset,
    int* __restrict__ d_token_id,
    int* __restrict__ d_position
) {
    *d_token_id = input_token_ids[token_offset];
    *d_position = positions[token_offset];
}

extern "C" void launch_qwen_megakernel_body(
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
    ldg_configure_kernel_attributes();
    ensure_barrier_alloc();

    int cache_elements = num_layers * NUM_KV_HEADS * max_seq_len * HEAD_DIM;
    int reset_blocks = min(1024, (cache_elements + 255) / 256);
    maybe_reset_qwen_megakernel_cache<<<reset_blocks, 256, 0, stream>>>(
        positions,
        (__nv_bfloat16*)k_cache,
        (__nv_bfloat16*)v_cache,
        cache_elements
    );

    for (int token_offset = 0; token_offset < num_tokens; ++token_offset) {
        set_qwen_megakernel_step<<<1, 1, 0, stream>>>(
            input_token_ids,
            positions,
            token_offset,
            d_mutable_token_id,
            d_mutable_position
        );
        ldg_decode_kernel_persistent<<<LDG_NUM_BLOCKS, LDG_BLOCK_SIZE, 0, stream>>>(
            (const __nv_bfloat16*)embed_weight,
            layer_weights,
            (const __nv_bfloat16*)final_norm_weight,
            (const __nv_bfloat16*)cos_table,
            (const __nv_bfloat16*)sin_table,
            (__nv_bfloat16*)k_cache,
            (__nv_bfloat16*)v_cache,
            (__nv_bfloat16*)hidden_buffer,
            (float*)g_activations,
            (float*)g_residual,
            (float*)g_q,
            (float*)g_k,
            (float*)g_v,
            (float*)g_attn_out,
            (float*)g_mlp_intermediate,
            (float*)g_normalized,
            d_barrier_counter,
            d_barrier_sense,
            d_kv_flag,
            d_attn_flag,
            num_layers,
            d_mutable_position,
            d_mutable_token_id,
            max_seq_len,
            attn_scale
        );
        copy_qwen_megakernel_hidden_bf16<<<4, 256, 0, stream>>>(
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
    kernel_dir = QWEN_MEGAKERNEL_PATH / "csrc"
    cuda_src = _load_v2_cuda_source()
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

extern "C" void launch_qwen_megakernel_body(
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

class QwenMegakernelBody {
public:
    QwenMegakernelBody(
        torch::Tensor embed_weight,
        torch::Tensor layer_weights_packed,
        std::vector<torch::Tensor> layer_weight_refs,
        torch::Tensor final_norm_weight,
        torch::Tensor cos_table,
        torch::Tensor sin_table,
        int num_layers,
        int max_seq_len
    ) : num_layers_(num_layers), max_seq_len_(max_seq_len) {
        embed_weight_ = embed_weight;
        layer_weights_packed_ = layer_weights_packed;
        layer_weight_refs_ = layer_weight_refs;
        final_norm_weight_ = final_norm_weight;
        cos_table_ = cos_table;
        sin_table_ = sin_table;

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
        g_mlp_intermediate_ = torch::empty({3072},
            torch::dtype(torch::kFloat32).device(torch::kCUDA));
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

        launch_qwen_megakernel_body(
            input_i32.data_ptr<int>(),
            positions_i32.data_ptr<int>(),
            output.data_ptr(),
            embed_weight_.data_ptr(),
            (const LDGLayerWeights*)layer_weights_packed_.data_ptr(),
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
    torch::Tensor layer_weights_packed_;
    std::vector<torch::Tensor> layer_weight_refs_;
    torch::Tensor final_norm_weight_;
    torch::Tensor cos_table_;
    torch::Tensor sin_table_;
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
    py::class_<QwenMegakernelBody>(m, "QwenMegakernelBody")
        .def(py::init<torch::Tensor, torch::Tensor,
                      std::vector<torch::Tensor>, torch::Tensor,
                      torch::Tensor, torch::Tensor, int, int>())
        .def("forward", &QwenMegakernelBody::forward);
}
"""

    cflags = [
        "-O3",
        "--use_fast_math",
        "-std=c++17",
        "--expt-relaxed-constexpr",
        _cuda_arch_flag(),
        f"-I{kernel_dir}",
        f"-DLDG_NUM_BLOCKS={_env_int('LDG_NUM_BLOCKS', 128)}",
        f"-DLDG_BLOCK_SIZE={_env_int('LDG_BLOCK_SIZE', 512)}",
        f"-DLDG_LM_NUM_BLOCKS={_env_int('LDG_LM_NUM_BLOCKS', 1280)}",
        f"-DLDG_LM_BLOCK_SIZE={_env_int('LDG_LM_BLOCK_SIZE', 384)}",
        f"-DLDG_LM_ROWS_PER_WARP={_env_int('LDG_LM_ROWS_PER_WARP', 2)}",
        f"-DLDG_ATTN_BLOCKS={_env_int('LDG_ATTN_BLOCKS', 8)}",
        f"-DLDG_PREFETCH_QK={_env_int('LDG_PREFETCH_QK', 0)}",
        "-DLDG_USE_UINT4",
        "-DLDG_ATTENTION_VEC4",
        "-DLDG_WEIGHT_LDCS",
        "-DLDG_MLP_SMEM",
    ]
    cflags.extend(
        [
            f"-DLDG_PREFETCH_THREAD_STRIDE="
            f"{_env_int('LDG_PREFETCH_THREAD_STRIDE', 10)}",
            f"-DLDG_PREFETCH_DOWN={_env_int('LDG_PREFETCH_DOWN', 1)}",
            f"-DLDG_PREFETCH_ELEM_STRIDE="
            f"{_env_int('LDG_PREFETCH_ELEM_STRIDE', 1)}",
            f"-DLDG_PREFETCH_BLOCK_STRIDE="
            f"{_env_int('LDG_PREFETCH_BLOCK_STRIDE', 1)}",
            f"-DLDG_PREFETCH_GATE={_env_int('LDG_PREFETCH_GATE', 1)}",
            f"-DLDG_PREFETCH_UP={_env_int('LDG_PREFETCH_UP', 1)}",
        ]
    )

    _EXTENSION = load_inline(
        name="megaqwen_vllm_body_v2",
        cpp_sources=[cpp_src],
        cuda_sources=[cuda_src],
        extra_cuda_cflags=cflags,
        verbose=False,
    )
    return _EXTENSION


def _rope_tables(
    max_seq_len: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (
        10000.0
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


def _pack_layer_weights(layer_weights: list[torch.Tensor]) -> torch.Tensor:
    ptr_size = 8
    n_ptrs = 11
    buf = bytearray(NUM_LAYERS * n_ptrs * ptr_size)
    for idx, tensor in enumerate(layer_weights):
        struct.pack_into("Q", buf, idx * ptr_size, tensor.data_ptr())
    return torch.frombuffer(buf, dtype=torch.uint8).cuda()


class QwenMegakernelBody:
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
        layer_weights_packed = _pack_layer_weights(layer_weights)
        self._body = ext.QwenMegakernelBody(
            embed_weight,
            layer_weights_packed,
            layer_weights,
            final_norm_weight,
            cos,
            sin,
            NUM_LAYERS,
            max_seq_len,
        )

    @classmethod
    def from_vllm_qwen3(cls, model: Qwen3ForCausalLM) -> "QwenMegakernelBody":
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
