# MegaQwen vLLM Plugin

Local proof-of-concept plugin for running `Qwen/Qwen3-0.6B` with MegaQwen
model-body decode kernels while keeping vLLM's LM head and sampler.

Two model-body versions are registered:

- `MegaQwenV1ForCausalLM`: original MegaQwen checkout from `MEGAQWEN_PATH`
- `MegaQwenV2ForCausalLM`: optimized checkout from `QWEN_MEGAKERNEL_PATH`

`MegaQwen3ForCausalLM` remains as a backward-compatible alias for v1.

This is intentionally restricted to:

- BF16
- TP=1
- one active sequence
- eager execution
- no quantization, LoRA, speculative decoding, prefix caching, or sleep mode

Install from the vLLM checkout:

```bash
UV_CACHE_DIR=/tmp/uv-cache uv pip install -e examples/megaqwen_vllm_plugin
```

Offline smoke test:

```bash
./.venv/bin/python examples/megaqwen_vllm_plugin/offline_inference.py \
  --backend v2 \
  --prompt "Hello world" \
  --max-tokens 16
```

Use `--backend native`, `--backend v1`, or `--backend v2`.

Smoke launch:

```bash
VLLM_PLUGINS=megaqwen VLLM_ENABLE_V1_MULTIPROCESSING=0 \
vllm serve Qwen/Qwen3-0.6B \
  --hf-overrides '{"architectures":["MegaQwen3ForCausalLM"]}' \
  --max-num-seqs 1 \
  --enforce-eager \
  --no-enable-prefix-caching
```

Native vs MegaQwen benchmark:

```bash
./.venv/bin/python examples/megaqwen_vllm_plugin/benchmark_compare.py \
  --tokens 100 \
  --warmup 1 \
  --runs 5 \
  --prompt "Hello world"
```

By default this runs native vLLM, v1, and v2. Use `--backend native`,
`--backend v1`, or `--backend v2` to run only one path. The benchmark launches
each backend in a separate subprocess, so plugin registration and CUDA state do
not leak across runs. It reports engine initialization time, TTFT,
full-generation latency, output-token throughput, and peak GPU memory. The
timing loop follows MegaQwen's framework benchmark: measure `max_tokens=1` TTFT
separately from a full `max_tokens=N` generation, with `torch.cuda.synchronize()`
before and after each timed section. MegaQwen's main benchmark scripts use 100
decode tokens by default; use `--tokens 200` to match its longer full-benchmark
script.

To also collect vLLM torch profiler traces:

```bash
./.venv/bin/python examples/megaqwen_vllm_plugin/benchmark_compare.py \
  --profile-dir /tmp/megaqwen-vllm-profile \
  --tokens 100 \
  --runs 1
```

Set `MEGAQWEN_PATH=/path/to/MegaQwen` if the checkout is not at
`/home/zixuan/dev/zixuan/MegaQwen`. Set
`QWEN_MEGAKERNEL_PATH=/path/to/qwen_megakernel` if the optimized checkout is not
at `/home/zixuan/dev/zixuan/qwen_megakernel`.
