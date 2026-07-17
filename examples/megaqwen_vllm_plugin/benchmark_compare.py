# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Benchmark native vLLM Qwen3-0.6B against MegaQwen v1/v2 plugins.

The parent process launches one subprocess per backend. This avoids reusing a
single vLLM engine after CUDA/plugin state has been initialized and makes the
native and MegaQwen runs easier to compare.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


DEFAULT_PROMPTS = [
    "Hello world",
    "The capital of France is",
    "Write one short sentence about GPU kernels:",
]
RESULT_PREFIX = "MEGAQWEN_BENCH_RESULT="


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--max-model-len", type=int, default=128)
    parser.add_argument("--max-tokens", "--tokens", type=int, default=100)
    parser.add_argument("--warmup-iters", "--warmup", type=int, default=1)
    parser.add_argument("--bench-iters", "--runs", type=int, default=5)
    parser.add_argument(
        "--prompt",
        action="append",
        dest="prompts",
        help="Prompt to benchmark. Can be passed more than once.",
    )
    parser.add_argument(
        "--backend",
        choices=("native", "mega", "v1", "v2", "both", "all"),
        default="all",
        help="Backend to run.",
    )
    parser.add_argument(
        "--profile-dir",
        type=Path,
        default=None,
        help="Optional directory for vLLM torch profiler traces.",
    )
    parser.add_argument(
        "--worker-backend",
        choices=("native", "mega", "v1", "v2"),
        default=None,
        help=argparse.SUPPRESS,
    )
    return parser.parse_args()


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(round((pct / 100.0) * (len(ordered) - 1))))
    return ordered[idx]


def summarize_latencies(latencies_s: list[float]) -> dict[str, float]:
    return {
        "mean_s": statistics.mean(latencies_s),
        "median_s": statistics.median(latencies_s),
        "min_s": min(latencies_s),
        "max_s": max(latencies_s),
        "p90_s": percentile(latencies_s, 90),
    }


def count_output_tokens(outputs: Any) -> int:
    return sum(len(item.outputs[0].token_ids) for item in outputs)


def make_llm_kwargs(args: argparse.Namespace, backend: str) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "model": args.model,
        "dtype": "bfloat16",
        "max_model_len": args.max_model_len,
        "max_num_seqs": 1,
        "enforce_eager": True,
        "enable_prefix_caching": False,
    }
    arch_by_backend = {
        "mega": "MegaQwen3ForCausalLM",
        "v1": "MegaQwenV1ForCausalLM",
        "v2": "MegaQwenV2ForCausalLM",
    }
    if backend in arch_by_backend:
        kwargs["hf_overrides"] = {"architectures": [arch_by_backend[backend]]}
    return kwargs


def run_worker(args: argparse.Namespace) -> int:
    import torch
    import vllm._C  # noqa: F401
    from vllm import LLM, SamplingParams

    backend = args.worker_backend
    assert backend is not None

    prompts = args.prompts or DEFAULT_PROMPTS
    ttft_sampling = SamplingParams(max_tokens=1, temperature=0.0)
    full_sampling = SamplingParams(max_tokens=args.max_tokens, temperature=0.0)

    profiler_config = None
    if args.profile_dir is not None:
        trace_dir = args.profile_dir / backend
        trace_dir.mkdir(parents=True, exist_ok=True)
        profiler_config = {
            "profiler": "torch",
            "torch_profiler_dir": str(trace_dir),
            "torch_profiler_with_stack": False,
        }

    llm_kwargs = make_llm_kwargs(args, backend)
    if profiler_config is not None:
        llm_kwargs["profiler_config"] = profiler_config

    torch.cuda.reset_peak_memory_stats()
    init_start = time.perf_counter()
    llm = LLM(**llm_kwargs)
    torch.cuda.synchronize()
    init_s = time.perf_counter() - init_start

    for _ in range(args.warmup_iters):
        llm.generate(prompts, full_sampling, use_tqdm=False)
    torch.cuda.synchronize()

    if profiler_config is not None:
        llm.start_profile()

    ttft_s: list[float] = []
    generate_s: list[float] = []
    output_tokens = 0
    for _ in range(args.bench_iters):
        for prompt in prompts:
            torch.cuda.synchronize()
            start = time.perf_counter()
            llm.generate([prompt], ttft_sampling, use_tqdm=False)
            torch.cuda.synchronize()
            ttft_s.append(time.perf_counter() - start)

            torch.cuda.synchronize()
            start = time.perf_counter()
            outputs = llm.generate([prompt], full_sampling, use_tqdm=False)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            generate_s.append(elapsed)
            output_tokens += count_output_tokens(outputs)

    if profiler_config is not None:
        llm.stop_profile()

    total_s = sum(generate_s)
    total_measured_s = sum(ttft_s) + total_s
    result = {
        "backend": backend,
        "model": args.model,
        "prompt_count": len(prompts),
        "max_tokens": args.max_tokens,
        "warmup_iters": args.warmup_iters,
        "bench_iters": args.bench_iters,
        "init_s": init_s,
        "ttft": summarize_latencies(ttft_s),
        "generation_latency": summarize_latencies(generate_s),
        "latency": summarize_latencies(generate_s),
        "total_generate_s": total_s,
        "total_measured_s": total_measured_s,
        "output_tokens": output_tokens,
        "output_tokens_per_s": output_tokens / total_s if total_s else 0.0,
        "measured_output_tokens_per_s": (
            output_tokens / total_measured_s if total_measured_s else 0.0
        ),
        "peak_memory_gib": torch.cuda.max_memory_allocated() / (1024**3),
    }
    print(RESULT_PREFIX + json.dumps(result, sort_keys=True), flush=True)
    return 0


def worker_command(args: argparse.Namespace, backend: str) -> list[str]:
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker-backend",
        backend,
        "--model",
        args.model,
        "--max-model-len",
        str(args.max_model_len),
        "--max-tokens",
        str(args.max_tokens),
        "--warmup-iters",
        str(args.warmup_iters),
        "--bench-iters",
        str(args.bench_iters),
    ]
    for prompt in args.prompts or DEFAULT_PROMPTS:
        cmd.extend(["--prompt", prompt])
    if args.profile_dir is not None:
        cmd.extend(["--profile-dir", str(args.profile_dir)])
    return cmd


def run_backend(args: argparse.Namespace, backend: str) -> dict[str, Any]:
    env = os.environ.copy()
    env["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    env["VLLM_PLUGINS"] = "megaqwen" if backend != "native" else "__none__"
    env.setdefault("MEGAQWEN_PATH", "/home/zixuan/dev/zixuan/MegaQwen")
    env.setdefault(
        "QWEN_MEGAKERNEL_PATH",
        "/home/zixuan/dev/zixuan/qwen_megakernel",
    )
    path_entries = [
        str(Path(sys.executable).parent),
        str(Path.cwd() / ".venv" / "bin"),
    ]
    if env.get("VIRTUAL_ENV"):
        path_entries.append(str(Path(env["VIRTUAL_ENV"]) / "bin"))
    env["PATH"] = os.pathsep.join(path_entries + [env.get("PATH", "")])

    proc = subprocess.run(
        worker_command(args, backend),
        cwd=Path(__file__).resolve().parents[2],
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    print(proc.stdout, end="")
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith(RESULT_PREFIX):
            return json.loads(line[len(RESULT_PREFIX) :])
    raise RuntimeError(f"{backend} benchmark failed with exit code {proc.returncode}")


def print_comparison(results: list[dict[str, Any]]) -> None:
    print("\nSummary")
    print("-" * 92)
    print(
        f"{'backend':<10} {'init_s':>8} {'ttft_s':>8} {'gen_s':>8} "
        f"{'tok/s':>12} {'all_tok/s':>12} {'peak_GiB':>10}"
    )
    for result in results:
        print(
            f"{result['backend']:<10} "
            f"{result['init_s']:>8.2f} "
            f"{result['ttft']['mean_s']:>8.4f} "
            f"{result['generation_latency']['mean_s']:>8.4f} "
            f"{result['output_tokens_per_s']:>12.2f} "
            f"{result['measured_output_tokens_per_s']:>12.2f} "
            f"{result['peak_memory_gib']:>10.2f}"
        )

    if len(results) >= 2:
        by_backend = {result["backend"]: result for result in results}
        native = by_backend.get("native")
        if native is not None:
            print()
            for backend in ("mega", "v1", "v2"):
                result = by_backend.get(backend)
                if result is None:
                    continue
                speedup = result["output_tokens_per_s"]
                speedup /= native["output_tokens_per_s"]
                label = "MegaQwen v1" if backend == "mega" else backend
                print(f"{label} generation throughput vs native: {speedup:.3f}x")


def main() -> int:
    args = parse_args()
    if args.worker_backend is not None:
        return run_worker(args)

    if args.backend == "all":
        backends = ["native", "v1", "v2"]
    elif args.backend == "both":
        backends = ["native", "v1"]
    else:
        backends = [args.backend]
    results = [run_backend(args, backend) for backend in backends]
    print_comparison(results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
