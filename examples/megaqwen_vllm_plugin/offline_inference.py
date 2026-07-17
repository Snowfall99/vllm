# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import argparse
import os


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--backend", choices=("native", "v1", "v2"), default="v2")
    parser.add_argument("--prompt", default="Hello world")
    parser.add_argument("--max-tokens", type=int, default=16)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    if args.backend != "native":
        os.environ.setdefault("VLLM_PLUGINS", "megaqwen")

    import vllm._C  # noqa: F401
    from vllm import LLM, SamplingParams

    architectures = {
        "v1": "MegaQwenV1ForCausalLM",
        "v2": "MegaQwenV2ForCausalLM",
    }
    llm_kwargs = {
        "model": args.model,
        "dtype": "bfloat16",
        "max_model_len": 128,
        "max_num_seqs": 1,
        "enforce_eager": True,
        "enable_prefix_caching": False,
    }
    if args.backend in architectures:
        llm_kwargs["hf_overrides"] = {
            "architectures": [architectures[args.backend]],
        }

    llm = LLM(**llm_kwargs)
    outputs = llm.generate(
        [args.prompt],
        SamplingParams(max_tokens=args.max_tokens, temperature=0.0),
    )
    print(outputs[0].outputs[0].text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
