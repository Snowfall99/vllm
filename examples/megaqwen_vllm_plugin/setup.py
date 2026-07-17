# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from setuptools import find_packages, setup

setup(
    name="megaqwen-vllm",
    version="0.1",
    packages=find_packages(),
    entry_points={
        "vllm.general_plugins": ["megaqwen = megaqwen_vllm:register"],
    },
)
