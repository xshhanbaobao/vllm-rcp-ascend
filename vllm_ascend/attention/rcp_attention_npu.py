#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright contributors to the vLLM project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
from __future__ import annotations

from collections.abc import Callable

import torch

from vllm.distributed.parallel_state import GroupCoordinator


class RcpAttentionNPU:
    """NPU-side RCP attention shim.

    This shim keeps a stable integration point for Ascend backends while
    reusing the existing decode attention kernels as fallback.
    """

    def __init__(
        self,
        rcp_group: GroupCoordinator,
        max_rcp_size: int,
        max_rcp_reqs: int,
    ):
        self.rcp_group = rcp_group
        self.max_rcp_size = max_rcp_size
        self.max_rcp_reqs = max_rcp_reqs

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata,
        output: torch.Tensor,
        fallback_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor, object, torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        # Current implementation intentionally reuses the established NPU
        # attention path; the dedicated RCP communication flow can be plugged
        # here without touching backend call sites.
        return fallback_fn(query, key, value, attn_metadata, output)
