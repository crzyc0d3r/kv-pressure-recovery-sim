"""Configuration for the engine and the synthetic workload."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

Recovery = Literal["fail", "preempt_recompute", "offload"]
Allocation = Literal["lazy", "reserve_max"]

# Relative bytes per cached value. FP8 halves the footprint of every block, so
# the same GPU budget holds twice as many tokens.
KV_DTYPE_BYTES = {"fp16": 2.0, "bf16": 2.0, "fp8": 1.0, "int4": 0.5}


@dataclass
class EngineConfig:
    """One serving engine on one GPU.

    Time is measured in *steps*: one step = one decode iteration in which every
    running request that has finished prefill emits one token.
    """

    gpu_kv_budget_tokens: int = 16384     # KV capacity in tokens at fp16
    block_size: int = 16                  # tokens per KV block (paged attention)
    kv_dtype: str = "fp16"                # see KV_DTYPE_BYTES
    max_concurrency: int = 64             # max running requests (max_num_seqs)
    allocation: Allocation = "lazy"       # grow as needed, or reserve max_output up front
    recovery: Recovery = "preempt_recompute"
    prefill_tokens_per_step: int = 256    # prompt tokens processed per step per request
    prefix_cache: bool = True             # keep KV of a shared system prompt after completion
    cpu_kv_budget_tokens: int = 0         # offload capacity (0 disables offload even if selected)
    transfer_tokens_per_step: int = 1024  # PCIe-ish swap bandwidth, tokens per step
    max_steps: int = 20_000

    @property
    def gpu_blocks(self) -> int:
        scale = KV_DTYPE_BYTES["fp16"] / KV_DTYPE_BYTES[self.kv_dtype]
        return int(self.gpu_kv_budget_tokens * scale) // self.block_size

    @property
    def cpu_blocks(self) -> int:
        scale = KV_DTYPE_BYTES["fp16"] / KV_DTYPE_BYTES[self.kv_dtype]
        return int(self.cpu_kv_budget_tokens * scale) // self.block_size


@dataclass
class WorkloadConfig:
    """Open-loop arrivals of chat-style requests sharing one system prompt."""

    n_requests: int = 200
    arrival_rate: float = 0.2             # requests per step (Poisson)
    system_prompt_tokens: int = 256       # shared prefix, identical for all requests
    user_tokens: tuple = (32, 256)        # uniform range for the unique part of the prompt
    output_tokens: tuple = (64, 512)      # uniform range for the real generated length
    max_output_tokens: int = 512          # what the client *asks* for (used by reserve_max)
    seed: int = 7
    extra: dict = field(default_factory=dict)
