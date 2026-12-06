"""Simulate what an LLM serving engine does when KV cache memory runs out.

The simulator models one GPU's KV block pool, a shared-prefix cache, an
admission queue and several recovery policies (queue only, preempt +
recompute, offload to CPU, KV quantization, or plain out-of-memory failure),
and measures the two delays a user actually experiences: the wait before the
first token and pauses after streaming has begun.
"""

from .config import EngineConfig, WorkloadConfig
from .workload import Request, generate_workload
from .engine import Engine
from .metrics import summarize
from .sweep import sweep_concurrency

__all__ = ["EngineConfig", "WorkloadConfig", "Request", "generate_workload", "Engine", "summarize", "sweep_concurrency"]
