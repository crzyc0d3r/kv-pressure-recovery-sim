"""Synthetic request stream."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import List, Optional

from .config import WorkloadConfig


@dataclass
class Request:
    id: int
    arrival: int
    prefix_tokens: int        # shared system prompt (prefix-cache candidate)
    user_tokens: int          # unique prompt tail
    output_tokens: int        # true length, unknown to the scheduler
    max_output_tokens: int    # client-declared cap, known to the scheduler

    # --- runtime state (filled by the engine) ---
    state: str = "waiting"    # waiting | prefill | running | swapped | done | failed
    admitted: Optional[int] = None
    first_token: Optional[int] = None
    finished: Optional[int] = None
    generated: int = 0
    prefill_remaining: int = 0
    prefill_after_swap: int = 0          # unfinished prompt/recompute work saved during transfer
    token_steps: List[int] = field(default_factory=list)   # step of every emitted token
    preemptions: int = 0
    recomputed_tokens: int = 0
    swapped_tokens: int = 0
    failure: Optional[str] = None
    blocks: list = field(default_factory=list)              # owned non-shared block ids
    uses_prefix: bool = False

    @property
    def prompt_tokens(self) -> int:
        return self.prefix_tokens + self.user_tokens

    @property
    def context_tokens(self) -> int:
        return self.prompt_tokens + self.generated

    # --- user-facing metrics ---
    @property
    def ttft(self) -> Optional[int]:
        return None if self.first_token is None else self.first_token - self.arrival

    @property
    def max_pause(self) -> int:
        """Longest gap between consecutive tokens after streaming began (0 = smooth)."""
        if len(self.token_steps) < 2:
            return 0
        return max(b - a - 1 for a, b in zip(self.token_steps, self.token_steps[1:]))

    @property
    def total_pause(self) -> int:
        if len(self.token_steps) < 2:
            return 0
        return sum(b - a - 1 for a, b in zip(self.token_steps, self.token_steps[1:]))

    @property
    def latency(self) -> Optional[int]:
        return None if self.finished is None else self.finished - self.arrival


def generate_workload(cfg: WorkloadConfig) -> List[Request]:
    rng = random.Random(cfg.seed)
    reqs, t = [], 0.0
    for i in range(cfg.n_requests):
        t += rng.expovariate(cfg.arrival_rate)
        reqs.append(
            Request(
                id=i,
                arrival=int(t),
                prefix_tokens=cfg.system_prompt_tokens,
                user_tokens=rng.randint(*cfg.user_tokens),
                output_tokens=min(cfg.max_output_tokens, rng.randint(*cfg.output_tokens)),
                max_output_tokens=cfg.max_output_tokens,
            )
        )
    return reqs
