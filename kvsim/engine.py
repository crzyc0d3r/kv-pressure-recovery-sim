"""Step-by-step serving engine with a KV block pool and pluggable pressure recovery.

Each step:

1. **Decode / prefill.** Every admitted request either burns prefill work or
   emits one token. Emitting a token may need a new KV block. If the pool is
   full, that is a *pressure event* handled by the configured recovery policy:

   * ``fail``             - the request dies with an out-of-memory error.
   * ``preempt_recompute`` - the newest running request is evicted, its blocks
     are freed, and it goes back to the head of the queue. When readmitted it
     re-prefills its prompt *and* everything it had already generated.
   * ``offload``          - the newest running request's blocks move to CPU
     memory. Nothing is recomputed, but the transfer out and back costs time.
     Falls back to preempt+recompute when CPU space is exhausted.

2. **Admission.** Swapped requests are resumed first (they already hold a
   place), then the FIFO queue is admitted while blocks and the concurrency
   limit allow. With ``allocation="reserve_max"`` a request is admitted only if
   its prompt *plus its full declared output* fits, so it never needs to grow.
   With ``"lazy"`` it is admitted with its prompt blocks only and grows later.

A shared system prompt is prefix-cached: a hit skips prefilling those tokens
and shares their blocks; idle prefix blocks are evicted before anyone is
preempted.
"""

from __future__ import annotations

import math
from collections import deque
from copy import deepcopy
from typing import Deque, Dict, List, Optional

from .config import EngineConfig
from .pool import BlockPool
from .workload import Request


class Engine:
    def __init__(self, cfg: EngineConfig, requests: List[Request]) -> None:
        self.cfg = cfg
        self.requests = sorted((deepcopy(r) for r in requests), key=lambda r: (r.arrival, r.id))
        prefix_tokens = self.requests[0].prefix_tokens if self.requests else 0
        self.pool = BlockPool(cfg.gpu_blocks, cfg.cpu_blocks, self._blocks(prefix_tokens), cfg.prefix_cache)
        self.waiting: Deque[Request] = deque()
        self.running: List[Request] = []          # admission order
        self.swapped: List[Request] = []
        self.events: List[dict] = []
        self.step = 0
        self._pending = deque(self.requests)

    # -- helpers ---------------------------------------------------------------------
    def _blocks(self, tokens: int) -> int:
        return math.ceil(tokens / self.cfg.block_size)

    def _private_tokens(self, r: Request, generated: Optional[int] = None) -> int:
        gen = r.generated if generated is None else generated
        return r.user_tokens + gen + (0 if r.uses_prefix else r.prefix_tokens)

    def _needed_blocks(self, r: Request, generated: Optional[int] = None) -> int:
        if self.cfg.allocation == "reserve_max":
            return self._blocks(self._private_tokens(r, 0) + r.max_output_tokens)
        return self._blocks(self._private_tokens(r, generated))

    def _log(self, kind: str, r: Request, **extra) -> None:
        self.events.append({"step": self.step, "event": kind, "request": r.id, **extra})

    # -- lifecycle ------------------------------------------------------------------
    def _free_request(self, r: Request) -> None:
        self.pool.release(r.blocks)
        r.blocks = 0
        if r.uses_prefix:
            self.pool.detach_prefix()
            r.uses_prefix = False

    def _preempt(self, victim: Request) -> None:
        """Evict ``victim`` and schedule it for recomputation."""
        self.running.remove(victim)
        ctx = victim.context_tokens
        self._free_request(victim)
        victim.state = "waiting"
        victim.preemptions += 1
        victim.recomputed_tokens += ctx
        victim.prefill_remaining = 0
        victim.prefill_after_swap = 0
        self.waiting.appendleft(victim)
        self.pool.stats.pressure_events += 1
        self._log("preempt", victim, recompute_tokens=ctx)

    def _offload(self, victim: Request) -> bool:
        n = victim.blocks
        if n == 0 or not self.pool.swap_out(n):
            return False
        self.running.remove(victim)
        if victim.state != "resuming":
            victim.prefill_after_swap = max(0, victim.prefill_remaining)
        victim.state = "swapped"
        victim.preemptions += 1
        # Only private allocated blocks move; the shared prefix remains on GPU.
        transfer_tokens = n * self.cfg.block_size
        victim.swapped_tokens += transfer_tokens
        # Out and back again: both transfers delay the user.
        victim.prefill_remaining = 2 * transfer_tokens
        self.swapped.append(victim)
        self.pool.stats.pressure_events += 1
        self._log("offload", victim, blocks=n)
        return True

    def _recover(self, needy: Request, need: int) -> bool:
        """Make room for ``need`` blocks. Returns True if ``needy`` may continue."""
        while not self.pool.can_allocate(need):
            if not self.running:
                self._fail(needy, "out_of_memory")
                return False
            victim = self.running[-1]
            if self.cfg.recovery == "fail":
                self._fail(needy, "out_of_memory")
                return False
            if self.cfg.recovery == "offload" and self._offload(victim):
                pass
            else:
                self._preempt(victim)
            if victim is needy:
                return False
        return True

    def _fail(self, r: Request, reason: str) -> None:
        if r in self.running:
            self.running.remove(r)
        self._free_request(r)
        r.state, r.failure, r.finished = "failed", reason, self.step
        self.pool.stats.pressure_events += 1
        self._log("fail", r, reason=reason)

    def _finish(self, r: Request) -> None:
        self.running.remove(r)
        self._free_request(r)
        r.state, r.finished = "done", self.step
        self._log("finish", r)

    # -- one step ---------------------------------------------------------------------
    def _decode(self) -> None:
        for r in list(self.running):
            if r not in self.running:
                continue
            if r.prefill_remaining > 0:                       # prefill or swap-in transfer
                rate = self.cfg.transfer_tokens_per_step if r.state == "resuming" else self.cfg.prefill_tokens_per_step
                r.prefill_remaining -= rate
                if r.prefill_remaining > 0:
                    continue
                if r.state == "resuming" and r.prefill_after_swap:
                    r.prefill_remaining, r.prefill_after_swap = r.prefill_after_swap, 0
                    r.state = "prefill"
                    continue
                if r.uses_prefix:
                    self.pool.prefix_ready = True
                r.state = "running"
                if r.generated > 0:                           # resumed after preempt/offload: no new token this step
                    continue
            need = self._needed_blocks(r, r.generated + 1) - r.blocks
            if need > 0:
                if not self._recover(r, need):
                    continue
                if not self.pool.allocate(need):
                    continue
                r.blocks += need
            r.generated += 1
            r.token_steps.append(self.step)
            if r.first_token is None:
                r.first_token = self.step
            if r.generated >= r.output_tokens:
                self._finish(r)

    def _admit(self) -> None:
        # Resume swapped requests first.
        for r in list(self.swapped):
            if len(self.running) >= self.cfg.max_concurrency:
                break
            n = self._needed_blocks(r)
            if self.pool.gpu_free >= n and self.pool.swap_in(n):
                self.swapped.remove(r)
                r.blocks = n
                r.state = "resuming"
                self.running.append(r)
                self._log("resume", r)
        # Then the FIFO queue.
        while self.waiting and len(self.running) < self.cfg.max_concurrency:
            r = self.waiting[0]
            prefix_hit = False
            if self.cfg.prefix_cache and r.prefix_tokens:
                if self.pool.prefix_resident:
                    prefix_hit = self.pool.prefix_ready
                elif self.pool.gpu_free < self.pool.prefix_blocks:
                    break
            r.uses_prefix = self.cfg.prefix_cache and r.prefix_tokens > 0
            # A preempted request must rebuild all previously generated KV too.
            n = self._needed_blocks(r)
            need_now = n + (0 if (self.pool.prefix_resident or not r.uses_prefix) else self.pool.prefix_blocks)
            if self.pool.gpu_free < need_now:
                r.uses_prefix = False
                break
            if r.uses_prefix:
                self.pool.attach_prefix()
            self.pool.allocate(n)
            self.waiting.popleft()
            r.blocks = n
            r.admitted = self.step if r.admitted is None else r.admitted
            r.state = "prefill"
            # Recompute everything already generated after a preemption.
            prompt = r.user_tokens + (0 if prefix_hit else r.prefix_tokens)
            r.prefill_remaining = prompt + r.generated
            self.running.append(r)
            self._log("admit", r, prefix_hit=prefix_hit, blocks=n)

    def run(self) -> List[Request]:
        while self.step < self.cfg.max_steps:
            while self._pending and self._pending[0].arrival <= self.step:
                self.waiting.append(self._pending.popleft())
            self._decode()
            self._admit()
            self.pool.sample(self.step)
            self.step += 1
            if not self._pending and not self.waiting and not self.running and not self.swapped:
                break
        # Future arrivals are unfinished too when the simulation horizon expires.
        for r in self.requests:
            if r.state not in ("done", "failed"):
                r.state, r.failure, r.finished = "failed", "step_limit", self.step
        return self.requests
