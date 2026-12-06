"""Block accounting for the GPU KV pool, the shared-prefix cache and CPU swap space."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class PoolStats:
    peak_gpu_used: int = 0
    prefix_evictions: int = 0
    prefix_hits: int = 0
    prefix_misses: int = 0
    pressure_events: int = 0
    samples: list = field(default_factory=list)   # (step, used, free) for plotting


class BlockPool:
    """Counts blocks; it does not track addresses.

    * ``private`` blocks belong to exactly one request.
    * ``prefix`` blocks hold the KV of the shared system prompt. They stay resident
      after the last user finishes (``refs == 0``) so the next request can reuse
      them, and are the first thing evicted under pressure because no running
      request needs them.
    """

    def __init__(self, gpu_blocks: int, cpu_blocks: int, prefix_blocks: int, prefix_cache: bool) -> None:
        self.gpu_total = gpu_blocks
        self.cpu_total = cpu_blocks
        self.prefix_blocks = prefix_blocks if prefix_cache else 0
        self.prefix_cache = prefix_cache
        self.private_used = 0
        self.cpu_used = 0
        self.prefix_resident = False
        self.prefix_ready = False
        self.prefix_refs = 0
        self.stats = PoolStats()

    # -- accounting ------------------------------------------------------------
    @property
    def gpu_used(self) -> int:
        return self.private_used + (self.prefix_blocks if self.prefix_resident else 0)

    @property
    def gpu_free(self) -> int:
        return self.gpu_total - self.gpu_used

    @property
    def prefix_evictable(self) -> bool:
        return self.prefix_resident and self.prefix_refs == 0

    def can_allocate(self, n: int) -> bool:
        return self.gpu_free >= n or (self.prefix_evictable and self.gpu_free + self.prefix_blocks >= n)

    def allocate(self, n: int) -> bool:
        """Allocate ``n`` private blocks, evicting an idle prefix cache first if needed."""
        if n <= 0:
            return True
        if self.gpu_free < n and self.prefix_evictable and self.gpu_free + self.prefix_blocks >= n:
            self.prefix_resident = False
            self.prefix_ready = False
            self.stats.prefix_evictions += 1
        if self.gpu_free < n:
            return False
        self.private_used += n
        self.stats.peak_gpu_used = max(self.stats.peak_gpu_used, self.gpu_used)
        return True

    def release(self, n: int) -> None:
        self.private_used -= n
        assert self.private_used >= 0, "released more blocks than allocated"

    # -- shared prefix -----------------------------------------------------------
    def attach_prefix(self) -> bool:
        """Return True only when resident prefix KV has completed prefill."""
        if not self.prefix_cache:
            return False
        if self.prefix_resident:
            self.prefix_refs += 1
            if self.prefix_ready:
                self.stats.prefix_hits += 1
            else:
                self.stats.prefix_misses += 1
            return self.prefix_ready
        if self.gpu_free >= self.prefix_blocks:
            self.prefix_resident = True
            self.prefix_refs = 1
            self.stats.prefix_misses += 1
            self.stats.peak_gpu_used = max(self.stats.peak_gpu_used, self.gpu_used)
            return False
        raise MemoryError("no room for prefix")

    def detach_prefix(self) -> None:
        if self.prefix_cache:
            self.prefix_refs -= 1
            assert self.prefix_refs >= 0

    # -- cpu swap ------------------------------------------------------------------
    def swap_out(self, n: int) -> bool:
        if self.cpu_total - self.cpu_used < n:
            return False
        self.release(n)
        self.cpu_used += n
        return True

    def swap_in(self, n: int) -> bool:
        if not self.allocate(n):
            return False
        self.cpu_used -= n
        return True

    def drop_swapped(self, n: int) -> None:
        self.cpu_used -= n

    def sample(self, step: int) -> None:
        self.stats.samples.append((step, self.gpu_used, self.gpu_free))
