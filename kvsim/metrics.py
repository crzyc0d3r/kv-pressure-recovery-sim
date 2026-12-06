"""Turn per-request timelines into the numbers that matter to users."""

from __future__ import annotations

import math
from typing import Dict, List

from .workload import Request


def percentile(values: List[float], p: float) -> float:
    if not values:
        return math.nan
    s = sorted(values)
    k = (len(s) - 1) * p / 100
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] if lo == hi else s[lo] + (s[hi] - s[lo]) * (k - lo)


def summarize(requests: List[Request], steps: int, pool_stats=None) -> Dict[str, float]:
    done = [r for r in requests if r.state == "done"]
    failed = [r for r in requests if r.state == "failed"]
    ttft = [r.ttft for r in done]
    pauses = [r.max_pause for r in done]
    tokens = sum(r.generated for r in done)
    out = {
        "requests": len(requests),
        "completed": len(done),
        "failed": len(failed),
        "steps": steps,
        "ttft_p50": percentile(ttft, 50),
        "ttft_p95": percentile(ttft, 95),
        "pause_p50": percentile(pauses, 50),
        "pause_p95": percentile(pauses, 95),
        "pause_max": max(pauses) if pauses else 0,
        "paused_share": (sum(1 for p in pauses if p > 0) / len(pauses)) if pauses else 0.0,
        "latency_p95": percentile([r.latency for r in done], 95),
        "tokens_per_step": tokens / steps if steps else 0.0,
        "preemptions": sum(r.preemptions for r in requests),
        "recomputed_tokens": sum(r.recomputed_tokens for r in requests),
        "swapped_tokens": sum(r.swapped_tokens for r in requests),
    }
    if pool_stats is not None:
        out.update(
            peak_gpu_blocks=pool_stats.peak_gpu_used,
            prefix_hits=pool_stats.prefix_hits,
            prefix_misses=pool_stats.prefix_misses,
            prefix_evictions=pool_stats.prefix_evictions,
            pressure_events=pool_stats.pressure_events,
        )
    return out


COLUMNS = [
    ("completed", "done", "{:d}"),
    ("failed", "fail", "{:d}"),
    ("ttft_p50", "ttft p50", "{:.0f}"),
    ("ttft_p95", "ttft p95", "{:.0f}"),
    ("pause_p95", "pause p95", "{:.0f}"),
    ("pause_max", "pause max", "{:d}"),
    ("paused_share", "paused %", "{:.0%}"),
    ("tokens_per_step", "tok/step", "{:.1f}"),
    ("preemptions", "preempt", "{:d}"),
    ("recomputed_tokens", "recomp tok", "{:d}"),
    ("swapped_tokens", "swap tok", "{:d}"),
    ("prefix_evictions", "pfx evict", "{:d}"),
]


def table(rows: List[Dict], label_key: str = "label") -> str:
    headers = [label_key] + [h for _, h, _ in COLUMNS]
    body = []
    for row in rows:
        cells = [str(row.get(label_key, ""))]
        for key, _, fmt in COLUMNS:
            v = row.get(key, "")
            try:
                cells.append(fmt.format(v) if v == v else "-")   # NaN check
            except (ValueError, TypeError):
                cells.append(str(v))
        body.append(cells)
    widths = [max(len(h), *(len(r[i]) for r in body)) for i, h in enumerate(headers)]
    line = lambda cells: "  ".join(c.ljust(w) if i == 0 else c.rjust(w) for i, (c, w) in enumerate(zip(cells, widths)))
    return "\n".join([line(headers), line(["-" * w for w in widths])] + [line(r) for r in body])
