"""Find the concurrency limit an application can tolerate.

Raise ``max_concurrency`` step by step on the same workload and measure both
delays. The recommended limit is the largest value whose p95 time-to-first-token
and p95 mid-stream pause both stay inside the SLOs. A single total-latency
number cannot distinguish "waited to start" from "stalled while streaming", so
both are reported.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Dict, Iterable, List, Optional

from .config import EngineConfig
from .engine import Engine
from .metrics import summarize
from .workload import Request


def run_once(cfg: EngineConfig, requests: List[Request]) -> Dict:
    eng = Engine(cfg, requests)
    reqs = eng.run()
    return summarize(reqs, eng.step, eng.pool.stats)


def sweep_concurrency(cfg: EngineConfig, requests: List[Request], levels: Iterable[int], ttft_slo: float, pause_slo: float) -> Dict:
    rows = []
    for c in levels:
        s = run_once(replace(cfg, max_concurrency=c), requests)
        s["label"] = str(c)
        s["concurrency"] = c
        s["within_slo"] = s["failed"] == 0 and s["ttft_p95"] <= ttft_slo and s["pause_p95"] <= pause_slo
        rows.append(s)
    ok = [r for r in rows if r["within_slo"]]
    best: Optional[Dict] = max(ok, key=lambda r: (r["tokens_per_step"], r["concurrency"])) if ok else None
    return {"rows": rows, "recommended": best["concurrency"] if best else None, "ttft_slo": ttft_slo, "pause_slo": pause_slo}
