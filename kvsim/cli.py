"""Command-line entry points.

    python -m kvsim compare                 # five policies, same workload, side by side
    python -m kvsim run --recovery offload --cpu-kv 8192 --concurrency 24
    python -m kvsim sweep --recovery preempt_recompute --ttft-slo 60 --pause-slo 8
    python -m kvsim trace                   # token timeline of the worst-paused request
    python -m kvsim trace --request 40      # ... or of one specific request
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, replace

from .config import EngineConfig, WorkloadConfig
from .engine import Engine
from .metrics import summarize, table
from .sweep import run_once, sweep_concurrency
from .workload import generate_workload


def add_common(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--gpu-kv", type=int, default=16384, help="GPU KV capacity in tokens at fp16")
    ap.add_argument("--cpu-kv", type=int, default=0, help="CPU offload capacity in tokens (0 = none)")
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--kv-dtype", default="fp16", choices=["fp16", "bf16", "fp8", "int4"])
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--allocation", default="lazy", choices=["lazy", "reserve_max"])
    ap.add_argument("--recovery", default="preempt_recompute", choices=["fail", "preempt_recompute", "offload"])
    ap.add_argument("--no-prefix-cache", action="store_true")
    ap.add_argument("--requests", type=int, default=200)
    ap.add_argument("--rate", type=float, default=0.2, help="arrivals per step")
    ap.add_argument("--system-prompt", type=int, default=256)
    ap.add_argument("--max-output", type=int, default=512)
    ap.add_argument("--seed", type=int, default=7)


def build(args) -> tuple[EngineConfig, list]:
    cfg = EngineConfig(
        gpu_kv_budget_tokens=args.gpu_kv,
        cpu_kv_budget_tokens=args.cpu_kv,
        block_size=args.block_size,
        kv_dtype=args.kv_dtype,
        max_concurrency=args.concurrency,
        allocation=args.allocation,
        recovery=args.recovery,
        prefix_cache=not args.no_prefix_cache,
    )
    wl = WorkloadConfig(n_requests=args.requests, arrival_rate=args.rate, system_prompt_tokens=args.system_prompt, max_output_tokens=args.max_output, seed=args.seed)
    return cfg, generate_workload(wl)


def cmd_run(args) -> int:
    cfg, reqs = build(args)
    s = run_once(cfg, reqs)
    s["label"] = f"{cfg.allocation}/{cfg.recovery}/{cfg.kv_dtype}/c{cfg.max_concurrency}"
    print(f"GPU blocks: {cfg.gpu_blocks} ({cfg.block_size} tokens each, {cfg.kv_dtype}); CPU blocks: {cfg.cpu_blocks}")
    print(table([s]))
    if args.json:
        print(json.dumps(s, indent=2))
    return 0


def cmd_compare(args) -> int:
    cfg, reqs = build(args)
    cpu = args.cpu_kv or 2 * args.gpu_kv
    variants = [
        ("queue only (reserve max output)", replace(cfg, allocation="reserve_max", recovery="fail")),
        ("lazy + fail (no recovery path)", replace(cfg, allocation="lazy", recovery="fail")),
        ("lazy + preempt & recompute", replace(cfg, allocation="lazy", recovery="preempt_recompute")),
        ("lazy + offload to CPU", replace(cfg, allocation="lazy", recovery="offload", cpu_kv_budget_tokens=cpu)),
        ("lazy + preempt, fp8 KV cache", replace(cfg, allocation="lazy", recovery="preempt_recompute", kv_dtype="fp8")),
        ("lazy + preempt, no prefix cache", replace(cfg, allocation="lazy", recovery="preempt_recompute", prefix_cache=False)),
    ]
    rows = []
    for label, c in variants:
        s = run_once(c, reqs)
        s["label"] = label
        rows.append(s)
    print(f"workload: {len(reqs)} requests, {args.rate}/step, shared prefix {args.system_prompt} tok, GPU KV {args.gpu_kv} tok (fp16), concurrency cap {cfg.max_concurrency}")
    print(table(rows, "label"))
    print("\nttft = steps from arrival to first token; pause = longest mid-stream gap (steps); tok/step = decode throughput")
    return 0


def cmd_sweep(args) -> int:
    cfg, reqs = build(args)
    levels = [int(x) for x in args.levels.split(",")] if args.levels else [2, 4, 8, 12, 16, 24, 32, 48, 64]
    res = sweep_concurrency(cfg, reqs, levels, args.ttft_slo, args.pause_slo)
    for r in res["rows"]:
        r["label"] = f"c={r['concurrency']}{' *' if r['within_slo'] else ''}"
    print(f"policy: {cfg.allocation}/{cfg.recovery}/{cfg.kv_dtype}; SLO: ttft p95 <= {args.ttft_slo}, pause p95 <= {args.pause_slo}")
    print(table(res["rows"], "label"))
    print("\n* = within both SLOs")
    print(f"recommended max_concurrency: {res['recommended']}" if res["recommended"] else "no level meets both SLOs; relax an SLO, add memory, or change the recovery policy")
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=[k for k in res["rows"][0] if k != "label"])
            w.writeheader()
            for r in res["rows"]:
                w.writerow({k: v for k, v in r.items() if k != "label"})
        print(f"wrote {args.csv}")
    return 0


def cmd_trace(args) -> int:
    cfg, reqs = build(args)
    eng = Engine(cfg, reqs)
    out = eng.run()
    if args.request is None:   # --worst: the request with the longest mid-stream pause
        r = max(out, key=lambda x: (x.max_pause, x.preemptions))
    else:
        r = next(x for x in out if x.id == args.request)
    print(f"request {r.id}: arrival={r.arrival} prompt={r.prompt_tokens} (prefix {r.prefix_tokens}) output={r.output_tokens} state={r.state}")
    print(f"  admitted={r.admitted} first_token={r.first_token} finished={r.finished} ttft={r.ttft} max_pause={r.max_pause} preemptions={r.preemptions} recomputed={r.recomputed_tokens} swapped={r.swapped_tokens}")
    gaps = [(a, b - a - 1) for a, b in zip(r.token_steps, r.token_steps[1:]) if b - a - 1 > 0]
    print("  pauses (after token at step, length):", gaps[:10] if gaps else "none")
    print("  events:")
    for e in [e for e in eng.events if e["request"] == r.id]:
        print("   ", e)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="kvsim", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run"); add_common(p); p.add_argument("--json", action="store_true"); p.set_defaults(fn=cmd_run)
    p = sub.add_parser("compare"); add_common(p); p.set_defaults(fn=cmd_compare)
    p = sub.add_parser("sweep"); add_common(p)
    p.add_argument("--levels", default="", help="comma-separated concurrency levels")
    p.add_argument("--ttft-slo", type=float, default=60.0)
    p.add_argument("--pause-slo", type=float, default=8.0)
    p.add_argument("--csv", default="")
    p.set_defaults(fn=cmd_sweep)
    p = sub.add_parser("trace"); add_common(p); p.add_argument("--request", type=int, default=None, help="request id (default: the request with the longest pause)"); p.set_defaults(fn=cmd_trace)
    args = ap.parse_args(argv)
    return args.fn(args)
