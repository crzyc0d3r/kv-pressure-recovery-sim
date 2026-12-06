# kv-pressure-recovery-sim

A small, dependency-free simulator of what an LLM serving engine does when it
runs out of KV cache memory — and what that does to the two delays users
actually feel: the **wait before the first token** and **pauses after streaming
has begun**.

## Why

An LLM response can start streaming normally, then freeze while other requests
on the same GPU keep generating. One cause is KV cache memory pressure: the
server already holds cache data for several requests and has no room to keep
all of them progressing. The same pressure can show up as a queue before an
answer starts *or* a pause after it has begun, depending on how the engine
manages memory:

| Mechanism | What it does | What the user sees |
|---|---|---|
| **Queueing** (`reserve_max`) | Admit a request only when its prompt *and full maximum output* fit. Nothing ever needs to grow. | Long time-to-first-token, never a mid-stream pause. Wastes capacity on reservations most answers never use. |
| **Lazy allocation, no recovery** (`fail`) | Allocate blocks as tokens are generated; if the pool is full, the request dies with an out-of-memory error. | Fast starts, random failures. |
| **Preemption + recomputation** (`preempt_recompute`) | Evict the newest running request, free its blocks, re-admit it later and re-prefill its prompt *plus everything it had already generated*. | A pause mid-stream equal to the scheduling delay plus the recompute. Repeated preemptions keep the server up while making latency unacceptable. |
| **KV offloading** (`offload`) | Move the victim's private blocks to CPU memory and copy them back later; the shared prefix stays on GPU. Nothing is recomputed, but both transfers take time. | Shorter pauses for this sample, at the cost of transfer traffic. Falls back to recompute when CPU space runs out. |
| **KV quantization** (`--kv-dtype fp8`) | Halve the bytes per cached token so the same GPU holds twice as many requests. | Pressure disappears for this workload — whether quality holds must be tested on the real model. |
| **Prefix caching** | Keep the KV of the shared system prompt after a request finishes; evict it first under pressure (no running request needs it). | Shorter first-token waits on a hit; a later request simply recomputes the prefix after an eviction. |

The simulator reports both delays separately. A single end-to-end latency
number cannot tell you which one a user experienced, and the fix for each is
different: pauses during generation point to allowing **fewer** concurrent
requests; long first-token waits point to the opposite.

## Architecture

```mermaid
flowchart LR
    W[workload.py<br/>Poisson arrivals · shared prefix<br/>true vs declared output length] --> Q[FIFO queue]
    Q -->|admit: blocks + concurrency| R[running set]
    R -->|1 token / step| T[token timeline<br/>TTFT · mid-stream gaps]
    R -->|needs a new block| P{pool.py<br/>GPU blocks free?}
    P -->|yes| R
    P -->|idle prefix cache| EV[evict shared prefix] --> R
    P -->|no| REC{recovery policy}
    REC -->|fail| X[OOM failure]
    REC -->|preempt_recompute| Q
    REC -->|offload| CPU[CPU swap space] -->|swap in| R
    T --> M[metrics.py<br/>p50/p95 TTFT · p95 pause · throughput]
    M --> S[sweep.py<br/>raise max_concurrency until<br/>an SLO breaks]
```

Time is counted in **steps**: one step is one decode iteration in which every
running request that has finished prefill emits one token. There is no compute
model — throughput is bounded only by memory and the concurrency cap — so the
numbers are about KV pressure, not absolute GPU performance.

Every request in a workload uses the same shared prefix. Its blocks can be
shared during prefill, but the cache is reusable only after a request finishes
prefill; concurrent cold arrivals each pay their full prefill cost. This is a
conservative readiness model, rather than token-by-token prefix publication.
Swap traffic counts the allocated private block capacity, including padding,
once per offload; the delay charges both directions at the configured transfer
rate. The `recomp tok` counter counts full logical contexts selected for
recomputation; a resident prefix can reduce the actual prefill work. At the
simulation horizon, every unfinished request, including future arrivals, is
reported as a `step_limit` failure; the pool remains a snapshot at that horizon.
An offloaded request finishes any pending prefill after its transfer completes.
No real GPU, inference engine, numerical
quantization, quality evaluation, or bandwidth benchmark is run.

## Code map

| Path | Responsibility |
|---|---|
| `kvsim/config.py` | `EngineConfig` (GPU/CPU KV budgets, block size, `kv_dtype`, `max_concurrency`, `allocation`, `recovery`, prefill and transfer rates) and `WorkloadConfig`. |
| `kvsim/__init__.py` | Public imports for the engine, configuration, workload, metrics and sweep helpers. |
| `kvsim/workload.py` | `Request` with its runtime timeline and derived metrics (`ttft`, `max_pause`, `total_pause`); `generate_workload()` for seeded Poisson arrivals with a shared system prompt. |
| `kvsim/pool.py` | `BlockPool`: private vs shared-prefix block accounting, idle-prefix eviction before failure, CPU swap space, peak/eviction/pressure statistics. |
| `kvsim/engine.py` | `Engine.run()`: per-step decode/prefill, block growth, pressure recovery (fail / preempt+recompute / offload with fallback), swap-in, FIFO admission with `lazy` or `reserve_max` allocation, prefix-cache hits, event log. |
| `kvsim/metrics.py` | `summarize()` → completed/failed, TTFT and pause percentiles, share of paused answers, tokens per step, preemptions, recomputed and swapped tokens; `table()` renderer. |
| `kvsim/sweep.py` | `sweep_concurrency()`: same workload at increasing `max_concurrency`; recommends the highest-throughput level whose p95 TTFT and p95 pause both meet the SLOs. |
| `kvsim/cli.py`, `kvsim/__main__.py` | `compare`, `run`, `sweep` (optional CSV), `trace` subcommands. |
| `tests/test_engine.py` | 16 tests: prefix eviction and readiness, prefix hits skipping prefill, reserve-max never preempting, lazy+fail OOM, recompute allocation and newest-first victims, offload traffic, saved prefill and fallback, fp8 capacity, concurrency trade-off, block balance, step-limit accounting, metric maths. |

## Run

```bash
pip install -r requirements.txt      # pytest only; the simulator is standard library
python -m pytest -q

python -m kvsim compare              # six policies on the same workload
python -m kvsim sweep --rate 0.18 --levels 32,40,48,56,64 --ttft-slo 80 --pause-slo 8
python -m kvsim trace                # timeline of the request with the longest pause
python -m kvsim run --recovery offload --cpu-kv 32768 --concurrency 24 --json
```

### Sample: six policies, one workload

```
workload: 200 requests, 0.2/step, shared prefix 256 tok, GPU KV 16384 tok (fp16), concurrency cap 64
label                            done  fail  ttft p50  ttft p95  pause p95  pause max  paused %  tok/step  preempt  recomp tok  swap tok
queue only (reserve max output)   200     0       552      1074          0          0        0%      21.6        0           0         0
lazy + fail (no recovery path)    179    21         1         4          0          0        0%      32.6        0           0         0
lazy + preempt & recompute        200     0         1        98         26         74       29%      37.3      140       57573         0
lazy + offload to CPU             200     0         1       103         20         34       26%      37.3      213           0     31744
lazy + preempt, fp8 KV cache      200     0         1         1          0          0        0%      37.3        0           0         0
lazy + preempt, no prefix cache   200     0       381       748         24         70       32%      24.9      115       46143         0
```

Reading it: queueing moves all the waiting to the front of the answer;
lazy allocation without a recovery path fails 10 % of requests; preemption
keeps everyone alive but 29 % of answers freeze mid-stream (p95 26 steps, worst
74); offloading shortens the worst stalls; halving the KV footprint removes the
pressure entirely for this load; and losing the prefix cache costs both memory
and first-token latency.

### Sample: finding the concurrency limit

```
policy: lazy/preempt_recompute/fp16; SLO: ttft p95 <= 80.0, pause p95 <= 8.0
label   done  fail  ttft p50  ttft p95  pause p95  pause max  paused %  tok/step  preempt  recomp tok
c=32     200     0       254       453          0          0        0%      27.2        0           0
c=40     200     0       107       206          0          0        0%      31.9        0           0
c=48 *   200     0         6        69          5         47       10%      34.7       34       14470
c=56     200     0         1        48         18         46       17%      34.7       87       36283
c=64     200     0         1        48         18         46       17%      34.7       87       36283
recommended max_concurrency: 48
```

Fewer simultaneous requests → less competition for KV memory and no pauses,
but more incoming requests wait before their answers begin. The sweep makes
that trade-off explicit for *your* prompt and output lengths, and a
`trace` shows exactly where a given answer stalled:

```
request 146: arrival=688 prompt=468 (prefix 256) output=284 state=done
  admitted=771 first_token=772 finished=1129 ttft=84 max_pause=74 preemptions=2 recomputed=938
  pauses (after token at step, length): [(772, 74)]
```

## Mapping to real engines

The policies mirror knobs in production servers; the simulator exists to build
intuition before you turn them:

* [vLLM](https://github.com/vllm-project/vllm) — PagedAttention block pool
  (`--block-size`), `--max-num-seqs` (concurrency cap), FCFS preemption with
  recomputation, `--kv-cache-dtype fp8`, CPU offloading, automatic prefix caching.
* [SGLang](https://github.com/sgl-project/sglang) — RadixAttention prefix
  sharing and retract-and-recompute under memory pressure.
* [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM) — paged KV cache with
  host-memory offloading and KV cache quantization.

Measure the same two numbers on the real system: how long users wait for an
answer to start, and how long it pauses once streaming — then raise
concurrency with realistic prompts and outputs until one of them breaks.
