import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest  # noqa: E402

from kvsim import Engine, EngineConfig, WorkloadConfig, generate_workload, summarize, sweep_concurrency  # noqa: E402
from kvsim.pool import BlockPool  # noqa: E402
from kvsim.workload import Request  # noqa: E402

BASE = EngineConfig(gpu_kv_budget_tokens=2048, block_size=16, max_concurrency=64, prefill_tokens_per_step=256)


def burst(n, prompt=96, out=200, prefix=64, t=0):
    return [Request(id=i, arrival=t, prefix_tokens=prefix, user_tokens=prompt, output_tokens=out, max_output_tokens=out) for i in range(n)]


def test_block_pool_evicts_idle_prefix_before_failing():
    pool = BlockPool(gpu_blocks=10, cpu_blocks=0, prefix_blocks=4, prefix_cache=True)
    assert pool.attach_prefix() is False          # miss: prefix becomes resident
    pool.prefix_ready = True                     # prefix prefill completes
    assert pool.gpu_used == 4
    pool.detach_prefix()                          # last user done: still resident, evictable
    assert pool.prefix_evictable
    assert pool.allocate(8)                       # needs eviction of the prefix
    assert pool.prefix_resident is False and pool.stats.prefix_evictions == 1
    assert not pool.allocate(3)                   # 2 left, cannot
    with pytest.raises(MemoryError):              # and the prefix cannot come back yet
        pool.attach_prefix()
    pool.release(8)
    assert pool.attach_prefix() is False          # room again: re-prefilled as a miss
    assert pool.stats.prefix_misses == 2


def test_prefix_hit_skips_prefill_and_shares_blocks():
    reqs = burst(2, prompt=64, out=10, prefix=256, t=0)
    reqs[1].arrival = 5
    eng = Engine(BASE, reqs)
    out = eng.run()
    admits = [e for e in eng.events if e["event"] == "admit"]
    assert admits[0]["prefix_hit"] is False and admits[1]["prefix_hit"] is True
    # The miss prefills 320 tokens (2 steps at 256/step); the hit prefills 64 (1 step).
    assert out[0].ttft == 2 and out[1].ttft == 1
    assert eng.pool.stats.prefix_hits == 1 and eng.pool.stats.prefix_misses == 1


def test_no_pressure_when_everything_fits():
    out = Engine(BASE, burst(4, out=50)).run()
    assert all(r.state == "done" for r in out)
    assert all(r.max_pause == 0 and r.preemptions == 0 for r in out)


def test_reserve_max_never_preempts_but_queues():
    cfg = replace(BASE, allocation="reserve_max", recovery="fail")
    out = Engine(cfg, burst(12, out=300)).run()
    s = summarize(out, 10_000)
    assert s["failed"] == 0 and s["preemptions"] == 0 and s["pause_max"] == 0
    assert s["ttft_p95"] > 0                       # later arrivals waited for a full reservation


def test_lazy_without_recovery_fails_with_oom():
    cfg = replace(BASE, allocation="lazy", recovery="fail")
    out = Engine(cfg, burst(12, out=300)).run()
    assert any(r.failure == "out_of_memory" for r in out)
    assert all(r.state in ("done", "failed") for r in out)


def test_preempt_recompute_pauses_and_recomputes():
    cfg = replace(BASE, allocation="lazy", recovery="preempt_recompute")
    out = Engine(cfg, burst(12, out=300)).run()
    assert all(r.state == "done" for r in out)
    victims = [r for r in out if r.preemptions]
    assert victims
    for v in victims:
        assert v.recomputed_tokens >= v.prompt_tokens
        assert v.max_pause > 0 or v.ttft > 1        # stalled mid-stream or before first token
        assert v.generated == v.output_tokens        # the answer itself is never regenerated twice
    # Newest-first victim choice: the last admitted request is preempted first.
    first_preempt = next(e for e in eng_events(cfg) if e["event"] == "preempt")
    assert first_preempt["request"] == 11


def eng_events(cfg):
    eng = Engine(cfg, burst(12, out=300))
    eng.run()
    return eng.events


def test_offload_avoids_recompute_and_falls_back_without_cpu():
    with_cpu = replace(BASE, recovery="offload", cpu_kv_budget_tokens=8192)
    out = Engine(with_cpu, burst(12, out=300)).run()
    s = summarize(out, 1)
    assert s["failed"] == 0 and s["swapped_tokens"] > 0 and s["recomputed_tokens"] == 0
    no_cpu = replace(BASE, recovery="offload", cpu_kv_budget_tokens=0)
    out2 = Engine(no_cpu, burst(12, out=300)).run()
    s2 = summarize(out2, 1)
    assert s2["failed"] == 0 and s2["swapped_tokens"] == 0 and s2["recomputed_tokens"] > 0


def test_fp8_doubles_capacity_and_removes_pressure():
    fp16 = replace(BASE, recovery="preempt_recompute")
    fp8 = replace(fp16, kv_dtype="fp8")
    assert fp8.gpu_blocks == 2 * fp16.gpu_blocks
    s16 = summarize(Engine(fp16, burst(12, out=300)).run(), 1)
    s8 = summarize(Engine(fp8, burst(12, out=300)).run(), 1)
    assert s16["preemptions"] > 0 and s8["preemptions"] < s16["preemptions"]


def test_concurrency_limit_trades_ttft_for_smoothness():
    wl = generate_workload(WorkloadConfig(n_requests=80, arrival_rate=0.3, seed=3))
    cfg = replace(BASE, gpu_kv_budget_tokens=8192)
    res = sweep_concurrency(cfg, wl, [4, 64], ttft_slo=1e9, pause_slo=1e9)
    low, high = res["rows"]
    assert low["pause_p95"] <= high["pause_p95"]
    assert low["ttft_p95"] >= high["ttft_p95"]
    assert res["recommended"] in (4, 64)


def test_block_accounting_balances():
    cfg = replace(BASE, recovery="preempt_recompute")
    eng = Engine(cfg, burst(12, out=300))
    eng.run()
    assert eng.pool.private_used == 0 and eng.pool.cpu_used == 0
    assert eng.pool.prefix_refs == 0
    assert eng.pool.stats.peak_gpu_used <= cfg.gpu_blocks


def test_readmission_reserves_generated_context_before_recompute():
    cfg = replace(BASE, gpu_kv_budget_tokens=128, prefix_cache=False)
    req = Request(id=0, arrival=0, prefix_tokens=0, user_tokens=16, output_tokens=80, max_output_tokens=80)
    eng = Engine(cfg, [req])
    r = eng.requests[0]
    r.generated, r.blocks, r.state = 32, 3, "running"
    eng.running.append(r)
    assert eng.pool.allocate(r.blocks)
    eng._preempt(r)
    eng._admit()
    assert r.state == "prefill" and r.prefill_remaining == 48
    assert r.blocks == 3 and eng.pool.private_used == 3


def test_cold_prefix_is_not_a_hit_until_prefill_finishes():
    cfg = replace(BASE, prefill_tokens_per_step=64)
    reqs = burst(3, prompt=64, out=10, prefix=256)
    reqs[2].arrival = 6
    eng = Engine(cfg, reqs)
    out = eng.run()
    admits = [e for e in eng.events if e["event"] == "admit"]
    assert [e["prefix_hit"] for e in admits] == [False, False, True]
    assert [r.ttft for r in out] == [5, 5, 1]
    assert eng.pool.stats.prefix_misses == 2 and eng.pool.stats.prefix_hits == 1

    # Shared storage is allocated once, even while it is still being filled.
    tight = Engine(replace(cfg, gpu_kv_budget_tokens=96), burst(2, prompt=16, out=1, prefix=64))
    out = tight.run()
    assert all(r.admitted == 0 and r.state == "done" for r in out)


def test_offload_transfers_private_blocks_not_shared_prefix():
    cfg = replace(BASE, cpu_kv_budget_tokens=128, block_size=16)
    req = Request(id=0, arrival=0, prefix_tokens=64, user_tokens=17, output_tokens=80, max_output_tokens=80)
    eng = Engine(cfg, [req])
    r = eng.requests[0]
    r.blocks, r.uses_prefix, r.state = 2, True, "running"
    eng.pool.attach_prefix()
    assert eng.pool.allocate(2)
    eng.running.append(r)
    assert eng._offload(r)
    assert r.swapped_tokens == 32 and r.prefill_remaining == 64
    assert eng.pool.prefix_resident and eng.pool.prefix_refs == 1
    assert eng.pool.cpu_used == 2 and eng.pool.private_used == 0


def test_step_limit_marks_future_arrivals_failed_too():
    cfg = replace(BASE, max_steps=3)
    reqs = burst(1, out=20) + [Request(id=1, arrival=10, prefix_tokens=0, user_tokens=16, output_tokens=10, max_output_tokens=10)]
    eng = Engine(cfg, reqs)
    out = eng.run()
    assert all(r.state == "failed" and r.failure == "step_limit" for r in out)
    s = summarize(out, eng.step)
    assert s["requests"] == s["completed"] + s["failed"] == 2


def test_offload_preserves_unfinished_prefill_after_transfer():
    cfg = replace(BASE, cpu_kv_budget_tokens=128, prefill_tokens_per_step=64, prefix_cache=False)
    req = Request(id=0, arrival=0, prefix_tokens=0, user_tokens=128, output_tokens=10, max_output_tokens=10)
    eng = Engine(cfg, [req])
    r = eng.requests[0]
    r.blocks, r.prefill_remaining, r.state = 8, 128, "prefill"
    assert eng.pool.allocate(8)
    eng.running.append(r)
    assert eng._offload(r)
    assert r.prefill_after_swap == 128
    eng._admit()
    eng._decode()  # complete transfer, then restore prompt work
    assert r.generated == 0 and r.state == "prefill" and r.prefill_remaining == 128
    eng._decode()
    assert r.generated == 0 and r.prefill_remaining == 64
    eng._decode()
    assert r.generated == 1 and r.state == "running"


def test_metrics_percentiles_and_pauses():
    r = Request(id=0, arrival=0, prefix_tokens=0, user_tokens=1, output_tokens=4, max_output_tokens=4)
    r.token_steps = [3, 4, 10, 11]
    r.first_token, r.finished, r.generated, r.state = 3, 11, 4, "done"
    assert r.ttft == 3 and r.max_pause == 5 and r.total_pause == 5 and r.latency == 11
    s = summarize([r], 12)
    assert s["pause_p95"] == 5 and s["ttft_p50"] == 3 and s["completed"] == 1
