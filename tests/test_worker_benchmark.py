"""Benchmark jobs in the worker (calibration, #4): measurements taken in the worker process, no uploads, the time limit.

The engine is the mock adapter; a fake `torch` in `sys.modules` stands in for the one Wan2GP imports, as in
`test_worker_peak_vram.py`. The fake core validates every request against the contract.
"""

from __future__ import annotations

import sys
import threading
import time
import types
from dataclasses import replace

import pytest
from test_worker_loop import ENROLLMENT_TOKEN, FakeCore, make_job, start_loop, wait_closed
from test_worker_peak_vram import MIB, FakeCuda

from cinewright.api.schemas import JobKind
from cinewright_worker.adapter import EngineStatus
from cinewright_worker.benchmark import MIN_TIMED_SPAN_S, POLL_INTERVAL_S, TIME_LIMIT_CODE, BenchmarkProbe, resident_bytes
from cinewright_worker.client import WorkerClient
from cinewright_worker.engines.mock import MockAdapter
from cinewright_worker.loop import WorkerLoop


class MeasuringCuda(FakeCuda):
    """Also has `mem_get_info`, which counts every process on the GPU: the benchmark must not read it."""

    def __init__(self, **options) -> None:
        super().__init__(**options)
        self.order: list[str] = []
        self.mem_get_info_calls = 0

    def reset_peak_memory_stats(self) -> None:
        super().reset_peak_memory_stats()
        self.order.append("reset")

    def max_memory_allocated(self) -> int:
        self.order.append("read")
        return super().max_memory_allocated()

    def mem_get_info(self) -> tuple[int, int]:
        self.mem_get_info_calls += 1
        return 1 * 1024 * MIB, 16 * 1024 * MIB  # 15 GB used by all processes: not the model's peak


@pytest.fixture
def core():
    fake = FakeCore()
    yield fake
    fake.shutdown()
    assert fake.violations == []


def benchmark_job(**options):
    time_limit = options.pop("time_limit_s", 600.0)
    return make_job(engine_model="mock-video", **options).model_copy(update={"kind": JobKind.BENCHMARK, "time_limit_s": time_limit})


def run_benchmark(core: FakeCore, tmp_path, adapter: MockAdapter | None = None, **job) -> None:
    core.queue.append(benchmark_job(**job))
    _, thread, result = start_loop(core, tmp_path, adapter=adapter, once=True)
    wait_closed(core, thread)
    assert result == [0]


def test_a_benchmark_completes_with_its_measurements_and_uploads_nothing(core, tmp_path, monkeypatch):
    cuda = MeasuringCuda(peak_bytes=9_876 * MIB)
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=cuda))

    run_benchmark(core, tmp_path, params={"steps": 3})

    [completion] = core.completed
    assert completion.outputs == [] and core.uploads == {}
    assert completion.measurements is not None
    assert completion.measurements.peak_vram_mb == 9_876  # max_memory_allocated() after reset_peak_memory_stats()
    assert cuda.order == ["reset", "read"] and cuda.mem_get_info_calls == 0  # not mem_get_info()
    assert completion.measurements.ram_offload_mb is None or completion.measurements.ram_offload_mb > 0
    # The same single reading went out as the job's log event, before the completion.
    assert [event.data["peak_vram_mb"] for event in core.events if "peak_vram_mb" in event.data] == [9_876]


def test_a_benchmark_measures_seconds_per_step_from_the_engine_s_progress(core, tmp_path):
    # Steps slower than the worker's poll interval, so each step is seen; the span exceeds MIN_TIMED_SPAN_S.
    run_benchmark(core, tmp_path, adapter=MockAdapter(models=("mock-video",), step_seconds=0.4), params={"steps": 5})

    [completion] = core.completed
    assert 0.3 < completion.measurements.seconds_per_step < 0.6


def test_a_benchmark_without_torch_completes_with_null_vram(core, tmp_path, monkeypatch):
    monkeypatch.delitem(sys.modules, "torch", raising=False)

    run_benchmark(core, tmp_path, params={"steps": 3})

    [completion] = core.completed
    assert completion.measurements.peak_vram_mb is None
    assert "torch" not in sys.modules


def test_a_benchmark_is_stopped_and_failed_at_its_time_limit(core, tmp_path):
    adapter = MockAdapter(models=("mock-video",), step_seconds=0.1)

    started = time.monotonic()
    run_benchmark(core, tmp_path, adapter=adapter, params={"steps": 200}, time_limit_s=0.3)

    assert time.monotonic() - started < 10  # 200 steps of 0.1 s would take 20 s
    [failure] = core.failed
    assert failure.error.code == TIME_LIMIT_CODE and not failure.error.retryable
    assert "time limit of 0.3 s" in failure.error.message
    assert core.completed == []


def test_a_preempted_benchmark_counts_its_time_limit_again_from_its_next_lease(core, tmp_path):
    # Limit 3 s. The first lease runs about 2.2 s before the preemption; the second one takes about 1 s, more than the
    # 0.8 s the first lease left, and still completes: the limit counts from each lease's start, not from the first.
    adapter = MockAdapter(models=("mock-video",), step_seconds=0.05)
    core.queue.append(benchmark_job(params={"steps": 200}, time_limit_s=3.0))
    core.queue.append(benchmark_job(params={"steps": 20}, time_limit_s=3.0).model_copy(update={"lease_id": "lease-again"}))
    loop, thread, _ = start_loop(core, tmp_path, adapter=adapter)

    def preempt_after_a_while() -> None:
        while not core.events:
            time.sleep(0.01)
        time.sleep(2.2)
        core.preempt_on_events = True

    threading.Thread(target=preempt_after_a_while, daemon=True).start()
    deadline = time.monotonic() + 15
    while not core.completed:
        assert time.monotonic() < deadline and not any(f.error.code == TIME_LIMIT_CODE for f in core.failed), core.failed
        time.sleep(0.01)
    loop.stop.set()
    thread.join(5)
    assert [(f.lease_id, f.error.code, f.error.retryable) for f in core.failed] == [("lease-job-1", "preempted", True)]
    [completion] = core.completed
    assert completion.lease_id == "lease-again" and completion.measurements is not None


def test_a_generation_job_has_no_time_limit_and_uploads_its_outputs(core, tmp_path):
    core.queue.append(make_job(params={"steps": 3}))
    _, thread, _ = start_loop(core, tmp_path, once=True)
    wait_closed(core, thread)
    [completion] = core.completed
    assert completion.measurements is None and len(completion.outputs) == 1


# ---------------------------------------------------------------------- the probe


class Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def status(phase: str, step: int | None, total: int | None = None) -> EngineStatus:
    return EngineStatus(state="running", phase=phase, step=step, total_steps=total)


def test_seconds_per_step_count_only_denoising_steps_of_one_pass():
    clock = Clock()
    probe = BenchmarkProbe(clock=clock, resident=lambda: None)
    timeline = [
        (0.0, status("loading", 1, 40)),  # loading counts blocks as steps of another phase
        (5.0, status("loading", 40, 40)),
        (6.0, status("inference_stage_1", 0, 4)),
        (7.0, status("inference_stage_1", 1, 4)),
        (7.4, status("inference_stage_1", 1, 4)),  # the same step at the next poll: its first sighting counts
        (9.0, status("inference_stage_1", 2, 4)),
        (11.0, status("inference_stage_1", 4, 4)),  # two steps between polls
        (30.0, status("inference_stage_2", 0, 4)),  # the gap between the passes is no step
        (31.0, status("inference_stage_2", 2, 4)),
        (40.0, status("decoding", 4, 4)),
    ]
    for at, observed in timeline:
        clock.now = 100.0 + at
        probe.observe(observed)
    # Pass 1: 5 s for 4 steps, pass 2: 1 s for 2 steps.
    assert probe.seconds_per_step() == pytest.approx(6.0 / 6)


def test_steps_that_count_tiles_or_loading_blocks_are_not_timed():
    # LTX-2's tiled second pass and a model reload report an `inference` phase with a unit; the adapter's denoising-step
    # rule skips them, and so does the probe, or 9 tiles in 1 s would count as nine fast steps.
    clock = Clock()
    probe = BenchmarkProbe(clock=clock, resident=lambda: None)
    timeline = [
        (0.0, status("inference", 0, 3)),
        (3.0, status("inference", 3, 3)),  # 3 s for 3 denoising steps
        (3.1, replace(status("inference", 0, 9), unit="tiles")),
        (4.1, replace(status("inference", 9, 9), unit="tiles")),
        (4.2, replace(status("inference", 1, 40), unit="blocks")),
        (4.3, replace(status("inference", 40, 40), unit="blocks")),
    ]
    for at, observed in timeline:
        clock.now = 100.0 + at
        probe.observe(observed)
    assert probe.seconds_per_step() == pytest.approx(1.0)


def test_a_model_load_in_the_middle_of_a_pass_is_not_timed_as_a_step():
    # A two-expert model loads its second expert mid-pass under the stale `inference` phase, counting blocks.
    clock = Clock()
    probe = BenchmarkProbe(clock=clock, resident=lambda: None)
    timeline = [
        (0.0, status("inference", 1, 4)),
        (0.1, replace(status("inference", 1, 40), unit="blocks")),
        (30.0, replace(status("inference", 40, 40), unit="blocks")),
        (31.0, status("inference", 2, 4)),
        (33.0, status("inference", 4, 4)),
    ]
    for at, observed in timeline:
        clock.now = 100.0 + at
        probe.observe(observed)
    assert probe.seconds_per_step() == pytest.approx(1.0)  # only 2/4 -> 4/4; the 31 s around the load count for nothing


def test_seconds_per_step_need_a_timed_span_of_several_poll_intervals():
    assert MIN_TIMED_SPAN_S == pytest.approx(5 * POLL_INTERVAL_S)  # the two are coupled: a step is seen at most a poll late
    clock = Clock()
    probe = BenchmarkProbe(clock=clock, resident=lambda: None)
    for at, step in ((0.0, 1), (0.1, 2), (0.2, 3)):
        clock.now = 100.0 + at
        probe.observe(status("inference", step, 8))
    assert probe.seconds_per_step() is None  # 0.2 s < MIN_TIMED_SPAN_S
    clock.now = 100.0 + MIN_TIMED_SPAN_S
    probe.observe(status("inference", 5, 8))
    assert probe.seconds_per_step() == pytest.approx(MIN_TIMED_SPAN_S / 4, abs=1e-3)


def test_a_fast_four_step_pass_shorter_than_a_second_gets_seconds_per_step():
    # Z-Image Turbo's 4 benchmark steps at about 0.3 s each, seen at the benchmark's poll interval: 0.9 s of steps.
    clock = Clock()
    probe = BenchmarkProbe(clock=clock, resident=lambda: None)
    clock.now = 100.0
    probe.observe(status("loading", 1, 1))
    for step in range(5):
        clock.now = 101.0 + step * 0.3 + POLL_INTERVAL_S / 2  # each step seen up to one poll late
        probe.observe(status("inference", step, 4))
    assert probe.seconds_per_step() == pytest.approx(0.3)


def test_the_worker_polls_a_benchmark_fast_enough_to_time_quick_steps(core, tmp_path):
    # A generation poll interval of 0.5 s would see at most two of these steps; the benchmark polls every POLL_INTERVAL_S.
    class CountingAdapter(MockAdapter):
        polls = 0

        def status(self, engine_job_id: str) -> EngineStatus:
            CountingAdapter.polls += 1
            return super().status(engine_job_id)

    adapter = CountingAdapter(models=("mock-video",), step_seconds=0.25)
    loop = WorkerLoop(
        adapter,
        WorkerClient(core.url, timeout=5),
        ENROLLMENT_TOKEN,
        lease_wait=0.2,
        poll_interval=0.5,
        event_interval=0.02,
        preview_interval=0,
        heartbeat_interval=0.02,
        register_timeout=2,
        retry_interval=0.05,
        work_dir=str(tmp_path),
        once=True,
    )
    core.queue.append(benchmark_job(params={"steps": 4}))  # 1 s of steps, 0.75 s timed between the first and last
    result: list = []
    thread = threading.Thread(target=lambda: result.append(loop.run()), daemon=True)
    thread.start()
    wait_closed(core, thread)
    assert result == [0]
    [completion] = core.completed
    seconds_per_step = completion.measurements.seconds_per_step
    assert seconds_per_step is not None and 0.2 <= seconds_per_step < 0.6  # a slow machine only adds time
    assert CountingAdapter.polls >= 8  # 1 s of steps: about 20 polls at POLL_INTERVAL_S, at most 3 at the 0.5 s interval


def test_the_probe_keeps_the_peak_resident_memory_of_its_samples():
    readings = iter([2_000 * MIB, None, 6_000 * MIB, 3_000 * MIB])
    probe = BenchmarkProbe(resident=lambda: next(readings))
    for _ in range(3):
        probe.observe(status("inference", None))
    assert probe.measurements(peak_vram_mb=None) == {"seconds_per_step": None, "peak_vram_mb": None, "ram_offload_mb": 6_000}


def test_a_failing_memory_reading_never_breaks_the_job():
    def broken() -> int:
        raise OSError("access denied")

    probe = BenchmarkProbe(resident=broken)
    probe.observe(status("inference", 1, 4))
    assert probe.measurements(peak_vram_mb=12)["ram_offload_mb"] is None


def test_the_resident_memory_of_this_process_can_be_read():
    value = resident_bytes()
    if sys.platform in ("win32", "linux"):
        assert isinstance(value, int) and value > 10 * MIB
    # A reading from another thread works too (the worker polls from its job thread).
    seen: list[int | None] = []
    thread = threading.Thread(target=lambda: seen.append(resident_bytes()))
    thread.start()
    thread.join()
    assert len(seen) == 1
