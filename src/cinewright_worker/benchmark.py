"""Measurements of a benchmark job in the worker process (calibration, #4). Standard library only, Python 3.10+.

The worker loop feeds every engine status it polls into a `BenchmarkProbe`, which keeps:

- the time of each denoising step: the first poll that shows a new step of a pass whose phase starts with
  `inference` (as Wan2GP and the mock engine name it). Seconds per step pair consecutive observations of one pass
  (same phase and number of steps, step went up), the rule of the GPU smoke tool, so model loading (another phase),
  decoding, saving and the time between two passes are not part of it. A status whose step carries a `unit` (Wan2GP's
  loading blocks and the tiles of LTX-2's tiled second pass, the adapter's own denoising-step rule) is not a denoising
  step, even in an `inference` phase, and ends the timed stretch, so a model load in the middle of a pass is not
  timed. The worker polls a benchmark every
  `POLL_INTERVAL_S` (a generation job twice a second), so each step is seen at most one poll late; spans shorter than
  `MIN_TIMED_SPAN_S`, five poll intervals, give no value. A fast model's 4 benchmark steps (Z-Image Turbo, about 0.3 s
  each on the reference PC) then still give seconds per step; only a pass of steps faster than about 0.1 s stays
  without, and the router keeps its ETA unknown;
- the peak resident memory of the worker process, sampled at each poll: the RAM Wan2GP needs while it offloads.

Peak VRAM is not measured here: the loop's per-job `max_memory_allocated()` reading after `reset_peak_memory_stats()`
(#40) is the one measurement, shared by the `peak_vram_mb` log event and the benchmark's completion.
"""

from __future__ import annotations

import ctypes
import os
import sys
import time
from collections.abc import Callable
from itertools import pairwise

from cinewright_worker.adapter import EngineStatus

KIND = "benchmark"  # `WorkerJob.kind` of a benchmark job
TIME_LIMIT_CODE = "time_limit"  # failure code of a benchmark the worker stopped at its time limit
DENOISING_PHASE = "inference"
POLL_INTERVAL_S = 0.05  # how often the worker polls a benchmark's engine status (an in-process read in Wan2GP's worker)
MIN_TIMED_SPAN_S = 5 * POLL_INTERVAL_S  # a step seen up to one poll late is then off by at most a fifth of the span
_MIB = 1024 * 1024


def time_limit_message(limit_s: float) -> str:
    return f"The benchmark reached its time limit of {limit_s:g} s, so the worker stopped it."


class BenchmarkProbe:
    """Collects one benchmark job's step timings and peak resident memory from the polled engine statuses."""

    def __init__(self, clock: Callable[[], float] = time.monotonic, resident: Callable[[], int | None] | None = None) -> None:
        self._clock = clock
        self._resident = resident if resident is not None else resident_bytes
        self._points: list[tuple[float, str, int | None, int]] = []
        self.peak_resident_bytes: int | None = None
        self.sample()

    def sample(self) -> None:
        """Take a reading of the process's resident memory; a failed reading is skipped."""
        try:
            value = self._resident()
        except Exception:  # noqa: BLE001 - a measurement must never break the job
            value = None
        if value is not None and (self.peak_resident_bytes is None or value > self.peak_resident_bytes):
            self.peak_resident_bytes = value

    def observe(self, status: EngineStatus) -> None:
        """Record a polled status: a memory sample, and the time a new step was first seen."""
        self.sample()
        step = status.step
        if not isinstance(step, int) or isinstance(step, bool):
            return
        # A step that counts loading blocks or tiles is no denoising step; it is kept under a phase of its own, so it
        # ends the timed stretch and a model load in the middle of a pass is not timed as a step.
        phase = f"unit:{status.unit}" if status.unit is not None else str(status.phase or "")
        point = (self._clock(), phase, status.total_steps, step)
        if self._points and self._points[-1][1:] == point[1:]:
            return  # the same step as at the last poll: its first sighting is its time
        self._points.append(point)

    def seconds_per_step(self) -> float | None:
        span = 0.0
        steps = 0
        for (before, phase, total, step), (after, next_phase, next_total, next_step) in pairwise(self._points):
            if phase.startswith(DENOISING_PHASE) and next_phase == phase and next_total == total and next_step > step:
                span += after - before
                steps += next_step - step
        if steps == 0 or span < MIN_TIMED_SPAN_S:
            return None
        return round(span / steps, 3)

    def measurements(self, peak_vram_mb: int | None) -> dict[str, float | int | None]:
        """The `BenchmarkMeasurements` of the completion; `peak_vram_mb` is the loop's own per-job reading."""
        ram = None if self.peak_resident_bytes is None else self.peak_resident_bytes // _MIB
        return {"seconds_per_step": self.seconds_per_step(), "peak_vram_mb": peak_vram_mb, "ram_offload_mb": ram}


def resident_bytes() -> int | None:
    """Resident memory of this process now (Windows: working set; Linux: resident pages); None where it cannot be read."""
    if sys.platform == "win32":
        return _windows_working_set()
    try:
        with open("/proc/self/statm", encoding="ascii") as statm:
            pages = int(statm.read().split()[1])
        return pages * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, IndexError):
        return None


class _ProcessMemoryCounters(ctypes.Structure):
    _fields_ = [  # noqa: RUF012 - ctypes reads the class attribute
        ("cb", ctypes.c_uint32),
        ("PageFaultCount", ctypes.c_uint32),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def _windows_working_set() -> int | None:
    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        kernel32.K32GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(_ProcessMemoryCounters), ctypes.c_uint32]
        kernel32.K32GetProcessMemoryInfo.restype = ctypes.c_int
        counters = _ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        if not kernel32.K32GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            return None
        return int(counters.WorkingSetSize)
    except (OSError, AttributeError):
        return None
