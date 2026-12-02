"""Hardware detection: NVIDIA GPUs via nvidia-smi, RAM via psutil, free disk of the data directory.

Never raises because a tool is missing: without nvidia-smi the profile simply lists no GPU. The minimum driver for
every NVIDIA GPU is `min_driver` of the engine pin (`registry/engines.yaml`). macOS is not supported, since it has no
CUDA.
"""

from __future__ import annotations

import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

import psutil

from cinewright.api.schemas import GpuInfo, HardwareProfile
from cinewright.core.clock import utcnow
from cinewright.core.engines import load_engine_pins

MIB = 1024 * 1024
NVIDIA_SMI_TIMEOUT_S = 10.0
NVIDIA_QUERY = "index,name,memory.total,driver_version,compute_cap,pcie.link.gen.current,pcie.link.width.current"
# Blackwell (compute capability 12.x) needs CUDA 12.8, i.e. driver branch 570 or newer.
BLACKWELL_MIN_DRIVER = 570
# The engine whose pin sets the minimum driver: its CUDA build runs on nothing older.
ENGINE_ID = "wan2gp"
NO_GPU_NOTE = "No NVIDIA GPU found, so no local engine can generate images or video."
MACOS_NOTE = (
    "macOS is not supported: Cinewright's local engines need an NVIDIA GPU with CUDA, which macOS does not offer, "
    "so nothing can be generated on this computer."
)


def query_nvidia_smi(timeout: float = NVIDIA_SMI_TIMEOUT_S) -> str | None:
    executable = shutil.which("nvidia-smi")
    if executable is None:
        return None
    # The launcher runs without a console on Windows; keep nvidia-smi from flashing a window.
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    try:
        result = subprocess.run(  # noqa: S603 - fixed arguments, executable resolved from PATH
            [executable, f"--query-gpu={NVIDIA_QUERY}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            creationflags=flags,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout if result.returncode == 0 else None


def _value(text: str) -> str | None:
    text = text.strip()
    return None if not text or text.startswith("[") or text.upper() == "N/A" else text


def parse_nvidia_smi(output: str) -> list[GpuInfo]:
    gpus = []
    for line in output.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 7:
            continue
        # A GPU name could contain a comma; the other six fields cannot.
        index, name, memory, driver, compute, gen, width = parts[0], ", ".join(parts[1:-5]), *parts[-5:]
        try:
            gpu_index = int(index)
            vram = int(float(memory))
        except ValueError:
            continue
        link_gen, link_width = _value(gen), _value(width)
        gpus.append(
            GpuInfo(
                index=gpu_index,
                name=name,
                vram_total_mb=vram,
                driver_version=_value(driver),
                compute_capability=_value(compute),
                pcie_link=f"Gen{link_gen} x{link_width}" if link_gen and link_width else None,
            )
        )
    return gpus


def _major(version: str | None) -> int | None:
    try:
        return int(version.split(".")[0]) if version else None
    except ValueError:
        return None


def _version(text: str | None) -> tuple[int, ...] | None:
    """`580.97` as (580, 97); None if the text does not start with a number."""
    match = re.match(r"\d+(\.\d+)*", text.strip()) if text else None
    return tuple(int(part) for part in match.group(0).split(".")) if match else None


def _older(version: tuple[int, ...], required: tuple[int, ...]) -> bool:
    """Compare with trailing zeros ignored, so `580` and `580.00` are the same version."""
    width = max(len(version), len(required))
    return version + (0,) * (width - len(version)) < required + (0,) * (width - len(required))


def engine_min_driver(path: Path | None = None) -> str:
    """`min_driver` of the engine pin: the oldest NVIDIA driver the pinned engine build runs on."""
    return load_engine_pins(path)[ENGINE_ID].min_driver


def is_macos(system: str | None = None) -> bool:
    return (platform.system() if system is None else system) == "Darwin"


def required_driver(system: str | None = None) -> str | None:
    """The `required_driver` a detection on this computer reports now: the engine pin's, None on macOS."""
    return None if is_macos(system) else engine_min_driver()


def is_outdated(profile: HardwareProfile, system: str | None = None) -> bool:
    """True if `profile` was judged against another threshold than the current one.

    That is a profile stored before Cinewright reported `required_driver` (null), or under an older engine pin. Its
    `cuda_driver_ok` may be wrong now, so it has to be detected again. On macOS, where `required_driver` stays null,
    a profile without the macOS note is one from before that note.
    """
    if is_macos(system) and MACOS_NOTE not in (profile.notes or []):
        return True
    return profile.required_driver != required_driver(system)


def driver_findings(gpus: list[GpuInfo], min_driver: str | None = None, system: str | None = None) -> tuple[bool | None, list[str]]:
    """`cuda_driver_ok` and the notes about it. None without an NVIDIA GPU, and on macOS.

    A driver older than `min_driver` (default: from the engine pin) fails for every NVIDIA GPU, because nothing
    GPU-bound runs below it. A Blackwell GPU also fails below `BLACKWELL_MIN_DRIVER`, with its own note. An unknown
    driver version fails neither check.
    """
    if is_macos(system):
        return None, [MACOS_NOTE]
    if not gpus:
        return None, [NO_GPU_NOTE]
    required = engine_min_driver() if min_driver is None else min_driver
    ok = True
    notes = []
    for gpu in gpus:
        capability, driver = _major(gpu.compute_capability), _major(gpu.driver_version)
        if capability is not None and capability >= 12 and driver is not None and driver < BLACKWELL_MIN_DRIVER:
            ok = False
            notes.append(
                f"Driver {gpu.driver_version} is too old for {gpu.name}: compute capability {gpu.compute_capability} "
                f"needs driver {BLACKWELL_MIN_DRIVER} or newer (CUDA 12.8)."
            )
    required_version = _version(required)
    old = sorted(
        (version, gpu.driver_version)
        for gpu in gpus
        if required_version and (version := _version(gpu.driver_version)) is not None and _older(version, required_version)
    )
    if old:
        ok = False
        notes.append(
            f"Driver {old[0][1]} is older than {required}, the oldest driver the pinned engine build runs on: nothing "
            "GPU-bound, such as calibration and generation, works until the NVIDIA driver is updated."
        )
    return ok, notes


def cpu_name() -> str | None:
    if sys.platform == "win32":
        import winreg

        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip() or None
        except OSError:
            pass
    elif sys.platform.startswith("linux"):
        try:
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip() or None
        except OSError:
            pass
    return platform.processor() or None


def detect(data_dir: Path, host_id: str = "local") -> HardwareProfile:
    output = query_nvidia_smi()
    gpus = parse_nvidia_smi(output) if output else []
    system = platform.system()
    required = required_driver(system)
    driver_ok, notes = driver_findings(gpus, required, system)
    disk_dir = data_dir if data_dir.exists() else Path(data_dir.anchor or ".")
    return HardwareProfile(
        host_id=host_id,
        os=f"{platform.system()} {platform.release()} ({platform.version()})",
        cpu=cpu_name(),
        ram_total_mb=psutil.virtual_memory().total // MIB,
        disk_free_mb=shutil.disk_usage(disk_dir).free // MIB,
        gpus=gpus,
        cuda_driver_ok=driver_ok,
        required_driver=required,
        notes=notes,
        detected_at=utcnow(),
    )
