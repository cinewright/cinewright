"""Hardware detection: nvidia-smi parsing, driver check, and no crash without NVIDIA."""

from __future__ import annotations

import shutil
import subprocess

import httpx
import yaml
from conftest import no_network

from cinewright.api.schemas import GpuInfo
from cinewright.config import Config
from cinewright.core import engines, hardware
from cinewright.core.clock import to_iso
from cinewright.core.core import Core
from cinewright.core.engines import DEFAULT_PATH, REGISTRY_DIR, load_engine_pins
from cinewright.core.registry import Registry

RTX_5080 = "0, NVIDIA GeForce RTX 5080, 16303, 621.14, 12.0, 5, 16\n"


def gpu(cc: str, driver: str) -> GpuInfo:
    return GpuInfo(index=0, name="GPU", vram_total_mb=8000, driver_version=driver, compute_capability=cc)


def test_parse_nvidia_smi():
    output = RTX_5080 + "1, Some, GPU, 8192, [N/A], 8.9, [N/A], [N/A]\ngarbage line\n"
    first, second = hardware.parse_nvidia_smi(output)
    assert first == GpuInfo(
        index=0,
        name="NVIDIA GeForce RTX 5080",
        vram_total_mb=16303,
        driver_version="621.14",
        compute_capability="12.0",
        pcie_link="Gen5 x16",
    )
    assert (second.name, second.driver_version, second.compute_capability, second.pcie_link) == ("Some, GPU", None, "8.9", None)


TOO_OLD = "is older than 580, the oldest driver the pinned engine build runs on: nothing GPU-bound"


def test_driver_check():
    windows = {"system": "Windows"}
    assert hardware.driver_findings([gpu("12.0", "621.14")], **windows) == (True, [])
    assert hardware.driver_findings([gpu("8.9", "580.88")], **windows) == (True, [])
    assert hardware.driver_findings([gpu("12.0", "580")], **windows) == (True, [])

    # Below the engine's minimum, nothing GPU-bound works on any NVIDIA GPU.
    ok, notes = hardware.driver_findings([gpu("8.9", "579.99")], **windows)
    assert ok is False
    assert notes == [f"Driver 579.99 {TOO_OLD}, such as calibration and generation, works until the NVIDIA driver is updated."]

    # A Blackwell GPU below 570 gets its own note as well.
    ok, notes = hardware.driver_findings([gpu("12.0", "566.36")], **windows)
    assert ok is False
    assert "compute capability 12.0 needs driver 570 or newer (CUDA 12.8)" in notes[0]
    assert notes[1].startswith(f"Driver 566.36 {TOO_OLD}")

    # The oldest driver of several GPUs is named; an unknown driver version fails neither check.
    ok, notes = hardware.driver_findings([gpu("8.9", "575.10"), gpu("8.9", "560.70"), gpu("8.9", None)], **windows)
    assert ok is False and len(notes) == 1 and notes[0].startswith("Driver 560.70 ")
    assert hardware.driver_findings([gpu("12.0", None)], **windows) == (True, [])

    assert hardware.driver_findings([], **windows) == (None, [hardware.NO_GPU_NOTE])


def test_engine_threshold_follows_min_driver_of_the_engine_pin(monkeypatch, tmp_path):
    assert hardware.engine_min_driver() == load_engine_pins()["wan2gp"].min_driver == "580"
    # The default threshold is the pin's.
    assert hardware.driver_findings([gpu("8.9", "579.99")], system="Windows")[0] is False

    raw = yaml.safe_load(DEFAULT_PATH.read_text(encoding="utf-8"))
    raw["wan2gp"]["min_driver"] = "590.10"
    for pin in raw.values():  # a source-archive pin names a lock next to engines.yaml
        if "lock" in pin:
            lock = tmp_path / pin["lock"]
            lock.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(REGISTRY_DIR / pin["lock"], lock)
    path = tmp_path / "engines.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    assert hardware.engine_min_driver(path) == "590.10"
    ok, notes = hardware.driver_findings([gpu("8.9", "590.05")], hardware.engine_min_driver(path), "Windows")
    assert ok is False
    assert notes[0].startswith("Driver 590.05 is older than 590.10, ")
    assert hardware.driver_findings([gpu("8.9", "590.10")], hardware.engine_min_driver(path), "Windows") == (True, [])

    # Without a threshold passed in, every default path reads the pin's engines.yaml.
    monkeypatch.setattr(engines, "DEFAULT_PATH", path)
    assert hardware.engine_min_driver() == hardware.required_driver("Windows") == "590.10"
    ok, notes = hardware.driver_findings([gpu("8.9", "585")], system="Windows")
    assert ok is False and notes[0].startswith("Driver 585 is older than 590.10, ")
    monkeypatch.setattr(hardware, "query_nvidia_smi", lambda: "0, NVIDIA GeForce RTX 4090, 24564, 585.00, 8.9, 4, 16\n")
    monkeypatch.setattr(hardware.platform, "system", lambda: "Windows")
    profile = hardware.detect(tmp_path)
    assert (profile.cuda_driver_ok, profile.required_driver) == (False, "590.10")

    # Trailing zeros do not count: a pin written as 580.00 accepts a driver reported as 580, and the other way round.
    assert hardware.driver_findings([gpu("8.9", "580")], "580.00", "Windows") == (True, [])
    assert hardware.driver_findings([gpu("8.9", "580.00")], "580", "Windows") == (True, [])
    assert hardware.driver_findings([gpu("8.9", "579")], "580.00", "Windows")[0] is False


def test_detect_reads_the_threshold_from_the_engine_pin(monkeypatch, tmp_path):
    monkeypatch.setattr(hardware, "query_nvidia_smi", lambda: "0, NVIDIA GeForce RTX 4090, 24564, 581.15, 8.9, 4, 16\n")
    monkeypatch.setattr(hardware.platform, "system", lambda: "Windows")
    profile = hardware.detect(tmp_path)
    assert (profile.cuda_driver_ok, profile.required_driver, profile.notes) == (True, "580", [])

    monkeypatch.setattr(hardware, "engine_min_driver", lambda path=None: "600")
    profile = hardware.detect(tmp_path)
    assert (profile.cuda_driver_ok, profile.required_driver) == (False, "600")
    assert profile.notes[0].startswith("Driver 581.15 is older than 600, ")


def test_macos_is_not_supported(monkeypatch, tmp_path):
    monkeypatch.setattr(hardware.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(hardware.shutil, "which", lambda name: None)
    profile = hardware.detect(tmp_path)
    assert (profile.gpus, profile.cuda_driver_ok, profile.required_driver) == ([], None, None)
    assert profile.notes == [hardware.MACOS_NOTE]
    assert profile.notes[0].startswith("macOS is not supported")
    assert "No NVIDIA GPU found" not in " ".join(profile.notes)


def test_missing_or_failing_nvidia_smi_does_not_crash(monkeypatch, tmp_path):
    monkeypatch.setattr(hardware.shutil, "which", lambda name: None)
    assert hardware.query_nvidia_smi() is None
    profile = hardware.detect(tmp_path)
    assert (profile.gpus, profile.cuda_driver_ok) == ([], None)
    assert profile.ram_total_mb > 0 and profile.disk_free_mb > 0

    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired("nvidia-smi", 10)

    monkeypatch.setattr(hardware.shutil, "which", lambda name: "/usr/bin/nvidia-smi")
    monkeypatch.setattr(hardware.subprocess, "run", timeout)
    assert hardware.query_nvidia_smi() is None


def test_detect_uses_nvidia_smi_output(monkeypatch, tmp_path):
    monkeypatch.setattr(hardware, "query_nvidia_smi", lambda: RTX_5080)
    monkeypatch.setattr(hardware.platform, "system", lambda: "Windows")
    profile = hardware.detect(tmp_path, "local")
    assert profile.gpus[0].name == "NVIDIA GeForce RTX 5080"
    assert profile.cuda_driver_ok is True


RTX_4090_575 = "0, NVIDIA GeForce RTX 4090, 24564, 575.51, 8.9, 4, 16\n"
RTX_4090_585 = "0, NVIDIA GeForce RTX 4090, 24564, 585.10, 8.9, 4, 16\n"


def test_core_detects_an_outdated_stored_profile_again(monkeypatch, config: Config, registry_dir):
    """A profile stored before the driver check, or under an older pin, is detected again at start-up."""
    detections = []

    def detect(data_dir, host_id="local"):
        detections.append(host_id)
        return hardware.detect(data_dir, host_id)

    core = Core(config, registry=Registry.load(registry_dir), detect=detect, download_transport=httpx.MockTransport(no_network))
    try:
        monkeypatch.setattr(hardware, "query_nvidia_smi", lambda: RTX_4090_575)
        monkeypatch.setattr(hardware.platform, "system", lambda: "Windows")

        # 0.3.0 judged driver 575 fine for a non-Blackwell GPU and stored no required_driver.
        legacy = hardware.detect(config.paths.root).model_copy(update={"cuda_driver_ok": True, "required_driver": None, "notes": []})
        core.db.execute(
            "INSERT INTO hardware_profiles (host_id, profile, detected_at) VALUES (?, ?, ?)",
            ("local", legacy.model_dump_json(), to_iso(legacy.detected_at)),
        )
        assert core.hardware().cuda_driver_ok is True and hardware.is_outdated(legacy)

        core.ensure_hardware()
        profile = core.hardware()
        assert (profile.cuda_driver_ok, profile.required_driver) == (False, "580")
        assert profile.notes[0].startswith("Driver 575.51 is older than 580, ")
        assert len(detections) == 1

        # While the driver is too old, every start detects again, so an update shows without "Detect again".
        core.ensure_hardware()
        assert len(detections) == 2 and core.hardware().cuda_driver_ok is False
        monkeypatch.setattr(hardware, "query_nvidia_smi", lambda: RTX_4090_585)
        core.ensure_hardware()
        assert len(detections) == 3
        assert (core.hardware().cuda_driver_ok, core.hardware().gpus[0].driver_version) == (True, "585.10")

        # An up-to-date profile with a good driver is kept: no detection on the next start.
        core.ensure_hardware()
        assert len(detections) == 3

        # An engine-pin update that raises min_driver makes the stored verdict outdated again.
        assert (core.hardware().cuda_driver_ok, core.hardware().required_driver) == (True, "580")
        monkeypatch.setattr(hardware, "engine_min_driver", lambda path=None: "590")
        detections.clear()
        core.ensure_hardware()
        assert len(detections) == 1
        assert (core.hardware().cuda_driver_ok, core.hardware().required_driver) == (False, "590")
    finally:
        core.close()


def test_macos_profile_without_threshold_is_not_outdated(monkeypatch, tmp_path):
    monkeypatch.setattr(hardware.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(hardware.shutil, "which", lambda name: None)
    profile = hardware.detect(tmp_path)
    assert profile.required_driver is None and not hardware.is_outdated(profile)
    assert hardware.is_outdated(profile.model_copy(update={"required_driver": "580"}))
    # 0.3.0 stored "No NVIDIA GPU found" on macOS, also with a null required_driver: detected again for the macOS note.
    assert hardware.is_outdated(profile.model_copy(update={"notes": [hardware.NO_GPU_NOTE]}))


def test_core_detects_a_macos_profile_from_before_the_macos_note_again(monkeypatch, config: Config, registry_dir):
    monkeypatch.setattr(hardware.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(hardware.shutil, "which", lambda name: None)
    core = Core(config, registry=Registry.load(registry_dir), detect=hardware.detect, download_transport=httpx.MockTransport(no_network))
    try:
        legacy = hardware.detect(config.paths.root).model_copy(update={"notes": [hardware.NO_GPU_NOTE]})
        core.db.execute(
            "INSERT INTO hardware_profiles (host_id, profile, detected_at) VALUES (?, ?, ?)",
            ("local", legacy.model_dump_json(), to_iso(legacy.detected_at)),
        )
        core.ensure_hardware()
        assert core.hardware().notes == [hardware.MACOS_NOTE]
    finally:
        core.close()
