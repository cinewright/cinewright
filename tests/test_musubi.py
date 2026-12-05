"""musubi-tuner as a training engine (#15): its worker adapter with a fake subprocess, its store hook and its registry entry.

No network, no GPU: the scripts never run; a fake `Popen` records each command and plays back its output.
"""

from __future__ import annotations

import io
import json
import os
import time
from pathlib import Path

import pytest

from cinewright.core.engines import load_engine_pins
from cinewright.core.modelstore import plan_files
from cinewright.core.registry import Registry
from cinewright.core.store_engines import STORE_HOOKS, MusubiStoreHook
from cinewright.paths import DataPaths
from cinewright_worker.adapter import EngineJob
from cinewright_worker.engines import ADAPTERS, EngineError
from cinewright_worker.engines.musubi import ENGINE_ID, OUTPUT_NAME, TRAINERS, MusubiAdapter, dataset_toml, parse_step

MODEL = "flux2_klein_base_4b"
TQDM = (
    "steps:  50%|█████     | 2/4 [00:05<00:05,  2.55s/it, avr_loss=0.6]\r"
    "steps: 100%|██████████| 4/4 [00:10<00:00,  2.55s/it, avr_loss=0.5]\n"
)


class FakeProcess:
    def __init__(self, output: bytes, code: int) -> None:
        self.stdout = io.BytesIO(output)
        self.returncode: int | None = None
        self._code = code
        self.terminated = False

    def wait(self, timeout: float | None = None) -> int:
        self.returncode = self._code
        return self._code

    def poll(self) -> int | None:
        return self.returncode

    def terminate(self) -> None:
        self.terminated = True


class FakePopen:
    """Records every command; the training script writes `<output_dir>/cw.safetensors` unless `fail` names its module."""

    def __init__(self, fail: str | None = None, output: bytes = b"") -> None:
        self.calls: list[tuple[list[str], dict]] = []
        self.fail = fail
        self.output = output

    def __call__(self, command: list[str], **kwargs) -> FakeProcess:
        self.calls.append((command, kwargs))
        module = command[2]
        if self.fail and module.endswith(self.fail):
            return FakeProcess(self.output, 1)
        if module.endswith("_train_network"):
            out = command[command.index("--output_dir") + 1]
            Path(out, "cw.safetensors").write_bytes(b"lora")
            return FakeProcess(TQDM.encode(), 0)
        return FakeProcess(b"caching\n", 0)


def store_with_files(tmp_path: Path) -> tuple[Path, Path]:
    """A data directory whose store holds every file of the trainer, and its store.json."""
    data = tmp_path / "data"
    store = data / "models"
    for file in TRAINERS[MODEL].files():
        path = store.joinpath(*file.split("/"))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")
    MusubiStoreHook(DataPaths(data)).register(store, "int8")
    return data, store


def training_job(tmp_path: Path, images: int = 2) -> EngineJob:
    inputs = []
    for index in range(images):
        path = tmp_path / f"ref-{index}.png"
        path.write_bytes(b"png")
        inputs.append(str(path))
    output = tmp_path / "job"
    output.mkdir()
    return EngineJob(
        job_id="job-1",
        engine_model=MODEL,
        quant="base",
        prompt="rook, a raven",
        negative_prompt=None,
        seed=42,
        params={},
        input_paths=tuple(inputs),
        output_dir=str(output),
        capability="lora_training",
        input_roles=("reference",) * images,
        training={"steps": 4, "rank": 8, "resolution": "1024x1024"},
    )


def wait(adapter: MusubiAdapter, job_id: str, timeout: float = 10.0):
    deadline = time.monotonic() + timeout
    while adapter.status(job_id).state in ("queued", "running"):
        assert time.monotonic() < deadline, "the job did not end"
        time.sleep(0.01)
    return adapter.status(job_id)


def test_the_worker_knows_musubi_tuner_and_its_pin_is_a_source_archive_without_ffmpeg():
    assert ADAPTERS[ENGINE_ID].needs_root
    pin = load_engine_pins()[ENGINE_ID]
    assert pin.ffmpeg is None and pin.optional_wheels == {} and pin.licence.name == "Apache-2.0"
    assert pin.entry == "src/musubi_tuner/flux_2_train_network.py"
    assert STORE_HOOKS[ENGINE_ID] is MusubiStoreHook


def test_the_trainer_offers_its_model_only_once_the_store_holds_every_file(tmp_path):
    adapter = MusubiAdapter(str(tmp_path / "root"), str(tmp_path / "empty"))
    assert [(m.engine_model, m.available) for m in adapter.capabilities()] == [(MODEL, False)]
    with pytest.raises(EngineError) as refused:
        adapter.prepare(MODEL, "base")
    assert refused.value.code == "model_unavailable"

    data, store = store_with_files(tmp_path)
    adapter = MusubiAdapter(str(tmp_path / "root"), str(data))
    assert [(m.engine_model, m.available) for m in adapter.capabilities()] == [(MODEL, True)]
    (store / "Qwen3" / "qwen3_bf16.safetensors").unlink()
    with pytest.raises(EngineError, match="qwen3_bf16"):
        adapter.prepare(MODEL, "base")


def test_a_training_caches_latents_and_text_then_trains_offline_and_returns_the_lora(tmp_path):
    data, store = store_with_files(tmp_path)
    popen = FakePopen()
    root = tmp_path / "root"
    adapter = MusubiAdapter(str(root), str(data), python="/env/python", popen=popen)
    job = training_job(tmp_path)
    engine_job = adapter.submit(job)
    status = wait(adapter, engine_job)
    assert (status.state, status.step, status.total_steps, status.percent) == ("succeeded", 4, 4, 100.0)

    modules = [command[2] for command, _ in popen.calls]
    assert modules == [
        "musubi_tuner.flux_2_cache_latents",
        "musubi_tuner.flux_2_cache_text_encoder_outputs",
        "musubi_tuner.flux_2_train_network",
    ]
    command, kwargs = popen.calls[2]
    assert command[:2] == ["/env/python", "-m"]
    args = dict(zip(command[3::1], command[4::1], strict=False))
    assert args["--model_version"] == "klein-base-4b"
    assert args["--dit"] == str(store / "flux-2-klein-base-4b.safetensors")
    assert args["--text_encoder"] == str(store / "Qwen3" / "qwen3_bf16.safetensors")
    assert (args["--network_dim"], args["--max_train_steps"], args["--seed"]) == ("8", "4", "42")
    assert "--persistent_data_loader_workers" in command and args["--max_data_loader_n_workers"] == "2"
    env = kwargs["env"]
    assert env["PYTHONPATH"] == os.path.join(str(root), "src") and env["HF_HUB_OFFLINE"] == "1"
    assert kwargs["cwd"] == str(root)

    (output,) = adapter.fetch_outputs(engine_job)
    assert output.name == OUTPUT_NAME and Path(output.path).read_bytes() == b"lora"
    assert Path(output.path).parent == Path(job.output_dir)
    assert not (Path(job.output_dir) / "musubi" / "data").exists()  # images, caches and tokenizer removed
    log = (Path(job.output_dir) / "musubi" / "musubi.log").read_text(encoding="utf-8")
    assert "steps: 100%" in log


def test_the_dataset_holds_each_image_with_its_caption_and_the_tokenizer_as_a_hub_cache(tmp_path):
    data, _ = store_with_files(tmp_path)
    seen: dict[str, object] = {}

    class Inspecting(FakePopen):
        def __call__(self, command, **kwargs):
            if not seen:
                work = Path(command[command.index("--dataset_config") + 1]).parent
                seen["images"] = sorted(p.name for p in (work / "images").iterdir())
                seen["caption"] = (work / "images" / "image-01.txt").read_text(encoding="utf-8")
                hub = Path(kwargs["env"]["HF_HOME"]) / "hub" / "models--Qwen--Qwen3-4B"
                seen["ref"] = (hub / "refs" / "main").read_text(encoding="utf-8")
                seen["tokenizer"] = (hub / "snapshots" / seen["ref"] / "tokenizer_config.json").is_file()
            return super().__call__(command, **kwargs)

    adapter = MusubiAdapter(str(tmp_path / "root"), str(data), popen=Inspecting())
    assert wait(adapter, adapter.submit(training_job(tmp_path))).state == "succeeded"
    assert seen == {
        "images": ["image-01.png", "image-01.txt", "image-02.png", "image-02.txt"],
        "caption": "rook, a raven",
        "ref": "cinewright",
        "tokenizer": True,
    }


def test_running_out_of_gpu_memory_fails_the_job_with_code_oom(tmp_path):
    data, _ = store_with_files(tmp_path)
    popen = FakePopen(fail="_train_network", output=b"torch.OutOfMemoryError: CUDA out of memory. Tried to allocate\n")
    adapter = MusubiAdapter(str(tmp_path / "root"), str(data), popen=popen)
    status = wait(adapter, adapter.submit(training_job(tmp_path)))
    assert (status.state, status.error_code) == ("failed", "oom")


def test_a_failing_script_fails_the_job_with_its_last_line(tmp_path):
    data, _ = store_with_files(tmp_path)
    popen = FakePopen(fail="_cache_latents", output=b"Traceback\nRuntimeError: bad VAE\n")
    adapter = MusubiAdapter(str(tmp_path / "root"), str(data), popen=popen)
    status = wait(adapter, adapter.submit(training_job(tmp_path)))
    assert (status.state, status.error_code) == ("failed", "engine_failed")
    assert "caching latents" in status.error_message and "RuntimeError: bad VAE" in status.error_message
    assert len(popen.calls) == 1


def test_only_training_jobs_with_images_are_accepted(tmp_path):
    data, _ = store_with_files(tmp_path)
    adapter = MusubiAdapter(str(tmp_path / "root"), str(data), popen=FakePopen())
    job = training_job(tmp_path)
    for wrong in (
        EngineJob(**{**job.__dict__, "capability": "t2i"}),
        EngineJob(**{**job.__dict__, "training": None}),
        EngineJob(**{**job.__dict__, "input_paths": ()}),
    ):
        with pytest.raises(EngineError):
            adapter.submit(wrong)


def test_tqdm_lines_and_the_dataset_configuration():
    assert parse_step("steps:  37%|███▋      | 111/300 [04:43<08:02,  2.55s/it, avr_loss=0.59]") == (111, 300)
    assert parse_step("epoch 3/50") is None
    toml = dataset_toml("C:\\data\\images", "C:\\data\\cache", "1024x768")
    assert "resolution = [1024, 768]" in toml
    assert 'image_directory = "C:\\\\data\\\\images"' in toml  # a TOML basic string, escaped as JSON escapes it


def test_the_store_hook_names_the_store_root_once(tmp_path):
    paths = DataPaths(tmp_path / "data")
    hook = MusubiStoreHook(paths)
    store = tmp_path / "data" / "models"
    store.mkdir(parents=True)
    assert hook.register(store, "int8") == "unchanged"  # the adapter reads it per job: no worker restart
    assert json.loads(hook.config_path.read_text(encoding="utf-8")) == {"models_root": str(store.resolve())}


@pytest.mark.parametrize("variant", ["int8", "bf16"])
def test_the_registry_installs_every_file_the_trainer_loads(variant):
    registry = Registry.load()
    (model,) = [m for m in registry.all() if any(b.engine == ENGINE_ID for b in m.engines)]
    (binding,) = [b for b in model.engines if b.engine == ENGINE_ID]
    assert binding.model_type in TRAINERS and binding.capabilities == ["lora_training"]
    planned = {file.path for file in plan_files(registry, model.id, binding.quant, variant)}
    trainer = TRAINERS[binding.model_type]
    assert set(trainer.files()) <= planned
    quant = next(q for q in model.quantizations if q.id == binding.quant)
    assert trainer.dit == quant.files[0].path and model.training is not None
