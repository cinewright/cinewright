"""musubi-tuner adapter: trains the LoRA of a cast entry (#15) with kohya-ss/musubi-tuner (Apache-2.0).

musubi-tuner runs as three scripts of the pinned checkout, each a subprocess on the worker's own interpreter (the engine
environment provisioning set up from the lock) with `<root>/src` on `PYTHONPATH`, since the checkout is not installed as
a package: caching the latents of the training images, caching their text encoder outputs, then training. The worker
holds no model between jobs, so `release` has nothing to free.

The adapter knows, per trainer it offers (`TRAINERS`, keyed by the engine model of the registry binding), the store
paths of the files musubi-tuner loads: the base transformer, the VAE, the unquantized text encoder and its tokenizer
files. The model store's hook writes the store root into `<data dir>/engines/musubi_tuner/store.json`
(`STORE_CONFIG`). musubi-tuner loads its tokenizer by Hugging Face repository id; the adapter lays the store's
tokenizer files out as that repository in a Hugging Face cache of the job's own and runs offline, so nothing is
downloaded.

Progress comes from the training script's tqdm line on stderr (`steps:  37%|...| 111/300 [...]`).
"""

from __future__ import annotations

import dataclasses
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import threading
import uuid
from collections import deque
from collections.abc import Callable, Sequence
from typing import IO, Any

from cinewright_worker.adapter import EngineHealth, EngineJob, EngineModel, EngineStatus, OutputFile
from cinewright_worker.engines import GENERIC_MEDIA_TYPE, EngineError

log = logging.getLogger(__name__)

ENGINE_ID = "musubi_tuner"
STORE_CONFIG = "store.json"  # in <data dir>/engines/musubi_tuner/, written by the model store's hook
PROVISIONING_RECORD = "provisioning.json"  # the same file name as Wan2GP's, in this engine's folder
OUTPUT_NAME = "lora.safetensors"
LEARNING_RATE = "1e-4"
DATA_LOADER_WORKERS = 2  # with persistent workers: on Windows a new loader per epoch costs a Python start (PC check #15)
TAIL_LINES = 40
_STEP = re.compile(r"steps:\s*(\d+)%\|[^|]*\|\s*(\d+)/(\d+)")
_OOM = ("CUDA out of memory", "OutOfMemoryError")
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp")


@dataclasses.dataclass(frozen=True)
class Trainer:
    """One model musubi-tuner trains LoRAs for: its script family, `--model_version` and the store paths it loads."""

    name: str
    family: str  # script prefix: flux_2 -> flux_2_cache_latents, flux_2_cache_text_encoder_outputs, flux_2_train_network
    model_version: str
    network_module: str
    dit: str
    vae: str
    text_encoder: str
    tokenizer_repo: str  # the Hugging Face repository id musubi-tuner loads the tokenizer by
    tokenizer_files: tuple[str, ...]  # store paths of the tokenizer files, laid out as that repository

    def files(self) -> tuple[str, ...]:
        return (self.dit, self.vae, self.text_encoder, *self.tokenizer_files)


_QWEN3_TOKENIZER = tuple(
    f"Qwen3/{name}"
    for name in (
        "config.json",
        "generation_config.json",
        "added_tokens.json",
        "chat_template.jinja",
        "merges.txt",
        "special_tokens_map.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
    )
)

TRAINERS: dict[str, Trainer] = {
    # FLUX.2 Klein base 4B (undistilled), which musubi-tuner recommends training on; Wan2GP applies the LoRA to the
    # distilled FLUX.2 Klein 4B (PC check #15). The text encoder is the unquantized Qwen3 file of the store: musubi-tuner
    # refuses quanto int8 weights.
    "flux2_klein_base_4b": Trainer(
        name="FLUX.2 Klein base 4B (LoRA training)",
        family="flux_2",
        model_version="klein-base-4b",
        network_module="networks.lora_flux_2",
        dit="flux-2-klein-base-4b.safetensors",
        vae="flux2_vae.safetensors",
        text_encoder="Qwen3/qwen3_bf16.safetensors",
        tokenizer_repo="Qwen/Qwen3-4B",
        tokenizer_files=_QWEN3_TOKENIZER,
    ),
}


def parse_step(line: str) -> tuple[int, int] | None:
    """(step, total) from a tqdm line of the training script, else None."""
    match = _STEP.search(line)
    return (int(match.group(2)), int(match.group(3))) if match else None


def dataset_toml(images: str, cache: str, resolution: str) -> str:
    """musubi-tuner's dataset configuration for one folder of captioned images."""
    width, height = (int(part) for part in resolution.lower().split("x"))
    return (
        "[general]\n"
        f"resolution = [{width}, {height}]\n"
        'caption_extension = ".txt"\n'
        "batch_size = 1\n"
        "enable_bucket = true\n"
        "bucket_no_upscale = false\n"
        "\n"
        "[[datasets]]\n"
        f"image_directory = {json.dumps(images)}\n"
        f"cache_directory = {json.dumps(cache)}\n"
        "num_repeats = 1\n"
    )


@dataclasses.dataclass
class _Job:
    job: EngineJob
    work: str
    status: EngineStatus
    cancel: threading.Event = dataclasses.field(default_factory=threading.Event)
    process: subprocess.Popen[bytes] | None = None
    outputs: list[OutputFile] = dataclasses.field(default_factory=list)


class MusubiAdapter:
    """`EngineAdapter` for musubi-tuner: `lora_training` jobs only."""

    def __init__(
        self,
        root: str,
        data_dir: str,
        *,
        python: str = sys.executable,
        popen: Callable[..., subprocess.Popen[bytes]] = subprocess.Popen,
    ) -> None:
        self.name = ENGINE_ID
        self.root = os.path.abspath(root)
        self.data_dir = data_dir
        self.python = python
        self._popen = popen
        self._jobs: dict[str, _Job] = {}
        self._lock = threading.Lock()
        self._version = self._read_version()

    # ------------------------------------------------------------------ contract

    def capabilities(self) -> list[EngineModel]:
        store = self._store_root()
        return [
            EngineModel(
                engine_model=engine_model,
                name=trainer.name,
                available=store is not None and all(os.path.isfile(self._path(store, file)) for file in trainer.files()),
            )
            for engine_model, trainer in TRAINERS.items()
        ]

    def prepare(self, engine_model: str, quant: str) -> None:
        trainer = TRAINERS.get(engine_model)
        if trainer is None:
            raise EngineError("model_unavailable", f"musubi-tuner does not train {engine_model}.")
        store = self._store_root()
        if store is None:
            raise EngineError("model_unavailable", "The model store is not registered for musubi-tuner yet, so it finds no model files.")
        missing = [file for file in trainer.files() if not os.path.isfile(self._path(store, file))]
        if missing:
            raise EngineError("model_unavailable", f"{trainer.name} misses {', '.join(missing)} in the model store.")

    def submit(self, job: EngineJob) -> str:
        if job.capability != "lora_training" or not job.training:
            raise EngineError("engine_failed", "musubi-tuner runs only LoRA training jobs with their training settings.")
        self.prepare(job.engine_model, job.quant)
        images = [path for path in job.input_paths if os.path.splitext(path)[1].lower() in IMAGE_SUFFIXES]
        if not images:
            raise EngineError("engine_failed", "The training job came without images.")
        engine_job_id = f"musubi-{uuid.uuid4().hex}"
        work = os.path.join(job.output_dir or os.path.join(self.data_dir, "tmp"), "musubi")
        steps = int(job.training["steps"])
        record = _Job(job=job, work=work, status=EngineStatus(state="queued", total_steps=steps))
        with self._lock:
            self._jobs[engine_job_id] = record
        threading.Thread(target=self._run, args=(record, images), name=f"musubi-{job.job_id}", daemon=True).start()
        return engine_job_id

    def status(self, engine_job_id: str) -> EngineStatus:
        with self._lock:
            return dataclasses.replace(self._record(engine_job_id).status)

    def cancel(self, engine_job_id: str) -> None:
        record = self._record(engine_job_id)
        record.cancel.set()
        process = record.process
        if process is not None and process.poll() is None:
            process.terminate()

    def fetch_outputs(self, engine_job_id: str) -> list[OutputFile]:
        with self._lock:
            record = self._record(engine_job_id)
            if record.status.state != "succeeded":
                raise EngineError("engine_failed", f"Job {engine_job_id} has no outputs (state {record.status.state}).")
            return list(record.outputs)

    def health(self) -> EngineHealth:
        with self._lock:
            busy = any(record.status.state in ("queued", "running") for record in self._jobs.values())
        return EngineHealth(state="busy" if busy else "ready", engine_version=self._version, detail="musubi-tuner (LoRA training)")

    def release(self) -> None:
        with self._lock:
            busy = any(record.status.state in ("queued", "running") for record in self._jobs.values())
        if busy:
            raise EngineError("engine_busy", "musubi-tuner is training and cannot free the GPU now.")

    def translate_prompt(self, intent: str, engine_model: str) -> str:
        return intent

    # ------------------------------------------------------------------ the run

    def _run(self, record: _Job, images: Sequence[str]) -> None:
        job = record.job
        trainer = TRAINERS[job.engine_model]
        training = job.training or {}
        steps, rank = int(training["steps"]), int(training["rank"])
        try:
            store = self._store_root()
            assert store is not None  # prepare() checked it
            paths = self._layout(record.work, job, images, trainer, store, str(training["resolution"]))
            files = {role: self._path(store, getattr(trainer, role)) for role in ("dit", "vae", "text_encoder")}
            script = f"musubi_tuner.{trainer.family}"
            common = ["--dataset_config", paths["toml"], "--model_version", trainer.model_version]
            latents = [f"{script}_cache_latents", *common, "--vae", files["vae"], "--vae_dtype", "bfloat16"]
            self._step(record, "caching_latents", latents, paths)
            self._step(
                record,
                "caching_text",
                [
                    f"{script}_cache_text_encoder_outputs",
                    *common,
                    "--text_encoder",
                    files["text_encoder"],
                    "--batch_size",
                    "8",
                    "--fp8_text_encoder",
                ],
                paths,
            )
            train = [
                f"{script}_train_network",
                *common,
                "--dit", files["dit"],
                "--vae", files["vae"],
                "--text_encoder", files["text_encoder"],
                "--sdpa",
                "--mixed_precision", "bf16",
                "--fp8_base",
                "--fp8_scaled",
                "--gradient_checkpointing",
                "--timestep_sampling", "flux2_shift",
                "--weighting_scheme", "none",
                "--optimizer_type", "adamw8bit",
                "--learning_rate", LEARNING_RATE,
                "--network_module", trainer.network_module,
                "--network_dim", str(rank),
                "--max_train_steps", str(steps),
                "--max_data_loader_n_workers", str(DATA_LOADER_WORKERS),
                "--persistent_data_loader_workers",
                "--seed", str(job.seed),
                "--output_dir", paths["out"],
                "--output_name", "cw",
            ]  # fmt: skip
            self._step(record, "training", train, paths, total=steps)
            result = os.path.join(paths["out"], "cw.safetensors")
            if not os.path.isfile(result):
                raise EngineError("engine_failed", "musubi-tuner ended without writing the LoRA file.")
            output = os.path.join(job.output_dir or record.work, OUTPUT_NAME)
            os.replace(result, output)
            with self._lock:
                record.outputs = [OutputFile(path=output, media_type=GENERIC_MEDIA_TYPE, name=OUTPUT_NAME)]
                record.status = EngineStatus(state="succeeded", phase="training", step=steps, total_steps=steps, percent=100.0)
        except _Cancelled:
            self._set(record, state="cancelled", error_code="cancelled", error_message="The training was cancelled.")
        except EngineError as exc:
            self._set(record, state="failed", error_code=exc.code, error_message=exc.message)
        except Exception as exc:  # noqa: BLE001 - any failure fails the job, with its reason
            log.exception("musubi-tuner job %s failed", job.job_id)
            self._set(record, state="failed", error_code="engine_failed", error_message=f"musubi-tuner failed: {exc}")
        finally:
            shutil.rmtree(os.path.join(record.work, "data"), ignore_errors=True)

    def _layout(self, work: str, job: EngineJob, images: Sequence[str], trainer: Trainer, store: str, resolution: str) -> dict[str, str]:
        """The job's folders: captioned images, caches, output, the tokenizer as a Hugging Face cache, and the dataset TOML."""
        data = os.path.join(work, "data")
        shutil.rmtree(data, ignore_errors=True)
        paths = {
            "images": os.path.join(data, "images"),
            "cache": os.path.join(data, "cache"),
            "hf": os.path.join(data, "hf"),
            "out": os.path.join(work, "out"),
            "log": os.path.join(work, "musubi.log"),
        }
        for key in ("images", "cache", "out"):
            os.makedirs(paths[key], exist_ok=True)
        for index, source in enumerate(images, start=1):
            stem = f"image-{index:02d}"
            shutil.copyfile(source, os.path.join(paths["images"], stem + os.path.splitext(source)[1].lower()))
            with open(os.path.join(paths["images"], stem + ".txt"), "w", encoding="utf-8") as caption:
                caption.write(job.prompt)
        owner, name = trainer.tokenizer_repo.split("/", 1)
        repo = os.path.join(paths["hf"], "hub", f"models--{owner}--{name}")
        snapshot = os.path.join(repo, "snapshots", "cinewright")
        os.makedirs(snapshot, exist_ok=True)
        os.makedirs(os.path.join(repo, "refs"), exist_ok=True)
        with open(os.path.join(repo, "refs", "main"), "w", encoding="utf-8") as ref:
            ref.write("cinewright")
        for file in trainer.tokenizer_files:
            shutil.copyfile(self._path(store, file), os.path.join(snapshot, file.rsplit("/", 1)[-1]))
        paths["toml"] = os.path.join(data, "dataset.toml")
        with open(paths["toml"], "w", encoding="utf-8") as toml:
            toml.write(dataset_toml(paths["images"], paths["cache"], resolution))
        return paths

    def _step(self, record: _Job, phase: str, args: list[str], paths: dict[str, str], total: int | None = None) -> None:
        """Run one script to its end; its output goes to the job's log, its tqdm steps to the status when `total` is set."""
        if record.cancel.is_set():
            raise _Cancelled
        self._set(record, state="running", phase=phase, step=0 if total else None, total_steps=total, percent=0.0)
        env = self._environment(paths["hf"])
        tail: deque[str] = deque(maxlen=TAIL_LINES)
        with open(paths["log"], "a", encoding="utf-8", errors="replace") as log_file:
            log_file.write(f"\n== {phase}: {' '.join(args)}\n")
            log_file.flush()
            process = self._popen(  # noqa: S603 - the engine's own interpreter and scripts, an argument list, no shell
                [self.python, "-m", *args],
                cwd=self.root,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            record.process = process
            assert process.stdout is not None
            for line in _lines(process.stdout):
                log_file.write(line + "\n")
                tail.append(line)
                if total:
                    progress = parse_step(line)
                    if progress is not None:
                        step, steps = progress
                        self._set(record, state="running", phase=phase, step=step, total_steps=steps, percent=round(100 * step / steps, 1))
            code = process.wait()
            record.process = None
        if record.cancel.is_set():
            raise _Cancelled
        if code != 0:
            text = "\n".join(tail)
            if any(marker in text for marker in _OOM):
                raise EngineError("oom", f"musubi-tuner ran out of GPU memory while {phase.replace('_', ' ')}.")
            last = next((line for line in reversed(tail) if line.strip()), "")
            raise EngineError("engine_failed", f"musubi-tuner stopped while {phase.replace('_', ' ')} (exit code {code}): {last[-300:]}")

    def _environment(self, hf_home: str) -> dict[str, str]:
        dropped = ("PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV", "CONDA_PREFIX")
        env = {key: value for key, value in os.environ.items() if key.upper() not in dropped and not key.upper().startswith("HF_")}
        env.update(
            PYTHONPATH=os.path.join(self.root, "src"),
            PYTHONNOUSERSITE="1",
            PYTHONIOENCODING="utf-8",
            PYTHONUNBUFFERED="1",
            HF_HOME=hf_home,
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            HF_HUB_DISABLE_TELEMETRY="1",
        )
        return env

    # ------------------------------------------------------------------ helpers

    def _set(self, record: _Job, **fields: Any) -> None:
        with self._lock:
            record.status = EngineStatus(**fields)

    def _record(self, engine_job_id: str) -> _Job:
        try:
            return self._jobs[engine_job_id]
        except KeyError:
            raise EngineError("unknown_job", f"musubi-tuner has no job {engine_job_id}.") from None

    def _store_root(self) -> str | None:
        try:
            with open(os.path.join(self.data_dir, "engines", ENGINE_ID, STORE_CONFIG), encoding="utf-8") as file:
                root = json.load(file).get("models_root")
        except (OSError, ValueError, AttributeError):
            return None
        return root if isinstance(root, str) and os.path.isdir(root) else None

    @staticmethod
    def _path(store: str, relative: str) -> str:
        return os.path.join(store, *relative.split("/"))

    def _read_version(self) -> str | None:
        try:
            with open(os.path.join(self.data_dir, "engines", ENGINE_ID, PROVISIONING_RECORD), encoding="utf-8") as file:
                commit = json.load(file).get("commit")
        except (OSError, ValueError, AttributeError):
            return None
        return commit if isinstance(commit, str) else None


class _Cancelled(Exception):
    pass


def _lines(stream: IO[bytes]) -> Any:
    """Decoded lines of a byte stream, split at `\\n` and at tqdm's `\\r`."""
    buffer = b""
    while True:
        chunk = stream.read1(4096) if hasattr(stream, "read1") else stream.read(4096)
        if not chunk:
            break
        buffer += chunk
        parts = re.split(rb"[\r\n]", buffer)
        buffer = parts.pop()
        for part in parts:
            if part:
                yield part.decode("utf-8", errors="replace")
    if buffer:
        yield buffer.decode("utf-8", errors="replace")
