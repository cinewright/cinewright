"""LoRA training for cast entries (#15): request checks, the trained file's checks and its place in the model store.

A training is a job with capability `lora_training`. It names exactly one cast entry and trains a LoRA on every reference
image of it, with the request's prompt as each image's caption, for the family of the routed model (the registry model
that offers `lora_training` and names the trainer engine in one of its bindings). It runs at batch priority, so an
interactive job preempts it, and only on the local host, because its result is a file of this computer's model store.

The worker uploads the LoRA as the job's one output. The core checks that it is a safetensors file, moves it to
`loras/<Wan2GP LoRA folder of the family>/<name>` in the model store and records it in `cast_loras`; it is not a
Library asset. Later jobs that name the entry apply it on models of that family (`cast.attach_loras`).
"""

from __future__ import annotations

import json
import os
import shutil
import struct
from pathlib import Path

from cinewright.api.schemas import LORA_DIR, Capability, JobRequest, ModelDescriptor, TrainingParams, WorkerTraining
from cinewright.core.errors import Invalid

TRAINED_PREFIX = "cw-cast-"  # file names of trained LoRAs; registry LoRAs never start with it
MAX_HEADER_BYTES = 100 * 1024 * 1024  # a safetensors header above this is no LoRA


class TrainedFileError(ValueError):
    pass


def check_request(request: JobRequest) -> None:
    """Refuse what a `lora_training` request cannot carry, and training settings on any other request."""
    if request.capability != Capability.LORA_TRAINING:
        if request.training is not None:
            raise Invalid("Training settings go with a lora_training job only; send training as null.")
        return
    if len(request.cast) != 1:
        raise Invalid("A LoRA training names exactly one cast entry in cast: the one it trains a LoRA for.")
    if request.inputs:
        raise Invalid("A LoRA training takes no inputs: it trains on the reference images of its cast entry.")
    if request.loras:
        raise Invalid("A LoRA training applies no LoRAs.")
    if request.recipe is not None:
        raise Invalid("A LoRA training runs no recipe.")
    if request.count != 1 or request.candidates != 1:
        raise Invalid("A LoRA training runs once: send count and candidates as 1.")


def resolve(request: JobRequest, model: ModelDescriptor) -> WorkerTraining:
    """Steps, rank and resolution of a training on `model`: the request's, else the registry's defaults."""
    spec = model.training
    assert spec is not None  # the router routes lora_training only to models with a training block
    params = request.training or TrainingParams()
    return WorkerTraining(
        steps=params.steps if params.steps is not None else spec.steps,
        rank=params.rank if params.rank is not None else spec.rank,
        resolution=spec.resolution,
    )


def check_safetensors(path: Path) -> None:
    """Refuse a file that is not a safetensors file: an 8-byte little-endian header length, a JSON object header of
    that length, and tensor data covering every offset the header names."""
    try:
        size = path.stat().st_size
        with path.open("rb") as stream:
            prefix = stream.read(8)
            if len(prefix) < 8:
                raise TrainedFileError("it is shorter than a safetensors header")
            (length,) = struct.unpack("<Q", prefix)
            if length < 2 or length > MAX_HEADER_BYTES or 8 + length > size:
                raise TrainedFileError("its safetensors header length is out of range")
            header = json.loads(stream.read(length).decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise TrainedFileError(f"it cannot be read as safetensors ({exc})") from exc
    if not isinstance(header, dict):
        raise TrainedFileError("its safetensors header is no JSON object")
    tensors = {name: entry for name, entry in header.items() if name != "__metadata__"}
    if not tensors:
        raise TrainedFileError("it holds no tensors")
    end = 0
    for name, entry in tensors.items():
        offsets = entry.get("data_offsets") if isinstance(entry, dict) else None
        if not (isinstance(offsets, list) and len(offsets) == 2 and all(isinstance(o, int) and o >= 0 for o in offsets)):
            raise TrainedFileError(f"tensor {name} has no valid data offsets")
        if offsets[0] > offsets[1]:
            raise TrainedFileError(f"tensor {name} has reversed data offsets")
        end = max(end, offsets[1])
    if 8 + length + end != size:
        raise TrainedFileError("its tensor data does not match the header")


def store_relative_path(model: ModelDescriptor, cast_id: str, sha256: str) -> str:
    """Where the model store keeps a trained LoRA: the Wan2GP LoRA folder of the model's family."""
    assert model.lora_dir is not None  # a model that offers lora_training takes LoRAs (schema)
    return f"{LORA_DIR}/{model.lora_dir}/{TRAINED_PREFIX}{cast_id[:12]}-{sha256[:16]}.safetensors"


def place(source: Path, target: Path) -> None:
    """Copy `source` to `target` through a temporary file beside it, so an engine never reads half a LoRA."""
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    try:
        shutil.copyfile(source, temporary)
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
