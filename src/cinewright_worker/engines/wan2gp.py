"""Wan2GP adapter over WanGP's in-process Python API (`shared/api.py` of the pinned checkout).

Cinewright uses WanGP (Wan2GP) by deepbeepmeep as its first generation engine. WanGP is
source-available under the WanGP Community License 2.0 and is downloaded from its official
repository during setup; it is not part of Cinewright.
https://github.com/deepbeepmeep/Wan2GP/blob/main/LICENSE.txt

Wan2GP is imported lazily from `root` (the checkout is put on `sys.path`), so this module imports
without it. `init()` runs once per process: WanGP keeps one global runtime. Its config file lives in
Cinewright's data directory, not in the checkout. The adapter never triggers downloads: Wan2GP runs
offline, `prepare()` and `submit()` refuse models whose files are not all present, and Wan2GP is not
started while its ffmpeg binaries are missing (its `init()` would fetch unpinned ones from GitHub).

Each job runs the quantization the core routed it to: `submit` names it in the task's `overrides` setting with
Wan2GP's own `set_override` (a checkout without it is not started), because Wan2GP otherwise loads its global
default (`transformer_quantization`, int8). For the same reason the adapter checks files per quantization itself,
from the Wan2GP root as `shared.api` does, instead of asking `shared.api`'s availability, which checks only the
global default. t2i jobs on a video model run in Wan2GP's image mode. i2i jobs run only on the instruction-based edit
models (`EDIT_MODEL_TYPES`), with the input image as their first reference image (`image_refs`, mode "KI"); any other
model type refuses them. Of `params.extra` the adapter passes on and reports only the keys Wan2GP's
validation leaves unchanged, as far as the adapter mirrors that validation (`_validated`, for the registry's model types
at the pinned commit).

Upscale jobs (#147) run Wan2GP's spatial upsampler plugins (`postprocessing/spatial_upsamplers.py`: SeedVR2, RelayVSR,
FlashVSR), which are no model types: the job's engine model is a plugin's method key (`seedvr2`, `seedvr2_7b`,
`relayvsr`), and `submit` sends a media post-processing task (`submit_media_postprocessing`) with the input image or clip
and `spatial_upsampling` `<method>*<scale>`. `capabilities()` lists the methods beside the model types, available when
every file the plugin downloads for any of its scales is present.

Model switches (#170), as read in `wgp.py` at the pinned commit: Wan2GP holds one model (`wan_model`, of model type
`transformer_type`). A task for another model type, or the same one in another quantization, profile or configuration,
first calls `release_model()`, which drops the model and its offload object (the pinned RAM copy as well), empties the
CUDA cache and collects garbage, and then loads the new one (phase `loading_model`); with Cinewright's empty
`preload_model_policy` nothing stays warm. `health()` reports the model the adapter last ran while Wan2GP still holds it
(`loaded_model`), and a job that loaded its model reports the seconds from its start to the end of the load
(`load_seconds`), which includes the release of the previous one.

Engine provisioning (`cinewright.core.provisioning`) writes `PROVISIONING_RECORD` into
`<data dir>/engines/wan2gp/` once the engine is installed. For the checkout it describes, the adapter
reports the record's commit as its engine version and passes the attention mode the record found working.
"""

from __future__ import annotations

import collections
import contextlib
import dataclasses
import importlib
import json
import logging
import os
import re
import shutil
import sys
import threading
import time
from collections.abc import Callable, Collection, Iterator, Mapping
from pathlib import Path
from typing import Any, NamedTuple

from cinewright_worker.adapter import EngineHealth, EngineJob, EngineModel, EngineStatus, OutputFile
from cinewright_worker.engines import EngineError, media_type_for

log = logging.getLogger(__name__)

PREVIEW_MAX_SIDE = 384
LOADING_PHASE = "loading_model"  # shared.api's progress phase while Wan2GP loads a model (`_normalize_phase`)
RESULT_TIMEOUT = 60.0
_MIB = 1024 * 1024
# Wan2GP rewrites CUDA OOM errors into "... unsufficient VRAM ..." / "... unsufficient RAM ..." (wgp.py).
_OOM = re.compile(r"out of memory|outofmemoryerror|tried to allocate|(?:un|in)sufficient v?ram", re.IGNORECASE)
# Wan2GP's init() downloads these into <root>/ffmpeg_bins from an unpinned GitHub release when one is
# missing (shared/ffmpeg_setup.py). Phase 1 provisioning places pinned copies there.
FFMPEG_DIR = "ffmpeg_bins"
FFMPEG_BINARIES = ("ffmpeg.exe", "ffprobe.exe", "ffplay.exe") if os.name == "nt" else ("ffmpeg", "ffprobe", "ffplay")
DEFAULT_ATTENTION = "sdpa"
# Wan2GP's multi_prompts_gen_type "All the Lines are Part of the Same Prompt" (shared/utils/prompt_parser.py at the pin).
SINGLE_PROMPT_MODE = "FG"
# SageAttention modes of wgp.py's --attention; provisioning records one only when its probe found it working.
SAGE_ATTENTION_MODES = ("sage", "sage2")
# wgp.py's --vram-allocator: PyTorch's own allocator instead of Wan2GP's default MMGP allocator (vmm_spill). On the
# reference PC (RTX 5080, Windows 11) the MMGP allocator, with or without spilling into RAM, ran LongCat Video
# 832x480 at 116 s per step with the GPU mostly idle, waiting in cuMemAddressReserve; PyTorch's allocator ran it
# at 25 s per step. LTX-2, Wan 2.2 5B and Z-Image ran within about 10 % either way. Set on the command line, it
# takes precedence over `vram_allocator` in wgp_config.json.
VRAM_ALLOCATOR = "default"
# Written by engine provisioning into <data dir>/engines/wan2gp/ (cinewright.core.provisioning).
PROVISIONING_RECORD = "provisioning.json"
# The only Wan2GP settings a job's `params.extra` may set: plain numbers and short enum tokens, plus the
# negative prompt. Nothing path-valued, and no upsampling, post-processing, prompt enhancer, LoRA or
# reference-image settings, which load further models or read files beyond the worker's inputs.
_PLAIN_SETTINGS = frozenset(
    {
        "resolution",
        "num_inference_steps",
        "video_length",
        "duration_seconds",
        "force_fps",
        "seed",
        "guidance_scale",
        "guidance2_scale",
        "guidance3_scale",
        "guidance_phases",
        "model_switch_phase",
        "switch_threshold",
        "switch_threshold2",
        "embedded_guidance_scale",
        "flow_shift",
        "denoising_strength",
        "sample_solver",
    }
)
_TEXT_SETTINGS = frozenset({"negative_prompt"})
_TOKEN = re.compile(r"[A-Za-z0-9._:-]{0,32}")  # "1280x720", "4s", "auto", "euler"; no path separators
# A LoRA as the core names it: a bare safetensors file name in Wan2GP's LoRA folder of the model type. Wan2GP's
# `activated_loras` also takes absolute paths and URLs, which it would read or download, so nothing else passes.
_LORA_NAME = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9_-])?\.safetensors")
_MAX_TEXT_CHARS = 4000
# Image mode renders Wan2GP's minimum frame count at 1 fps and keeps the first frame, whatever these say.
_VIDEO_SETTINGS = frozenset({"video_length", "force_fps", "duration_seconds"})
IMAGE_CAPABILITIES = frozenset({"t2i", "i2i"})  # jobs that return one still image
# Instruction-based image editors (#108): Wan2GP model types whose image mode edits the images of `image_refs` as the
# prompt says. Their handler's `image_ref_choices` offer "KI" at the pinned commit: the first reference image is the
# main subject or scene, which the edit keeps, and any further ones are people or objects. Other model types take no
# image to edit in image mode (LTX-2.3's only image input there is an IC-LoRA's Control Image), so they refuse i2i.
EDIT_MODEL_TYPES = frozenset({"qwen_image_edit_plus2_20B", "flux2_klein_4b"})
EDIT_REFERENCE_MODE = "KI"
UPSCALE_CAPABILITY = "upscale"  # jobs that enlarge their one input image or clip with a post-processing plugin (#147)
UPSAMPLER_TYPE_POSTPROCESSING = "postprocessing"  # spatial_upsamplers.UPSAMPLER_TYPE_POSTPROCESSING at the pinned commit
# Wan2GP's `transformer_quantization_choices` at the pinned commit; `submit` reads the live list from wgp.
TRANSFORMER_QUANTIZATIONS = ("int8", "fp8", "bf16")
# Wan2GP's writer of the task setting `overrides` (`set_override`), which the adapter needs to select a quantization.
OVERRIDES_MODULE = "shared.utils.generation_overrides"

# Files a family handler's `query_model_files` lists for a model type that never loads them: (repoId, folder) of the
# download entry, per model type. Wan2GP fetches every listed file before it loads a model, which fails offline, so
# the adapter takes these entries out of the list (`skip_unused_files`) and the registry need not ship them.
# longcat_video: the LongCat handler lists the chinese-wav2vec2-base speech encoder for every type except
# longcat_avatar_v1_5, but only the avatar types load it (longcat_main.py: `audio_encoder` is None for plain video).
# Its weights are a pickle file (`pytorch_model.bin`), which the registry refuses.
# qwen_image_edit_plus2_20B: the Qwen handler lists the 2x upscaling VAE (`Wan2.1_VAE_upscale2x_imageonly_real_v1`,
# DeepBeepMeep/Wan2.1, root folder) for every Qwen Image type, but `load_vae` reads it only for VAE upsampling, a
# generation setting `params.extra` cannot set.
UNUSED_ENGINE_FILES: dict[str, frozenset[tuple[str, str]]] = {
    "longcat_video": frozenset({("DeepBeepMeep/Wan2.1", "chinese-wav2vec2-base")}),
    "qwen_image_edit_plus2_20B": frozenset({("DeepBeepMeep/Wan2.1", "")}),
}
# Model types whose `preload_URLs` name a file only a mode the adapter never runs loads. Wan2GP's availability check and
# `download_models` want every preload file present, so the adapter empties the list after `init()`
# (`skip_unused_preloads`) and the registry need not ship it. qwen_image_edit_plus2_20B: its definition points to
# qwen_image_edit_20B's preload, the inpainting LoRA `qwen_image_edit_inpainting.safetensors`, which `qwen_main.py`
# loads only for inpainting (image mode 2 with model mode 1); the adapter runs image mode 1.
UNUSED_PRELOADS = frozenset({"qwen_image_edit_plus2_20B"})

# Model types whose pipeline applies a LoRA by itself (a "system LoRA"): the key of the model definition that holds its
# URL, and the file name. Wan2GP would download it into its LoRA folder at generation, which fails offline; the store
# installs it at the checkpoint root as a shared file, so `prepare` locates it there and puts its absolute path into the
# model definition, which Wan2GP's LoRA loader takes as it is (`get_lora_local_path` in wgp.py at the pinned commit).
# ltx2_22B (LTX-2 2.3 Dev): its two-stage pipeline applies the distilled LoRA in the second stage
# (models/ltx2/ltx2.py, `get_loras_transformer`), the 1.1 variant instead with the distilled_8_steps and res2s samplers.
# The registry pins only the first, so the adapter runs ltx2_22B on euler (FIXED_SAMPLERS).
SYSTEM_LORAS: dict[str, dict[str, str]] = {
    "ltx2_22B": {"ltx2_lora_distilled": "ltx-2.3-22b-distilled-lora-384.safetensors"},
}
# Wan2GP's LTX-2 family handler moves every LTX system LoRA it finds in the checkpoint roots into its LoRA folder, once,
# when wgp.py imports the handlers (`_migrate_loras` from `query_supported_types` at the pinned commit). That would take
# the store's file away from where the store installed and tracks it, so the adapter marks the migration done before
# `init()` imports wgp (`keep_system_loras_in_place`). On an engine pin update, check that the flag still exists.
LTX2_HANDLER_MODULE = "models.ltx2.ltx2_handler"
LTX2_LORAS_MIGRATED = "_LORAS_MIGRATED"
# Model types that run one sampler whatever the job asks for, because another one would load a file the registry does
# not pin (see SYSTEM_LORAS). Wan2GP's own default for ltx2_22B is distilled_8_steps.
FIXED_SAMPLERS: dict[str, str] = {"ltx2_22B": "euler"}

# Model types whose transformer needs upstream's int8 precision rule (`require_int8_residual` in Wan2GP's
# shared/kernels/int8_backend.py), installed on the loaded transformer before MMGP profiles it. Upstream uses the
# rule for Qwen Image 20B and the ACE-Step LM but not for LongCat. On the reference PC (RTX 5080) LongCat Video
# int8 with the default Comfy Kitchen kernels drew coloured dots and grain into image-to-video clips from about the
# middle on, at every seed; with the rule the clip was clean (832x480, 61 frames: 31 min instead of 12). Triton
# (17 min) left a spot and grain; PyTorch and WGPKernels (39 min each) left a dark haze. The rule only changes
# int8 linears, so the bf16 quantization runs as before. On an engine pin update, check whether upstream installs
# the rule for LongCat itself; then this entry goes.
INT8_RESIDUAL_MODEL_TYPES: dict[str, str] = {"longcat_video": "LongCat Video"}
INT8_BACKEND_MODULE = "shared.kernels.int8_backend"


def is_oom(messages: list[str]) -> bool:
    return any(_OOM.search(message or "") for message in messages)


def wgp_args(attention: str = DEFAULT_ATTENTION) -> tuple[str, ...]:
    """wgp.py command-line arguments. `--offline` makes wgp.py set HF_HUB_OFFLINE; through shared.api that
    comes too late for huggingface_hub, so `_ensure_session` also sets it before the import (see there).
    wgp.py reads `--vram-allocator` when it is imported, before CUDA starts (`VRAM_ALLOCATOR`)."""
    return ("--attention", attention, "--offline", "--vram-allocator", VRAM_ALLOCATOR)


def read_provisioning_record(data_dir: str) -> dict[str, Any] | None:
    """The provisioning record in `<data_dir>/engines/wan2gp/`, or None when it is missing or unreadable."""
    path = Path(data_dir) / "engines" / "wan2gp" / PROVISIONING_RECORD
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return record if isinstance(record, dict) else None


def attention_mode(record: dict[str, Any] | None) -> str:
    """A SageAttention mode the record found working, else `sdpa`."""
    mode = record.get("attention") if record else None
    return mode if mode in SAGE_ATTENTION_MODES else DEFAULT_ATTENTION


def _accepted(key: str, value: Any) -> bool:
    if key in _TEXT_SETTINGS:
        return isinstance(value, str) and len(value) <= _MAX_TEXT_CHARS
    if key not in _PLAIN_SETTINGS or isinstance(value, bool):
        return False
    if key == "sample_solver" and value == "":  # Wan's handler (fix_settings) replaces an empty solver with its default
        return False
    return isinstance(value, (int, float)) or (isinstance(value, str) and _TOKEN.fullmatch(value) is not None)


def _image_job(job: EngineJob) -> bool:
    return job.capability in IMAGE_CAPABILITIES


def _validated(settings: Mapping[str, Any], model_def: Mapping[str, Any]) -> dict[str, Any]:
    """The values Wan2GP's `validate_settings` (wgp.py at the pinned commit) ends with for the allowlisted settings it
    resets or limits, whatever the task asks for. Mirrored for the registry's model types, so a pin update or a new
    model type must check them again:
    - `denoising_strength` stays only with a control image ("V" and "G" in `video_prompt_type`);
    - `guidance_phases` is capped at the model's `guidance_max_phases` (fixed there with `lock_guidance_phases`);
    - `model_switch_phase` stays only with three phases;
    - LTX-2's distilled pipeline runs 8 steps at guidance 1.0 (`validate_generative_settings` of models/ltx2).
    """
    video_prompt_type = str(settings.get("video_prompt_type") or "")
    values: dict[str, Any] = {}
    if model_def.get("ltx2_pipeline") == "distilled":
        values.update(num_inference_steps=8, guidance_scale=1.0)
    if not ("V" in video_prompt_type and "G" in video_prompt_type):
        values["denoising_strength"] = 1.0
    phases = settings.get("guidance_phases", 1)
    most = model_def.get("guidance_max_phases", 0)
    if model_def.get("lock_guidance_phases"):
        phases = most
    elif isinstance(phases, (int, float)) and not isinstance(phases, bool):
        phases = min(phases, most)
    else:
        phases = None  # Wan2GP cannot compare it with the maximum
    values["guidance_phases"] = phases
    if phases != 3:
        values["model_switch_phase"] = 1
    return values


def _extra_settings(
    defaults: dict[str, Any], job: EngineJob, inputs: dict[str, Any], model_def: Mapping[str, Any]
) -> tuple[dict[str, Any], list[str]]:
    """The allowed `params.extra` values for keys Wan2GP's defaults have, and the names of the keys left out: those the
    adapter does not accept, and those Wan2GP's validation would change for this job (`_validated`).
    `inputs` are the job's input settings (`_input_settings`)."""
    applied: dict[str, Any] = {}
    ignored = []
    for key, value in (job.params.get("extra") or {}).items():
        fixed = FIXED_SAMPLERS.get(job.engine_model)
        if key == "sample_solver" and fixed is not None and value != fixed:
            ignored.append(key)
        elif key in defaults and _accepted(key, value) and not (_image_job(job) and key in _VIDEO_SETTINGS):
            applied[key] = value
        else:
            ignored.append(str(key)[:64])
    while True:  # leaving one out can change what Wan2GP does with another (guidance_phases, model_switch_phase)
        validated = _validated({**defaults, **applied, **inputs}, model_def)
        changed = [key for key in applied if key in validated and validated[key] != applied[key]]
        if not changed:
            return applied, ignored
        for key in changed:
            del applied[key]
            ignored.append(key)


def _job_settings(job: EngineJob) -> dict[str, Any]:
    """Settings from the job's own fields, which the core filled from the registry defaults; they win over extras."""
    params = job.params
    settings: dict[str, Any] = {"model_type": job.engine_model, "prompt": job.prompt, "seed": job.seed}
    # One job is one generation: every line of the prompt belongs to it (a cast entry adds its own line, #14). Wan2GP's
    # default "PG" would split paragraphs into separate requests and refuse the task.
    settings["multi_prompts_gen_type"] = SINGLE_PROMPT_MODE
    if job.negative_prompt is not None:
        settings["negative_prompt"] = job.negative_prompt
    if params.get("resolution"):
        settings["resolution"] = params["resolution"]
    if params.get("steps"):
        settings["num_inference_steps"] = int(params["steps"])
    if params.get("guidance") is not None:
        settings["guidance_scale"] = params["guidance"]
    if _image_job(job):  # frames, fps and duration of a video model's registry defaults do not apply
        return settings
    if params.get("fps"):
        settings["force_fps"] = int(params["fps"])
    if params.get("frames"):
        settings["video_length"] = int(params["frames"])
    elif params.get("duration_s"):
        settings["video_length"] = f"{float(params['duration_s']):g}s"  # Wan2GP converts seconds to a valid frame count
    if params.get("duration_s"):
        settings["duration_seconds"] = params["duration_s"]
    return settings


def _input_settings(job: EngineJob) -> dict[str, Any]:
    if job.capability == "i2i" and job.engine_model not in EDIT_MODEL_TYPES:
        # LTX-2.3's only image input in image mode is the Control Image (`image_guide`, "VG"), a raw control input meant
        # for an IC-LoRA: a video model, not an instruction editor, it returned a different picture on the reference PC.
        message = f"The Wan2GP adapter runs no i2i job: Wan2GP's image mode takes no image to edit for {job.engine_model}."
        raise EngineError("unsupported_input", message)
    if any(not media_type_for(path).startswith("image/") for path in job.input_paths):
        raise EngineError("unsupported_input", "The Wan2GP adapter accepts image inputs only.")
    roles = job.input_roles if len(job.input_roles) == len(job.input_paths) else ("",) * len(job.input_paths)
    references = [path for path, role in zip(job.input_paths, roles, strict=True) if role == "reference"]
    images = [path for path, role in zip(job.input_paths, roles, strict=True) if role != "reference"]
    settings: dict[str, Any] = {}
    if references:  # a cast's reference images (#14); Wan2GP infers the reference mode from `image_refs`
        settings["image_refs"] = references
        # Kept as they are: Wan2GP's background removal (VACE's default) would load rembg's u2net model, which
        # Cinewright does not install.
        settings["remove_background_images_ref"] = 0
    if job.capability == "i2i":
        if references:
            raise EngineError("unsupported_input", "An i2i job takes no cast reference images, only the image to edit.")
        if len(images) != 1:
            raise EngineError("unsupported_input", "An i2i job takes exactly one image, the one to edit.")
        # No background removal of the image to edit: Wan2GP would load rembg's u2net model for it, which Cinewright
        # does not install (Qwen Image Edit's definition, unlike FLUX.2 Klein's, leaves removal on at the pin).
        return {"image_refs": images, "video_prompt_type": EDIT_REFERENCE_MODE, "remove_background_images_ref": 0}
    if _image_job(job):
        if images:
            raise EngineError("unsupported_input", "A t2i job takes no input image.")
        return settings
    if len(images) > 2:
        raise EngineError("unsupported_input", "The Wan2GP adapter accepts at most two images (start and end frame).")
    if images:
        settings["image_start"] = images[0]  # Wan2GP infers the image prompt mode flags from these
    if len(images) > 1:
        settings["image_end"] = images[1]
    return settings


def upscale_value(job: EngineJob) -> str:
    """Wan2GP's `spatial_upsampling` value of an upscale job: `<method>*<scale>` (`format_multiplier_value`)."""
    scale = job.params.get("scale")
    if isinstance(scale, bool) or not isinstance(scale, (int, float)) or scale <= 0:
        raise EngineError("invalid_request", f"An upscale job names its factor in params.scale; got {scale!r}.")
    factor = str(int(scale)) if float(scale).is_integer() else f"{float(scale):g}"
    return f"{job.engine_model.strip().lower()}*{factor}"


def upscale_input(job: EngineJob) -> str:
    """The one image or clip an upscale job enlarges."""
    if len(job.input_paths) != 1:
        raise EngineError("unsupported_input", "An upscale job takes exactly one input, the image or clip to enlarge.")
    path = job.input_paths[0]
    kind = media_type_for(path).split("/")[0]
    if kind not in ("image", "video"):
        raise EngineError("unsupported_input", "An upscale job enlarges an image or a clip, nothing else.")
    return path


def build_settings(
    defaults: dict[str, Any],
    job: EngineJob,
    *,
    override: Callable[[str, str, Any], str],
    quantizations: Collection[str] = TRANSFORMER_QUANTIZATIONS,
    model_def: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Wan2GP task settings: the model's pristine defaults, overlaid with the accepted `params.extra` values, then
    with the job's own values, its input images, image mode for an image job and the routed quantization.

    `override` is Wan2GP's `set_override`. `quantizations` are Wan2GP's transformer quantizations, which the task's
    `overrides` can select; a GGUF quantization has its own model type and gets no override. `model_def` is Wan2GP's
    definition of the model type (`wgp.get_model_def`), whose limits decide which extras run as asked.
    """
    inputs = _input_settings(job)
    applied, ignored = _extra_settings(defaults, job, inputs, model_def or {})
    if ignored:
        log.warning("Ignored params.extra keys the Wan2GP adapter does not accept or Wan2GP resets: %r", sorted(ignored)[:20])
    settings = {**defaults, **applied, **_job_settings(job), **inputs, **lora_settings(job)}
    if job.engine_model in FIXED_SAMPLERS:
        settings["sample_solver"] = FIXED_SAMPLERS[job.engine_model]
    if _image_job(job) and not defaults.get("image_mode"):
        settings["image_mode"] = 1  # exactly 1, Wan2GP's image generation (2 is inpainting)
    if job.quant in quantizations:
        try:
            settings["overrides"] = override(str(defaults.get("overrides") or ""), "transformer_quantization", job.quant)
        except ValueError as exc:
            raise EngineError("engine_failed", f"Wan2GP's default overrides of {job.engine_model} cannot be read: {exc}") from exc
    return settings


def lora_settings(job: EngineJob) -> dict[str, Any]:
    """Wan2GP's `activated_loras` and `loras_multipliers` for the job's LoRAs (#45); none without LoRAs.

    Each name must be a bare safetensors file name: `params.extra` can never set these two settings, and the core names
    only files its model store installed. One multiplier per LoRA applies to every denoising phase.
    """
    if not job.loras:
        return {}
    for name, _ in job.loras:
        if not _LORA_NAME.fullmatch(name):
            raise EngineError("invalid_request", f"{name[:80]!r} is not a LoRA file name the Wan2GP adapter accepts.")
    return {
        "activated_loras": [name for name, _ in job.loras],
        "loras_multipliers": " ".join(f"{float(weight):g}" for _, weight in job.loras),
    }


def accepted_extra(defaults: dict[str, Any], job: EngineJob, model_def: Mapping[str, Any] | None = None) -> tuple[str, ...]:
    """The `params.extra` keys `build_settings` passes on to Wan2GP, which its validation leaves unchanged (`_validated`)
    and the job's own values do not replace, sorted. Whether a model's code then uses a key is up to Wan2GP."""
    applied, _ = _extra_settings(defaults, job, _input_settings(job), model_def or {})
    return tuple(sorted(set(applied) - set(_job_settings(job))))


class DenoisingStep(NamedTuple):
    """The denoising step a job reached: completed steps of the pass, its steps, its name, and whether it completed."""

    done: int
    total: int | None
    phase: str
    completed: bool = False


def _unit(update: Any) -> str | None:
    """What a progress update's step counts when it is not a denoising step (loading blocks, tiles); None otherwise."""
    unit = getattr(update, "unit", None)
    return None if unit is None else str(unit)


def _denoising_step(update: Any, previous: DenoisingStep | None) -> DenoisingStep | None:
    """The denoising step reached once a progress update arrived; `previous` if the update reports none.

    Wan2GP labels the update after the last step of a pass "VAE Decoding" (phase `decoding`, current step = total),
    also between the two passes of LTX-2 distilled, so the pass completed; its name stays that of the step before.
    LTX-2 distilled counts each pass from 0, so the pass name comes from `raw_phase`. Loading (blocks, phases) and the
    tiles of LTX-2's tiled second pass report a unit, and saving has another phase.
    """
    step, total = getattr(update, "current_step", None), getattr(update, "total_steps", None)
    phase = str(getattr(update, "phase", "") or "")
    if step is None or _unit(update) is not None:
        return previous
    if phase == "decoding":
        if not total or step != total:
            return previous
        name = previous.phase if previous is not None and previous.total == total else ""
        return DenoisingStep(int(step), total, name, completed=True)
    if not phase.startswith("inference"):
        return previous
    return DenoisingStep(int(step), total, " ".join(str(getattr(update, "raw_phase", "") or "").split())[:80])


def oom_message(step: DenoisingStep | None, message: str) -> str:
    """Wan2GP's out-of-memory message, led by the denoising step the job had reached."""
    if step is None:
        where = "before the first denoising step"
    elif step.completed:
        where = f"after the last step of {step.phase}" if step.phase else "after the last denoising step"
        where += f" (step {step.done} of {step.total})"
    elif step.done:
        where = f"at step {step.done}" + (f" of {step.total}" if step.total else "") + (f" ({step.phase})" if step.phase else "")
    else:
        where = "before the first step" + (f" of {step.phase}" if step.phase else "")
    return f"Out of memory {where}. Wan2GP: {message}"


def _is_unused(entry: Any, unused: frozenset[tuple[str, str]]) -> bool:
    if not isinstance(entry, Mapping):
        return False
    folders = entry.get("sourceFolderList") or ()
    return len(folders) == 1 and (entry.get("repoId"), folders[0]) in unused


def without_unused_files(query_model_files: Any) -> Any:
    """Wrap a family handler's `query_model_files` so it leaves out the UNUSED_ENGINE_FILES of the model type."""

    def query(computeList: Any, base_model_type: str, model_def: Any = None) -> Any:  # noqa: N803 - Wan2GP's name
        files = query_model_files(computeList, base_model_type, model_def)
        unused = UNUSED_ENGINE_FILES.get(base_model_type)
        if not unused:
            return files
        return [entry for entry in (files if isinstance(files, list) else [files]) if not _is_unused(entry, unused)]

    query.cinewright_unused_files = True  # type: ignore[attr-defined]
    return query


def skip_unused_files(wgp: Any) -> None:
    """Install `without_unused_files` on the family handlers of the UNUSED_ENGINE_FILES model types, once."""
    handlers = getattr(wgp, "model_types_handlers", None) or {}
    for model_type in UNUSED_ENGINE_FILES:
        handler = handlers.get(model_type)
        current = getattr(handler, "query_model_files", None)
        if current is None or getattr(current, "cinewright_unused_files", False):
            continue
        handler.query_model_files = staticmethod(without_unused_files(current))


def skip_unused_preloads(wgp: Any) -> None:
    """Empty `preload_URLs` of the UNUSED_PRELOADS model types in Wan2GP's model definitions, which `get_model_def` and
    `get_model_recursive_prop` read; a model type without a definition is left alone."""
    definitions = getattr(wgp, "models_def", None) or {}
    for model_type in UNUSED_PRELOADS:
        definition = definitions.get(model_type)
        if isinstance(definition, dict) and definition.get("preload_URLs"):
            definition["preload_URLs"] = []


def keep_system_loras_in_place() -> None:
    """Stop Wan2GP's LTX-2 handler from moving the system LoRAs out of the checkpoint roots (LTX2_HANDLER_MODULE).
    Run it after the Wan2GP root is on `sys.path` and before `init()` imports wgp, which imports the same module."""
    try:
        module = importlib.import_module(LTX2_HANDLER_MODULE)
    except ImportError as exc:  # a checkout without the LTX-2 family has no system LoRAs to keep
        log.warning("Wan2GP's LTX-2 handler did not import (%s); its system LoRAs may be moved into the LoRA folder.", exc)
        return
    if not hasattr(module, LTX2_LORAS_MIGRATED):
        log.warning("Wan2GP's LTX-2 handler has no %s; its system LoRAs may be moved into the LoRA folder.", LTX2_LORAS_MIGRATED)
        return
    setattr(module, LTX2_LORAS_MIGRATED, True)


def locate_system_loras(wgp: Any, model_def: Any, model_type: str) -> bool:
    """Point the SYSTEM_LORAS entries of `model_type`'s definition at their files in the checkpoint roots (absolute
    paths), as Wan2GP's file locator finds them; False when one is missing. Run it from the Wan2GP root."""
    loras = SYSTEM_LORAS.get(model_type)
    if not loras:
        return True
    if not isinstance(model_def, dict):
        return False
    for key, name in loras.items():
        path = wgp.fl.locate_file(name, error_if_none=False)
        if path is None:
            return False
        model_def[key] = os.path.abspath(path)
    return True


def with_int8_residual(load_model: Any, require: Callable[[Any, str], Any]) -> Any:
    """Wrap a family handler's `load_model` so it installs the int8 precision rule on the transformer of the
    INT8_RESIDUAL_MODEL_TYPES. wgp.py calls `load_model(files, model_type, base_model_type, model_def, ...)` and
    profiles the returned pipe with MMGP right after, as the rule requires."""

    def load(*args: Any, **kwargs: Any) -> Any:
        loaded = load_model(*args, **kwargs)
        base_model_type = kwargs.get("base_model_type", args[2] if len(args) > 2 else None)
        reason = INT8_RESIDUAL_MODEL_TYPES.get(str(base_model_type))
        pipe = loaded[1] if isinstance(loaded, tuple) and len(loaded) == 2 else None
        transformer = pipe.get("transformer") if isinstance(pipe, Mapping) else None
        if reason and transformer is not None:
            require(transformer, reason)
        return loaded

    load.cinewright_int8_residual = True  # type: ignore[attr-defined]
    return load


def require_int8_precision(wgp: Any) -> None:
    """Install `with_int8_residual` on the family handlers of the INT8_RESIDUAL_MODEL_TYPES, once. A checkout
    without upstream's rule runs as before."""
    handlers = getattr(wgp, "model_types_handlers", None) or {}
    try:
        require = importlib.import_module(INT8_BACKEND_MODULE).require_int8_residual
    except (ImportError, AttributeError):
        return
    for model_type in INT8_RESIDUAL_MODEL_TYPES:
        handler = handlers.get(model_type)
        current = getattr(handler, "load_model", None)
        if current is None or getattr(current, "cinewright_int8_residual", False):
            continue
        handler.load_model = staticmethod(with_int8_residual(current, require))


def _basenames(names: list[str]) -> str:
    return ", ".join(name.replace("\\", "/").rsplit("/", 1)[-1] for name in names)


def _transformer_files(deps: Any, model_type: str, quantization: str, dtype_policy: str) -> list[str]:
    """The transformer files Wan2GP's `load_models` picks for `quantization`, both experts of a two-expert model."""
    model_def = deps.get_model_def(model_type) or {}
    names = [deps.get_model_filename(model_type, quantization=quantization, dtype_policy=dtype_policy)]
    if "URLs2" in model_def:
        names.append(deps.get_model_filename(model_type, quantization=quantization, dtype_policy=dtype_policy, submodel_no=2))
    return [name for name in names if isinstance(name, str) and name]


@dataclasses.dataclass
class _Job:
    handle: Any  # shared.api.SessionJob
    output_dir: str
    status: EngineStatus = dataclasses.field(default_factory=lambda: EngineStatus(state="queued"))
    image: bool = False  # an image job, which must return images only
    outputs: list[OutputFile] = dataclasses.field(default_factory=list)
    errors: list[str] = dataclasses.field(default_factory=list)
    stream_tail: collections.deque = dataclasses.field(default_factory=lambda: collections.deque(maxlen=20))
    previews: int = 0
    step: DenoisingStep | None = None  # the last denoising step reached (`_denoising_step`)
    model: tuple[str, str] = ("", "")  # (model type, quantization) of the job
    started_at: float | None = None  # monotonic time of the engine's `started` event
    loading: bool = False  # inside phase `loading_model`


class Wan2GPAdapter:
    """`EngineAdapter` for Wan2GP model types such as `ltx2_22B_distilled`, `i2v_2_2`, `t2v_2_2`, `z_image`."""

    name = "wan2gp"

    def __init__(self, root: str, data_dir: str, output_dir: str | None = None, cli_args: tuple[str, ...] | None = None) -> None:
        """`cli_args` defaults to `wgp_args` with the mode from the provisioning record."""
        self._root = Path(root).resolve()
        engine_dir = Path(data_dir).resolve() / "engines" / "wan2gp"
        self._config_path = engine_dir / "wgp_config.json"  # WanGP requires exactly this file name
        self._output_dir = Path(output_dir).resolve() if output_dir else engine_dir / "outputs"
        self._provisioning = self._own_record(read_provisioning_record(data_dir))
        self._cli_args = tuple(cli_args) if cli_args is not None else wgp_args(attention_mode(self._provisioning))
        self._session: Any = None
        self._version: str | None = None
        self._override: Callable[[str, str, Any], str] | None = None  # Wan2GP's set_override, once it is imported
        self._init_lock = threading.Lock()
        self._lock = threading.Lock()
        self._jobs: dict[str, _Job] = {}
        self._held: tuple[str, str] | None = None  # (model type, quantization) of the last job that loaded or used its model

    # ------------------------------------------------------------------ EngineAdapter

    def capabilities(self) -> list[EngineModel]:
        """Wan2GP's model types; one is available when all files of at least one of Wan2GP's transformer
        quantizations are present (the worker has no registry, so these are the quantizations it can ask about)."""
        session = self._ensure_session()
        wgp = self._wgp()
        quantizations = self._quantizations(wgp)
        definitions = session.list_model_defs()
        models = []
        with self._in_root():
            deps = wgp._get_dropdown_deps()
            for definition in definitions:
                model_type = str(definition["model_type"])
                metadata = definition.get("metadata") or {}
                models.append(
                    EngineModel(
                        engine_model=model_type,
                        name=str(definition.get("name") or model_type),
                        available=any(self._files_present(wgp, deps, model_type, quantization) for quantization in quantizations),
                        outputs=tuple(str(kind) for kind in metadata.get("outputs") or metadata.get("main_output") or ()),
                    )
                )
            for method, (label, media) in self._upscalers(wgp).items():
                present = self._upscaler_files_present(wgp, method)
                models.append(EngineModel(engine_model=method, name=label, available=present, outputs=media))
        return models

    def prepare(self, engine_model: str, quant: str) -> None:
        """Check that Wan2GP finds every file the model needs in quantization `quant`, since it would download a missing
        one at generation. Wan2GP loads the model on the first generation.

        A transformer quantization of Wan2GP (bf16, int8, fp8) is checked as `submit` makes Wan2GP load it, with the
        dtype policy `load_models` uses; any other quantization (GGUF) has its own model type, which Wan2GP loads with
        its global default. It refuses a quantization Wan2GP would load from another file than the one the registry
        pins: an int8 that resolves to the bf16 file (no quantized kernels), or a dtype policy that picks Wan 2.2's
        fp16 files, of which the registry pins none.
        """
        self._ensure_session()
        wgp = self._wgp()
        if engine_model in self._upscalers(wgp):
            with self._in_root():
                present = self._upscaler_files_present(wgp, engine_model)
            if not present:
                raise EngineError(
                    "model_unavailable",
                    f"The files of Wan2GP's upscaler {engine_model} are not all installed; install the model before running it "
                    "(the worker never downloads model files).",
                )
            return
        routed = quant in self._quantizations(wgp)
        with self._in_root():
            deps = wgp._get_dropdown_deps()
            if deps.get_model_def(engine_model) is None:
                raise EngineError("model_unavailable", f"Wan2GP does not know the model type {engine_model}.")
            if routed:
                self._check_selectable(deps, engine_model, quant)
            present = self._files_present(wgp, deps, engine_model, quant if routed else deps.transformer_quantization)
            if present:
                present = locate_system_loras(wgp, deps.get_model_def(engine_model), engine_model)
        if not present:
            raise EngineError(
                "model_unavailable",
                f"The {quant} files of Wan2GP model {engine_model} are not all installed; "
                "install the model before running it (the worker never downloads model files).",
            )

    def submit(self, job: EngineJob) -> str:
        if job.capability == UPSCALE_CAPABILITY:
            return self._submit_upscale(job)
        self.prepare(job.engine_model, job.quant)  # also guards against a download started by generation
        session = self._ensure_session()
        wgp = self._wgp()
        defaults = session.get_default_settings(job.engine_model)
        model_def = wgp.get_model_def(job.engine_model) or {}
        if self._override is None:  # imported with the session
            raise EngineError("engine_unavailable", f"Wan2GP's {OVERRIDES_MODULE}.set_override is not loaded.")
        settings = build_settings(defaults, job, override=self._override, quantizations=self._quantizations(wgp), model_def=model_def)
        self._check_loras(wgp, job)
        with self._lock:
            if any(record.status.state in ("queued", "running") for record in self._jobs.values()):
                raise EngineError("engine_busy", "Wan2GP runs one job at a time and is busy.")
        try:
            handle = session.submit_task(settings)
        except (ValueError, TypeError) as exc:
            raise EngineError("invalid_request", f"Wan2GP rejected the job settings: {exc}") from exc
        output_dir = job.output_dir or str(self._output_dir)
        status = EngineStatus(state="queued", accepted_extra=accepted_extra(defaults, job, model_def))
        record = _Job(handle=handle, output_dir=output_dir, status=status, image=_image_job(job), model=(job.engine_model, job.quant))
        with self._lock:
            self._jobs[job.job_id] = record
        threading.Thread(target=self._consume, args=(record,), daemon=True, name=f"wan2gp-{job.job_id}").start()
        return job.job_id

    def _submit_upscale(self, job: EngineJob) -> str:
        """Run an upscale job as Wan2GP's media post-processing task: the input through the plugin of the job's method."""
        session = self._ensure_session()
        if job.engine_model not in self._upscalers(self._wgp()):
            raise EngineError("model_unavailable", f"Wan2GP has no upscaler {job.engine_model}.")
        source, value = upscale_input(job), upscale_value(job)
        self.prepare(job.engine_model, job.quant)  # its files, since Wan2GP would download a missing one
        if job.params.get("extra"):
            log.warning("Ignored params.extra keys of an upscale job: %r", sorted(job.params["extra"])[:20])
        with self._lock:
            if any(record.status.state in ("queued", "running") for record in self._jobs.values()):
                raise EngineError("engine_busy", "Wan2GP runs one job at a time and is busy.")
        try:
            handle = session.submit_media_postprocessing(source, spatial_upsampling=value, seed=job.seed)
        except (ValueError, TypeError) as exc:
            raise EngineError("invalid_request", f"Wan2GP rejected the upscale job: {exc}") from exc
        output_dir = job.output_dir or str(self._output_dir)
        image = media_type_for(source).startswith("image/")
        status = EngineStatus(state="queued", accepted_extra=())
        record = _Job(handle=handle, output_dir=output_dir, status=status, image=image, model=(job.engine_model, job.quant))
        with self._lock:
            self._jobs[job.job_id] = record
        threading.Thread(target=self._consume, args=(record,), daemon=True, name=f"wan2gp-{job.job_id}").start()
        return job.job_id

    @staticmethod
    def _upscalers(wgp: Any) -> dict[str, tuple[str, tuple[str, ...]]]:
        """Wan2GP's spatial upsampler plugins that post-process media, by method key: (label, media they take)."""
        api = getattr(wgp, "upsampler_api", None)
        if api is None:
            return {}
        methods: dict[str, tuple[str, tuple[str, ...]]] = {}
        for definition in api.query_upsampler_defs(UPSAMPLER_TYPE_POSTPROCESSING):
            media = tuple(str(kind) for kind in definition.get("media", ()))
            for label, method in definition.get("methods", ()):
                methods[str(method)] = (str(label), media)
        return methods

    @staticmethod
    def _upscaler_files_present(wgp: Any, method: str) -> bool:
        """Whether every file the plugin downloads for any of the method's scales is present, as its own download check
        looks them up (`files_locator.locate_file` of `<folder>/<file>`); run it from the Wan2GP root."""
        api, locator = wgp.upsampler_api, wgp.fl
        names = set()
        for scale in api.method_multipliers(method) or (1.0,):
            for definition in api.download_defs_for_value(api.format_multiplier_value(method, scale)):
                folders, lists = definition.get("sourceFolderList") or [""], definition.get("fileList") or []
                for folder, files in zip(folders, lists, strict=False):
                    names.update(f"{folder}/{name}" if folder else name for name in files)
        return bool(names) and all(locator.locate_file(name, error_if_none=False) is not None for name in names)

    def _check_loras(self, wgp: Any, job: EngineJob) -> None:
        """Refuse a job whose LoRA file is not in Wan2GP's LoRA folder of its model type; Wan2GP would fail the task."""
        if not job.loras:
            return
        with self._in_root():
            folder = Path(wgp.get_lora_dir(job.engine_model)).resolve()
        missing = [name for name, _ in job.loras if not (folder / name).is_file()]
        if missing:
            raise EngineError(
                "model_unavailable",
                f"The LoRA {', '.join(missing)} is not in Wan2GP's LoRA folder of {job.engine_model}; install it before running the job.",
            )

    def status(self, engine_job_id: str) -> EngineStatus:
        with self._lock:
            return dataclasses.replace(self._record(engine_job_id).status)

    def cancel(self, engine_job_id: str) -> None:
        self._record(engine_job_id).handle.cancel()

    def fetch_outputs(self, engine_job_id: str) -> list[OutputFile]:
        with self._lock:
            record = self._record(engine_job_id)
            if record.status.state != "succeeded":
                raise EngineError("engine_failed", f"Job {engine_job_id} has no outputs (state {record.status.state}).")
            return list(record.outputs)

    def health(self) -> EngineHealth:
        if self._session is None:  # CUDA must not be touched before WanGP applied its allocator settings
            return EngineHealth(state="starting", detail="Wan2GP is not initialised yet.")
        used = total = None
        try:
            import torch  # Wan2GP's environment provides it

            if torch.cuda.is_available():
                free_bytes, total_bytes = torch.cuda.mem_get_info()
                used, total = (total_bytes - free_bytes) // _MIB, total_bytes // _MIB
        except Exception:  # noqa: BLE001, S110 - VRAM figures are optional
            pass
        with self._lock:
            busy = any(record.status.state in ("queued", "running") for record in self._jobs.values())
        return EngineHealth(
            state="busy" if busy else "ready",
            vram_used_mb=used,
            vram_total_mb=total,
            engine_version=self._version,
            loaded_model=self._loaded_model(),
        )

    def _loaded_model(self) -> tuple[str, str] | None:
        """The model Wan2GP holds: the adapter's last one, while `wgp` still has it loaded and needs no reload."""
        held = self._held
        wgp = sys.modules.get("wgp")
        if held is None or wgp is None:
            return None
        loaded = getattr(wgp, "wan_model", None) is not None and not getattr(wgp, "reload_needed", True)
        return held if loaded and getattr(wgp, "transformer_type", None) == held[0] else None

    def release(self) -> None:
        """Free Wan2GP's model with `session.close()`, which runs `release_model()` under Wan2GP's generation lock."""
        session = self._session
        if session is None:  # not started: nothing loaded, and CUDA must not be touched before Wan2GP set it up
            return
        with self._lock:
            if any(record.status.state in ("queued", "running") for record in self._jobs.values()):
                raise EngineError("engine_busy", "Wan2GP runs a job and cannot release its model now.")
        try:
            session.close()
        except Exception as exc:  # noqa: BLE001 - reported as the engine's failure, the model may still be loaded
            raise EngineError("engine_failed", f"Wan2GP could not release its model: {exc}") from exc
        self._held = None

    def translate_prompt(self, intent: str, engine_model: str) -> str:
        """Return the intent unchanged: the core translates the prompt into the model's dialect before it leases
        the job (`cinewright.core.dialect.translate_prompt`), since the worker has no registry."""
        return intent

    # ------------------------------------------------------------------ internals

    def _ensure_session(self) -> Any:
        with self._init_lock:
            if self._session is None:
                bin_dir = self._root / FFMPEG_DIR
                missing = [name for name in FFMPEG_BINARIES if not (bin_dir / name).is_file()]
                if missing:
                    raise EngineError(
                        "engine_unavailable",
                        f"Wan2GP is not started because {', '.join(missing)} {'is' if len(missing) == 1 else 'are'} "
                        f"missing in {bin_dir}, where setup "
                        "places pinned ffmpeg binaries (Wan2GP would otherwise download unpinned ones).",
                    )
                # shared.api imports huggingface_hub, which reads this once at import, before wgp.py
                # handles --offline; setting it here keeps Wan2GP's downloader offline.
                os.environ["HF_HUB_OFFLINE"] = "1"
                if str(self._root) not in sys.path:
                    sys.path.insert(0, str(self._root))
                api = importlib.import_module("shared.api")
                try:
                    self._override = importlib.import_module(OVERRIDES_MODULE).set_override
                except (ImportError, AttributeError):
                    raise EngineError(
                        "engine_unavailable",
                        f"Wan2GP is not started because its checkout has no {OVERRIDES_MODULE}.set_override, "
                        "which the adapter needs to run each job in its routed quantization.",
                    ) from None
                self._config_path.parent.mkdir(parents=True, exist_ok=True)
                self._output_dir.mkdir(parents=True, exist_ok=True)
                keep_system_loras_in_place()
                self._session = api.init(
                    root=self._root,
                    config_path=self._config_path,
                    output_dir=self._output_dir,
                    cli_args=list(self._cli_args),
                    console_output=False,
                )
                skip_unused_files(sys.modules.get("wgp"))
                skip_unused_preloads(sys.modules.get("wgp"))

                require_int8_precision(sys.modules.get("wgp"))
                commit = self._provisioning.get("commit") if self._provisioning else None
                if isinstance(commit, str) and commit:
                    self._version = commit  # the pinned commit provisioning installed, so provenance names it
                else:  # a checkout set up by hand, e.g. for the live probe
                    version = getattr(sys.modules.get("wgp"), "WanGP_version", None)
                    self._version = str(version) if version is not None else None
            return self._session

    @staticmethod
    def _wgp() -> Any:
        """Wan2GP's main module, which shared.api's `init()` imported."""
        module = sys.modules.get("wgp")
        if module is None:
            raise EngineError("engine_unavailable", "Wan2GP's module wgp is not loaded.")
        return module

    @staticmethod
    def _quantizations(wgp: Any) -> tuple[str, ...]:
        """Wan2GP's transformer quantizations, the values its `overrides` setting accepts."""
        return tuple(str(value) for _label, value in wgp.transformer_quantization_choices)

    @contextlib.contextmanager
    def _in_root(self) -> Iterator[None]:
        """Run Wan2GP's file lookups from its root, as shared.api does: its checkpoint roots may be relative."""
        previous = os.getcwd()
        os.chdir(self._root)
        try:
            yield
        finally:
            os.chdir(previous)

    @staticmethod
    def _files_present(wgp: Any, deps: Any, model_type: str, quantization: str) -> bool:
        """Whether Wan2GP finds every file of `model_type` in `quantization`: its own availability check
        (`model_dropdowns.get_model_download_status`) with the quantization passed in instead of the global one, and
        with the dtype policy `load_models` uses (the module global), not the one in Wan2GP's config."""
        policy = deps.transformer_dtype_policy
        names = _transformer_files(deps, model_type, quantization, policy)
        if not names or any(deps.get_local_model_filename(name) is None for name in names):
            return False
        return bool(wgp.model_dropdowns.has_secondary_model_files_for_status(deps, model_type, quantization, policy))

    @staticmethod
    def _check_selectable(deps: Any, model_type: str, quant: str) -> None:
        """Refuse a transformer quantization that Wan2GP would load from a file the registry does not pin for it."""
        policy = deps.transformer_dtype_policy
        names = _transformer_files(deps, model_type, quant, policy)
        choices = deps.get_model_recursive_prop(model_type, "URLs", return_list=True)
        several = isinstance(choices, list) and len(choices) > 1
        if quant != "bf16" and several and names == _transformer_files(deps, model_type, "bf16", policy):
            raise EngineError(
                "model_unavailable",
                f"Wan2GP cannot select the {quant} file of {model_type} and would load {_basenames(names)} instead "
                f"(its {quant} kernels are not available).",
            )
        if names != _transformer_files(deps, model_type, quant, "bf16"):  # the registry pins bf16-dtype files only
            raise EngineError(
                "model_unavailable",
                f"Wan2GP's transformer dtype policy {policy!r} selects {_basenames(names)} for {model_type} {quant}, "
                "a file Cinewright does not install.",
            )

    def _own_record(self, record: dict[str, Any] | None) -> dict[str, Any] | None:
        """The provisioning record if it describes this adapter's checkout, else None."""
        root = record.get("root") if record else None
        if not isinstance(root, str) or not root:
            return None
        try:
            return record if Path(root).resolve() == self._root else None
        except (OSError, ValueError):
            return None

    def _record(self, engine_job_id: str) -> _Job:
        try:
            return self._jobs[engine_job_id]
        except KeyError:
            raise EngineError("engine_failed", f"Unknown Wan2GP job {engine_job_id}.") from None

    def _update(self, record: _Job, **changes: Any) -> None:
        with self._lock:
            record.status = dataclasses.replace(record.status, **changes)

    def _consume(self, record: _Job) -> None:
        """Follow the job's event stream until WanGP closes it, then record the final state."""
        try:
            self._finalize(record, self._follow_events(record))
        except Exception as exc:  # noqa: BLE001 - any failure of the API ends the job
            self._update(record, state="failed", phase="failed", error_code="engine_failed", error_message=str(exc))

    def _follow_events(self, record: _Job) -> Any:
        handle = record.handle
        for event in handle.events.iter(timeout=0.2):
            kind, data = event.kind, event.data
            if kind == "started":
                record.started_at = time.monotonic()
                self._update(record, state="running", phase="starting")
            elif kind == "progress":
                self._note_load(record, str(data.phase or ""))
                self._update(
                    record,
                    state="running",
                    phase=str(data.phase or ""),
                    step=data.current_step,
                    total_steps=data.total_steps,
                    percent=float(data.progress or 0),
                    unit=_unit(data),  # set on every update, so a loading or tile unit does not stick to later steps
                )
                record.step = _denoising_step(data, record.step)
            elif kind == "preview" and getattr(data, "image", None) is not None:
                self._save_preview(record, data.image)
            elif kind == "error":
                record.errors.append(str(getattr(data, "message", data)))
            elif kind == "stream":
                record.stream_tail.append(str(getattr(data, "text", "")))
        return handle.result(timeout=RESULT_TIMEOUT)

    def _note_load(self, record: _Job, phase: str) -> None:
        """Follow phase `loading_model` before the first denoising step: Wan2GP released the model it held, and once the phase
        ends the job's model is loaded. A loading phase after the first step (a load in the middle of a pass) is neither a
        model switch nor part of the load time. Of Wan2GP's other "Loading" statuses, which `shared.api` maps to the same
        phase, the prompt enhancer's is off in Cinewright (`enhancer_enabled` unset) and Deepy's never runs in a task."""
        if record.step is not None:
            return
        if phase == LOADING_PHASE:
            if not record.loading:
                record.loading = True
                self._held = None
            return
        if record.loading:
            record.loading = False
            self._held = record.model
            if record.started_at is not None:
                self._update(record, load_seconds=round(time.monotonic() - record.started_at, 3))

    def _finalize(self, record: _Job, result: Any) -> None:
        messages = [error.message for error in result.errors] or record.errors
        if result.success and result.generated_files:
            outputs = [self._take_output(path, record.output_dir) for path in result.generated_files]
            videos = [output.name for output in outputs if not output.media_type.startswith("image/")]
            if record.image and videos:
                message = f"Wan2GP returned {', '.join(videos)[:200]} for an image job instead of an image."
                self._update(record, state="failed", phase="failed", error_code="engine_failed", error_message=message)
                return
            self._note_load(record, "done")  # a load whose phase never ended still loaded the model
            self._held = record.model  # the job ran on it, so Wan2GP holds it now
            with self._lock:
                record.outputs = outputs
                record.status = dataclasses.replace(record.status, state="succeeded", phase="done", percent=100.0)
        elif result.cancelled or (record.handle.cancel_requested and not result.success):
            self._update(record, state="cancelled", phase="cancelled", error_code="cancelled", error_message="Cancelled on request.")
        else:
            code = "oom" if is_oom(messages + list(record.stream_tail)) else "engine_failed"
            message = messages[0] if messages else "Wan2GP finished without an output."
            if code == "oom":
                message = oom_message(record.step, message)
            self._update(record, state="failed", phase="failed", error_code=code, error_message=message)

    def _save_preview(self, record: _Job, image: Any) -> None:
        record.previews += 1
        path = os.path.join(record.output_dir, f"preview-{record.previews:04d}.png")
        partial = path + ".part"
        try:
            thumbnail = image.copy()
            thumbnail.thumbnail((PREVIEW_MAX_SIDE, PREVIEW_MAX_SIDE))
            thumbnail.save(partial, format="PNG")
            os.replace(partial, path)
        except Exception:  # noqa: BLE001, S110 - a missing preview is not an error
            return
        self._update(record, preview_path=path)

    @staticmethod
    def _take_output(path: str, output_dir: str) -> OutputFile:
        """Move a generated file into the job's output directory, which the worker removes after upload."""
        source = Path(path)
        target = Path(output_dir) / source.name
        if source.resolve() != target.resolve():
            shutil.move(str(source), str(target))
        return OutputFile(path=str(target), media_type=media_type_for(str(target)), name=target.name)
