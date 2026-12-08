"""Engine adapters and the helpers they share with the worker loop.

`ADAPTERS` is the worker's table of engines: one `AdapterSpec` per engine id. A new engine adds its adapter module
under this package and one entry here; the worker's command line, the core's supervisor and the router take the id
from there and from the registry's engine bindings, and need no change.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from cinewright_worker.adapter import EngineAdapter

# File extension <-> media type for inputs and outputs. Fixed table instead of `mimetypes`, whose
# answers depend on the Windows registry. Every type here is accepted by the core for uploads.
MEDIA_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".mp4": "video/mp4",
    ".webm": "video/webm",
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".flac": "audio/flac",
}
EXTENSIONS = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/webp": ".webp",
    "video/mp4": ".mp4",
    "video/webm": ".webm",
    "audio/wav": ".wav",
    "audio/x-wav": ".wav",
    "audio/mpeg": ".mp3",
    "audio/flac": ".flac",
}
GENERIC_MEDIA_TYPE = "application/octet-stream"


class EngineError(RuntimeError):
    """An engine failure with a stable machine code, e.g. `oom`, `engine_failed`, `model_unavailable`."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def media_type_for(path: str) -> str:
    return MEDIA_TYPES.get(os.path.splitext(path)[1].lower(), GENERIC_MEDIA_TYPE)


# Wan2GP model types bound in the bundled registry (src/cinewright/registry/models/*.yaml), which the mock engine
# serves when it stands in for Wan2GP.
MOCK_STAND_IN_MODELS = (
    "z_image",
    "t2v_2_2",
    "vace_14B_2_2",
    "i2v_2_2",
    "fun_inp",
    "cw_fun_inp_2_2",
    "ti2v_2_2",
    "longcat_video",
    "seedvr2",
    "seedvr2_7b",
    "relayvsr",
    "qwen_image_edit_plus2_20B",
    "flux2_klein_4b",
    "ltx2_22B_distilled",
    "ltx2_22B_distilled_gguf_q4_k_m",
    "ltx2_22B_distilled_gguf_q6_k",
    "ltx2_22B_distilled_gguf_q8_0",
)


@dataclass(frozen=True)
class AdapterSpec:
    """How the worker builds one engine's adapter: `build(engine_root, data_dir)`.

    `needs_root` says whether the engine needs `--engine-root` (the folder of its installation). The import of the
    adapter module happens inside `build`, so the worker loads only the engine it runs.
    """

    build: Callable[[str | None, str], EngineAdapter]
    needs_root: bool = False
    description: str = ""


def _build_wan2gp(root: str | None, data_dir: str) -> EngineAdapter:
    from cinewright_worker.engines.wan2gp import Wan2GPAdapter

    assert root is not None  # needs_root
    return Wan2GPAdapter(root=root, data_dir=data_dir)


def _build_musubi(root: str | None, data_dir: str) -> EngineAdapter:
    from cinewright_worker.engines.musubi import MusubiAdapter

    assert root is not None  # needs_root
    return MusubiAdapter(root=root, data_dir=data_dir)


def _build_mock(_root: str | None, _data_dir: str) -> EngineAdapter:
    from cinewright_worker.engines.mock import MockAdapter

    # Registers as engine `wan2gp`, because the bundled registry binds its models to real engines only.
    return MockAdapter(models=MOCK_STAND_IN_MODELS, engine="wan2gp")


ADAPTERS: dict[str, AdapterSpec] = {
    "wan2gp": AdapterSpec(_build_wan2gp, needs_root=True, description="WanGP (Wan2GP), from the folder of its checkout"),
    "musubi_tuner": AdapterSpec(_build_musubi, needs_root=True, description="musubi-tuner (LoRA training), from its checkout"),
    "mock": AdapterSpec(_build_mock, description="no GPU; stands in for wan2gp in tests and development"),
}
