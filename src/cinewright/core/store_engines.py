"""Engine hooks of the model store (`modelstore.EngineStoreHook`): what each engine needs to find the store's files.

The store keeps files by registry path below one root, which any engine can be pointed at. Wan2GP needs three
things more, which `Wan2GPStoreHook` does:

- its config `<data dir>/engines/wan2gp/wgp_config.json` names the store first in `checkpoints_paths`, the host's
  text encoder variant as `text_encoder_quantization` and the store's `loras/` folder as `loras_root`;
- a model type the Wan2GP checkout does not define itself (`defaults/<model_type>.json`) gets a finetune definition
  in `<wan2gp root>/finetunes/`, when an architecture for it is known: from the binding's `finetune` in the registry
  (Wan2.2 Fun InP on `i2v_2_2`, #244), else from the hook's `architectures` map;
- an upscale model needs neither, since Wan2GP runs it as a post-processing plugin (#147).

musubi-tuner (#15) needs only the store root, which `MusubiStoreHook` writes into
`<data dir>/engines/musubi_tuner/store.json`; its worker adapter knows the paths of the files it trains with.

A further engine adds its own hook here and the core passes it to the store.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Collection, Mapping
from pathlib import Path

from cinewright.api.schemas import LORA_DIR, ModelDescriptor
from cinewright.core.modelstore import MODEL_TYPE, EngineStoreHook, ModelStoreError, RegisterResult, store_path, write_json
from cinewright.paths import DataPaths

WAN2GP = "wan2gp"
MUSUBI = "musubi_tuner"
MUSUBI_STORE = "store.json"  # in <data dir>/engines/musubi_tuner/ (`cinewright_worker.engines.musubi.STORE_CONFIG`)
WGP_CONFIG = "wgp_config.json"  # in <data dir>/engines/wan2gp/, where the Wan2GP adapter points Wan2GP
FINETUNES_DIR = "finetunes"  # below the Wan2GP root


def merge_wgp_config(path: Path, store_root: Path, variant: str) -> RegisterResult:
    """Register the store in Wan2GP's config: `checkpoints_paths` with the store first, `text_encoder_quantization`, and
    `loras_root`, the store's `loras/` folder (#45).

    Every other key keeps its value. A missing file stays missing (`missing`): Wan2GP writes its full defaults
    only when the file does not exist and reads some of them without a fallback at import, so a file with only
    these keys would stop it; merge again once Wan2GP wrote it. Wan2GP reads the file once at import, so a
    change takes effect when the worker restarts.
    """
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return "missing"
    try:
        config = json.loads(data.decode("utf-8"))
    except ValueError:  # not UTF-8 or not JSON: only `config_invalid` and `OSError` leave this function
        config = None
    if not isinstance(config, dict):
        raise ModelStoreError("config_invalid", f"{path} is not a JSON object, so the model store is not registered in WanGP.")
    store = str(store_root.resolve())
    current = config.get("checkpoints_paths")
    kept = (
        [entry for entry in current if isinstance(entry, str) and entry.strip() and not _names_store(entry, store)]
        if isinstance(current, list)
        else []
    )
    paths = [store, *kept]
    loras_root = str(store_root.resolve() / LORA_DIR)
    if current == paths and config.get("text_encoder_quantization") == variant and config.get("loras_root") == loras_root:
        return "unchanged"
    config["checkpoints_paths"] = paths
    config["text_encoder_quantization"] = variant
    config["loras_root"] = loras_root
    write_json(path, config)
    return "updated"


def _names_store(entry: str, store: str) -> bool:
    """Whether a `checkpoints_paths` entry is the store; a relative entry is relative to Wan2GP's root, never the store."""
    return os.path.isabs(entry) and os.path.normcase(os.path.normpath(entry)) == os.path.normcase(os.path.normpath(store))


def wan2gp_defines(engine_root: Path, model_type: str) -> bool:
    """Whether the Wan2GP checkout defines `model_type` itself, in `defaults/<model_type>.json`."""
    return MODEL_TYPE.fullmatch(model_type) is not None and (engine_root / "defaults" / f"{model_type}.json").is_file()


def finetune_path(engine_root: Path, model_type: str) -> Path:
    if MODEL_TYPE.fullmatch(model_type) is None:
        raise ModelStoreError("unsafe_path", f"The model type {model_type!r} is no file name, so no finetune definition was written.")
    return store_path(engine_root / FINETUNES_DIR, f"{model_type}.json")


def write_finetune(
    engine_root: Path,
    model_type: str,
    *,
    name: str,
    architecture: str,
    files: list[str] | list[list[str]],
    settings: Mapping[str, object] | None = None,
) -> Path:
    """Define a model type Wan2GP does not define: `<wan2gp root>/finetunes/<model_type>.json`.

    `architecture` names an architecture Wan2GP supports. `files` are transformer file paths below the store, one per
    quantization, which Wan2GP finds in its checkpoint roots; for a model of several submodels (Wan2.2's high- and low-noise experts)
    one such list per submodel, written as `URLs`, `URLs2`, ... `settings` become the type's default settings (top-level
    keys, as in Wan2GP's own `defaults/`). Wan2GP reads `finetunes/` only at import.
    """
    target = finetune_path(engine_root, model_type)
    target.parent.mkdir(parents=True, exist_ok=True)
    submodels = [list(group) for group in files] if files and isinstance(files[0], list) else [list(files)]
    # Wan2GP reads `description` without a default (wgp.py get_model_name), so a definition without one fails each job.
    model: dict[str, object] = {
        "name": name,
        "architecture": architecture,
        "description": f"{name}, defined by Cinewright on {architecture}.",
    }
    for number, group in enumerate(submodels, 1):
        model["URLs" if number == 1 else f"URLs{number}"] = group
    write_json(target, {"model": model, **dict(settings or {})})
    return target


class Wan2GPStoreHook:
    """The model store's hook for Wan2GP (see the module docstring)."""

    engine = WAN2GP

    def __init__(
        self, paths: DataPaths, engine_root: Callable[[], Path | None] = lambda: None, architectures: Mapping[str, str] | None = None
    ) -> None:
        """`engine_root` names the provisioned Wan2GP root, None while there is none."""
        self.config_path = paths.engines_dir / WAN2GP / WGP_CONFIG
        self._engine_root = engine_root
        self._architectures = dict(architectures or {})

    def register(self, store_root: Path, variant: str) -> RegisterResult:
        return merge_wgp_config(self.config_path, store_root, variant)

    def _definition(self, model: ModelDescriptor, model_type: str) -> tuple[str, dict[str, object]] | None:
        """Architecture and default settings to define `model_type` with: the registry binding's `finetune`, else the
        hook's `architectures` map; None when neither knows one."""
        for binding in model.engines:
            if binding.engine == self.engine and binding.model_type == model_type and binding.finetune is not None:
                return binding.finetune.architecture, dict(binding.finetune.settings)
        if model_type in self._architectures:
            return self._architectures[model_type], {}
        return None

    def _engine_types(self, model: ModelDescriptor, quant: str) -> list[str]:
        """The Wan2GP model types of a quantization; none for an upscale model, which Wan2GP runs as a post-processing
        plugin, not as a model type, so it needs neither a definition nor a finetune (#147)."""
        if model.upscaler:
            return []
        return [binding.model_type for binding in model.engines if binding.engine == self.engine and binding.quant == quant]

    def check(self, model: ModelDescriptor, quant: str, label: str) -> None:
        """Refuse a model type the provisioned Wan2GP neither defines nor gets a finetune definition for."""
        root = self._engine_root()
        if root is None:
            return
        for model_type in self._engine_types(model, quant):
            if wan2gp_defines(root, model_type):
                continue
            definition = self._definition(model, model_type)
            if definition is None:
                raise ModelStoreError(
                    "engine_type_unknown",
                    f"WanGP does not define the model type {model_type} of {label}, and no architecture is known to define it with, "
                    "so nothing was installed.",
                )
            files = [q.files for q in model.quantizations if any(b.model_type == model_type and b.quant == q.id for b in model.engines)]
            if len({len(group) for group in files}) != 1:
                raise ModelStoreError(
                    "engine_type_unknown",
                    f"A finetune definition for {model_type} of {label} needs the same number of transformer files (one per "
                    "submodel) in each quantization, so nothing was installed.",
                )

    def installed(self, model: ModelDescriptor, quant: str) -> None:
        root = self._engine_root()
        if root is None:
            return
        for model_type in self._engine_types(model, quant):
            definition = self._definition(model, model_type)
            if wan2gp_defines(root, model_type) or definition is None:
                continue
            architecture, settings = definition
            bound = [b.quant for b in model.engines if b.engine == self.engine and b.model_type == model_type]
            quants = [q for q in model.quantizations if q.id in bound]
            submodels = max(len(q.files) for q in quants)
            files: list[str] | list[list[str]] = (
                [q.files[0].path for q in quants]
                if submodels == 1
                else [[q.files[number].path for q in quants] for number in range(submodels)]
            )
            write_finetune(root, model_type, name=f"{model.name} ({model_type})", architecture=architecture, files=files, settings=settings)

    def removed(self, model: ModelDescriptor, installed_quants: Collection[str]) -> None:
        """Delete the finetune definitions of the model's types that no installed quantization uses any more."""
        root = self._engine_root()
        if root is None:
            return
        for model_type in {b.model_type for b in model.engines if b.engine == self.engine and not model.upscaler}:
            if self._definition(model, model_type) is None or wan2gp_defines(root, model_type):
                continue
            if any(b.model_type == model_type and b.quant in installed_quants for b in model.engines):
                continue
            finetune_path(root, model_type).unlink(missing_ok=True)


class MusubiStoreHook:
    """The model store's hook for musubi-tuner: the store root in `store.json`, read by the worker adapter at each job."""

    engine = MUSUBI

    def __init__(self, paths: DataPaths, engine_root: Callable[[], Path | None] = lambda: None) -> None:
        self.config_path = paths.engines_dir / MUSUBI / MUSUBI_STORE

    def register(self, store_root: Path, variant: str) -> RegisterResult:
        """Write the store root; always `unchanged`, since the adapter reads the file at each job and its worker needs no
        restart (`updated` would restart the local workers). The text encoder variant does not matter: training loads the
        unquantized text encoder its own quantization installs."""
        config = {"models_root": str(store_root.resolve())}
        try:
            if json.loads(self.config_path.read_text(encoding="utf-8")) == config:
                return "unchanged"
        except (OSError, ValueError):
            pass
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        write_json(self.config_path, config)
        return "unchanged"

    def check(self, model: ModelDescriptor, quant: str, label: str) -> None:
        return None

    def installed(self, model: ModelDescriptor, quant: str) -> None:
        return None

    def removed(self, model: ModelDescriptor, installed_quants: Collection[str]) -> None:
        return None


# The store hook of each engine that needs one, by engine id: `factory(paths, engine_root)`.
STORE_HOOKS: dict[str, Callable[[DataPaths, Callable[[], Path | None]], EngineStoreHook]] = {
    WAN2GP: Wan2GPStoreHook,
    MUSUBI: MusubiStoreHook,
}
