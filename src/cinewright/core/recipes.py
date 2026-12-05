"""Recipes (#12): declarative, versioned pipelines of generation steps, one YAML file each.

A recipe is a list of steps. Each step is a capability request (`t2i`, `i2v`, ...) with an optional model pin, its own
parameters and LoRAs (by registry id, never a file path), and inputs: an output of an earlier step or an input of the
request that runs the recipe. A step may use only steps listed before it, so the graph has no cycles and the file reads
top to bottom. Named parameters with defaults fill `{name}` placeholders in prompts and parameter values; `{prompt}` is
the prompt of the request.

The recipes bundled with the application live under `src/cinewright/registry/recipes/`; an invalid one stops the core,
because it is a bug. Shared recipes are files in the `recipes` folder of the data directory: they are untrusted, so an
invalid or duplicate one is skipped with a warning and never stops the core. Both are read with `yaml.safe_load` into
strict models.
"""

from __future__ import annotations

import logging
import string
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from cinewright.api.schemas import (
    MAX_JOB_LORAS,
    MAX_RECIPE_STEPS,
    AppCategory,
    AppInput,
    AppMedia,
    AppOutput,
    AppParameter,
    AppPrompt,
    Aspect,
    Capability,
    InputRole,
    JobParams,
    LoraRef,
    ModelId,
    PresetCategory,
    QualityTier,
    RecipeParameterInfo,
    RecipeStepInfo,
    RecipeSummary,
)
from cinewright.core.registry import REGISTRY_ROOT

log = logging.getLogger(__name__)

SCHEMA = "cinewright.recipe/1"
DEFAULT_DIRECTORY = REGISTRY_ROOT / "recipes"
MAX_STEPS = MAX_RECIPE_STEPS
MAX_RECIPE_BYTES = 256 * 1024  # a shared file larger than this is not read
PROMPT = "prompt"  # the placeholder of the request's prompt

StepId = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]{0,39}$")]
ParameterName = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]{0,39}$")]
Scalar = bool | int | float | str


class RecipeError(ValueError):
    pass


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class RecipeParameter(_Strict):
    """A named value with a default. Its type is the default's; `choices`, `minimum` and `maximum` narrow it, and `label`
    names it in an app's form (#150)."""

    default: Scalar
    description: str | None = Field(default=None, max_length=500)
    label: str | None = Field(default=None, min_length=1, max_length=80)
    choices: list[Scalar] = Field(default_factory=list, max_length=40)
    minimum: float | None = None
    maximum: float | None = None

    @model_validator(mode="after")
    def _typed(self) -> RecipeParameter:
        for choice in self.choices:
            if not _same_type(choice, self.default):
                raise ValueError(f"the choice {choice!r} is not of the default's type ({type(self.default).__name__})")
        numeric = isinstance(self.default, int | float) and not isinstance(self.default, bool)
        if (self.minimum is not None or self.maximum is not None) and not numeric:
            raise ValueError("minimum and maximum apply to numbers only")
        if self.minimum is not None and self.maximum is not None and self.minimum > self.maximum:
            raise ValueError("minimum is above maximum")
        problem = self.problem(self.default)
        if problem:
            raise ValueError(f"the default {problem}")
        return self

    def problem(self, value: Scalar) -> str | None:
        """Why `value` is not a valid value of this parameter, or None."""
        if not _same_type(value, self.default):
            return f"{value!r} is not of the type {type(self.default).__name__}"
        if self.choices and value not in self.choices:
            return f"{value!r} is none of {', '.join(repr(choice) for choice in self.choices)}"
        if self.minimum is not None and value < self.minimum:  # type: ignore[operator]
            return f"{value!r} is below {self.minimum:g}"
        if self.maximum is not None and value > self.maximum:  # type: ignore[operator]
            return f"{value!r} is above {self.maximum:g}"
        return None

    def info(self, name: str) -> AppParameter:
        default = self.default
        if self.choices:
            kind = "choice"
        elif isinstance(default, bool):
            kind = "toggle"
        elif isinstance(default, int):
            kind = "integer"
        elif isinstance(default, float):
            kind = "number"
        else:
            kind = "text"
        return AppParameter(
            name=name,
            label=self.label or name.replace("_", " ").capitalize(),
            kind=kind,
            default=default,
            choices=list(self.choices),
            minimum=self.minimum,
            maximum=self.maximum,
            description=self.description,
        )


def _same_type(value: Scalar, default: Scalar) -> bool:
    """A value fits a parameter whose default is `default`: the same type, and an integer where a float is."""
    if isinstance(default, bool) or isinstance(value, bool):
        return isinstance(default, bool) and isinstance(value, bool)
    if isinstance(default, float):
        return isinstance(value, int | float)
    return type(value) is type(default)


class RecipeInput(_Strict):
    """An input of a step: the first output of an earlier `step`, or the request's `input` of that role."""

    step: StepId | None = None
    input: InputRole | None = None
    role: InputRole = Field(description="The role the asset has in this step")

    @model_validator(mode="after")
    def _one_source(self) -> RecipeInput:
        if (self.step is None) == (self.input is None):
            raise ValueError("an input names either `step` (an earlier step) or `input` (an input of the request)")
        return self


class RecipePreset(_Strict):
    """Marks a one-step recipe as a preset (#13), shown as a tile in Create and in Presets."""

    category: PresetCategory
    icon: str | None = Field(default=None, pattern=r"^[a-z][a-z0-9-]{0,39}$", description="A hint for the tile's icon")


class RecipeAppPrompt(_Strict):
    label: str | None = Field(default=None, min_length=1, max_length=80, description="null: the app asks for no text")
    placeholder: str | None = Field(default=None, max_length=200)
    default: str | None = Field(default=None, min_length=1, max_length=4000, description="Sent when the user writes none")

    @model_validator(mode="after")
    def _sends_text(self) -> RecipeAppPrompt:
        if self.label is None and self.default is None:
            raise ValueError("an app that asks for no text names the prompt it sends as `default`")
        return self


class RecipeAppInput(_Strict):
    role: InputRole
    label: str = Field(min_length=1, max_length=80)
    media: list[AppMedia] = Field(default_factory=lambda: ["image"], min_length=1, max_length=2)
    cast: bool = Field(default=False, description="A cast entry's cover image may fill it")


class RecipeAppOutput(_Strict):
    description: str = Field(min_length=1, max_length=200)


class RecipeApp(_Strict):
    """Makes a recipe an app (#150): its typed inputs, the text it asks for and what it makes, shown in Apps."""

    category: AppCategory
    icon: str | None = Field(default=None, pattern=r"^[a-z][a-z0-9-]{0,39}$", description="A hint for the card's icon")
    featured: bool = False
    prompt: RecipeAppPrompt
    inputs: list[RecipeAppInput] = Field(default_factory=list)
    output: RecipeAppOutput


# Where a step takes a clip as its start input: image-to-video continues it from its last frame (#148), an upscale
# enlarges it (#147). Anywhere else a clip is refused, so an app input that offers clips must only reach these.
CLIP_CAPABILITIES = frozenset({Capability.I2V, Capability.UPSCALE})
VIDEO_CAPABILITIES = frozenset({Capability.T2V, Capability.I2V, Capability.V2V})


class RecipeStep(_Strict):
    id: StepId
    capability: Capability
    prompt: str = Field(default="{prompt}", min_length=1, max_length=4000)
    negative_prompt: str | None = Field(default=None, max_length=4000)
    model: ModelId | None = Field(default=None, description="An optional pin; null lets the router choose")
    quant: str | None = None
    quality: QualityTier | None = Field(default=None, description="null takes the request's quality tier")
    aspect: Aspect | None = Field(default=None, description="null takes the request's aspect ratio")
    params: dict[str, Any] = Field(default_factory=dict, description="JobParams; a value `{name}` takes the parameter `name`")
    loras: list[LoraRef] = Field(default_factory=list, max_length=MAX_JOB_LORAS)
    inputs: list[RecipeInput] = Field(default_factory=list)

    @model_validator(mode="after")
    def _quant_needs_model(self) -> RecipeStep:
        if self.quant is not None and self.model is None:
            raise ValueError(f"step {self.id} names a quantization without a model; pin the model too")
        return self

    @property
    def uses(self) -> list[str]:
        return [item.step for item in self.inputs if item.step is not None]


class Recipe(_Strict):
    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)

    schema_id: Literal["cinewright.recipe/1"] = Field(alias="schema")
    id: ModelId
    version: int = Field(ge=1)
    name: str = Field(min_length=1, max_length=80)
    description: str | None = Field(default=None, max_length=2000)
    parameters: dict[ParameterName, RecipeParameter] = Field(default_factory=dict)
    steps: list[RecipeStep] = Field(min_length=1, max_length=MAX_STEPS)
    output: StepId | None = Field(default=None, description="The step whose outputs are the result; null: the one step no other uses")
    preset: RecipePreset | None = Field(default=None, description="Makes a one-step recipe a preset (#13)")
    app: RecipeApp | None = Field(default=None, description="Makes the recipe an app (#150)")

    @model_validator(mode="after")
    def _graph(self) -> Recipe:
        if PROMPT in self.parameters:
            raise ValueError(f"`{PROMPT}` is the request's prompt and cannot be a parameter")
        seen: set[str] = set()
        for step in self.steps:
            if step.id in seen:
                raise ValueError(f"step id {step.id} appears more than once")
            for used in step.uses:
                if used not in seen:
                    raise ValueError(f"step {step.id} uses {used}, which is not a step listed before it")
            roles = [item.role for item in step.inputs]
            twice = sorted({role.value for role in roles if roles.count(role) > 1})
            if twice:
                raise ValueError(f"step {step.id} has more than one input with the role {', '.join(twice)}")
            for text in (step.prompt, step.negative_prompt):
                if text is not None:
                    self._check_placeholders(step.id, text, {PROMPT, *self.parameters})
            for name, value in step.params.items():
                reference = _whole_placeholder(value)
                if reference is not None and reference not in self.parameters:
                    raise ValueError(f"step {step.id}: params.{name} names {{{reference}}}, which is not a parameter")
            seen.add(step.id)
        used = {name for step in self.steps for name in step.uses}
        if self.output is None:
            sinks = [step.id for step in self.steps if step.id not in used]
            if len(sinks) != 1:
                raise ValueError(f"steps {', '.join(sinks)} are used by no other step; name the result with `output`")
        elif self.output not in seen:
            raise ValueError(f"output {self.output} is not a step")
        if self.preset is not None and len(self.steps) != 1:
            raise ValueError("a preset is a recipe of one step")
        if self.app is not None:
            self._check_app(self.app)
        defaults = self.values({})
        for step in self.steps:  # the defaults must form valid parameters
            try:
                self.step_params(step, defaults)
            except ValidationError as exc:
                raise ValueError(f"step {step.id}: invalid params: {exc.errors()[0]['msg']}") from None
        return self

    def _check_app(self, app: RecipeApp) -> None:
        if self.preset is not None:
            raise ValueError("a recipe is a preset or an app, not both")
        roles = [item.role for item in app.inputs]
        if len(set(roles)) != len(roles):
            raise ValueError("an app lists each input role once")
        if sorted(roles) != sorted(self.request_inputs):
            wanted = ", ".join(role.value for role in self.request_inputs) or "none"
            raise ValueError(f"app.inputs must describe the inputs the steps take from the request: {wanted}")
        for item in app.inputs:
            if "video" not in item.media:
                continue
            for step in self.steps:
                for used in step.inputs:
                    if used.input == item.role and (used.role != InputRole.START or step.capability not in CLIP_CAPABILITIES):
                        raise ValueError(
                            f"app input {item.role.value} offers clips, but step {step.id} takes it as {used.role.value} of "
                            f"{step.capability}; a clip is only the start of i2v or upscale"
                        )

    def app_output_media(self) -> list[AppMedia]:
        """What the result is: a clip or an image by the output step's capability; an upscale keeps its input's media."""
        step = self.output_step
        if step.capability == Capability.UPSCALE:
            start = next((item for item in step.inputs if item.role == InputRole.START), None)
            if start is not None and start.input is not None and self.app is not None:
                described = next((item for item in self.app.inputs if item.role == start.input), None)
                if described is not None:
                    return list(described.media)
            if start is not None and start.step is not None:
                source = next(other for other in self.steps if other.id == start.step)
                return ["video"] if source.capability in VIDEO_CAPABILITIES else ["image"]
            return ["image", "video"]
        return ["video"] if step.capability in VIDEO_CAPABILITIES else ["image"]

    @staticmethod
    def _check_placeholders(step_id: str, text: str, known: set[str]) -> None:
        try:
            fields = list(string.Formatter().parse(text))
        except ValueError as exc:
            raise ValueError(
                f"step {step_id}: the prompt {text!r} is not a valid template ({exc}); write {{{{ and }}}} for braces"
            ) from None
        for _, name, spec, conversion in fields:
            if name is None:
                continue
            if spec or conversion or not name.isidentifier():
                raise ValueError(f"step {step_id}: the placeholder {{{name}}} must be a plain name, like {{prompt}}")
            if name not in known:
                raise ValueError(f"step {step_id}: the prompt names {{{name}}}, which is neither {{prompt}} nor a parameter")

    @property
    def output_step(self) -> RecipeStep:
        if self.output is not None:
            return next(step for step in self.steps if step.id == self.output)
        used = {name for step in self.steps for name in step.uses}
        return next(step for step in self.steps if step.id not in used)

    @property
    def request_inputs(self) -> list[InputRole]:
        """The roles of the inputs a request that runs this recipe must provide, in order of first use."""
        roles = [item.input for step in self.steps for item in step.inputs if item.input is not None]
        return list(dict.fromkeys(roles))

    def values(self, given: Mapping[str, Scalar]) -> dict[str, Scalar]:
        """The parameter values: each given one, else its default. An unknown name raises `RecipeError`."""
        unknown = sorted(set(given) - set(self.parameters))
        if unknown:
            raise RecipeError(f"Recipe {self.id} has no parameter {', '.join(unknown)}.")
        for name, value in given.items():
            problem = self.parameters[name].problem(value)
            if problem:
                raise RecipeError(f"Recipe {self.id}: the parameter {name}: {problem}.")
        return {name: given.get(name, parameter.default) for name, parameter in self.parameters.items()}

    def step_prompt(self, step: RecipeStep, prompt: str, values: Mapping[str, Scalar]) -> str:
        return step.prompt.format_map({PROMPT: prompt, **values})

    def step_negative_prompt(self, step: RecipeStep, prompt: str, values: Mapping[str, Scalar]) -> str | None:
        return step.negative_prompt.format_map({PROMPT: prompt, **values}) if step.negative_prompt is not None else None

    def step_params(self, step: RecipeStep, values: Mapping[str, Scalar]) -> JobParams:
        """The step's `JobParams`, a value `{name}` replaced by the parameter's value; raises `ValidationError`."""
        filled = {}
        for name, value in step.params.items():
            reference = _whole_placeholder(value)
            filled[name] = values[reference] if reference is not None else value
        return JobParams.model_validate(filled)

    def summary(self, bundled: bool) -> RecipeSummary:
        return RecipeSummary(
            id=self.id,
            name=self.name,
            version=self.version,
            description=self.description,
            capability=self.output_step.capability,
            inputs=self.request_inputs,
            parameters=[
                RecipeParameterInfo(name=name, default=parameter.default, description=parameter.description)
                for name, parameter in self.parameters.items()
            ],
            steps=[RecipeStepInfo(id=step.id, capability=step.capability, model=step.model, uses=step.uses) for step in self.steps],
            output=self.output_step.id,
            bundled=bundled,
        )

    def app_parts(self) -> tuple[AppPrompt, list[AppInput], list[AppParameter], AppOutput]:
        """The app's prompt, inputs, typed parameters and output as the API lists them (#150); only for an app."""
        assert self.app is not None
        app = self.app
        return (
            AppPrompt(label=app.prompt.label, placeholder=app.prompt.placeholder, default=app.prompt.default),
            [AppInput(role=item.role, label=item.label, media=list(item.media), cast=item.cast) for item in app.inputs],
            [parameter.info(name) for name, parameter in self.parameters.items()],
            AppOutput(media=self.app_output_media(), description=app.output.description),
        )


def _whole_placeholder(value: Any) -> str | None:
    """`name` for a value that is exactly `{name}`, else None."""
    if isinstance(value, str) and len(value) > 2 and value[0] == "{" and value[-1] == "}" and value[1:-1].isidentifier():
        return value[1:-1]
    return None


def parse(text: str) -> Recipe:
    """Read one recipe file; raises `RecipeError` with the reason."""
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise RecipeError(f"not valid YAML: {exc}") from None
    if not isinstance(data, dict):
        raise RecipeError("a recipe file holds one mapping (schema, id, version, name, steps, ...)")
    try:
        return Recipe.model_validate(data)
    except ValidationError as exc:
        first = exc.errors()[0]
        where = ".".join(str(part) for part in first["loc"])
        raise RecipeError(f"{where + ': ' if where else ''}{first['msg']}") from None


@dataclass(frozen=True)
class Entry:
    recipe: Recipe
    bundled: bool
    text: str  # the file as read: what an export sends


class Recipes:
    """The bundled recipes (read once) and the shared ones in `user_directory` (read again on every call)."""

    def __init__(self, user_directory: Path | None, bundled_directory: Path = DEFAULT_DIRECTORY) -> None:
        self.user_directory = user_directory
        self._bundled: dict[tuple[str, int], Entry] = {}
        for path in sorted(bundled_directory.glob("*.yaml")) if bundled_directory.is_dir() else []:
            text = path.read_text(encoding="utf-8")
            try:
                recipe = parse(text)
            except RecipeError as exc:
                raise RecipeError(f"Invalid bundled recipe {path.name}: {exc}") from None
            key = (recipe.id, recipe.version)
            if key in self._bundled:
                raise RecipeError(f"Bundled recipe {path.name} repeats {recipe.id} version {recipe.version}.")
            self._bundled[key] = Entry(recipe, True, text)

    def all(self) -> list[Entry]:
        """Every recipe, by id and version; a shared file that is invalid or repeats a known id and version is skipped."""
        entries = dict(self._bundled)
        directory = self.user_directory
        for path in sorted(directory.glob("*.yaml")) if directory is not None and directory.is_dir() else []:
            try:
                if path.stat().st_size > MAX_RECIPE_BYTES:
                    raise RecipeError(f"larger than {MAX_RECIPE_BYTES // 1024} KiB")
                text = path.read_text(encoding="utf-8")
                recipe = parse(text)
            except (OSError, UnicodeDecodeError, RecipeError) as exc:
                log.warning("Skipped the recipe file %s: %s", path.name, exc)
                continue
            key = (recipe.id, recipe.version)
            if key in entries:
                log.warning("Skipped the recipe file %s: recipe %s version %s exists already.", path.name, *key)
                continue
            entries[key] = Entry(recipe, False, text)
        return [entries[key] for key in sorted(entries)]

    def entry(self, recipe_id: str, version: int) -> Entry | None:
        return next((entry for entry in self.all() if (entry.recipe.id, entry.recipe.version) == (recipe_id, version)), None)

    def get(self, recipe_id: str, version: int) -> Recipe | None:
        entry = self.entry(recipe_id, version)
        return entry.recipe if entry is not None else None

    def add(self, text: str) -> tuple[Entry, str]:
        """Store a shared recipe file (an import) as `<id>-v<version>.yaml` in the shared folder; returns it and the name.

        Raises `RecipeError` for an invalid file, `FileExistsError` when the id and version exist already.
        """
        if self.user_directory is None:
            raise RecipeError("this core has no folder for shared recipes")
        if len(text.encode("utf-8")) > MAX_RECIPE_BYTES:
            raise RecipeError(f"larger than {MAX_RECIPE_BYTES // 1024} KiB")
        recipe = parse(text)
        if self.entry(recipe.id, recipe.version) is not None:
            raise FileExistsError(f"Recipe {recipe.id} version {recipe.version} exists already; raise its version to import it.")
        name = f"{recipe.id}-v{recipe.version}.yaml"
        self.user_directory.mkdir(parents=True, exist_ok=True)
        with (self.user_directory / name).open("x", encoding="utf-8", newline="\n") as file:  # never overwrite a file
            file.write(text)
        return Entry(recipe, False, text), name
