"""The fixed visual QA test catalog: load, check, plan and render its scenarios.

The catalog (.claude/visual-qa/catalog/*.yaml) holds the scenarios every QA run uses, one file per feature, the input
files they start from (catalog/inputs/, pinned in catalog/inputs.yaml) and the calibration set the judge must get right
(catalog/calibration.yaml). See catalog/README.md for how a run uses it.

    python .claude/visual-qa/catalog.py check
    python .claude/visual-qa/catalog.py plan --tier smoke --feature image-edit [--model qwen-image-edit-2511]
    python .claude/visual-qa/catalog.py plan --tier full
    python .claude/visual-qa/catalog.py plan --tier calibration
    python .claude/visual-qa/catalog.py request edit-sky-stormy --model qwen-image-edit-2511
    python .claude/visual-qa/catalog.py section edit-sky-stormy
    python .claude/visual-qa/catalog.py baseline edit-sky-stormy --model qwen-image-edit-2511

Needs PyYAML (a dependency of Cinewright, so the repository's virtual environment has it).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
CATALOG = HERE / "catalog"
RUBRICS = HERE / "rubrics.md"
REGISTRY = HERE.parent.parent / "src" / "cinewright" / "registry"

TIERS = ("smoke", "full", "calibration")
# What a scenario can require of a model beyond its capability: a registry flag, or the trainer binding of LoRA training.
REQUIREMENTS = ("end_frame", "sound", "reference_images", "training")
REQUEST_KEYS = {"capability", "prompt", "negative_prompt", "inputs", "params", "quality", "aspect", "recipe", "cast", "loras"}
NOT_SCENARIOS = ("inputs.yaml", "calibration.yaml", "baselines.yaml")
SHA256 = re.compile(r"^[0-9a-f]{64}$")

# Gemini 4 Hydrogen list price (USD per million tokens, input and output with thinking), December 2026.
USD_PER_MTOK_IN = 1.50
USD_PER_MTOK_OUT = 7.50
# Tokens per judge call, from the reference PC's runs of 2026-12-06 (.claude/visual-qa/gemini_judge.py at 8 fps, high
# media resolution): about 2,400 input tokens per second of clip, 4,500 for an image, 3,000 for request, rubric and
# references, and about 2,000 output tokens. A clip is judged twice (full frame and detail crop).
TOKENS_PER_CLIP_S = 2400
TOKENS_PER_IMAGE = 4500
TOKENS_OVERHEAD = 3000
TOKENS_OUT = 2000
# Rough minutes per output on the reference PC (RTX 5090 class, balanced tier, about 5 s of clip), from the QA runs of
# December 2026. Only for planning; update them after a full run.
GPU_MINUTES = {
    "z-image-turbo": 1,
    "flux2-klein-4b": 1,
    "qwen-image-edit-2511": 2,
    "wan-2.2-t2v-14b": 15,
    "wan-2.2-i2v-14b": 15,
    "wan-2.2-ti2v-5b": 6,
    "wan-2.2-vace-14b": 12,
    "longcat-video": 31,
    "ltx-2.3-distilled-22b": 3,
    "seedvr2-3b": 3,
    "seedvr2-7b": 5,
    "relayvsr": 2,
}
TRAINING_MINUTES = 15
AUTO_MINUTES = 8  # a run without a model pin; the router mostly picks a fast model
IMAGE_MINUTES_MAX = 3  # a video model rendering a single image
# A plan entry without a model pin: recipe and app scenarios (`router: true`) run once on the router's choice unless a
# model is named, since the recipe itself is model-agnostic and the models get their own scenarios.
AUTO = "auto"


class CatalogError(ValueError):
    pass


@dataclass
class Model:
    id: str
    capabilities: list[str]
    flags: set[str]


@dataclass
class Scenario:
    id: str
    feature: str
    rubric: str
    title: str
    intent: str
    request: dict
    criteria: list[dict]
    output: str  # image or clip
    duration_s: float = 0.0
    requires: list[str] = field(default_factory=list)
    models: list[str] | None = None
    detail: str | None = None
    heavy: bool = False
    regression: list[str] = field(default_factory=list)
    references: list[str] = field(default_factory=list)
    setup: str | None = None
    router: bool = False


@dataclass
class CalibrationCase:
    id: str
    expect: str  # FAIL or NOT_FAIL
    rubric: str
    asset: str
    output: str
    issue: str | None
    why: str
    must_catch: list[str]
    request: dict
    scenario: str | None
    references: list[str]
    duration_s: float


@dataclass
class Catalog:
    inputs: dict[str, dict]
    scenarios: dict[str, Scenario]
    calibration: list[CalibrationCase]
    models: dict[str, Model]
    baselines: dict[str, dict[str, str]] = field(default_factory=dict)

    def baseline(self, scenario_id: str, model: str) -> str | None:
        """The accepted output of a scenario on a model, the reference for base 8; None before the first accepted run."""
        return (self.baselines.get(scenario_id) or {}).get(model)

    # ------------------------------------------------------------------ selection

    def models_for(self, scenario: Scenario) -> list[str]:
        """Every registry model that can run the scenario, or the scenario's own list."""
        if scenario.models is not None:
            return list(scenario.models)
        capability = scenario.request["capability"]
        found = []
        for model in self.models.values():
            if capability not in model.capabilities:
                continue
            if all(req in model.flags for req in scenario.requires):
                found.append(model.id)
        return found

    def plan(self, tier: str, features: list[str] | None = None, models: list[str] | None = None) -> list[tuple[Scenario, str]]:
        runs = []
        for scenario in self.scenarios.values():
            if features and scenario.feature not in features:
                continue
            if scenario.heavy and tier == "smoke" and not features:
                continue
            if scenario.router and not models:
                runs.append((scenario, AUTO))  # the router's choice: what a user gets who picks no model
                continue
            for model in self.models_for(scenario):
                if models and model not in models:
                    continue
                runs.append((scenario, model))
        return runs

    # ------------------------------------------------------------------ rendering

    def input_sha(self, name: str) -> str:
        return self.inputs[name]["sha256"]

    def request(self, scenario_id: str, model: str | None) -> dict:
        """The JobRequest of a scenario, with input names replaced by the pinned SHA-256 and the model pinned."""
        scenario = self.scenario(scenario_id)
        req = json.loads(json.dumps(scenario.request))
        req["inputs"] = [{"sha256": self.input_sha(i["input"]), "role": i["role"]} for i in req.get("inputs", [])]
        if model and model != AUTO:
            req["model"] = model
        return req

    def section(self, scenario_id: str) -> str:
        """The scenario's intent and its own criteria, in the rubric's markdown form, for the judge."""
        s = self.scenario(scenario_id)
        lines = [f"## scenario {s.id}", "", f"Intent: {s.intent.strip()}", ""]
        for n, c in enumerate(s.criteria, 1):
            lines.append(f"{n}. *{c['level']}* {c['text'].strip()}")
        if s.criteria:
            lines += ["", "Score these as scenario.1, scenario.2, ... after the rubric's own criteria."]
        return "\n".join(lines) + "\n"

    def scenario(self, scenario_id: str) -> Scenario:
        if scenario_id not in self.scenarios:
            raise CatalogError(f"no scenario '{scenario_id}' (have: {', '.join(self.scenarios)})")
        return self.scenarios[scenario_id]


# ---------------------------------------------------------------------- loading


def _rubric_ids() -> set[str]:
    return {m.group(1).strip() for m in re.finditer(r"^## (.+)$", RUBRICS.read_text(encoding="utf-8"), flags=re.M)}


def _registry_models() -> dict[str, Model]:
    models = {}
    for path in sorted((REGISTRY / "models").glob("*.yaml")):
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        flags = set()
        if data.get("sound"):
            flags.add("sound")
        if data.get("end_frame"):
            flags.add("end_frame")
        if data.get("reference_images"):
            flags.add("reference_images")
        if "lora_training" in data.get("capabilities", []):
            flags.add("training")
        models[data["id"]] = Model(data["id"], list(data.get("capabilities", [])), flags)
    return models


def _criteria(raw: list, where: str) -> list[dict]:
    out = []
    for c in raw or []:
        if not isinstance(c, dict) or len(c) != 1 or next(iter(c)) not in ("must", "should"):
            raise CatalogError(f"{where}: a criterion is one 'must: ...' or 'should: ...' entry, got {c!r}")
        level, text = next(iter(c.items()))
        out.append({"level": level, "text": str(text)})
    return out


def load(root: Path = CATALOG) -> Catalog:
    inputs = yaml.safe_load((root / "inputs.yaml").read_text(encoding="utf-8"))["inputs"]
    scenarios: dict[str, Scenario] = {}
    for path in sorted(root.glob("*.yaml")):
        if path.name in NOT_SCENARIOS:
            continue
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        feature = data["feature"]
        if feature != path.stem:
            raise CatalogError(f"{path.name}: feature '{feature}' must match the file name")
        for raw in data["scenarios"]:
            sid = raw["id"]
            if sid in scenarios:
                raise CatalogError(f"{path.name}: scenario id '{sid}' used twice")
            unknown = set(raw["request"]) - REQUEST_KEYS
            if unknown:
                raise CatalogError(f"{sid}: request keys {sorted(unknown)} are not JobRequest fields the catalog sets")
            scenarios[sid] = Scenario(
                id=sid,
                feature=feature,
                rubric=raw["rubric"],
                title=raw["title"],
                intent=raw["intent"],
                request=raw["request"],
                criteria=_criteria(raw.get("criteria"), sid),
                output=raw["output"],
                duration_s=float(raw.get("duration_s", raw["request"].get("params", {}).get("duration_s", 0) or 0)),
                requires=list(raw.get("requires", [])),
                models=raw.get("models"),
                detail=raw.get("detail"),
                heavy=bool(raw.get("heavy", False)),
                regression=list(raw.get("regression", [])),
                references=list(raw.get("references", [])),
                setup=raw.get("setup"),
                router=bool(raw.get("router", False)),
            )
    cal = yaml.safe_load((root / "calibration.yaml").read_text(encoding="utf-8"))
    cases = [
        CalibrationCase(
            id=c["id"],
            expect=c["expect"],
            rubric=c["rubric"],
            asset=c["asset"],
            output=c["output"],
            issue=c.get("issue"),
            why=c["why"],
            must_catch=list(c.get("must_catch", [])),
            request=c["request"],
            scenario=c.get("scenario"),
            references=list(c.get("references", [])),
            duration_s=float(c.get("duration_s", 0)),
        )
        for c in cal["cases"]
    ]
    baselines_file = root / "baselines.yaml"
    baselines = {}
    if baselines_file.is_file():
        baselines = (yaml.safe_load(baselines_file.read_text(encoding="utf-8")) or {}).get("baselines") or {}
    return Catalog(inputs=inputs, scenarios=scenarios, calibration=cases, models=_registry_models(), baselines=baselines)


def check(cat: Catalog, root: Path = CATALOG) -> list[str]:
    """Problems with the catalog; an empty list when it is sound."""
    problems = []
    rubrics = _rubric_ids()
    for name, spec in cat.inputs.items():
        path = root / spec["file"]
        if not SHA256.match(spec.get("sha256", "")):
            problems.append(f"input {name}: sha256 missing or malformed")
        elif not path.is_file():
            problems.append(f"input {name}: no file {spec['file']}")
        elif hashlib.sha256(path.read_bytes()).hexdigest() != spec["sha256"]:
            problems.append(f"input {name}: {spec['file']} does not match its sha256")
        if not spec.get("source"):
            problems.append(f"input {name}: says nowhere where it comes from (source)")
    for s in cat.scenarios.values():
        if s.rubric not in rubrics or s.rubric == "base":
            problems.append(f"{s.id}: rubric '{s.rubric}' is not a feature rubric in rubrics.md")
        if s.output not in ("image", "clip"):
            problems.append(f"{s.id}: output must be image or clip")
        if s.output == "clip" and s.duration_s <= 0:
            problems.append(f"{s.id}: a clip scenario needs duration_s")
        if len(s.intent.split()) < 15:
            problems.append(f"{s.id}: the intent is too short to judge against; say what the user wants and what not")
        if not s.criteria:
            problems.append(f"{s.id}: no scenario criteria")
        for req in s.requires:
            if req not in REQUIREMENTS:
                problems.append(f"{s.id}: unknown requirement '{req}'")
        for inp in s.request.get("inputs", []):
            if inp.get("input") not in cat.inputs:
                problems.append(f"{s.id}: input '{inp.get('input')}' is not in inputs.yaml")
        for ref in s.references:
            if ref not in cat.inputs:
                problems.append(f"{s.id}: reference '{ref}' is not in inputs.yaml")
        if "seed" not in s.request.get("params", {}):
            problems.append(f"{s.id}: no fixed seed")
        for m in s.models or []:
            if m not in cat.models:
                problems.append(f"{s.id}: model '{m}' is not in the registry")
        if not cat.models_for(s):
            problems.append(f"{s.id}: no registry model can run it")
    for sid, per_model in cat.baselines.items():
        if sid not in cat.scenarios:
            problems.append(f"baseline for unknown scenario '{sid}'")
            continue
        for model, sha in (per_model or {}).items():
            if not SHA256.match(str(sha)):
                problems.append(f"baseline {sid}/{model}: not a full sha256")
    expects = {"FAIL": 0, "NOT_FAIL": 0}
    for c in cat.calibration:
        if c.expect not in expects:
            problems.append(f"calibration {c.id}: expect must be FAIL or NOT_FAIL")
            continue
        expects[c.expect] += 1
        if c.rubric not in rubrics:
            problems.append(f"calibration {c.id}: rubric '{c.rubric}' not in rubrics.md")
        if not SHA256.match(c.asset):
            problems.append(f"calibration {c.id}: asset must be a full sha256")
        if c.scenario and c.scenario not in cat.scenarios:
            problems.append(f"calibration {c.id}: scenario '{c.scenario}' not in the catalog")
        if c.expect == "FAIL" and not c.must_catch:
            problems.append(f"calibration {c.id}: a FAIL case names the criteria that must catch it (must_catch)")
    if expects["FAIL"] and not expects["NOT_FAIL"]:
        problems.append("calibration: every FAIL case set needs good counterparts (NOT_FAIL), or a judge that fails all passes")
    return problems


# ---------------------------------------------------------------------- cost


def judge_cost(output: str, duration_s: float, references: int = 0) -> tuple[int, float]:
    """Tokens and USD for judging one output: one call for an image, two (full frame, detail crop) for a clip."""
    if output == "clip":
        tokens_in = (TOKENS_PER_CLIP_S * duration_s + TOKENS_OVERHEAD + TOKENS_PER_IMAGE * references) * 2
        tokens_out = TOKENS_OUT * 2
    else:
        tokens_in = TOKENS_PER_IMAGE * (1 + references) + TOKENS_OVERHEAD
        tokens_out = TOKENS_OUT
    usd = tokens_in / 1e6 * USD_PER_MTOK_IN + tokens_out / 1e6 * USD_PER_MTOK_OUT
    return int(tokens_in + tokens_out), usd


def _plan_text(cat: Catalog, tier: str, features: list[str] | None, models: list[str] | None) -> str:
    lines = []
    total_usd = 0.0
    total_min = 0.0
    if tier == "calibration":
        for c in cat.calibration:
            _, usd = judge_cost(c.output, c.duration_s, len(c.references))
            total_usd += usd
            lines.append(f"{c.id:28} {c.expect:9} {c.rubric:16} {c.asset[:12]}  ~${usd:.2f}")
        lines.append(f"{len(cat.calibration)} judge runs, no GPU, about ${total_usd:.2f} Gemini")
        return "\n".join(lines)
    runs = cat.plan(tier, features, models)
    for s, model in runs:
        _, usd = judge_cost(s.output, s.duration_s, len(s.references) + len(s.request.get("inputs", [])))
        base = AUTO_MINUTES if model == AUTO else GPU_MINUTES.get(model, 10)
        minutes = base * max(s.duration_s, 5) / 5 if s.output == "clip" else min(base, IMAGE_MINUTES_MAX)
        if s.heavy:
            minutes += TRAINING_MINUTES
        if s.rubric == "lora-effect":
            usd *= 1.5  # two outputs in one call
        total_usd += usd
        total_min += minutes
        lines.append(f"{s.id:28} {model:24} {s.rubric:16} ~{minutes:4.0f} min  ~${usd:.2f}")
    lines.append(f"{len(runs)} outputs, about {total_min / 60:.1f} h GPU and ${total_usd:.2f} Gemini")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check", help="validate the catalog")
    p = sub.add_parser("plan", help="list the outputs a run makes, with GPU time and Gemini cost")
    p.add_argument("--tier", choices=TIERS, required=True)
    p.add_argument("--feature", action="append", help="only these features (repeatable)")
    p.add_argument("--model", action="append", help="only these models (repeatable)")
    r = sub.add_parser("request", help="print a scenario's JobRequest as JSON")
    r.add_argument("scenario")
    r.add_argument("--model", help="pin this registry model")
    b = sub.add_parser("baseline", help="print the accepted output of a scenario on a model (empty when none)")
    b.add_argument("scenario")
    b.add_argument("--model", required=True)
    s = sub.add_parser("section", help="print a scenario's intent and criteria for the judge")
    s.add_argument("scenario")
    args = ap.parse_args(argv)

    try:
        cat = load()
        if args.cmd == "check":
            problems = check(cat)
            for line in problems:
                print(line)
            if not problems:
                print(f"ok: {len(cat.scenarios)} scenarios, {len(cat.inputs)} inputs, {len(cat.calibration)} calibration cases")
            return 1 if problems else 0
        if args.cmd == "baseline":
            print(cat.baseline(args.scenario, args.model) or "")
            return 0
        if args.cmd == "plan":
            print(_plan_text(cat, args.tier, args.feature, args.model))
        elif args.cmd == "request":
            print(json.dumps(cat.request(args.scenario, args.model), indent=1))
        elif args.cmd == "section":
            print(cat.section(args.scenario), end="")
    except (CatalogError, KeyError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
