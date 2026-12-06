# Visual QA test catalog

The fixed scenarios every visual QA run uses, so that runs are comparable and no QA run invents its own tests. A run
renders each scenario on each model that can run it, and the `visual-qa` agent (`.claude/agents/visual-qa.md`) judges
every output against the scenario's rubric (`../rubrics.md`) and the scenario's own intent and criteria. The owner's
principle: the value of Cinewright is the quality of what it produces.

| File | What it holds |
| --- | --- |
| `<feature>.yaml` | The scenarios of one feature: id, intent, fixed request (prompt, seed, quality, inputs), rubric, the scenario's own *must*/*should* criteria, the area for the detail crop, the issues it guards. |
| `inputs.yaml`, `inputs/` | The input images and clips the scenarios start from, pinned by SHA-256, each with where it comes from. |
| `calibration.yaml` | Outputs the judge must get right: owner-confirmed faults it must FAIL, and good counterparts it must not FAIL. |
| `baselines.yaml` | The accepted output per scenario and model, the reference for base 8 (photo or film look). |
| `owner-samples.md` | The owner's blind verdicts on each release's sample, against the judge's. |
| `../catalog.py` | `check` validates the catalog (also run by `tests/test_visual_qa_catalog.py`), `plan` lists a run with GPU time and Gemini cost, `request` prints a scenario's job request, `section` prints what the judge gets. |

A scenario runs on every registry model with its capability (and with `end_frame`, `sound`, `reference_images` or a
trainer where it `requires` one), so a new model is in the catalog the day it enters the registry. Preset, app and
recipe scenarios (`router: true`) are model-agnostic wrappers: they run once without a model pin, on what the router
picks for a user who picks nothing, and on a named model only when a run names it (`--model`).

## Tiers

| Tier | When | What | Cost (estimate) |
| --- | --- | --- | --- |
| Calibration | A pull request that changes a rubric, `gemini_judge.py`, `visual-qa.md`, the catalog's criteria or the Gemini model | Only the judge, on every case of `calibration.yaml`; no GPU | about $1 |
| Smoke | Every pull request that changes what a job produces (CLAUDE.md, "Issues and QA") | Every scenario of each feature the change touches, on each model it touches | about 1 h GPU, $0.30–1 |
| Full | Before the owner merges a release pull request | Every scenario on every model, on the release candidate's build (about 56 outputs) | about 7–8 h GPU (overnight), about $4 |

`python .claude/visual-qa/catalog.py plan --tier <tier> [--feature ...] [--model ...]` gives the exact list and
estimate. With a Gemini budget of about $10 a month, that is one full run per release and smoke runs in between; a
second full run in a month needs the owner's go.

What a change touches: a model's registry file or its engine binding touches every feature whose scenarios run on that
model (`--model <id>`); a recipe or app touches its feature (`--feature presets|apps|recipes`); a change to the engine
adapter, worker, router parameters or a shared component touches every feature on the affected models. When unsure,
run more, not less. Heavy scenarios (LoRA training) run in smoke only when their feature is named.

## How a run goes

1. On the reference PC, with the change's build installed and the Cinewright MCP server connected: `plan` the tier.
2. Upload each input of `inputs/` once (`upload_asset`; the SHA-256 matches `inputs.yaml`). Do a scenario's `setup`
   (a cast entry, a training) where it has one.
3. Per scenario and model: `catalog.py request <id> --model <model>` gives the request; `submit` it, follow it with
   `job_status`, `fetch_asset` the output and its provenance.
4. Per output, dispatch `visual-qa` with the rubric id, the scenario id, the request, the output and its provenance, and
   the scenario's `references`. Do not tell it what you expect.
5. Report one table per run in the pull request: scenario, model, asset hash, verdict, and for each FAIL or HUMAN
   REVIEW the agent's reason. The merge gate is CLAUDE.md's: PASS for every output merges, a FAIL blocks, HUMAN REVIEW
   goes to the owner.

A calibration run dispatches `visual-qa` on each case's asset with its rubric, request, references and scenario (where
it names one). It passes when no `FAIL` case comes back PASS: each comes back FAIL, or HUMAN REVIEW with one of its
`must_catch` criteria borderline, so that a known fault never merges without the owner. Every `NOT_FAIL` case must come
back PASS or HUMAN REVIEW. Anything else blocks the change to the judge. Report how many FAIL cases came back FAIL
rather than HUMAN REVIEW: every one of those is the owner's time, and the number should go up, not down. The judge is
not deterministic (on 2026-12-06 the same clip came back FAIL in one run and HUMAN REVIEW or PASS in the next), so a
case that missed is run twice more before a change to the judge is judged by it.

## Photo and film look against the baseline

Base 8 asks whether an output that should look like a photograph or film footage does. The owner's rule (2026-12-06):
it blocks a merge only when the output is clearly less realistic than the baseline, the same scenario's output on the
same model from the last accepted run (`catalog.py baseline <scenario> --model <model>`, passed to the judge as
`baseline-<name>`). Where there is no baseline yet, the judge records the look and the verdict ignores it. Every full
run the owner accepts replaces the baselines it rendered, and its report lists the absolute look per model, which is
what model choice and parameter work go by.

## The owner's sample

Until the judge has proved itself, the owner sees a sample from each release's full run: every HUMAN REVIEW output and
random others up to five, at least one of them a clip the judge passed. The owner judges first, without the judge's
verdict, and the result goes into `owner-samples.md`. The judge has proved itself after two releases in a row in which
the owner found no fault in an output the judge passed; the owner then decides whether the sample stops.

## When the owner finds a fault the judge missed

Every such fault becomes a calibration case: the asset, the owner's reason, the criteria that should have caught it,
and, where one exists, a good counterpart of the same feature. End-frame clips have none yet: the owner failed every
end-frame clip of December 2026; the first one he passes joins the set. Where the rubric or a scenario had no criterion for it, add one in the same pull request; that
pull request runs the calibration set. A fault in what a model produces also gets an issue, and its scenario names the
issue under `regression`.

## Adding a scenario

Keep scenarios few and plausible: what a real user would ask for, not a stress test. Write the intent as what the user
wants and what would make the result unusable for them; pin the seed; prefer the existing inputs. A new input file goes
into `inputs/` (an image as JPEG of at most 1024 px on the long side, a clip of at most a few seconds) with its
SHA-256 and its source in `inputs.yaml`; only files Cinewright generated or that are free to redistribute.
