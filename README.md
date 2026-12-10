# Cinewright

> **Status: archived (2026-12-10). No further development, releases or support.**
> Cinewright set out to generate believable video with open-weight models on one consumer graphics card. Measured
> against a fixed quality bar, the open video models available in December 2026 do not reach it on that hardware.
> This README records what was tested and what failed, so that others can skip the effort.

Cinewright is a local app for generating images, video and sound with open-weight models: a core that routes jobs to
models and workers, a web UI, an MCP server for AI agents, and a Windows installer. The software works. The video it
produces does not meet the bar the project set for itself, and the name promises cinema. Without convincing video,
what is left is a local image tool, and mature ones exist (for example [InvokeAI](https://github.com/invoke-ai/InvokeAI)
and [ComfyUI](https://github.com/comfyanonymous/ComfyUI)).

## The finding

**Open-weight video models, run locally on a 16 GB consumer GPU, did not produce clips that pass a strict check for
physical plausibility and a photographic look.** Single cases passed; no model passed reliably across the test catalog.
Image generation, image editing and upscaling mostly passed their checks, but they do not need Cinewright.

### Hardware and engine

- Reference PC: NVIDIA RTX 5080 (16 GB VRAM), 62 GB RAM, Windows 11.
- Engine: [WanGP (Wan2GP)](https://github.com/deepbeepmeep/Wan2GP) at a pinned commit, models mostly in int8, larger
  ones offloaded to RAM.

### Video models tested

| Model | Use | Result |
| --- | --- | --- |
| LTX-2.3 Distilled 22B (int8) | text and image to video, sound | Fast (20–65 s per clip). Typical faults below; end frames faked with a crossfade or cut. |
| LTX-2.3 Dev 22B (int8) | text and image to video | Smoke QA: 3 PASS, 2 HUMAN REVIEW, 11 FAIL; about 3x slower than Distilled. Not shipped ([#255](https://github.com/cinewright/cinewright/pull/255)). |
| Wan 2.2 Image-to-Video 14B (int8) | image to video | 6.5–8.5 min per clip. End frames faked (crossfade, wipe, cut). |
| Wan 2.2 Text-to-Video 14B, TextImage-to-Video 5B | text to video | In the catalog; not reached by the last full run (see Limits). |
| Wan 2.2 VACE 14B (int8) | clips that keep a cast member | Passed its cast check (reproducible, keeps the figure only with a written description). |
| Wan 2.1 Fun InP 14B | start and end frame | End frame **passed at balanced quality**, failed at draft. The one end-frame model the router picks. |
| Wan 2.2 Fun InP 14B (bf16) | start and end frame | Smoke QA: 3 PASS, 2 HUMAN REVIEW, 6 FAIL; end frame passed at balanced only. Shipped as experimental ([#256](https://github.com/cinewright/cinewright/pull/256)). |
| Wan 2.1 FLF2V 14B | start and end frame | Colour streaks, walking on the spot. Never added. |
| LongCat Video 13.6B (int8) | text and image to video | Image to video showed coloured specks with the default int8 kernels; a fix removed most of them (31 min per clip), traces remained ([#238](https://github.com/cinewright/cinewright/issues/238)). |

### The bar

Every output was judged by a fixed procedure, not by impression:

- A **test catalog** of fixed scenarios with pinned inputs and seeds ([`.claude/visual-qa/catalog/`](.claude/visual-qa/catalog/README.md)):
  text to video, image to video, end frame, extend, camera presets, apps, sound, images, edits, upscaling.
- A **rubric** per feature ([`.claude/visual-qa/rubrics.md`](.claude/visual-qa/rubrics.md)) with must and should
  criteria. Two base criteria decided most video verdicts: *base 7, causality* (every motion has a visible cause: a
  car has a driver, a person walks with alternating planted steps, rigid things stay rigid) and *base 8, photographic
  look* (it looks filmed, not rendered).
- A **judge** (the `visual-qa` agent with a Gemini model for watching clips with sound, plus detail crops), checked
  against a **calibration set** of known faults it must catch and good outputs it must not fail.
- The **owner's blind verdict** on a sample of 12 catalog outputs, mostly clips from Wan 2.2, LTX-2.3 and LongCat:
  **12 of 12 FAIL**, several for looking like a game cutscene rather than film. That verdict is where base 8 came from.

The judge was stricter than a casual viewer and, by design, never let a known fault pass. A looser bar would pass
more clips. It would not make them believable.

### How the clips failed

The same few fault classes appeared across models, quantizations and seeds:

1. **Deformation.** Rigid things melt or turn into other things: shop windows and signs warp, cliffs become a path
   with a cart, a ship mast becomes a wind turbine, boat hulls merge, rocks crawl.
2. **Motion without a cause.** A pickup drives with nobody in the cab, a chair rolls by itself, a pedestrian walks
   through glass, feet glide instead of stepping.
3. **Faked transitions.** Asked to reach an end frame, most models dissolve, wipe or cut to it instead of moving there.
4. **Instructions not followed.** Camera moves too small or absent (a dolly in that grows the subject by 5–14 %
   instead of a third, no crane rise, no orbit), a film-noir look that stays in colour, sound that is piano instead
   of surf and gulls.
5. **Game look.** Clean, plastic, evenly lit frames that read as rendered, not filmed.

### What passed

- **Images:** Z-Image Turbo 6B and FLUX.2 Klein 4B for text to image passed the judge when they were added (one Klein
  image in the owner's blind sample failed as well).
- **Image edits:** Qwen Image Edit Plus (2511) and FLUX.2 Klein 4B (Qwen sometimes changes regions the edit does not
  name, [#237](https://github.com/cinewright/cinewright/issues/237)).
- **Upscaling:** SeedVR2 3B and 7B, RelayVSR.
- **Sound** generated with LTX-2.3 Distilled clips (passed with the Gemini judge).
- **Single video cases:** the end frame with Wan 2.1 Fun InP at balanced quality, a portrait turn, a lighthouse shot.
- **Cast and LoRA training:** reproducible clips with a fixed character (same seed, same pixels), a LoRA trained
  locally with musubi-tuner in about 15 minutes that visibly moves the output.

### Limits of this finding

- One GPU class (16 GB). Larger cards run bf16 weights without offloading; that might help, but it is not what this
  project was for.
- A planned ceiling test (best quality tier, bf16, more steps, prompts that name the cause of every motion) was not
  run. The last full catalog run was stopped after 44 of 64 outputs, when the owner had looked at them and found none
  convincing; they were not put through the judge (the Gemini budget was spent), and Wan 2.2 Text-to-Video,
  TextImage-to-Video 5B, VACE and LongCat had not been reached in that run.
- Models from December 2026. A new open video model may change the picture; the catalog and rubric are a ready test
  for one.

## What may be worth reusing

The parts that do not depend on the video models are the most original:

- **The visual QA procedure:** the scenario catalog with pinned inputs, rubrics with must and should criteria, a
  calibration set with known faults, and the rule that no known fault may pass. It is model-independent
  ([`.claude/visual-qa/`](.claude/visual-qa/), [`.claude/agents/visual-qa.md`](.claude/agents/visual-qa.md)).
- **The MCP server**, which lets an agent submit jobs, watch previews and fetch results with provenance
  ([`src/cinewright/`](src/cinewright/), tool list in the [user guide](docs/user-guide.md#mcp-tools)).
- **Candidate scoring** with a local vision-language model (Qwen3.5 via llama.cpp): render several candidates, keep the
  best ([`src/cinewright_worker/scoring.py`](src/cinewright_worker/scoring.py)).
- Hash-pinned model and engine provisioning, the engine adapter layer and the provenance records
  ([`ARCHITECTURE.md`](ARCHITECTURE.md)).

## If you want to run it anyway

The last release is [v0.5.0](https://github.com/cinewright/cinewright/releases/tag/v0.5.0); `main` has a few unreleased
fixes after it. The [user guide](docs/user-guide.md) is the README as it stood before the project stopped: how to
install, generate, and develop. It describes features, not their quality. Nothing will be fixed.

## WanGP notice

Cinewright uses WanGP (Wan2GP) by deepbeepmeep as its generation engine. WanGP is source-available under the WanGP
Community License 2.0 and is downloaded from its official repository during setup; it is not part of Cinewright.
Licence: <https://github.com/deepbeepmeep/Wan2GP/blob/main/LICENSE.txt>

## Licence

Cinewright is licensed under the [MIT License](LICENSE). [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) lists the
third-party software Cinewright uses and bundles.
