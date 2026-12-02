# Cinewright: content-first UI and roadmap update — issue handoff

Source of truth: the spec "Cinewright: Spezifikation" (updated 2026-12-01: new Phase 3 Studio, Distribution moves to Phase 4, Expansion to Phase 5; new Web-UI in Phase 1) and the design canvas "Cinewright · Content-first UI" (https://claude.ai/code/artifact/c0bc4985-2987-4848-a989-46d940eb3bfc, exported to `design/concepts/content-first/`). Issues are written in English to match the repository.

Labels to create if missing: `phase-1` … `phase-5`, `area:api`, `area:core`, `area:ui`, `area:mcp`, `area:docs`.

Rule for every issue below: a feature that lands in the API also lands in MCP in the same PR (design principle 5, "agents and humans see the same thing"), unless the issue says otherwise.

## 0. Repository housekeeping (do first)

### Record the roadmap change and renumber phases

Labels: `phase-1`, `area:docs`

- Add a decision to `ARCHITECTURE.md` › Current decisions (2026-12-01): "Roadmap: new Phase 3 Studio (complex apps: composition step, music/TTS/lip-sync models, storyboard decomposition) between Workflow and Distribution. Distribution becomes Phase 4, Expansion Phase 5. The content-first Web-UI (Home, Create with an image/video/audio switch, Presets, Apps, Cast, Library, System) is part of Phase 1 and comes after calibration; Presets, Cast and Apps stay empty states until Phase 2."
- Update the tracking issues: #26 (old Phase 3) → Phase 4, #27 (old Phase 4) → Phase 5, open a new tracking issue for Phase 3 Studio with gate "An app turns a photo and a text into a finished clip with cuts and sound."
- Renumber "phase 3" to "phase 4" wherever it means remote hosts/approvals: `README.md` (What does not work yet › Later phases), `core/core.py` (`NotImplementedFeature("Adding hosts", "phase 3")`, `NotImplementedFeature("Approval decisions", "phase 3")`), and any test that asserts these strings.

Acceptance: no reference to "phase 3" for hosts/approvals remains; CI green.

## Phase 1 (before Gate 1)

### Calibration feeds every number in the UI (extends #4)

Labels: `phase-1`, `area:core`, `area:api`

Context: the new UI shows measured time, peak VRAM and "Runs on this PC" everywhere. Without calibration these numbers are invented.

Scope: per model × quantization × quality tier on the local host: seconds per step, ETA for the tier's default length, peak VRAM, status `runs | slow | wont_run`. `/estimate` uses calibration results when present and says so in `reasons` when it falls back to a heuristic.

Acceptance: after a calibration run, `/estimate` returns an ETA and peak VRAM per tier; the Setup view (later: System) shows the model traffic light from real results.

### Quality tiers and aspect ratio in the job request

Labels: `phase-1`, `area:api`, `area:core`

Scope:

- `JobRequest.quality: "draft" | "balanced" | "best"` (default `balanced`) and `JobRequest.aspect: "16:9" | "9:16" | "1:1" | "21:9"`.
- The router maps tier + aspect to `resolution`, `steps` and `quant` per model, within the model's `limits`. Explicit `params` still win (advanced use, agents).
- Phase 1 `best` = higher resolution/steps, no upscale step (upscale arrives in Phase 2).
- `/estimate` accepts a list of variants (or a `tiers: true` flag) and returns one estimate per tier, so the UI can show three times at once.

Acceptance: a request with only prompt, capability, quality and aspect runs; provenance records the resolved parameters and the tier.

### Input roles (schema only)

Labels: `phase-1`, `area:api`

Scope: `inputs[]` items get `role: "start" | "end" | "reference"`. Phase 1 accepts `start` only; `end` and `reference` answer `501` with problem type `not-implemented` until Phase 2. Migrate existing clients (UI, MCP) to send `role: "start"`.

Acceptance: contract change in `openapi.json`, old shape rejected with a clear problem, tests updated.

### Variations as a generation group

Labels: `phase-1`, `area:api`, `area:core`

Scope: `JobRequest.count` (1–4). The core creates one job per variation under a shared `generation_id`, seeds incremented from the resolved base seed. `GET /jobs?generation_id=` (or a `GET /generations` list) returns jobs grouped. Cancel works per job and per group.

Acceptance: count 2 yields two jobs, consecutive seeds, one group; the Create feed renders them side by side.

### Asset lineage, Remix and Animate

Labels: `phase-1`, `area:core`, `area:api`

Context: the spec already lists parent assets in the provenance record.

Scope:

- Provenance records `parents[]` (input assets with role) for every output.
- Remix: a helper that returns a prefilled `JobRequest` from an asset's provenance (`GET /assets/{sha256}/remix-request`), so UI and MCP rebuild the job without duplicating logic.
- Animate: image asset as `start` input of an i2v request (client path, no new core logic).

Acceptance: Library detail shows "made from" with links; Remix reproduces prompt, tier, aspect, preset/cast refs (when present) and a new seed.

### Library index: search, filters, favourites, thumbnails

Labels: `phase-1`, `area:core`, `area:api`

Scope:

- SQLite FTS5 over prompts; filters by media type, client (`human` / agent name), data class, preset, cast (the last two return empty until Phase 2).
- `favourite` flag on assets (`PATCH /assets/{sha256}`).
- Cursor pagination on `GET /assets`.
- Poster frame (and optionally a short low-res loop) per video, generated with the engine environment's ffmpeg after completion, served as a derived asset.
- Library totals (count, bytes) for the header.

Acceptance: a library of a few hundred items loads the grid without fetching full clips; search by prompt words works.

### Failure with local alternatives

Labels: `phase-1`, `area:core`, `area:api`

Scope: on infeasible estimates and on failures such as out-of-memory, `JobError` / `Estimate` carry `alternatives[]`: machine-readable request patches (lower tier, shorter length, other model) with their own estimate. Remote alternatives arrive in Phase 4.

Acceptance: an OOM at Best yields "Retry as Balanced" with ETA; the UI offers it as one click.

### New Web-UI shell and navigation

Labels: `phase-1`, `area:ui`

Scope: replace the current eleven-item navigation with: Home; Create (Image, Video, Audio); Discover (Presets, Apps); Yours (Cast, Library); footer with Queue counter, GPU/VRAM card and System (Setup and calibration, Models, Hosts, Settings). Presets, Apps and Cast stay empty states until Phase 2. Visual language stays the Cinewright design system; layout and copy follow the design canvas.

Acceptance: every current function stays reachable; hash routes keep working (redirect old routes such as `#/generate` → `#/create/video`).

### Create workspace with media switch

Labels: `phase-1`, `area:ui`

Depends on: quality tiers, input roles, variations, failure alternatives.

Scope: one workspace for image, video and audio with a segmented switch. Left: settings (Engine: Auto with reason from `Route.reasons`, start frame, aspect, length, quality tiers with measured time, Advanced for seed, model pin, host, data class). Right: prompt composer with the single primary "Generate" and the generation feed (running with preview and progress, failed with alternatives, done with actions). End frame, preset, cast, sound, upscale and extend appear as disabled or hidden until Phase 2.

Acceptance: an i2v clip can be made from Create alone, which is what Gate 1 tests through the UI.

### Home

Labels: `phase-1`, `area:ui`

Scope: prompt entry with media switch and settings chips (submits into Create), "Start from" entries, recently made (from the Library), placeholders for camera moves and apps until Phase 2.

### MCP parity for Phase 1

Labels: `phase-1`, `area:mcp`

Scope: `submit` and `estimate` accept quality, aspect, count and input roles; new tools or parameters for library search and remix request. Update the MCP table in `README.md`.

## Phase 2 (Workflow, gate: a preset with a fixed cast member yields reproducible clips)

### Recipe engine

Labels: `phase-2`, `area:core`

Scope as in the spec: declarative YAML graph of steps with capability requirements, versioned, run as one job, recorded in provenance.

### LoRA registry

Labels: `phase-2`, `area:core`

Scope: LoRAs as registry entries pinned by SHA-256 (safetensors only), per model family, downloaded through the model store's host allow-list; provenance already has a LoRA field.

### Presets

Labels: `phase-2`, `area:api`, `area:ui`

Scope: a preset is a single-step recipe with fixed parameters (prompt fragment, optional LoRA, parameters). `PresetSummary` gains category, description, preview asset, compatible capabilities, needs-start-frame, feasibility on this host (from calibration), usage count. Import/export as a data file (no code), every referenced file hash-pinned. Presets view and preset picker in Create; filter "Runs on this PC" on by default.

### Cast

Labels: `phase-2`, `area:core`, `area:api`, `area:ui`

Scope: entities with kind (person, fictional, product, pet), reference images, description. Photo check (blur, face present, duplicates) with a local model. Consent as its own record (who, when, text version) referenced from provenance; Biometric class enforced by the router (exists). Reference-image conditioning first where a supported model offers it; LoRA training as a job type (`lora_training`), pausable, batch priority. `cast` refs in `JobRequest`.

### Upscale

Labels: `phase-2`, `area:core`

Scope: `upscale` capability and a registry model; usable standalone (Library, feed action) and as the last step of tier `best`.

### Extend and end frame

Labels: `phase-2`, `area:core`

Scope: continuation from an asset's last frame; `end` input role enabled where the model supports first/last-frame conditioning. Check per model what Wan2GP offers.

### Sound with video

Labels: `phase-2`, `area:api`

Scope: `params.audio: true` for t2v/i2v on models that generate sound (LTX-2), reflected in capabilities and estimate.

### Image editing (i2i)

Labels: `phase-2`, `area:core`

Scope: add an image-editing model to the registry (candidate: Qwen-Image-Edit); re-enable `i2i`; "Edit" action in feed and Library.

### Prompt improvement and VLM quality loop

Labels: `phase-2`, `area:core`

Decision needed first (owner): where the language model runs, given it competes with the video model for 16 GB VRAM. Options in recommended order: delegate to an MCP agent; small CPU model; optional cloud with data class and approval.

### Simple apps and the Apps view

Labels: `phase-2`, `area:api`, `area:ui`

Scope: an app = recipe + typed input schema + output description. Ship single-step apps (photo to clip, upscale and restore, character sheet, loop for socials). Apps view with featured app and grid.

## Phase 3 Studio (gate: an app turns a photo and a text into a finished clip with cuts and sound)

### Composition step

Labels: `phase-3`, `area:core`

Scope: a recipe step outside the generation models: concatenate shots, underlay music, text overlay (brand line), export in 9:16 and 16:9, using the engine environment's ffmpeg.

### Audio models: music, speech, lip-sync

Labels: `phase-3`, `area:core`

Scope: registry entries and capabilities for music generation, TTS and talking portrait / lip-sync. Check first which of these Wan2GP already supports (registry work) and which need a further engine.

### Storyboard decomposition

Labels: `phase-3`, `area:core`

Scope: a language-model step that turns a shot list or sketches into per-shot requests; same placement decision as prompt improvement.

### App dependency resolution

Labels: `phase-3`, `area:core`, `area:api`

Scope: from an app, resolve the models it needs into one install plan (size, quota, disk), so the app card can offer "Install · 24 GB".

### Complex apps

Labels: `phase-3`, `area:ui`

Scope: Product ad, Music video, Storyboard to shots, Talking portrait.

## Phase 4 Distribution (formerly Phase 3)

No new issue; add to the existing scope: remote alternatives in `alternatives[]` ("Send to atelier · €0.84", with approval), and "Use a host" for apps whose models do not fit locally.
