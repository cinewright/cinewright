<!-- badges -->
[![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/cinewright/cinewright/badge)](https://scorecard.dev/viewer/?uri=github.com/cinewright/cinewright)

# Cinewright

Cinewright is a platform for generating images, video and audio on your own computer with open-weight models. A local core decides which model, quantization and computer runs a job. Workers run the generation engines behind an adapter layer, so engines are interchangeable: Cinewright picks from the market of open-weight models and engines, and you choose within what your hardware can do. The first engine adapter is for WanGP (Wan2GP); others can be added beside it. You use Cinewright in your browser, and AI agents can use it through its MCP server. Cinewright is free software under the MIT licence.

> **Status: phase 2 in progress.** Models can be installed and jobs run on the WanGP adapter, the only engine adapter so far. Generation was checked on the reference PC (RTX 5080) with LTX-2 2.3 Distilled int8 and Z-Image Turbo bf16. The walking skeleton still runs jobs on a mock engine for tests and the tutorial below.

## What works now

- **Walking skeleton.** A text-to-image job goes from the internal API through the router and the queue to a worker running the mock engine. It comes back as a PNG asset with a provenance record, and its events stream over server-sent events. `tests/test_e2e_mock.py` runs this end to end over real HTTP.
- **Core and internal API.** The core serves the API under `/api/v1` on `127.0.0.1:8737`. Its contract is [`openapi.json`](openapi.json). The core keeps jobs, events, asset records and settings in SQLite, and stores asset files by their SHA-256.
- **Hardware detection.** At start, and on request from the Setup view, the core reads the NVIDIA GPUs (through `nvidia-smi`), the driver, RAM and free disk space. If the driver is older than the pinned engine needs (580), the Setup view shows the detected and the required version, what to update, and what works until then. On macOS it says that macOS is not supported.
- **Web UI shell.** A navigation rail with Home; Create (image, video, audio); Discover (Presets, Apps); Yours (Cast, Library); and at its foot the Queue, the GPU with its video memory, and System, which holds the Setup, Models, Hosts and Settings views as tabs. Presets run from Create as tiles and have their own view (import and export of preset files); Apps have their own view; audio is a placeholder until Studio. The top bar searches the Library. A fresh installation opens on Setup until the engine is ready and a model is installed, then on Home. Links of the earlier navigation (`#/generate`, `#/setup`, `#/models` and so on) still work. Fonts and icons ship with the UI, so it makes no third-party requests.
- **Home.** A prompt with a media switch and chips for aspect ratio and quality, with a live estimate (runs on this PC, the model, ready in, peak video memory); **Generate** hands it to Create. Below: places to start from, the newest Library items, the camera moves and the apps, with those that Studio brings.
- **Create.** One workspace per medium (image, video; audio follows with Studio): settings on the left (the engine the router picks, the start image (and for image-to-video an end image, on Wan 2.2 and LTX-2), aspect ratio, length, sound (with or without; LTX-2 clips always carry a soundtrack, Wan clips are silent), the quality tiers with the time each takes on this PC, variations, and an Advanced section with capability, model, data class, resolution, frames, frame rate, priority and seed), the prompt and the results on the right. It uploads a start image for image-to-video jobs and offers the resolutions, frame counts and frame rates of the pinned model or of the model the router picks. After you submit, it shows the job's progress and preview frames, then the finished image or clip, with Extend for a clip (a new image-to-video clip that continues it from its last frame; also in the Library), and opens the result in the Library with its provenance record, where you can also delete images and clips you do not want. The owner has run it with LTX-2 on the reference PC; the finished image or clip in the Job panel has not been checked there yet.
- **Apps.** Ready-made workflows in the Apps view: **Photo to clip** (a photo becomes a shot with a chosen camera move), **Loop for socials** (a portrait photo becomes a seamless 9:16 loop; needs Wan 2.2 Image-to-Video or LTX-2, which take an end frame; a landscape photo stays landscape, as the engine keeps a start image's orientation), **Upscale and restore** (an image or a clip, x2 to x4) and **Character sheet** (one reference image, or a cast entry's cover, becomes front, side and back views and expressions). Each is a recipe with typed inputs and an output description, so it runs, estimates and records provenance like any recipe; its card says whether it runs on this PC or which kind of model is missing. App files import like preset files. The API lists them at `GET /api/v1/apps`, MCP as `list_apps`. All four ran on the reference PC (RTX 5080): Photo to clip and Loop for socials on LTX-2.3, upscaling on SeedVR2 3B, the character sheet on FLUX.2 Klein.
- **MCP server.** It runs over streamable HTTP at `/mcp` and offers twelve tools. Agents can upload their own start image for image-to-video, see the latest preview frame while a job runs, and get small images back as image content. `tests/test_e2e_mock.py` runs an image-to-video job over MCP with the mock engine.
- **Model registry.** It has descriptors for Z-Image Turbo 6B, LTX-2 2.3 Distilled 22B and its non-distilled sibling LTX-2 2.3 Dev 22B, Wan 2.2 Image-to-Video and Text-to-Video 14B, Wan 2.2 VACE 14B for clips that keep the people and objects of a cast entry, Wan 2.2 TextImage-to-Video 5B, LongCat Video 13.6B, Qwen Image Edit Plus (2511) 20B for editing images, FLUX.2 Klein 4B for fast images and edits, and the upscalers SeedVR2 3B, SeedVR2 7B and RelayVSR. Every model file is pinned by SHA-256, including the text encoders, VAEs, upscalers, tokenizer and config files WanGP needs next to the model.
- **Windows installer.** `scripts/build.py` builds it.
- **Engine adapters.** The worker builds its engine's adapter from a table of engines (`cinewright_worker.engines.ADAPTERS`), and a model's registry entry names its engine per quantization, so a further engine adds an adapter and its bindings without changes to the core's routing. Today there are two: `wan2gp` and the `mock` engine for tests.
- **WanGP adapter.** The worker side exists. It runs each job in the quantization the router chose, after checking that this quantization's files are installed, makes still images with LTX-2 and Wan 2.2 Text-to-Video (see [Images from video models](#images-from-video-models)), and reports which model settings it passed on to WanGP unchanged. When a job runs out of video memory, the error names the step it reached. An earlier version was checked against a WanGP checkout without any downloaded models; the per-quantization file checks have not been run against a real checkout yet. `tests/test_wan2gp_generation.py` runs an image-to-video and a text-to-image job from the request to the provenance record on a stand-in for WanGP.
- **WanGP setup.** On the first start of the installed app, the core sets up WanGP in the background: the pinned WanGP commit, ffmpeg and WanGP's own Python environment, with every file checked against its pinned SHA-256. The Setup view shows the progress. Once WanGP is ready, the core starts its worker on it. Later starts reuse the installation. Windows only.
- **Model installs.** In the Models view you install a model in one quantization, follow its download, and remove it again. The core installs it with the shared files it needs into its model store, each file checked by SHA-256. The view also shows each installed model's size, the store's total, the storage quota and the free disk space, and lets you switch your computer's text encoder variant. After every change the core restarts the local worker, so a model can run seconds after its install. The API offers the same (`POST /api/v1/models/{model_id}/install?quant=`, `DELETE /api/v1/models/{model_id}`, `PATCH /api/v1/hosts/local`); `tests/test_e2e_model_install.py` runs an install end to end with the mock engine.
- **Worker supervision.** The installed app starts the local worker in WanGP's own Python environment once the WanGP setup is ready, restarts it after a crash and stops it when the core exits. The Hosts view shows the worker's state and the VRAM it uses. `tests/test_supervisor_e2e.py` runs this with the mock engine.
- **Recommended models.** Before any calibration, the Setup view recommends a model and quantization for text-to-image, text-to-video and image-to-video, and a text encoder variant, from your computer's GPU memory, RAM and free disk space and the model sizes, each with the reason. It shows the total download and the free disk, and one **Install recommended models** button installs them all once the engine is set up; if the drive is too full, or the recommended models do not fit within the model store quota you set, it says how much is missing and downloads nothing. A quantization of a recommended model you already installed counts when it is expected to run on your computer: it stays recommended instead of a new download, so **Calibrate** becomes the next step; the reason names a larger one you can install in the Models view, but only when it would fit on the drive and within the quota. If no video model can run on your computer (too little RAM or graphics memory), or the recommended one does not fit the free disk or the quota, Setup shows a notice that says why and roughly how much is missing, for example about 0.5 GB of RAM; images are still recommended as usual. You can dismiss the notice; Cinewright remembers that across reloads and restarts and shows it again only if the reason changes, or goes away and comes back. If your computer already uses a text encoder variant other than the recommended one, the Setup view shows the one the installs use and the recommendation next to it. Models whose licence excludes your country are never recommended. Recommended cards in the Models view say **Recommended (not measured)** until calibration measures them. The API serves it per host as `GET /api/v1/recommendations`.
- **Queue order.** Interactive jobs go before batch jobs and interrupt a running batch job, which goes back to the queue and runs again from the start later without losing an attempt. Batch jobs for the model the worker has loaded go first, and retries wait a little longer each time. `tests/test_e2e_preemption.py` runs an interruption end to end with the mock engine; it has not been checked on the reference PC yet (see [Queue order](#queue-order)).
- **Calibration.** The Setup view's **Calibrate** button runs a short test generation of each installed model on your computer, one after another, behind your own jobs: 4 denoising steps (8 for LTX-2 2.3 Distilled, whose pipeline fixes them) at the resolution of each quality tier (draft, balanced and best; balanced is the model's default), stopped after 20 minutes. Each model then shows whether it runs, runs slowly (its weights do not fit into the GPU's memory, so WanGP streams them from RAM) or won't run (out of video memory, or the time limit), with seconds per step and peak VRAM; the light shows the balanced tier. Estimates at a measured resolution show a runtime and the peak VRAM; at another resolution the runtime is estimated from the nearest measurement by pixel count, and the estimate's reasons say so. The benchmarks appear in the queue, where you can cancel them; a cancelled benchmark keeps the earlier result. `tests/test_e2e_calibration.py` runs a calibration end to end with the mock engine.

## What does not work yet

- **Real generation.** Models can be installed, and each job runs the installed quantization it is routed to. On the reference PC (RTX 5080), image-to-video, text-to-video and text-to-image on LTX-2 2.3 Distilled int8 and text-to-image on Z-Image Turbo bf16 were checked with the GPU smoke tool and in the Generate view; an image-to-image test on LTX-2 led to its removal (see [Images from video models](#images-from-video-models)). Wan 2.2 has not been run on real hardware yet. Calibration has not been run on the reference PC yet. Until a model is installed, the worker on WanGP has no model files to serve, so the Generate view reports that no model can run the request.
- **Image-to-image.** Qwen Image Edit Plus (2511) and FLUX.2 Klein 4B edit an image by instruction (see [Editing images](#editing-images)). Neither has been run on the reference PC yet.
- **Later phases.** Recipes, presets and apps run already (phase 2); cast follows in phase 2, remote hosts and approvals in phase 4. Their API routes return empty lists or `501 Not Implemented`.
- **Code signing.** The installer is not code-signed yet, so Windows SmartScreen warns before it runs.

## Tutorial: run the walking skeleton

This tutorial takes about ten minutes. You run a job through Cinewright on the mock engine, then open the web UI. You need Git, Python 3.12 and Node.js (`^20.19.0 || >=22.12.0`). The commands are for Git Bash or a Linux shell.

1. Get the code and install it into a virtual environment:

   ```sh
   git clone https://github.com/cinewright/cinewright.git
   cd cinewright
   python -m venv .venv
   source .venv/Scripts/activate    # Linux: source .venv/bin/activate
   python -m pip install -e ".[dev]"
   ```

2. Run the end-to-end test:

   ```sh
   pytest tests/test_e2e_mock.py -v
   ```

   The test starts a real core on a free port, with a temporary data directory. It then starts the mock worker as a separate process (`python -m cinewright_worker --engine mock`), which registers with the core's enrollment token. Next it records `z-image-turbo` in `int8` as installed, without its files, because the router routes only installed quantizations, and submits a text-to-image job pinned to that model. The mock worker stands in for WanGP and writes a small PNG instead of running the model. The test then checks four things: the job's events over SSE, the PNG, its provenance record (seed, parameters, model and its files, host) and the MCP tools at `/mcp`. You should see `1 passed`.

3. Build the web UI and the wheel:

   ```sh
   python scripts/build.py --skip-installer
   ```

4. Start Cinewright:

   ```sh
   python -m cinewright
   ```

   Your browser opens `http://127.0.0.1:8737/`. The Setup view shows the hardware the core detected. Its Engine panel says that WanGP cannot be set up here: only the installed app on Windows sets it up, with the installer's `uv.exe`. The Generate view shows that no model can run a request, because no model files are installed yet. The core keeps its data in the default data directory and writes its log to `logs/cinewright.log` there, so the terminal stays quiet. Stop the core with Ctrl+C.

## How-to guides

### Install Cinewright on Windows

1. Download `CinewrightSetup-<version>.exe` from the [GitHub releases](https://github.com/cinewright/cinewright/releases).
   Optionally, check its build provenance attestation with the GitHub CLI: `gh attestation verify CinewrightSetup-<version>.exe --repo cinewright/cinewright`. It reports that the installer was built by this repository's release workflow.
2. Run it. Setup installs Cinewright for your user account, into `%LOCALAPPDATA%\Programs\Cinewright`, and needs no administrator rights. It downloads Python 3.12 and Cinewright's Python packages during installation, so it needs an internet connection.
3. Start Cinewright from the Start menu. The web UI opens in your browser. If Cinewright already runs, starting it again only opens the browser. If another version from the same installation folder still runs, starting this one closes it first.
4. On the first start, Cinewright sets up its engine WanGP in the background. It downloads several gigabytes, so this takes a while; open **Setup** to watch the progress. Once the Engine panel shows **Ready**, Cinewright starts its worker on WanGP, and the **Hosts** view shows the local worker as ready. Later starts skip the setup. Below the Engine panel, Setup recommends models for your computer with their total download size: choose **Install recommended models**, and once they are installed, **Calibrate**. If no video model fits your computer, a notice there says why and roughly how much RAM, graphics memory or disk space is missing; you can dismiss it.
5. Install a model in the **Models** view (see [Install or remove a model](#install-or-remove-a-model)).

For a silent installation, run `CinewrightSetup-<version>.exe /S /D=<folder>`. `/D=` must come last and must not be quoted.

### Updates

The installed app checks GitHub for a newer stable release of Cinewright when it starts and then once a day. It downloads the new installer into `%LOCALAPPDATA%\Cinewright\updates` and keeps it only if the installer's SHA-256 matches the one the release names and its build provenance attestation shows that this repository's release workflow built it from `main`; Cinewright checks that itself, without the GitHub CLI. A release that fails a check is not offered, and neither is one whose installer is larger than 512 MB, which is not downloaded at all. A release that is still being published (its installer not uploaded yet) is checked again an hour later; if it is still incomplete after a day, only once a day. **Settings > Updates** shows the running version, the time and result of the last check and, when a verified update is waiting, **Update ready: <version>** with the button **Install update**. After a restart, an update verified before shows as **Checking again** until the first check, about 15 seconds after the start, has verified it once more; then **Update ready** appears. The button checks the installer's SHA-256 once more and opens the normal setup wizard; if the file is missing or changed, nothing starts and Settings says so. While that setup wizard is open (it may open behind the browser), the button stays disabled, also after reloading Settings, so a second wizard never starts. Setup then works as below. An update never touches your models, results or settings in `%LOCALAPPDATA%\Cinewright`. The check needs the internet hosts `api.github.com`, `github.com`, `release-assets.githubusercontent.com` and `tuf-repo-cdn.sigstore.dev`. A development run (`python -m cinewright` from a checkout) does not check for updates; `CINEWRIGHT_UPDATE_CHECK=0` turns the check off in an installation.

To update by hand, run the setup of the new version. You can do this while Cinewright runs: setup asks the running Cinewright to quit first, as **Quit** does, also in a silent installation. Running jobs return to the queue, and model installs stop. A model install that was cut off shows as failed in the **Models** view, and **Try again** continues it. If Cinewright still runs after setup tried to close it, setup stops before changing anything and asks you to restart the computer, then run setup again. If setup cannot check whether Cinewright runs, it continues, and the first start of the new version closes the old one.

### Stop Cinewright

Choose **Quit** at the top right of the web UI. If jobs are running, a dialog asks first: quitting stops them and returns them to the queue, and they start again from the beginning after the next start. Cinewright then stops its worker and closes, and the page says "Cinewright has stopped." Start it again from the Start menu.

Setup and the uninstaller quit a running Cinewright the same way before they change files. If it does not stop within a minute, they close it by force.

From a command prompt, `"%LOCALAPPDATA%\Programs\Cinewright\runtime\Scripts\python.exe" -m cinewright --quit` does the same and waits until Cinewright has ended. It never starts Cinewright.

### Retry the WanGP setup

If the WanGP setup fails, for example because the internet connection dropped, the Setup view's Engine panel says what went wrong and what that means.

1. Fix the cause the message names, for example reconnect to the internet.
2. Open **Setup** and choose **Try again** in the Engine panel. Downloads continue where they stopped, and files that were already checked are not downloaded again.

If the panel shows no **Try again**, trying again cannot help: a file that already passed its hash check does not have the content Cinewright expects, so only a Cinewright update can fix it.

Quitting Cinewright during the setup is safe too: the next start continues it. When a downloaded file does not match its pinned hash, Cinewright deletes it and downloads it again on the retry. The details of each step are in `logs/provisioning.log` in the data directory.

### Uninstall Cinewright

Open Settings > Apps > Installed apps, select Cinewright and choose Uninstall. The uninstaller removes the program, the shortcuts and the Add/Remove Programs entry. It then asks whether to delete your data in `%LOCALAPPDATA%\Cinewright`. The default is No, and a silent uninstall (`uninstall.exe /S`) always keeps the data. If Cinewright is running, the uninstaller closes it first.

### Set up a development environment

You need Python 3.12 and Node.js `^20.19.0 || >=22.12.0`. To build the installer on Windows, you also need [NSIS 3](https://nsis.sourceforge.io/Download).

```sh
python -m venv .venv
source .venv/Scripts/activate    # Linux: source .venv/bin/activate
python -m pip install -e ".[dev]"
```

### Build the web UI, the wheel and the installer

```sh
python scripts/build.py                    # web UI, wheel, uv, icon, installer -> dist/
python scripts/build.py --skip-installer   # everything except makensis
python scripts/build.py --skip-web         # reuse the web UI that is already built
```

On Linux, if `makensis` is not on PATH, the script installs the `nsis` package with `apt-get` when that needs no password. Otherwise it unpacks NSIS into `build/nsis` without root. [`installer/README.md`](installer/README.md) describes the steps and what the installer does.

### Run the tests and checks

```sh
ruff check . && ruff format --check src tests
pytest -q
cd web && npm test && npm run typecheck
```

`pytest -q` also runs the web tests. The component tests need `web/node_modules`: run `npm ci` in `web/` or `python scripts/build.py` first, or pytest skips them.

### Smoke-test a build on the GPU

CI has no GPU, so the owner checks a build on the reference PC with the GPU smoke test before accepting it. It runs one short generation with a fixed seed for each smoke model that is installed: LTX-2 2.3 Distilled (image to video), Wan 2.2 Image-to-Video and Z-Image Turbo (text to image). For each one it records the peak VRAM, the seconds per step, the wall time and the SHA-256 of the output. Once per run it records the Cinewright version, the WanGP commit, the GPU and its driver, and whether WanGP runs with SageAttention or with PyTorch's standard attention (`sdpa`). The test contacts only the local Cinewright.

The test comes with Cinewright and runs with Cinewright's own Python. Release 0.1.0 does not contain it yet: there, the commands below end with `invalid choice: 'smoke'`. Run the commands in a Command Prompt (Start menu, type `cmd`). In PowerShell, put `&` before the quoted path at the start and write each `%NAME%` as `$env:NAME`, for example `& "$env:LOCALAPPDATA\Programs\Cinewright\runtime\Scripts\python.exe" -m cinewright.devtools smoke`.

**Test the installed Cinewright**

1. Use the Windows account where the build is installed. Cinewright must be running, with at least one of the three smoke models installed.
2. Run:

   ```bat
   "%LOCALAPPDATA%\Programs\Cinewright\runtime\Scripts\python.exe" -m cinewright.devtools smoke
   ```

   The test uses the Cinewright that answers on `127.0.0.1`, on port 8737, or on the port in `CINEWRIGHT_PORT` if that is set. The jobs run one after another; the first job of a model can take several minutes, because WanGP loads the model first. While a job runs, the test prints a line about once a minute. To stop the test, press Ctrl+C: it cancels the job that is running and ends with exit code 2.
3. Read the last line. It states the result and the exit code:
   - `Smoke test passed: ... Exit code 0.`: every installed smoke model produced its output. Continue with step 4.
   - `Smoke test failed: ... Exit code 1.`: at least one generation failed. The line names the models. The summary is written as usual and lists the error of each failed model, so continue with step 4 and post it.
   - `Smoke test could not run: ... Exit code 2.`: the line says why, for example that no Cinewright answers or that none of the smoke models is installed. The test wrote no report and no summary. Copy this last line into your review or into issue #24 instead. If it names a folder, replace your Windows user name in it with `<user>` first.
4. The lines `Report:` and `Summary:` name the two files. Both are in `logs` in the data directory, usually `%LOCALAPPDATA%\Cinewright\logs`: `smoke-<version>.json` is the full report, and `smoke-<version>.md` is the summary, where `<version>` is the Cinewright version under test. To open the summary, type `notepad` and then the path from the `Summary:` line in quotes, for example `notepad "%LOCALAPPDATA%\Cinewright\logs\smoke-0.2.0.md"`. Check that it lists the peak VRAM, the seconds per step and the attention result for each installed smoke model. Peak VRAM is the most memory PyTorch allocated in WanGP's process during that job. It counts neither other programs nor memory PyTorch keeps in reserve, so it is usually lower than the GPU memory Task Manager shows.
5. Copy the whole summary and paste it into your review of the pull request with the build, or into a comment on issue #24. The summary replaces the folders of your computer, whose paths contain your Windows user name, with placeholders such as `<data dir>` or `%TEMP%`. Still, look over its error lines for your user name before you post it.

**Test an installer in a temporary folder**

With `--installer`, the test installs a build into a temporary folder and tests it there. Your own installation keeps its Start menu and desktop shortcuts and its Installed apps entry. This takes a long time, because the temporary Cinewright first sets up WanGP and installs the smoke models, like a new installation. The test runs with the Python of your installed Cinewright, so that installation must already contain the smoke test (see above). With 0.1.0 installed, install the build normally instead and use "Test the installed Cinewright".

1. Quit Cinewright, so that the temporary Cinewright has the GPU and the models to itself: choose **Quit** at the top right of the web UI (see "Stop Cinewright").
2. The first time, create a folder for the models of the test (step 3 explains it):

   ```bat
   mkdir "%USERPROFILE%\cinewright-smoke-models"
   ```

   Then run, on one line, with the path of the downloaded installer:

   ```bat
   "%LOCALAPPDATA%\Programs\Cinewright\runtime\Scripts\python.exe" -m cinewright.devtools smoke --installer "%USERPROFILE%\Downloads\CinewrightSetup-<version>.exe" --model-store "%USERPROFILE%\cinewright-smoke-models"
   ```

   The test then does the following:
   - It installs the build silently into a new folder `cinewright-smoke-...` in your temporary folder (`%TEMP%`). As soon as the installer ends, it puts the Start menu and desktop shortcuts and the Installed apps entry of your own installation back as they were. Do not close the window while the installer runs, during the first minutes. If it was closed anyway, the next run with `--installer` puts the shortcuts and the entry back first.
   - It starts the temporary Cinewright with its own, empty data directory on a free port. A browser tab opens on it, where you can watch the WanGP setup. You can close the tab.
   - It waits until WanGP is set up, which downloads several gigabytes, then installs the `int8` quantization of each smoke model, one after another, and runs the test as above. If the build cannot install models, the test ends with exit code 2 as soon as the temporary Cinewright has started, before the WanGP setup, and the last line says so.
   - At the end, it stops the temporary Cinewright. To stop the test earlier, press Ctrl+C.
3. `--model-store` is optional. It names a folder for the models, which the temporary Cinewright uses directly, without copying it. It reuses each file in the folder that passes its hash check, and it downloads the files the build needs and the folder lacks into it. Without `--model-store`, the temporary Cinewright downloads every model again into the temporary folder, tens of gigabytes, and they go when you delete that folder.
   - A folder of its own, as in the command above, leaves your installation's models alone. The first run downloads all three smoke models into it, so its drive needs free space for all three together. Later runs reuse them.
   - You can also name the `models` folder of your own installation, `%LOCALAPPDATA%\Cinewright\models`, so that nothing is downloaded twice. But if the build pins a different version of a model file, the temporary Cinewright replaces that file there, and your own Cinewright then uses the new version too.
   - Even when the folder already holds all the models, its drive needs as much free space as the largest smoke model takes, tens of gigabytes. The temporary Cinewright checks the free space before it looks for the files. Without that space, the test ends with exit code 2 after the WanGP setup. A download that was interrupted stays in the hidden folder `.downloads` inside it.
4. The last lines name the temporary folder, and the very last line states the result, as above. The report and the summary are in `data\logs` in the temporary folder; the lines `Report:` and `Summary:` give their full paths. Paste the summary as in step 5 above.
5. Delete the temporary folder afterwards. It holds a whole Cinewright installation with WanGP, several gigabytes. At the end, the test removes the link from the temporary folder to your model folder, so deleting the temporary folder leaves your models alone. If the output warns that this link could not be removed, remove only the link first, with `rmdir "<temporary folder>\data\models"` (without `/s`), then delete the temporary folder.

### Work on the web UI

Start the core with `python -m cinewright`, then run `npm run dev` in `web/`. The Vite dev server proxies `/api` and `/mcp` to the core on `127.0.0.1:8737`. [`web/README.md`](web/README.md) lists the scripts.

### Change the API contract

The routes, `src/cinewright/api/schemas.py` and the generated `openapi.json` form the contract. After a change, regenerate the document and the web client types. A test fails while `openapi.json` does not match the code.

```sh
python -m cinewright.devtools openapi openapi.json
cd web && npm run gen:api
```

### Connect an MCP client

While Cinewright runs, point an MCP client that supports streamable HTTP at `http://127.0.0.1:8737/mcp`. The server accepts only the `Host` values `127.0.0.1` and `localhost`, and only requests with an agent token:

1. Open **Settings** and, under **Agent tokens**, enter a name for the agent, for example `Claude Code`. Jobs per day (default 100) and a monthly budget are optional limits; empty means no limit. Local jobs cost €0, so for now a budget does not stop them.
2. Choose **Create token** and copy the token right away. Cinewright shows it only once and keeps only a hash of it.
3. Add the token to the MCP client as the HTTP header `Authorization: Bearer <token>`. For Claude Code:

   ```sh
   claude mcp add --transport http cinewright http://127.0.0.1:8737/mcp --header "Authorization: Bearer <token>"
   ```

The Queue and the Library then show the agent's jobs and uploads under the token's name, whatever name the client gives itself. A request without a valid token is refused with a message that points to Settings. When an agent has used up its jobs per day, further jobs are refused and none is created. **Revoke** in Settings refuses the client's next request; to connect it again, create a new token, also under the same name.

### Install or remove a model

While Cinewright runs:

1. Open **Models**. The Model store panel shows how much is installed, the storage quota and the free disk space. Each card is one model in one quantization.
2. Choose **Install** on a card. If the model does not fit on the drive, a message at the top of the view says how much space is missing, and nothing is downloaded. Otherwise the card shows the download's progress. Once every file has passed its hash check, the card shows **Installed**, and the Generate view can use the model a few seconds later, without restarting Cinewright. With a storage quota set, the models used least recently make room only once the new model is installed, and the Model store panel says which ones were removed. If the drive has room for the new model only after removing them, a dialog names them with their sizes first: **Remove and install** removes them before the download, and they stay removed even if the download fails; **Cancel** keeps everything as it is.
3. To remove a model, choose **Remove** on its card and confirm with **Remove model**. Text encoders and VAEs that another installed model needs stay.

Jobs run only on installed quantizations. If no quantization of the model you choose in Create is installed, the estimate lists the missing ones. A request through the API can pin one quantization with `quant`; if that one is not installed, the estimate names it.

If an install fails, its card says why. An install that was still running when Cinewright closed shows as failed too. **Try again** keeps the files that were already downloaded and checked; **Remove** deletes them. Removing a model that a queued or running job needs is refused with a message.

### Generate an image or a clip

While Cinewright runs, with at least one model installed:

1. Open **Create** › **Video** (or **Image**) and enter a prompt. Pick **Aspect ratio**, **Length** and **Quality**: each tier shows its resolution and the time it takes on this PC once calibration has measured it. **Variations** runs up to four at once with consecutive seeds, shown side by side.
2. Under **Advanced**, choose a capability, for example `i2v` for a clip that starts from an image, and leave **Model** at **Router chooses** or pin a model.
3. Choose the **Data class**, for example **Biometric** for an image that shows a face.
4. For `i2v`, use **Choose image** in the settings to pick a PNG, JPEG or WebP file. Cinewright uploads it right away, with the selected data class, and shows a small preview. If you choose a stricter data class afterwards, Cinewright uploads the image again, so the Library keeps it under the stricter class. A looser class never loosens the stored one. **Replace image** and **Remove image** change the image. The uploaded image also appears in the Library.
5. Set **Resolution**, **Frames** and **Frame rate**, or leave them at **Model default** (an empty **Frames** field). They offer what the model can render: the pinned model, or the model the estimate names, and stay disabled until one of them is known. A frame count off the model's frame grid moves to the nearest valid count when you leave the field. For example, LTX-2 2.3 Distilled renders 17, 25, 33 and so on, so 30 becomes 33. Still images (`t2i`) have no frames or frame rate. Changing the capability, or removing the pinned model before the router has picked one, sets all three back to the model defaults.
6. Leave **Priority** at **Interactive** for a job you wait for, or choose **Batch** for work that may wait (see [Queue order](#queue-order)).
7. Choose **Generate**. While something is missing, the button says what, for example **Add a start image**.
8. The Job panel shows the progress and the latest preview frame. Preview frames are small, so when the job is done the panel shows the finished image, or the clip in a player, as soon as it has loaded. The panel scales it down to fit; the Library shows it larger. The clip does not start by itself and plays muted until you turn the sound on. If the result cannot be loaded, the panel keeps the last preview frame and says that the result is in the Library. It tries again when the connection to the core comes back. If the job fails, the panel shows the full cause. When the job is done, choose **Open in Library**. The Library opens with the result selected and shows its provenance: model, seed and parameters (resolution, frames, fps, steps, guidance). A still image shows no frames or fps.

If a change makes the router pick another model, for example a different data class, the fields switch to that model's choices. A resolution or frame rate it does not offer goes back to the model default, and the frame count moves to its grid. Any link of the form `http://127.0.0.1:8737/#/library/<sha256>` opens the Library with that asset selected. Selecting another asset changes the address to that asset's link, so you can copy it.

Hashes and ids are shown shortened, with the full value in the tooltip. The copy icon next to each one copies the full value, a hash as the bare 64 hex characters the API and the MCP tools take, without the `sha256:` prefix: in the Library and its provenance (asset, model files, parents, job), in the Job panel, and the engine version in Setup and About. Where the model hash row shows `+2`, its icon copies all the model's file hashes, one per line.

### Delete an image or clip from the Library

While Cinewright runs:

1. Open **Library** and select the image or clip.
2. Choose **Delete**. A dialog says how large the file is and what stays.
3. Confirm with **Delete image** (or **Delete clip**). The asset leaves the Library, nothing is selected any more, and its file is deleted from the disk. **Cancel** keeps it.

Deleting cannot be undone; there is no recycle bin. Jobs that made or used the asset keep their history but no longer list it as an output. An asset made from it keeps its provenance, and its **Parents** row marks the deleted asset as `(deleted)`.

Deleting is refused with a message, and nothing is deleted, in two cases:

- A job that has not ended yet (waiting for approval, queued, starting or running) uses the asset as its input image. Delete it once that job has ended or after you cancel it.
- Its file is still open, for example as a clip playing in another browser tab. Close it and try again.

Through the API, `curl -X DELETE http://127.0.0.1:8737/api/v1/assets/<sha256>` deletes an asset. The answer is `204`, `404` for an unknown asset, or `409` with a message that says why it was not deleted and what to do. AI agents cannot delete assets: the MCP server has no tool for it.

### Upscale an image or clip

While Cinewright runs and an upscaler (for example SeedVR2 3B) is installed:

1. Open **Library** and select the image or clip.
2. Pick the factor next to **Upscale** (x2 by default; the list holds what the installed upscalers offer) and choose **Upscale**.
3. The job joins the queue. Its result appears in the Library as a new asset whose provenance names the source, the upscaler and the factor.

An upscale keeps the input's aspect ratio and its sound; the output's size is the input's size times the factor. The router picks the upscaler, as for any job; there are no quality tiers. Through the API, an upscale is a job with `capability: "upscale"`, the asset as its one input with role `start` and `params.scale`. The API asks for a prompt; an upscaler ignores it.

### Switch the text encoder variant

Every model on your computer uses the same text encoder variant: `int8` (about half the size) or `bf16`. Until you choose one, the variant Cinewright recommends for your computer applies.

1. Open **Models**. The Text encoder panel marks the variant in use and the recommended one.
2. Select the other variant and choose **Switch to bf16** (or **Switch to int8**). The panel shows **Switching** while Cinewright downloads the new variant's files, restarts the worker and removes the previous variant's files. **Install** and **Remove** are unavailable until the switch is done.

A switch is refused while a job runs or a model is being installed, and when the new files do not fit on the drive; a message says why. If a switch fails while it downloads, the panel shows **Switch to bf16 failed** with the reason, and the previous variant stays in use. Choose **Switch to bf16** again to retry; files that were already downloaded and checked are kept.

### Install or remove a model through the API

While Cinewright runs, with WanGP set up:

1. Pick a model id and quantization from `GET http://127.0.0.1:8737/api/v1/models`, for example `z-image-turbo` and `int8`.
2. Start the install: `curl -X POST "http://127.0.0.1:8737/api/v1/models/z-image-turbo/install?quant=int8"`. The answer is `202`, or `409` with one sentence that says why the install cannot run now (for example, how much free disk space is missing). With a storage quota set, a `409` with the `code` `eviction_needed` means the drive has room only after removing the models listed in `evictions`. To remove them first, send the request again with each of them as `evict`, for example `?quant=int8&evict=wan-2.2-t2v-14b:int8`. They stay removed if the download fails.
3. Follow it in `GET /api/v1/events` (`model` events with the downloaded bytes) or in `GET /api/v1/models`, where the quantization goes from `downloading` to `installed`, or to `failed` with the reason in `error`.
4. To remove it: `curl -X DELETE "http://127.0.0.1:8737/api/v1/models/z-image-turbo?quant=int8"`.

To switch the text encoder variant of your computer, send `curl -X PATCH http://127.0.0.1:8737/api/v1/hosts/local -H "Content-Type: application/json" -d "{\"text_encoder_variant\": \"bf16\"}"`. `GET /api/v1/hosts` shows the switch as the host's `text_encoder_switch` while it runs (or with an `error` after it failed), and the new `text_encoder_variant` once it is done.

### Use another port or data directory

Set `CINEWRIGHT_PORT` or `CINEWRIGHT_HOME` before you run `python -m cinewright` (see [Environment variables](#environment-variables)). The Start menu shortcut sets neither.

## Reference

### Requirements

| Use | Needs |
| --- | --- |
| Installed app | 64-bit Windows; an internet connection during setup |
| Generation | An NVIDIA GPU with driver 580 or newer (`min_driver` in `src/cinewright/registry/engines.yaml`), which Cinewright does not install. macOS is not supported, since it has no CUDA |
| Development | Python 3.12 or newer; Node.js `^20.19.0 \|\| >=22.12.0`; NSIS 3 to build the installer on Windows |
| Worker package | Python 3.10 or newer, standard library only |

### Environment variables

| Variable | Read by | Meaning |
| --- | --- | --- |
| `CINEWRIGHT_HOME` | core, worker | Data directory. Default: `%LOCALAPPDATA%\Cinewright` on Windows, `$XDG_DATA_HOME/cinewright` or `~/.local/share/cinewright` elsewhere |
| `CINEWRIGHT_PORT` | core | Port, default `8737` |
| `CINEWRIGHT_HOST` | core | Bind address, default `127.0.0.1`. Only `127.0.0.1` and `localhost` are accepted; any other value stops the launcher with exit code 2 |
| `CINEWRIGHT_CORE_URL` | worker | Core URL, default `http://127.0.0.1:8737` |
| `CINEWRIGHT_ENROLLMENT_TOKEN` | worker | Registration token; the core creates a new one at each start and holds it in memory only |

The core starts its worker with `CINEWRIGHT_CORE_URL`, `CINEWRIGHT_ENROLLMENT_TOKEN` and `CINEWRIGHT_HOME` set, and removes every other `CINEWRIGHT_*` variable from the worker's environment. It also sets `HTTP_PROXY` and `HTTPS_PROXY` to a closed port on `127.0.0.1` and `NO_PROXY` to `127.0.0.1,localhost` (on Linux also the lower-case names), replacing any proxy setting of your own.

### Data directory

| Path | Holds |
| --- | --- |
| `db/cinewright.sqlite3` | Jobs, events, assets, workers, settings (SQLite, WAL) |
| `assets/<sha[:2]>/<sha256>` | Inputs and outputs, stored by SHA-256 |
| `models/` | Installed model files, where WanGP looks them up: transformer, VAE and upscaler files directly in it, each text encoder with its tokenizer and config files in its own folder (`umt5-xxl/`, `xlm-roberta-large/`, `Qwen3/`, `Qwen2.5-VL-7B-Instruct/`, `gemma-3-12b-it-qat-q4_0-unquantized/`). `models/.downloads/` holds downloads in progress; an interrupted one continues from its `.part` file |
| `engines/` | Engine data, e.g. `engines/wan2gp/wgp_config.json` |
| `tools/ffmpeg/` | Cinewright's own ffmpeg for poster frames and last frames, independent of the engines: copied from WanGP's pinned ffmpeg when that is the same build, else downloaded; `tools/downloads/` holds a download in progress |
| `engines/wan2gp/<commit>/` | WanGP's source at the pinned commit (`wgp.py` lies directly in it), with the pinned ffmpeg in `ffmpeg_bins/` |
| `engines/wan2gp/env/` | WanGP's Python environment (Python 3.11, PyTorch with CUDA 13.0, the locked packages) |
| `engines/wan2gp/provisioning.json` | Record of a completed setup: commit, paths and the attention mode that worked (`sage2`, `sage` or `sdpa`) |
| `engines/wan2gp/downloads/` | Checked downloads; an interrupted one continues from its `.part` file |
| `engines/python/`, `engines/uv-cache/` | The Python that uv downloaded for WanGP, and uv's package cache |
| `engines/worker/cinewright_worker/` | Copy of the worker package that the engine's Python runs; the core replaces it at each start |
| `logs/cinewright.log` | Launcher and core log |
| `logs/worker.log` | Output of the worker the core started: the worker's log and the engine's messages |
| `logs/provisioning.log` | Output of uv and of the attention check during the WanGP setup |
| `logs/smoke-<version>.json`, `logs/smoke-<version>.md` | Report and summary of the GPU smoke test (`python -m cinewright.devtools smoke`) |
| `logs/smoke-core-output.log` | Only in the temporary data directory of `smoke --installer`: what the temporary Cinewright printed before its own log started |

### Commands

End users never need these. They exist for CI and development.

| Command | Does |
| --- | --- |
| `python -m cinewright` | Starts the core and opens the web UI in the browser |
| `python -m cinewright --version` | Prints `cinewright <version>` |
| `python -m cinewright --quit` | Asks the running core to stop (`POST /api/v1/system/shutdown`) and waits until its process has ended; starts none. Run from an installation, it stops only a core of that installation. Exit code 0: stopped or none running, 1: it did not stop, 3: that core has no quit command (0.2.0 and older), 4: that core is not from this installation |
| `python -m cinewright_worker --engine ENGINE [--engine-root PATH] [--once] [--stop-on-stdin-eof]` | Runs a worker on one engine of the adapter table (`mock`, `wan2gp`); `--engine-root` is the folder of the engine's installation, which `wan2gp` needs (`--wan2gp-root` is its former name). It needs `CINEWRIGHT_ENROLLMENT_TOKEN` from the core; the installed app starts one on WanGP once WanGP is set up. `mock` stands in for WanGP and serves its model types; the core routes jobs only to quantizations recorded as installed, so a hand-started mock worker gets jobs only for those. With `--stop-on-stdin-eof` the worker stops when its standard input closes; the core starts its worker this way |
| `python -m cinewright.devtools openapi [PATH]` | Writes the OpenAPI document |
| `python -m cinewright.devtools surface` | Prints the public surface: routes, schemas and MCP tools |
| `python -m cinewright.devtools upstream-check [--json]` | Reports a Wan2GP commit that is eligible for a pin update. Exit code 0: none, 10: one is eligible, 1: the check failed |
| `python -m cinewright.devtools smoke [--installer EXE [--model-store DIR]]` | Runs the GPU smoke test against the running Cinewright, or against a temporary installation of the installer `EXE`, and writes `logs/smoke-<version>.json` and a Markdown summary to the data directory (see [Smoke-test a build on the GPU](#smoke-test-a-build-on-the-gpu)). Exit code 0: every installed smoke model produced its output, 1: a generation failed, 2: the test could not run |
| `python scripts/build.py [--skip-web] [--skip-installer]` | Builds the web UI, the wheel and the installer |

### Internal API

All routes live under `/api/v1`. [`openapi.json`](openapi.json) is the contract, and [ARCHITECTURE.md](ARCHITECTURE.md) has the route table. Errors are RFC 9457 problem documents (`application/problem+json`). Operations of later phases return `501` with the problem type `urn:cinewright:problem:not-implemented`.

`GET /api/v1/events` streams server-sent events. Each message is named after its kind, and its `data` line is one JSON object, which `openapi.json` describes: `JobEvent` for the job events `state`, `progress`, `preview` and `log` (with the fields of each kind), `SystemEvent` for the others. Job events have an `id` (`<job_id>:<seq>`) and are replayed after `Last-Event-ID`. Previews are the exception: they are sent live but not stored and have no `id`, so after its replay a stream sends only the latest preview of each running job it covers. Without `job_id`, the stream also carries `engine` events with the engine's state, progress and error, as `GET /api/v1/system` reports it, and `model` events with a model install's state, progress and error, also for a removal. They have no `id` and are not replayed. `POST /api/v1/engines/wan2gp/provision` starts the WanGP setup again after a failure; it does nothing while the setup runs or once the engine is ready.

### MCP tools

| Tool | Does |
| --- | --- |
| `list_capabilities` | Lists capabilities, models, quantizations, limits and calibration status |
| `estimate` | Checks a job request without starting it: feasibility, route, parameters, runtime, peak VRAM, cost; with `tiers`, one estimate per quality tier |
| `search_library` | Searches the Library by prompt words, media, maker and favourites, newest first |
| `remix_request` | Returns the request that made an asset, with a new seed, to change or pass to `submit` (Remix) |
| `submit` | Starts a job, or one per variation with `count` (1 to 4), and returns the job ids, the first one's state and the generation id |
| `upload_asset` | Stores an input file sent as base64 (at most 25 MiB) and returns its SHA-256 for `inputs` in `submit` |
| `job_status` | Reports state, progress, ETA, output hashes and error of a job, and the latest preview frame as an image while it runs |
| `fetch_asset` | Returns an asset's metadata, provenance and content URL, and an image of at most 1 MiB as an image |
| `list_recipes` | Lists recipes (phase 2) |
| `list_cast` | Lists cast entries (phase 2) |
| `list_loras` | Lists the LoRAs (style and camera add-ons) and their install state; `submit` takes installed ones in `loras` by id |

An image-to-video job over MCP takes four steps:

1. `upload_asset` with the start image as base64 content and its media type, for example `image/png`. It returns the image's SHA-256.
2. `submit` with `capability` `i2v` and that SHA-256 in `inputs` as `{"sha256": "<sha256>", "role": "start"}`.
3. `job_status` until the job has ended. While it runs, the answer also shows the latest preview frame.
4. `fetch_asset` for each output hash: provenance, content URL and, for an image of at most 1 MiB, the image itself.

`upload_asset` accepts only base64 content, never a file path, so an agent cannot make Cinewright read files on your computer. Content that is not strict base64 (for example a path such as `D:\clips\start.png`), content above 25 MiB and media types the upload does not accept are refused, and nothing is stored.

Jobs submitted and inputs uploaded over MCP carry the client `mcp` and the name of the agent token the MCP client sends (see [Connect an MCP client](#connect-an-mcp-client)); the name the client gives itself plays no part. The MCP server sends the header `X-Cinewright-Client: mcp` and passes the token on to `POST /api/v1/jobs` and `POST /api/v1/assets`, and the provenance records the token's agent. An upload from the web UI names no client. Identical bytes are one asset, so an upload of bytes that already exist keeps the first provenance.

### Models in the registry

| Registry id | Engine model types (WanGP) | Capabilities | Clip frames and fps | Licence |
| --- | --- | --- | --- | --- |
| `longcat-video` | `longcat_video` | t2v, i2v (silent, 13.6B; Auto takes it only where it is the one that fits, after the Wan 5B model) | 5 + a multiple of 4, up to 737; 15 fps | MIT |
| `z-image-turbo` | `z_image` | t2i | none (images only) | Apache-2.0 |
| `ltx-2.3-distilled-22b` | `ltx2_22B_distilled`, `ltx2_22B_distilled_gguf_*` | t2v, i2v (clips with sound), t2i | 17 + a multiple of 8, up to 737; 24 fps | LTX-2 Community License Agreement |
| `ltx-2.3-dev-22b` | `ltx2_22B` | t2v, i2v (clips with sound), t2i; the full model with 40 steps and real guidance, slower than Distilled (Auto prefers Distilled until calibration measures both) | 17 + a multiple of 8, up to 737; 24 fps | LTX-2 Community License Agreement |
| `wan-2.2-i2v-14b` | `i2v_2_2` | i2v | 5 + a multiple of 4, up to 737; 16 fps | Apache-2.0 |
| `wan-2.1-fun-inp-14b` | `fun_inp` | i2v with an end image (trained for first and last frame; Auto takes it for plain image-to-video only where it is the one that fits) | 5 + a multiple of 4, up to 737; 16 fps | Apache-2.0 |
| `wan-2.2-t2v-14b` | `t2v_2_2` | t2v, t2i | 5 + a multiple of 4, up to 737; 16 fps | Apache-2.0 |
| `wan-2.2-ti2v-5b` | `ti2v_2_2` | t2v, i2v (silent, smaller and faster; Auto takes it only where it is the one that fits) | 5 + a multiple of 4, up to 737; 24 fps | Apache-2.0 |
| `seedvr2-3b` | none (WanGP's postprocessing upscaler `seedvr2`) | upscale (images and clips, x1 to x4) | the input's | Apache-2.0 |
| `seedvr2-7b` | none (WanGP's postprocessing upscaler `seedvr2_7b`) | upscale (images and clips, x1 to x4; int8, closer to the source on real footage, slower) | the input's | Apache-2.0 |
| `relayvsr` | none (WanGP's postprocessing upscaler `relayvsr`) | upscale (images and clips, x1 to x4; fast, suits sources up to about 540p at x4) | the input's | Apache-2.0 |

[`src/cinewright/registry/README.md`](src/cinewright/registry/README.md) explains the descriptor fields and where the hashes come from.

### Repository layout

| Path | Contents |
| --- | --- |
| `src/cinewright/` | Core: API, router, scheduler, asset store, database, MCP server, launcher |
| `src/cinewright_worker/` | Worker and engine adapters (adapter table in `engines/__init__.py`; `mock`, `wan2gp`) |
| `src/cinewright/registry/` | Model descriptors, shared engine files and the engine pins (`engines.yaml`; WanGP so far) |
| `web/` | Web UI (React, TypeScript, Vite), built into `src/cinewright/web_dist/` |
| `installer/` | NSIS script, icon renderer, pins and notices of the Windows installer |
| `scripts/build.py` | Build script |
| `design/` | Design system: brand book, tokens, components, logos |
| `tests/` | pytest suite |

## Explanation

### Core and workers

The core decides and the workers compute. The core owns the API, the registry, the router, the queue and the asset store. Workers are separate processes that pull jobs from the core (`POST /worker/lease`). Each worker drives one engine through an adapter (`EngineAdapter`), the layer that keeps engines interchangeable: the core never talks to an engine directly. The worker reports progress, uploads its outputs and completes the job. The worker package uses only the Python standard library, so it can run inside an engine's own environment. WanGP, for example, needs Python 3.11, while the core needs Python 3.12.

### Worker supervision

The core keeps one long-running worker on your computer, so WanGP's models stay loaded between jobs. It runs the worker with the engine's own Python, isolated from your Python settings, and from a copy of the worker package in the data directory, never from the core's own packages.

- **Start.** The installed app starts the worker as soon as the WanGP setup is ready: right at start when an earlier start completed the setup, otherwise when the setup or a retry completes. It starts no worker while the setup runs or after it failed.
- **Crashes.** If the worker ends unexpectedly, the core starts it again after a pause that doubles with each quick crash, from 1 second up to 1 minute. Jobs keep running on the new worker. A job that was running when the worker crashed returns to the queue when its lease expires, after two minutes.
- **Stopping.** When the core exits, it stops granting jobs, asks the worker to stop by closing the worker's standard input, and ends the worker after 5 seconds. If the core itself is killed, or ends when you sign out, Windows ends the worker too, because the worker belongs to a job object that dies with the core. On Linux the worker gets a kill signal when the core ends.
- **Network.** The worker's proxy settings point at a closed local port, so engine libraries that honour the standard proxy variables (Python's `urllib` and `requests` among them) cannot reach the internet, while the worker still reaches the core. Code that ignores these variables is not stopped: on Windows this is configuration only, because a per-user installation cannot add firewall rules.
- **Health.** The Hosts view shows the worker's state (starting, ready, busy or failed) and the VRAM it uses. The state comes from the worker's own reports and, while the worker is starting or down, from the core's view of the process.

### Queue order

Every job is `interactive` (the default) or `batch`: the **Priority** field in the Generate view, `priority` in a request to the API or to the MCP `submit` tool. Calibration benchmarks are always `batch`.

- **Interactive first.** A worker takes interactive jobs before batch jobs, each group oldest first.
- **Interruption.** When an interactive job arrives while a batch job runs on the worker it needs, the worker stops the batch job and runs the interactive job. The worker checks for such a request about once a second, so the batch job runs on for up to about one and a half seconds (the default check interval of 1 s plus the 0.5 s engine poll) and then to the end of its current denoising step: with long video steps that is usually only the step that was running, with very short steps (an image model) several more. A batch job still preparing its model (for example waiting for a download) is stopped before WanGP starts it, so WanGP loads no model for it; the interactive job still waits until that preparation ends. WanGP cannot pause a job, so the batch job goes back to the queue (the Queue shows it as queued again) and later starts again from its first step. An interruption does not count as a failed attempt, however often it happens, and an interrupted benchmark records no result for that try.
- **Same model together.** Among batch jobs, those for the model the worker has just used go first, so WanGP need not load another model in between. This never holds up an interactive job, and an older batch job for another model waits for at most four such jobs.
- **Retries.** A job that fails with an error worth retrying, such as a busy engine, waits 10 seconds before its second attempt and 20 seconds before its third, the last. A job whose worker stopped reporting, or whose worker was stopped or restarted while it ran, goes back to the queue at once.

### Routing

For each request, the router checks four things in order. Policy comes first: the data class and the licence's geographic exclusions. Feasibility comes next: capability, a pinned model, limits, a quantization installed on your computer, a registered worker for the engine model, and calibration. The limits come from the model's registry entry, also in `GET /api/v1/capabilities`: resolutions, frames, fps and duration. A clip's frame count must lie on the model's frame grid, `min_frames + n * frames_step`: 17, 25, 33 and so on for LTX-2 2.3 Distilled, 5, 9, 13 and so on for Wan 2.2. The estimate names the nearest valid counts. Text-to-image and image-to-image jobs are checked only against the resolutions: they make one still image, so their frames, fps and duration do not apply (see [Images from video models](#images-from-video-models)). Then come cost (local jobs cost €0.00) and runtime. When several routes remain, the cheapest wins; among equally cheap ones, a model the registry prefers comes first (Z-Image Turbo for text-to-image, as a model made for images), then calibration, runtime and registry order. The estimate lists every decision, so the UI and MCP clients can show why a request cannot run.

A request can name a quality tier, `quality` (`draft`, `balanced`, `best`; default `balanced`), and an aspect ratio, `aspect` (`16:9`, `9:16`, `1:1`, `21:9`). The router takes resolution and steps from the model's tier table in the registry; for an aspect ratio other than the tier's own it picks the model's listed resolution of that shape nearest the tier's size, or refuses with a reason when the model lists none. Explicit `params` win over both; `params.duration_s` without `frames` becomes the nearest frame count on the model's grid at its frame rate. A request that names neither runs as before: `balanced` equals the registry defaults. `POST /api/v1/estimate?tiers=true` (MCP: `estimate` with `tiers`) adds one estimate per tier, and every estimate returns the parameters the job would run with. With `best`, an image or clip ends with an upscale step when an upscaler is installed: the core queues the render and, for each variation, an upscale job (upscaler and factor chosen by the router, the model's default factor) that takes the render as its start input and runs once it succeeded; the response is the upscale job, and both carry `step` (`render`, `upscale`). The render stays in the Library as the upscale's parent. Without an upscaler, or with an explicit resolution, `best` renders alone, and the estimate's reasons say so; upscalers are not calibrated, so the estimate scales the time of the latest upscale of the same kind (image or clip) on this PC by output pixels and frames; before the first one its ETA covers the render only. Provenance records the tier, the aspect ratio and the resolved parameters. `count` (1 to 4) queues one job per variation under a shared `generation_id`, with consecutive seeds from the resolved seed; `GET /api/v1/jobs?generation_id=` lists them and `POST /api/v1/generations/{generation_id}/cancel` cancels those that have not ended. Runtimes of clips are scaled by their frame count against the benchmark's, and the estimate's reasons say so.

When a request does not fit, or a job runs out of video memory, the estimate (`alternatives`) and the job's error (`error.alternatives`) list up to three local ways that do fit, each with its own estimate: a lower quality tier, a clip of about half the frames, another installed model. Each is a JSON merge patch to the request; the web UI runs one with a click.

The Library (`GET /api/v1/assets`) searches prompts (`q`: every word, each as a prefix, accents aside) and filters by media (`image`, `video`, `audio`), maker (`made_by`: `human` or an agent's name), data class and favourites (`PATCH /api/v1/assets/{sha256}` with `{"favourite": true}`); each page carries the whole Library's count and size. Videos get a poster frame (`GET /api/v1/assets/{sha256}/poster`), made with the engine's ffmpeg once the engine is ready, so the grid loads no clips.

### Local only

The core listens on `127.0.0.1` only. A web page in your browser can still send requests to local addresses, so the core also accepts only the `Host` values `127.0.0.1:<port>` and `localhost:<port>`. It rejects foreign `Origin` headers, and it refuses the body types a page can send without a CORS preflight. Workers authenticate with a token per worker, which they get by registering with the core's enrollment token.

### Provenance

Every output asset has a provenance record: prompt, seed, the requested parameters, model, quantization, the model files, engine version, host, client and job. `GET /api/v1/assets/{sha256}/provenance` exports it as sidecar JSON.

- **Parameters** are the request's, with the model's registry defaults filled in where the request left them open: resolution, steps, guidance, and for videos frames and fps. WanGP can still adjust them: LTX-2 2.3 Distilled always runs 8 steps at guidance 1.0. A video's frame count is one the model renders as asked: every video model in the registry has a default frame count, and the router accepts only counts on the model's frame grid. `extra` lists the model-specific settings the worker passed on to the engine unchanged, or is `null` when the worker did not report them. The WanGP worker reports them. It leaves out a setting it does not accept, one the job's own parameters replace, and one WanGP would change for this job, for example `denoising_strength`, which WanGP keeps only with a control image the worker never sends, more guidance phases than the model has, or `guidance_scale` on LTX-2 2.3 Distilled. The worker knows these rules for the registry's models at the pinned WanGP commit. A listed setting reached WanGP as asked; whether the model uses it is up to WanGP.
- **Model files** are the SHA-256 of the quantization's own files plus the shared files the model loads: the text encoder in the variant your computer's worker ran, the VAE and the other engine files.
- Records stored by earlier releases have no parameters (`params` is `null`) and list only the quantization's own files.

### Images from video models

LTX-2 2.3 Distilled and Wan 2.2 Text-to-Video can also make still images. For a text-to-image job on them, the worker switches WanGP to its image mode. WanGP then renders the shortest clip the model can make and keeps its first frame, so the job's frames, fps and duration do not apply: the router does not check them against the model's limits, and provenance records no frames or fps. The image comes back as a JPEG, WanGP's default image format.

A text-to-image job takes no input image. Neither model edits images (image-to-image). LTX-2 is a video model, not an image editor: WanGP's image mode takes an image for it only as a control image, a raw input meant for an IC-LoRA that Cinewright does not install. Tried on real hardware with "the same scene, but in a black suit", it returned a different person, ignored the instruction and added stray ring-shaped artifacts. So neither offers image-to-image, and the WanGP worker refuses an image-to-image job on them.

### Editing images

Qwen Image Edit Plus (2511) 20B (Qwen, Apache-2.0) edits an image by instruction: give it a photo and, as the prompt, what should change and what should stay, for example "the same scene, but in a black suit; keep the face, pose and background". The worker passes the photo to WanGP as the first reference image, the scene the edit keeps. It edits one image per job; inpainting with a mask, several reference images and control images are not offered yet. The model is large (int8 about 20 GB, bf16 about 41 GB, plus a 9 to 17 GB text encoder), so on a 16 GB graphics card WanGP streams part of it from RAM, which is slower.

FLUX.2 Klein 4B (Black Forest Labs, Apache-2.0) makes images from text and edits them the same way. It is small (int8 about 4 GB, bf16 about 8 GB, plus the 4 to 8 GB Qwen3 text encoder it shares with Z-Image) and needs only 4 steps, so it is fast; it keeps faces less reliably than Qwen. Both are offered, and the router picks among the installed ones by calibration and runtime, or you pin one. The 9B Klein models are not offered: their licence forbids commercial use.

### WanGP setup

The installer sets up only Cinewright itself. WanGP comes on the first start, because Cinewright may not redistribute it (see below). The core sets it up in the background:

1. It downloads the source archive of the pinned WanGP commit from GitHub and checks its SHA-256 before it opens it. The commit id inside the archive proves nothing, because anyone could write it there. It then unpacks the archive into the data directory.
2. It downloads a pinned ffmpeg release and puts its checked binaries where WanGP looks for them. Otherwise WanGP would download the newest ffmpeg without any check.
3. It uses the `uv.exe` that the installer installed to download Python 3.11 and create WanGP's own environment. It then installs exactly the packages of the lock, each checked against its SHA-256. uv ignores your own uv and pip settings, and no package comes from any index the lock does not name.
4. It tries the optional SageAttention and Triton wheels, which speed up generation on recent NVIDIA cards. It installs a wheel only if the wheel matches its pinned hash, then runs one attention calculation on the GPU. WanGP uses SageAttention only if that calculation works. Otherwise it uses PyTorch's standard attention (`sdpa`), which works everywhere. If a wheel could not be downloaded, each later start tries it once more before the worker starts; a wheel that did not match its hash is not tried again. If the calculation failed, for example because the NVIDIA driver was older than 580, the first start after a driver update runs it again.
5. Finally, it writes a record of the setup and starts the worker on WanGP. A later start that finds the record and the files downloads and installs nothing else.

During the setup, the core and uv connect to `github.com`, `codeload.github.com`, `release-assets.githubusercontent.com`, `releases.astral.sh`, `files.pythonhosted.org`, `download.pytorch.org`, `download-r2.pytorch.org` (the lock's PyTorch wheels), `aiinfra.pkgs.visualstudio.com` and `*.vsblob.vsassets.io`. WanGP itself needs no internet connection afterwards: it runs offline, and model downloads go through the core (see [Model store](#model-store)). The setup runs on Windows only so far, because the pins cover only 64-bit Windows.

### Model store

The core keeps every model file in one model store, `models/` in the data directory, and tells WanGP to look there first. Installs follow these rules:

- **Checked files.** Every file is pinned by SHA-256 and size in the registry. A download is checked before the file is used; a file that does not match is deleted, and the model is not installed. Weights are safetensors or GGUF files only. Next to them, only non-executable tokenizer and config files (`.json`, `.txt`, `.model`) are allowed.
- **Shared files.** Text encoders, VAEs and the other engine files several models need are kept once. Removing a model removes a shared file only when no other installed model and no queued or running job needs it.
- **Text encoder variant.** Each computer uses one text encoder variant, `int8` or `bf16`, for all models. Until you choose one, Cinewright installs the variant it recommends for your computer: `bf16` only when the GPU memory, the RAM and the free disk hold the bf16 text encoders of the recommended models with room to spare, otherwise `int8`. Switching first checks the free space, then installs the other variant's files, restarts the worker and, once it has registered again, removes the previous variant's files. It is refused while a job runs or a model is being installed, and when the new files do not fit.
- **The worker learns about new models.** WanGP reports its models only when its worker starts, so the core restarts the worker after every install, removal and switch. If a job is running, the restart waits until the job ended.
- **Each job runs its own quantization.** WanGP would otherwise load its default quantization (`int8`). The worker tells WanGP for each job which quantization to load, and first checks that its files are installed, because WanGP would otherwise try to download a missing file.
- **Licence.** Models whose licence excludes your country (`country` in the settings) are not offered and cannot be installed.
- **Sizes.** The Models view shows each installed model's size with the shared files it uses, and the store's total, which counts every shared file once. So the models' sizes can add up to more than the total. On a card, **installed** marks that size; before the install, **model files** is the size of the model's own files, without the shared files it may still need. Free disk space is measured each time the view loads the model list, and every 30 seconds while a download runs.
- **Free space and quota.** Before anything is downloaded, the core checks the free space of the drive that holds the model store, counting what installs that are still running will download; if the model does not fit, the install stops with the amount that is missing. With a storage quota set (`model_store_quota_gb`), the models used least recently make room, never one that a queued or running job needs. They are removed only after the new model is installed, so a failed or cancelled download leaves every installed model in place. If the drive has room for the new model only after removing them, the install is refused with the models it would remove and their sizes, and nothing is removed until you confirm. `GET /api/v1/models` names the models the quota removed last (`store.last_eviction`) until Cinewright restarts.
- **Download hosts.** Model files come only over HTTPS from `huggingface.co` and the download host it forwards to, `us.aws.cdn.hf.co` (later also `civitai.com`).

### Why WanGP is not bundled

WanGP is source-available under the WanGP Community License 2.0, and Cinewright never redistributes it. The WanGP setup downloads a pinned commit from WanGP's official repository.

[ARCHITECTURE.md](ARCHITECTURE.md) records the components, data flows, boundaries and current decisions.

## WanGP notice

Cinewright uses WanGP (Wan2GP) by deepbeepmeep as its first generation engine. WanGP is source-available under the WanGP Community License 2.0 and is downloaded from its official repository during setup; it is not part of Cinewright.

Licence: <https://github.com/deepbeepmeep/Wan2GP/blob/main/LICENSE.txt>

## Licence

Cinewright is licensed under the [MIT License](LICENSE). [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) lists the third-party software Cinewright uses and bundles.
