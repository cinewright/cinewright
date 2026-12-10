# Changelog

## [0.6.0](https://github.com/cinewright/cinewright/compare/v0.5.0...v0.6.0) (2026-12-10)


### Features

* let Auto take the end-frame model that passed the visual QA and mark the others experimental ([#251](https://github.com/cinewright/cinewright/issues/251)) ([3b7d654](https://github.com/cinewright/cinewright/commit/3b7d6542a8dfc9c5ed623106e5827f27e93c6e4c))
* offer Wan 2.1 Fun InP 14B, trained for first and last frame ([#243](https://github.com/cinewright/cinewright/issues/243)) ([86c3456](https://github.com/cinewright/cinewright/commit/86c3456cb4717d07a5e00c5a4e802eee1848ae45))
* offer Wan2.2 Fun InP 14B as an experimental end-frame model, defined on Wan2GP's i2v_2_2 architecture ([#256](https://github.com/cinewright/cinewright/issues/256)) ([b5497ae](https://github.com/cinewright/cinewright/commit/b5497ae928ff71e2d2b0fed7576e759490daae68))
* **web:** show timestamps in readable local time ([#258](https://github.com/cinewright/cinewright/issues/258)) ([86f2ea3](https://github.com/cinewright/cinewright/commit/86f2ea33f8f7c888d660c4d9f2cabbdffd319c4e))


### Bug Fixes

* **web:** keep Library card badges inside the card ([#257](https://github.com/cinewright/cinewright/issues/257)) ([8b42305](https://github.com/cinewright/cinewright/commit/8b423052e75ee6d6fee46249adce6a85d7bc408a))
* **web:** share one event stream across browser tabs ([#254](https://github.com/cinewright/cinewright/issues/254)) ([fbba8c6](https://github.com/cinewright/cinewright/commit/fbba8c61dcf0594ca8a298d011465011e7df79fa))

## [0.5.0](https://github.com/cinewright/cinewright/compare/v0.4.0...v0.5.0) (2026-12-06)


### Features

* add cast entries with reference images and consent ([#191](https://github.com/cinewright/cinewright/issues/191)) ([95a972d](https://github.com/cinewright/cinewright/commit/95a972d2ce373af5cb99c633e03358fe3b7796c0))
* add simple apps and the Apps view ([#201](https://github.com/cinewright/cinewright/issues/201)) ([779bb0c](https://github.com/cinewright/cinewright/commit/779bb0c3f1825518ee5b05d47ba588c9e085e0d8))
* ask for sound with a clip and route to models that make it ([#179](https://github.com/cinewright/cinewright/issues/179)) ([c7d38c1](https://github.com/cinewright/cinewright/commit/c7d38c15b4f2dbd0d0821651d534b9db281307af))
* compare, drag in and rate a cast member's photos for likeness ([#221](https://github.com/cinewright/cinewright/issues/221)) ([a930c1e](https://github.com/cinewright/cinewright/commit/a930c1e17a5b11cc5cb989b0a1be07d7affc688b))
* count model switches in estimates and bundle jobs by the model the engine holds ([#173](https://github.com/cinewright/cinewright/issues/173)) ([7134efc](https://github.com/cinewright/cinewright/commit/7134efc61f299dd7e379e9bed849015ec6963a1f))
* curate a cast member's reference photos and take shots over as references ([#217](https://github.com/cinewright/cinewright/issues/217)) ([1d6fe97](https://github.com/cinewright/cinewright/commit/1d6fe9740921627b52279b9286db256753306285))
* end an image-to-video clip on an end frame ([#181](https://github.com/cinewright/cinewright/issues/181)) ([eec8cbe](https://github.com/cinewright/cinewright/commit/eec8cbe3f59dfc8a269fee505e45e75dbb6cba30))
* end quality tier best with an upscale step where an upscaler is installed ([#205](https://github.com/cinewright/cinewright/issues/205)) ([57754f4](https://github.com/cinewright/cinewright/commit/57754f49839698222d26d9b4b5c4a20a8f3c94a7))
* enlarge the Library's preview of an image or clip in a lightbox ([#215](https://github.com/cinewright/cinewright/issues/215)) ([eb34494](https://github.com/cinewright/cinewright/commit/eb3449493f7a9813713e23a6f1c77d0632dedee6))
* extend a clip from its last frame ([#190](https://github.com/cinewright/cinewright/issues/190)) ([baca56e](https://github.com/cinewright/cinewright/commit/baca56e3bf70cd4db9bb98be974596580dcc1762))
* guide a cast member from one photo to a trained LoRA ([#218](https://github.com/cinewright/cinewright/issues/218)) ([ffe0920](https://github.com/cinewright/cinewright/commit/ffe0920e76284ccdcf7aab4757d887b6ddd6927d))
* hand a host's GPU to one engine process at a time ([#174](https://github.com/cinewright/cinewright/issues/174)) ([fd8b43f](https://github.com/cinewright/cinewright/commit/fd8b43fd5da7ab4f46d9394b6ecac55f89521924))
* install hash-pinned LoRAs and apply them to jobs ([#171](https://github.com/cinewright/cinewright/issues/171)) ([0f78ff2](https://github.com/cinewright/cinewright/commit/0f78ff2bfd69cbeced9a1b978813659a26a878dc))
* install llama.cpp as a local engine for image understanding (quality loop, part 2a) ([#206](https://github.com/cinewright/cinewright/issues/206)) ([d78b745](https://github.com/cinewright/cinewright/commit/d78b745ffb513fb5a37526637e0ce89a87154ff1))
* keep the best of several candidates scored on the worker (quality loop, part 1) ([#193](https://github.com/cinewright/cinewright/issues/193)) ([7e0e0ab](https://github.com/cinewright/cinewright/commit/7e0e0ab3b2641b2b6852f9d47bdcae12c26480f1))
* let models bind any pinned engine and build worker adapters from a table ([#194](https://github.com/cinewright/cinewright/issues/194)) ([5272e20](https://github.com/cinewright/cinewright/commit/5272e20a6beea590fd38558d3670640d6edd0dd9))
* link Cast and Library both ways and start a cast member from a Library item ([#216](https://github.com/cinewright/cinewright/issues/216)) ([32f6334](https://github.com/cinewright/cinewright/commit/32f6334eea5c8d2509a79519d70218ab294815d9))
* offer FLUX.2 Klein 4B for fast images and edits ([#195](https://github.com/cinewright/cinewright/issues/195)) ([71abf46](https://github.com/cinewright/cinewright/commit/71abf46cceea229c01a81b228996ca76bd959225))
* offer LongCat Video for silent clips ([#186](https://github.com/cinewright/cinewright/issues/186)) ([c612e2b](https://github.com/cinewright/cinewright/commit/c612e2bbed473694346ef93b86ecf48b8fe97684))
* offer Qwen Image Edit Plus (2511) for editing images by instruction ([#192](https://github.com/cinewright/cinewright/issues/192)) ([972f562](https://github.com/cinewright/cinewright/commit/972f5621160099c9b16910dfb5982508d8546e70))
* offer RelayVSR for fast upscaling ([#198](https://github.com/cinewright/cinewright/issues/198)) ([53cf382](https://github.com/cinewright/cinewright/commit/53cf38206324b580559fa251fb9266d534c55504))
* offer SeedVR2 7B for upscaling ([#197](https://github.com/cinewright/cinewright/issues/197)) ([18ba561](https://github.com/cinewright/cinewright/commit/18ba561c50346bba9ab045364ef78496d9b73ae7))
* offer upscaling with SeedVR2 3B ([#196](https://github.com/cinewright/cinewright/issues/196)) ([92430cd](https://github.com/cinewright/cinewright/commit/92430cdc59cf055605428b91a5aaf7c2b5a63230))
* offer Wan 2.2 TI2V 5B for silent clips and smaller GPUs ([#184](https://github.com/cinewright/cinewright/issues/184)) ([fdd2593](https://github.com/cinewright/cinewright/commit/fdd259320ebcad198ed8e22ae58e989c0548429d))
* offer Wan 2.2 VACE 14B for clips that keep a cast entry's look ([#200](https://github.com/cinewright/cinewright/issues/200)) ([6581f40](https://github.com/cinewright/cinewright/commit/6581f408c698623c731e8168fd320de946ca6060))
* read declarative recipe files and list them ([#175](https://github.com/cinewright/cinewright/issues/175)) ([1d6aab8](https://github.com/cinewright/cinewright/commit/1d6aab808941524b5c890e9e405793b082c000eb))
* recommend a description for cast entries and warn when a reference model gets one without ([#209](https://github.com/cinewright/cinewright/issues/209)) ([6a808b6](https://github.com/cinewright/cinewright/commit/6a808b65ac903e5f3fed1d269ed912cebf107f1b))
* refresh the video memory bar while a job runs ([#178](https://github.com/cinewright/cinewright/issues/178)) ([cc09e5b](https://github.com/cinewright/cinewright/commit/cc09e5b02baa01bff6bb3651360269afea3c669b))
* run recipes step by step through POST /jobs and MCP submit ([#176](https://github.com/cinewright/cinewright/issues/176)) ([5b9d85d](https://github.com/cinewright/cinewright/commit/5b9d85db7ceb0170fa0b1185eb883722087910aa))
* run several local engines, give the core its own ffmpeg and reach engines from the model store through hooks ([#202](https://github.com/cinewright/cinewright/issues/202)) ([0a78856](https://github.com/cinewright/cinewright/commit/0a78856650042e3112865b14a52a3b391acba3a8))
* score quality-loop candidates with Qwen3.5 through llama.cpp (quality loop, part 2b) ([#208](https://github.com/cinewright/cinewright/issues/208)) ([29995f3](https://github.com/cinewright/cinewright/commit/29995f3ebed99779a59797267c7587f248b4298d))
* show presets as tiles and import or export recipe files ([#177](https://github.com/cinewright/cinewright/issues/177)) ([6ab89c3](https://github.com/cinewright/cinewright/commit/6ab89c3f1e53eece6858258be3f2dcb0783b6439))
* train a LoRA for a cast entry and apply it in later jobs ([#207](https://github.com/cinewright/cinewright/issues/207)) ([b6fa156](https://github.com/cinewright/cinewright/commit/b6fa156da7c90b79d1b996fca6cb702ccb275dd9))
* train cast LoRAs with musubi-tuner as a local engine (LoRA training, part 2) ([#213](https://github.com/cinewright/cinewright/issues/213)) ([a36dd73](https://github.com/cinewright/cinewright/commit/a36dd7364275d452ea22f8f4d5aa20390fd7df01))


### Bug Fixes

* keep a worker of an earlier start out of routing, prune old worker rows and store best's measured upscale time on its job ([#212](https://github.com/cinewright/cinewright/issues/212)) ([0ef9cf6](https://github.com/cinewright/cinewright/commit/0ef9cf6ac2326cc6ccc97e4eab7ef0a36f7a5acf))
* keep opentelemetry-api below 1.46 so FastAPI requests work ([#187](https://github.com/cinewright/cinewright/issues/187)) ([e91a46c](https://github.com/cinewright/cinewright/commit/e91a46c46ba553bc31dbc940b8a62d98c9bd9ef8))
* load LongCat Video with the engine's int8 precision rule so clips have no coloured dots ([#199](https://github.com/cinewright/cinewright/issues/199)) ([449f7d9](https://github.com/cinewright/cinewright/commit/449f7d9bbe949566207456b67c6d637f7dcdec2e))
* make Crane up look down on its subject ([#180](https://github.com/cinewright/cinewright/issues/180)) ([73c0180](https://github.com/cinewright/cinewright/commit/73c0180358962fa62b403d20f90db8639f287ad7))
* record the size an image or clip was made at in its provenance ([#204](https://github.com/cinewright/cinewright/issues/204)) ([9421c6f](https://github.com/cinewright/cinewright/commit/9421c6fbe2633a251ec4a420c63ce1ceb6d68f7e))
* record whether a clip has sound in its provenance ([#182](https://github.com/cinewright/cinewright/issues/182)) ([bba2c58](https://github.com/cinewright/cinewright/commit/bba2c589281aa3ceeb6cd680028585f2e222190a))
* resume a stalled download on a new connection instead of hanging ([#188](https://github.com/cinewright/cinewright/issues/188)) ([8f5cede](https://github.com/cinewright/cinewright/commit/8f5cede7b93961436bb4d0180b96e79862858f2c))
* run Wan2GP with PyTorch's VRAM allocator so LongCat keeps the GPU busy ([#189](https://github.com/cinewright/cinewright/issues/189)) ([bd9374c](https://github.com/cinewright/cinewright/commit/bd9374c8c695734f09d7ee46a4e88c62ea60b44e))
* send a job's whole prompt to Wan2GP as one generation so cast jobs run ([#203](https://github.com/cinewright/cinewright/issues/203)) ([1160093](https://github.com/cinewright/cinewright/commit/11600931bf08cd55f392583bddca95a43d98bd54))
* show an upscale's factor in the Library and say that best's upscale waits for its render ([#210](https://github.com/cinewright/cinewright/issues/210)) ([688d01c](https://github.com/cinewright/cinewright/commit/688d01c70d16bbf5f105b12072f17fb2660e6a7e))
* turn a duration into frames, read a busy worker's model from its job and estimate best's upscale time ([#211](https://github.com/cinewright/cinewright/issues/211)) ([19f0575](https://github.com/cinewright/cinewright/commit/19f0575d05447778724546ff45b5c24e12b50ccf))

## [0.4.0](https://github.com/cinewright/cinewright/compare/v0.3.0...v0.4.0) (2026-12-02)


### ⚠ BREAKING CHANGES

* name the role of each job input ([#159](https://github.com/cinewright/cinewright/issues/159))

### Features

* asset lineage with input roles, Remix and Animate ([#161](https://github.com/cinewright/cinewright/issues/161)) ([42e5b91](https://github.com/cinewright/cinewright/commit/42e5b91962ce80d8fa0fdf9a5493d1d5095f9981))
* calibrate every quality tier and report peak VRAM and status in estimates ([#156](https://github.com/cinewright/cinewright/issues/156)) ([5a79108](https://github.com/cinewright/cinewright/commit/5a7910835adcd816af4ec463584867f5e9cacc21))
* calibrate installed models on the local GPU ([#130](https://github.com/cinewright/cinewright/issues/130)) ([4a694d1](https://github.com/cinewright/cinewright/commit/4a694d1d0b12a445a7c6ed4f26564b83087d91d3))
* check for verified updates and start their setup from Settings ([#169](https://github.com/cinewright/cinewright/issues/169)) ([0a5b114](https://github.com/cinewright/cinewright/commit/0a5b114ed1baede4b9dbfb40bb4fbd38e8885b97))
* check the GPU driver against the engine pin and guide the user ([#128](https://github.com/cinewright/cinewright/issues/128)) ([93b7445](https://github.com/cinewright/cinewright/commit/93b7445971100936ed049328b2b068581f6d4412))
* content-first web UI shell and navigation ([#165](https://github.com/cinewright/cinewright/issues/165)) ([6c4d30e](https://github.com/cinewright/cinewright/commit/6c4d30e22a13808885f0814579a847e8175002b2))
* Create workspace with media switch, quality tiers, aspect, length and variations ([#166](https://github.com/cinewright/cinewright/issues/166)) ([2aad6b3](https://github.com/cinewright/cinewright/commit/2aad6b3220c25dd01251cdf933ce3aa0063d709d))
* Home with prompt composer, start points and recent work ([#167](https://github.com/cinewright/cinewright/issues/167)) ([5169a81](https://github.com/cinewright/cinewright/commit/5169a810932f2fc08232ea7615bd6f0ce6d888f8))
* Library index with search, filters, favourites, totals and poster frames ([#163](https://github.com/cinewright/cinewright/issues/163)) ([19563cb](https://github.com/cinewright/cinewright/commit/19563cbaaf238325afab137aa35b433085c05c7f))
* name the role of each job input ([#159](https://github.com/cinewright/cinewright/issues/159)) ([8544273](https://github.com/cinewright/cinewright/commit/8544273f98fb78c017e4f989f338240fd699f6e6))
* offer local alternatives for infeasible requests and out-of-memory failures ([#162](https://github.com/cinewright/cinewright/issues/162)) ([04cab72](https://github.com/cinewright/cinewright/commit/04cab72a91a4051bdc9f4454a9c3622a91e08720))
* preempt batch jobs for interactive ones, bundle by model and back off retries ([#164](https://github.com/cinewright/cinewright/issues/164)) ([7356bcd](https://github.com/cinewright/cinewright/commit/7356bcd822dd84f954e9e322d830ae969548927b))
* quality tiers and aspect ratio in the job request ([#158](https://github.com/cinewright/cinewright/issues/158)) ([eb50ff6](https://github.com/cinewright/cinewright/commit/eb50ff6c8a9ab8229e241e6091a7735c92a3860c))
* recommend models for this PC and install them from Setup ([#168](https://github.com/cinewright/cinewright/issues/168)) ([f3beb20](https://github.com/cinewright/cinewright/commit/f3beb20858a09ce14e8d28984c0f7c7f596e3370))
* require agent tokens on /mcp with per-agent quotas and budgets ([#129](https://github.com/cinewright/cinewright/issues/129)) ([c6c3b73](https://github.com/cinewright/cinewright/commit/c6c3b737042cf1527d6fd0857d18df09b02266ae))
* variations as a generation group ([#160](https://github.com/cinewright/cinewright/issues/160)) ([7175326](https://github.com/cinewright/cinewright/commit/71753267d457a578c0d147a824c1bf26a08291d7))


### Bug Fixes

* raise GitPython in the engine lock to 3.2.1 ([#126](https://github.com/cinewright/cinewright/issues/126)) ([8793c9d](https://github.com/cinewright/cinewright/commit/8793c9dcba560d48606438ffbe8f29bea8aa6c37))

## [0.3.0](https://github.com/cinewright/cinewright/compare/v0.2.0...v0.3.0) (2026-12-01)


### Features

* MCP input images and previews for agents ([#120](https://github.com/cinewright/cinewright/issues/120)) ([ad221a4](https://github.com/cinewright/cinewright/commit/ad221a4451785b3afcf27cb883f8bb0ed70fc269))
* quit Cinewright from the web UI, and let setup and the uninstaller quit it ([#119](https://github.com/cinewright/cinewright/issues/119)) ([be5c193](https://github.com/cinewright/cinewright/commit/be5c1936c7d1e86f9019f19d2b46f7fce2c91a5e))


### Bug Fixes

* copy the bare hash that the API accepts, without the sha256: prefix ([#116](https://github.com/cinewright/cinewright/issues/116)) ([d6617a4](https://github.com/cinewright/cinewright/commit/d6617a44f35cf11e305dc1c5cf994c1ca2c8bc1f))
* drop the release-candidate wording from the Settings view ([#121](https://github.com/cinewright/cinewright/issues/121)) ([6ac5f6b](https://github.com/cinewright/cinewright/commit/6ac5f6b89dd202358efd90a90f282cabe78e0575))

## [0.2.0](https://github.com/cinewright/cinewright/compare/v0.1.0...v0.2.0) (2026-11-26)


### Features

* add a copy icon next to every shortened hash and id ([#114](https://github.com/cinewright/cinewright/issues/114)) ([78ef6a5](https://github.com/cinewright/cinewright/commit/78ef6a5651a3176b60b3656ced0593f635ee83ac))
* complete the Wan2GP generation path for installed quantizations and still images ([#88](https://github.com/cinewright/cinewright/issues/88)) ([dee9791](https://github.com/cinewright/cinewright/commit/dee979132ae09466d1f4ac092eb6b97c5c6759a9))
* create images and clips in the Generate view and open them in the Library ([#89](https://github.com/cinewright/cinewright/issues/89)) ([f219e0a](https://github.com/cinewright/cinewright/commit/f219e0a80cdc0f4885d52ffcf2147c2c962704e8))
* delete images and clips from the Library ([#115](https://github.com/cinewright/cinewright/issues/115)) ([b3e082e](https://github.com/cinewright/cinewright/commit/b3e082e87327a9098a2f5884f603593d434e7351))
* install and remove models from the Models view with hash-checked downloads ([#86](https://github.com/cinewright/cinewright/issues/86)) ([35458d7](https://github.com/cinewright/cinewright/commit/35458d7dca4b7e75887cfef3fa2e9c37c2271907))


### Bug Fixes

* remove models for the quota only after the new install registered ([#105](https://github.com/cinewright/cinewright/issues/105)) ([67bcb30](https://github.com/cinewright/cinewright/commit/67bcb3038acbe1f28fdcd7b092fae38d936e7b9e))
* show the finished result in the Job panel instead of the last preview frame ([#113](https://github.com/cinewright/cinewright/issues/113)) ([ad3cc2e](https://github.com/cinewright/cinewright/commit/ad3cc2e2e646297a9c2a03f1c391a8aadfbf779d))
* stop a running Cinewright from the installation folder before installing or starting another version ([#112](https://github.com/cinewright/cinewright/issues/112)) ([8215575](https://github.com/cinewright/cinewright/commit/8215575f9c1d24430ed169dd23d0ae1c2bd13092))
* stop offering image-to-image on LTX-2 2.3, which cannot edit images ([#111](https://github.com/cinewright/cinewright/issues/111)) ([38c3aa9](https://github.com/cinewright/cinewright/commit/38c3aa9adfa06fbedc6c47ee5baf94d6cb5793b9))

## [0.1.0](https://github.com/cinewright/cinewright/compare/v0.0.4...v0.1.0) (2026-11-25)


### Features

* provision the Wan2GP engine on first start ([#81](https://github.com/cinewright/cinewright/issues/81)) ([df3093f](https://github.com/cinewright/cinewright/commit/df3093f772aefe2cbf87320afe54b254643a01ff))

## [0.0.4](https://github.com/cinewright/cinewright/compare/v0.0.3...v0.0.4) (2026-11-25)


### Bug Fixes

* keep per-job output records so identical outputs keep each job's provenance ([#78](https://github.com/cinewright/cinewright/issues/78)) ([73da90c](https://github.com/cinewright/cinewright/commit/73da90ca3e1d62f9170b82dd638c0657a182da7f)), closes [#38](https://github.com/cinewright/cinewright/issues/38)

## [0.0.3](https://github.com/cinewright/cinewright/compare/v0.0.2...v0.0.3) (2026-11-24)


### Bug Fixes

* send the SSE keepalive and keep only the latest preview per job ([#72](https://github.com/cinewright/cinewright/issues/72)) ([c37d75c](https://github.com/cinewright/cinewright/commit/c37d75c6fef213a106c548c4455591983006503c))

## [0.0.2](https://github.com/cinewright/cinewright/compare/v0.0.1...v0.0.2) (2026-11-24)


### Performance

* stream uploads to disk instead of buffering them in memory ([#57](https://github.com/cinewright/cinewright/issues/57)) ([5f1227a](https://github.com/cinewright/cinewright/commit/5f1227ae91e81f822ef33e4f921ed6edc6f18abe))

## 0.0.1 (2026-11-24)


### Bug Fixes

* **security:** resolve the first SAST findings and pin governance to d9b120f ([#29](https://github.com/cinewright/cinewright/issues/29)) ([422460a](https://github.com/cinewright/cinewright/commit/422460a9803553fd85c3a8d9d298e2084b2a957f))
