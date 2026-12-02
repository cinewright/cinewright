# Changelog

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
