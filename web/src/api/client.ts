// Typed client for the internal API. Paths are checked against the generated contract
// (schema.d.ts from openapi.json); errors arrive as RFC 9457 problems and surface as ApiError.

import type { components, paths } from './schema';

export type Schemas = components['schemas'];
export type ApiPath = keyof paths;

export type Agent = Schemas['Agent'];
export type AgentCreate = Schemas['AgentCreate'];
export type AgentCreated = Schemas['AgentCreated'];
export type Asset = Schemas['Asset'];
export type CalibrationResult = Schemas['CalibrationResult'];
export type CalibrationRun = Schemas['CalibrationRun'];
export type CalibrationStatus = Schemas['CalibrationStatus'];
export type Capability = Schemas['Capability'];
export type CapabilityEntry = Schemas['CapabilityEntry'];
export type CastCreate = Schemas['CastCreate'];
export type CastKind = Schemas['CastKind'];
export type CastSummary = Schemas['CastSummary'];
export type CastLora = Schemas['CastLora'];
export type CastPatch = Schemas['CastPatch'];
export type DataClass = Schemas['DataClass'];
export type EngineInfo = Schemas['EngineInfo'];
export type Estimate = Schemas['Estimate'];
export type HardwareProfile = Schemas['HardwareProfile'];
export type Host = Schemas['Host'];
export type HostPatch = Schemas['HostPatch'];
export type HostRecommendation = Schemas['HostRecommendation'];
export type InstallRefusal = Schemas['InstallRefusal'];
export type Job = Schemas['Job'];
export type JobError = Schemas['JobError'];
export type Alternative = Schemas['Alternative'];
export type JobRequest = Schemas['JobRequest'];
export type JobState = Schemas['JobState'];
export type Limits = Schemas['Limits'];
export type ModelStoreUsage = Schemas['ModelStoreUsage'];
export type ModelSummary = Schemas['ModelSummary'];
export type PresetSummary = Schemas['PresetSummary'];
export type AppSummary = Schemas['AppSummary'];
export type Priority = Schemas['Priority'];
export type Progress = Schemas['Progress'];
export type Provenance = Schemas['Provenance'];
export type ProvenanceParent = Schemas['ProvenanceParent'];
export type InputRole = Schemas['InputRole'];
export type QuotaEviction = Schemas['QuotaEviction'];
export type Settings = Schemas['Settings'];
export type SettingsPatch = Schemas['SettingsPatch'];
export type WorkerHealth = Schemas['WorkerHealth'];

// The SSE payloads of GET /events, as openapi.json describes the text/event-stream response: a job event
// (`state|progress|preview|log`, with an id unless it is a preview) or a system event (`engine|model`, no id).
export type EventKind = Schemas['EventKind'];
export type JobEvent = Schemas['JobEvent'];
export type SystemEventKind = Schemas['SystemEventKind'];
export type ModelInstall = Schemas['ModelInstall'];
export type SystemEvent = Schemas['SystemEvent'];

type Problem = Schemas['Problem'] & Record<string, unknown>;

export class ApiError extends Error {
  readonly status: number;
  readonly type: string;
  readonly title: string;
  readonly detail: string | null;
  /** The full problem body, including extensions such as `reasons` or `errors`. */
  readonly problem: Problem | null;

  constructor(status: number, title: string, detail: string | null, type = 'about:blank', problem: Problem | null = null) {
    super(detail ?? title);
    this.name = 'ApiError';
    this.status = status;
    this.title = title;
    this.detail = detail;
    this.type = type;
    this.problem = problem;
  }

  /** The stable `code` of a refusal, e.g. `eviction_needed` or `not_enough_space`, or null. */
  get code(): string | null {
    const code = this.problem?.code;
    return typeof code === 'string' ? code : null;
  }

  /** Router findings attached to an infeasible problem (409). */
  get reasons(): string[] {
    const reasons = this.problem?.reasons;
    return Array.isArray(reasons) ? reasons.map(String) : [];
  }

  get infeasible(): boolean {
    return this.type === 'urn:cinewright:problem:infeasible';
  }
}

export const NOT_RUNNING = 'Cinewright is not responding. Requests fail until the core runs again.';

/** Human-readable message for any thrown value. */
export function errorMessage(error: unknown): string {
  if (error instanceof ApiError) return error.detail ?? error.title;
  if (error instanceof Error) return error.message;
  return String(error);
}

export function isAbort(error: unknown): boolean {
  return error instanceof DOMException && error.name === 'AbortError';
}

function isQuotaEviction(value: unknown): value is QuotaEviction {
  if (typeof value !== 'object' || value === null) return false;
  const { model_id, quant, name, size_bytes } = value as Record<string, unknown>;
  return typeof model_id === 'string' && typeof quant === 'string' && typeof name === 'string' && typeof size_bytes === 'number';
}

/**
 * The removals an install refused with `eviction_needed` (409) asks to confirm, or null for any other error. Send the
 * install again with these as `evict` to remove them first.
 */
export function evictionNeeded(error: unknown): { evictions: QuotaEviction[]; freesBytes: number } | null {
  if (!(error instanceof ApiError) || error.status !== 409 || error.code !== 'eviction_needed' || !error.problem) return null;
  // The contract's field names; the body is still checked, since it arrives unchecked.
  const { evictions, frees_bytes: freesBytes } = error.problem as InstallRefusal;
  if (!Array.isArray(evictions) || evictions.length === 0 || !evictions.every(isQuotaEviction)) return null;
  if (typeof freesBytes !== 'number') return null;
  return { evictions, freesBytes };
}

/** A query parameter: one value, a value per repetition (`?evict=a&evict=b`), or left out when undefined. */
export type QueryValue = string | readonly string[] | undefined;

/** Substitute `{name}` segments of a contract path. */
export function apiUrl(path: ApiPath, params: Record<string, string> = {}, query: Record<string, QueryValue> = {}): string {
  const filled = path.replace(/\{(\w+)\}/g, (_, name: string) => {
    const value = params[name];
    if (value === undefined) throw new Error(`Missing path parameter ${name} for ${path}`);
    return encodeURIComponent(value);
  });
  const search = new URLSearchParams();
  for (const [key, value] of Object.entries(query)) {
    if (typeof value === 'string') search.append(key, value);
    else for (const item of value ?? []) search.append(key, item);
  }
  const qs = search.toString();
  return qs ? `${filled}?${qs}` : filled;
}

interface RequestOptions {
  params?: Record<string, string>;
  query?: Record<string, QueryValue>;
  /** Sent as JSON. */
  body?: unknown;
  /** Sent as the raw body, with `mediaType` as its Content-Type (uploads; the core refuses multipart). */
  file?: { data: Blob; mediaType: string };
  signal?: AbortSignal;
}

async function toApiError(response: Response): Promise<ApiError> {
  const type = response.headers.get('content-type') ?? '';
  if (type.includes('json')) {
    try {
      const body = (await response.json()) as Problem;
      return new ApiError(response.status, body.title ?? response.statusText, body.detail ?? null, body.type ?? 'about:blank', body);
    } catch {
      // fall through to the status line
    }
  }
  return new ApiError(response.status, response.statusText || `HTTP ${response.status}`, null);
}

async function request<T>(method: string, path: ApiPath, options: RequestOptions = {}): Promise<T> {
  const headers: Record<string, string> = { Accept: 'application/json' };
  let body: string | Blob | undefined;
  if (options.file !== undefined) {
    headers['Content-Type'] = options.file.mediaType;
    body = options.file.data;
  } else if (options.body !== undefined) {
    headers['Content-Type'] = 'application/json';
    body = JSON.stringify(options.body);
  }
  let response: Response;
  try {
    response = await fetch(apiUrl(path, options.params, options.query), { method, headers, body, signal: options.signal });
  } catch (error) {
    if (isAbort(error)) throw error;
    throw new ApiError(0, 'Not responding', NOT_RUNNING);
  }
  if (!response.ok) throw await toApiError(response);
  if (response.status === 204 || response.headers.get('content-length') === '0') return undefined as T;
  // A 202 without a body (installModel, updateHost) may come without a content-length.
  const text = await response.text();
  return (text ? JSON.parse(text) : undefined) as T;
}

/** Image types an input upload may have: the image types of the core's allow-list (UPLOAD_MEDIA_TYPES in api/deps.py). */
export const UPLOAD_IMAGE_TYPES: readonly string[] = ['image/png', 'image/jpeg', 'image/webp'];
const IMAGE_FORMATS = 'PNG, JPEG or WebP';

/** Clip types an input upload may have (an app that upscales a clip, #150): the video types of the core's allow-list. */
export const UPLOAD_CLIP_TYPES: readonly string[] = ['video/mp4', 'video/webm'];
const CLIP_FORMATS = 'an MP4 or WebM clip';

/**
 * Why `file` is not uploaded as an image (or, with `clips`, as an image or a clip), or null. Browsers leave `File.type`
 * empty for a type they do not know.
 */
export function imageTypeProblem(file: File, clips = false): string | null {
  const wanted = clips ? `a ${IMAGE_FORMATS} image or ${CLIP_FORMATS}` : `a ${IMAGE_FORMATS} image`;
  const allowed = clips ? [...UPLOAD_IMAGE_TYPES, ...UPLOAD_CLIP_TYPES] : UPLOAD_IMAGE_TYPES;
  if (!file.type) return `${file.name} has no known ${clips ? 'media' : 'image'} type, so it is not uploaded; choose ${wanted}.`;
  if (!allowed.includes(file.type)) return `${file.name} is ${file.type}, so it is not uploaded; choose ${wanted}.`;
  return null;
}

/** Readable refusals of an upload. The core itself answers 422 with a detail of its own (type, size, empty body). */
function uploadError(error: unknown): unknown {
  if (!(error instanceof ApiError)) return error;
  if (error.status === 413) return new ApiError(413, 'Too large', 'The image is too large for the core, so it was not uploaded.', error.type, error.problem);
  if (error.status === 415)
    return new ApiError(415, 'Unsupported media type', `The core refused the file type, so the image was not uploaded; choose a ${IMAGE_FORMATS} image.`, error.type, error.problem);
  return error;
}

const PAGE = '50';

export const api = {
  system: (signal?: AbortSignal) => request<Schemas['SystemInfo']>('GET', '/api/v1/system', { signal }),
  /** Quit Cinewright: running jobs return to the queue; the core answers (202), then stops. */
  shutdown: () => request<Schemas['ShutdownStarted']>('POST', '/api/v1/system/shutdown', { body: {} }),
  /** Start the verified update's setup wizard (#9); the core checks the installer's SHA-256 again first. */
  installUpdate: () => request<Schemas['UpdateInstallStarted']>('POST', '/api/v1/system/update/install', { body: {} }),
  provisionEngine: (engineId: string) =>
    request<EngineInfo>('POST', '/api/v1/engines/{engine_id}/provision', { params: { engine_id: engineId } }),
  licenses: (signal?: AbortSignal) => request<Schemas['LicenseNotices']>('GET', '/api/v1/licenses', { signal }),
  settings: (signal?: AbortSignal) => request<Settings>('GET', '/api/v1/settings', { signal }),
  updateSettings: (patch: SettingsPatch) => request<Settings>('PATCH', '/api/v1/settings', { body: patch }),

  agents: (signal?: AbortSignal) => request<Schemas['AgentList']>('GET', '/api/v1/agents', { signal }),
  /** The answer holds the plaintext token once; the core keeps only its hash. 409 for a name with an active token. */
  createAgent: (spec: AgentCreate) => request<AgentCreated>('POST', '/api/v1/agents', { body: spec }),
  revokeAgent: (agentId: string) => request<Agent>('POST', '/api/v1/agents/{agent_id}/revoke', { params: { agent_id: agentId } }),

  hardware: (signal?: AbortSignal) => request<HardwareProfile>('GET', '/api/v1/hardware', { signal }),
  detectHardware: () => request<HardwareProfile>('POST', '/api/v1/hardware/detect'),

  capabilities: (signal?: AbortSignal) => request<Schemas['CapabilityList']>('GET', '/api/v1/capabilities', { signal }),
  calibration: (signal?: AbortSignal) => request<Schemas['CalibrationReport']>('GET', '/api/v1/calibration', { signal }),
  /**
   * Queues one benchmark job per installed quantization (202) and names them; each ends like any job (job events) and
   * stores its result in GET /calibration. 409 while a run is going, or when nothing installed can run.
   */
  startCalibration: () => request<CalibrationRun>('POST', '/api/v1/calibration/runs'),
  models: (signal?: AbortSignal) => request<Schemas['ModelList']>('GET', '/api/v1/models', { signal }),
  /** The models and text encoder variant recommended per host before calibration, with the download size and free disk. */
  recommendations: (signal?: AbortSignal) => request<Schemas['RecommendationList']>('GET', '/api/v1/recommendations', { signal }),
  /**
   * Starts the install in the background (202); progress follows as `model` events. `evict` confirms the removals an
   * `eviction_needed` refusal listed (see `evictionNeeded`).
   */
  installModel: (modelId: string, quant: string, evict: readonly Pick<QuotaEviction, 'model_id' | 'quant'>[] = []) =>
    request<void>('POST', '/api/v1/models/{model_id}/install', {
      params: { model_id: modelId },
      query: { quant, evict: evict.map((item) => `${item.model_id}:${item.quant}`) },
    }),
  /** Removes one quantization, or every one of the model when `quant` is left out. */
  removeModel: (modelId: string, quant?: string) =>
    request<void>('DELETE', '/api/v1/models/{model_id}', { params: { model_id: modelId }, query: { quant } }),

  /** With `tiers`, also one estimate per quality tier (`Estimate.tiers`), for the Quality choice's times. */
  estimate: (job: JobRequest, signal?: AbortSignal, tiers = false) =>
    request<Estimate>('POST', '/api/v1/estimate', { body: job, signal, query: tiers ? { tiers: 'true' } : {} }),
  submitJob: (job: JobRequest) => request<Job>('POST', '/api/v1/jobs', { body: job }),
  /** The first page of jobs in one state, e.g. the running ones before quitting. */
  jobsInState: (state: JobState, signal?: AbortSignal) =>
    request<Schemas['JobList']>('GET', '/api/v1/jobs', { query: { state, limit: PAGE }, signal }),
  jobs: (cursor?: string, signal?: AbortSignal, state?: JobState) =>
    request<Schemas['JobList']>('GET', '/api/v1/jobs', { query: { cursor, limit: PAGE, state }, signal }),
  /** The jobs of one generation: the variations of one request (#139). */
  generation: (generationId: string, signal?: AbortSignal) =>
    request<Schemas['JobList']>('GET', '/api/v1/jobs', { query: { generation_id: generationId, limit: '10' }, signal }),
  job: (jobId: string, signal?: AbortSignal) => request<Job>('GET', '/api/v1/jobs/{job_id}', { params: { job_id: jobId }, signal }),
  cancelJob: (jobId: string) => request<Job>('POST', '/api/v1/jobs/{job_id}/cancel', { params: { job_id: jobId } }),

  /** A page of the Library, newest first; `filters` narrow it (#141: prompt words, media, favourites). */
  assets: (cursor?: string, signal?: AbortSignal, filters: LibraryFilters = {}) =>
    request<Schemas['AssetList']>('GET', '/api/v1/assets', {
      query: { cursor, limit: PAGE, q: filters.q || undefined, media: filters.media, favourite: filters.favourite ? 'true' : undefined, cast: filters.cast },
      signal,
    }),
  /** Mark or unmark an asset as a favourite. */
  updateAsset: (sha256: string, patch: Schemas['AssetPatch']) =>
    request<Asset>('PATCH', '/api/v1/assets/{sha256}', { params: { sha256 }, body: patch }),
  /** One asset; `sha256` must already be checked as 64 lowercase hex characters. */
  asset: (sha256: string, signal?: AbortSignal) => request<Asset>('GET', '/api/v1/assets/{sha256}', { params: { sha256 }, signal }),
  /** The request that made the asset, with a new seed and one variation (Remix); 409 `not_generated` for an upload. */
  remixRequest: (sha256: string, signal?: AbortSignal) =>
    request<JobRequest>('GET', '/api/v1/assets/{sha256}/remix-request', { params: { sha256 }, signal }),
  /** Deletes an asset with its file, for good (204); 409 while a job that has not ended uses it, or its file is still open. */
  deleteAsset: (sha256: string) => request<void>('DELETE', '/api/v1/assets/{sha256}', { params: { sha256 } }),
  /**
   * Uploads an input image (with `clips`, also a clip) as the raw body with its media type; a type outside
   * UPLOAD_IMAGE_TYPES (and UPLOAD_CLIP_TYPES) is refused before sending.
   */
  uploadImage: async (file: File, dataClass: DataClass, clips = false): Promise<Asset> => {
    const problem = imageTypeProblem(file, clips);
    if (problem) throw new Error(problem);
    try {
      return await request<Asset>('POST', '/api/v1/assets', { query: { data_class: dataClass }, file: { data: file, mediaType: file.type } });
    } catch (error) {
      throw uploadError(error);
    }
  },

  /** The apps (#150): recipes with typed inputs and an output, the featured one first; each runs as its recipe. */
  apps: (signal?: AbortSignal) => request<Schemas['AppList']>('GET', '/api/v1/apps', { signal }),
  /** The presets (#13): one-step recipes with a category, the models they run with and whether they run on this PC. */
  presets: (signal?: AbortSignal) => request<Schemas['PresetList']>('GET', '/api/v1/presets', { signal }),
  /** Stores a recipe or preset file in the data folder (201); 409 `recipe_exists` when its id and version exist, 422 when invalid. */
  loras: (signal?: AbortSignal) => request<Schemas['LoraList']>('GET', '/api/v1/loras', { signal }),
  /** Starts a LoRA install in the background (202); progress follows as `lora` events, GET /loras holds the state. */
  installLora: (loraId: string) => request<void>('POST', '/api/v1/loras/{lora_id}/install', { params: { lora_id: loraId } }),
  importRecipe: (text: string) => request<Schemas['RecipeImported']>('POST', '/api/v1/recipes', { body: { text } }),

  /** Cast entries (#14): characters, real people, products and pets with reference images, by name. */
  cast: (signal?: AbortSignal) => request<Schemas['CastList']>('GET', '/api/v1/cast', { signal }),
  /** The consent text a real person's entry needs, with the version the consent record names. */
  castConsent: (signal?: AbortSignal) => request<Schemas['CastConsentText']>('GET', '/api/v1/cast/consent', { signal }),
  /** 201 with the entry; 422 without consent for a person, 409 `cast_exists` for a taken name. */
  createCast: (spec: CastCreate) => request<CastSummary>('POST', '/api/v1/cast', { body: spec }),
  /** Changes an entry (its reference photos: the first is the cover); each change counts its version up. 422 for a photo it may not use. */
  checkLikeness: (castId: string, candidates: readonly string[]) =>
    request<Job>('POST', '/api/v1/cast/{cast_id}/likeness', { params: { cast_id: castId }, body: { candidates: [...candidates] } }),
  castLikeness: (castId: string, signal?: AbortSignal) =>
    request<Schemas['LikenessList']>('GET', '/api/v1/cast/{cast_id}/likeness', { params: { cast_id: castId }, signal }),
  updateCast: (castId: string, patch: CastPatch) =>
    request<CastSummary>('PATCH', '/api/v1/cast/{cast_id}', { params: { cast_id: castId }, body: patch }),
  /** Deletes the entry (204); a person's consent record stays, revoked, and the photos stay in the Library. */
  deleteCast: (castId: string) => request<void>('DELETE', '/api/v1/cast/{cast_id}', { params: { cast_id: castId } }),
  deleteCastLora: (castId: string, loraId: string) =>
    request<void>('DELETE', '/api/v1/cast/{cast_id}/loras/{lora_id}', { params: { cast_id: castId, lora_id: loraId } }),

  hosts: (signal?: AbortSignal) => request<Schemas['HostList']>('GET', '/api/v1/hosts', { signal }),
  /** A new text encoder variant is switched in the background (202); GET /hosts shows it once the switch is done. */
  updateHost: (hostId: string, patch: HostPatch) => request<void>('PATCH', '/api/v1/hosts/{host_id}', { params: { host_id: hostId }, body: patch }),
};

/** An asset id as the API writes it: 64 lowercase hex characters. Check data from links and events before building a path. */
export function isSha256(value: unknown): value is string {
  return typeof value === 'string' && /^[0-9a-f]{64}$/.test(value);
}

export const assetContentUrl = (sha256: string) => apiUrl('/api/v1/assets/{sha256}/content', { sha256 });
/** The poster frame of a video asset (`Asset.poster`), a small JPEG. */
export const assetPosterUrl = (sha256: string) => apiUrl('/api/v1/assets/{sha256}/poster', { sha256 });
/** The last frame of a clip, a full-size PNG: the frame image-to-video continues it from (extend, #148). */
export const assetLastFrameUrl = (sha256: string) => apiUrl('/api/v1/assets/{sha256}/last-frame', { sha256 });

export interface LibraryFilters {
  q?: string;
  media?: Schemas['MediaKind'];
  favourite?: boolean;
  /** A cast entry's id: its reference images and the assets made with it. */
  cast?: string;
}
/** A recipe's or preset's file, to share it (an export, #13). */
export const recipeFileUrl = (recipeId: string, version: number) =>
  apiUrl('/api/v1/recipes/{recipe_id}/versions/{version}/file', { recipe_id: recipeId, version: String(version) });
export const assetProvenanceUrl = (sha256: string) => apiUrl('/api/v1/assets/{sha256}/provenance', { sha256 });
export const EVENTS_URL = apiUrl('/api/v1/events');
