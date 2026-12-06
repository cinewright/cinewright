// Generate: prompt, capability, optional model pin, input image, resolution, frames and frame rate, data class,
// priority and seed, with a live estimate; then the submitted job's progress, preview frames and Library link.
// The primary button stays disabled with a label that says what is missing. A preset tile (#13) of the chosen
// capability adds its recipe to the request; a pinned model hides the presets that do not run with it.
//
// Field limits come from the pinned model, or from the model the latest estimate routed to (CapabilityEntry.limits).
// A snapped value changes the request, so the estimate, the route and the limits can change again. The request
// therefore holds only what the user set (empty = model default), and a route change adjusts it at most once per
// user edit (see `snapArmed`); a frame count left off the grid blocks the request instead of snapping again.
//
// Input images (a start image, and for image-to-video an end frame on a model that takes one, #148) upload when chosen,
// with the data class selected then (`useInputImage`); a stricter class chosen later uploads the file again.

import { Play } from 'lucide-react';
import { useEffect, useId, useMemo, useRef, useState, type FormEvent } from 'react';

import {
  ApiError,
  api,
  isAbort,
  type Alternative,
  type Asset,
  type Capability,
  type DataClass,
  type Estimate,
  type JobRequest,
  type PresetSummary,
  type Priority,
  type Schemas,
} from '../api/client';
import { Alternatives, applyPatch } from '../components/Alternatives';
import { DATA_CLASSES, DataClassTag } from '../components/DataClassTag';
import { ErrorBanner } from '../components/Feedback';
import { GenerationStrip } from '../components/GenerationStrip';
import { ImageInputField } from '../components/ImageInputField';
import { JobPanel, jobAnnouncement, useTrackedJob } from '../components/JobPanel';
import { PresetTile } from '../components/PresetTile';
import { Light } from '../components/StatusLight';
import { DASH, formatDuration, formatEur } from '../lib/format';
import { IMAGE_CAPABILITIES, IMAGE_INPUT_CAPABILITIES, describeGrid, frameGrid, onGrid, parseFrames, snapFrames } from '../lib/limits';
import { useApi } from '../lib/useApi';
import { stricter, useInputImage } from '../lib/useInputImage';

const CAPABILITIES = {
  t2i: true,
  i2i: true,
  t2v: true,
  i2v: true,
  v2v: true,
  audio: true,
  tts: true,
  lora_training: true,
} satisfies Record<Exclude<Capability, 'upscale' | 'understand'>, true>; // upscale runs from the Library's Upscale action (#147); understand scores candidates (#16)
const ALL_CAPABILITIES = Object.keys(CAPABILITIES) as Capability[];
const DATA_CLASS_ORDER: DataClass[] = ['public', 'private', 'biometric'];
const ESTIMATE_DELAY_MS = 300;

export type EstimateState = { status: 'idle' } | { status: 'loading' } | { status: 'done'; estimate: Estimate } | { status: 'error'; error: unknown };

/**
 * `#/create/<medium>?remix=<sha256>`, `#/create/video?animate=<sha256>` (an image) or `#/create/video?extend=<sha256>`
 * (a clip, continued from its last frame, #148): the asset the form starts from.
 */
function startFrom(hash: string = window.location.hash): { remix: string | null; animate: string | null; extend: string | null } {
  const query = new URLSearchParams(hash.split('?')[1] ?? '');
  return { remix: query.get('remix'), animate: query.get('animate'), extend: query.get('extend') };
}

function parseSeed(text: string): number | null | undefined {
  const trimmed = text.trim();
  if (trimmed === '') return null;
  if (!/^\d+$/.test(trimmed)) return undefined;
  const value = Number(trimmed);
  return Number.isSafeInteger(value) ? value : undefined;
}

/** An infeasible problem (409) is an answer, not a failure: show it like `feasible: false`. */
export function asEstimate(error: unknown): Estimate | null {
  return error instanceof ApiError && error.infeasible ? { feasible: false, reasons: error.reasons, requires_approval: false } : null;
}

const ASPECTS: readonly (Schemas['Aspect'] | null)[] = [null, '16:9', '9:16', '1:1', '21:9'];
const LENGTHS: readonly (number | null)[] = [null, 3, 5, 10];
// Sound with the clip (#149): the model's own choice, or one the router must honour (true: LTX-2; false: a silent model).
const SOUNDS: readonly { value: boolean | null; label: string }[] = [
  { value: null, label: 'Model' },
  { value: true, label: 'With sound' },
  { value: false, label: 'Silent' },
];
const TIERS: readonly { id: Schemas['QualityTier']; label: string; hint: string }[] = [
  { id: 'draft', label: 'Draft', hint: 'For trying ideas' },
  { id: 'balanced', label: 'Balanced', hint: 'The model default' },
  { id: 'best', label: 'Best', hint: 'Higher resolution' },
];
const tierLabel = (tier: Schemas['QualityTier']) => TIERS.find((entry) => entry.id === tier)?.label ?? tier;

/** The capabilities of each medium of Create (#143); the form offers only those of its medium. */
const MEDIUM_CAPABILITIES: Record<'image' | 'video', ReadonlySet<Capability>> = {
  image: new Set<Capability>(['t2i', 'i2i']),
  video: new Set<Capability>(['t2v', 'i2v', 'v2v']),
};

const MAX_CAST = 4; // most cast entries one request names (`MAX_JOB_CAST`)

export function GenerateView({ medium }: { medium?: 'image' | 'video' } = {}) {
  const capabilities = useApi((signal) => api.capabilities(signal));
  const models = useApi((signal) => api.models(signal));
  // Presets are an extra: when they cannot load, Create works without tiles.
  const presets = useApi((signal) => api.presets(signal));
  // Cast entries (#14) are an extra too: without them Create works as before.
  const castList = useApi((signal) => api.cast(signal));

  const [prompt, setPrompt] = useState('');
  const [capability, setCapability] = useState<Capability | ''>('');
  const [modelId, setModelId] = useState('');
  const [resolution, setResolution] = useState('');
  const [framesText, setFramesText] = useState('');
  // A number field reports text it cannot read as an empty value; `badInput` tells the two apart.
  const [framesUnreadable, setFramesUnreadable] = useState(false);
  const [fps, setFps] = useState('');
  const [dataClass, setDataClass] = useState<DataClass>('private');
  const [priority, setPriority] = useState<Priority>('interactive');
  const [seedText, setSeedText] = useState('');
  const [estimate, setEstimate] = useState<EstimateState>({ status: 'idle' });
  const [routed, setRouted] = useState<{ capability: Capability; modelId: string } | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [submitError, setSubmitError] = useState<unknown>();
  // Kept from a Remix, which has no fields here yet (the Create workspace adds them, #144).
  const [quality, setQuality] = useState<Schemas['QualityTier']>('balanced');
  const [aspect, setAspect] = useState<Schemas['Aspect'] | null>(null);
  // The quantization a Remix names with its model (#170); sent only while that model stays pinned.
  const [keptQuant, setKeptQuant] = useState<{ model: string; quant: string } | null>(null);
  const [startError, setStartError] = useState<unknown>();
  const lastSubmitted = useRef<JobRequest | null>(null);
  const [count, setCount] = useState(1);
  // Sound with the clip (#149): null lets the model decide; LTX-2 always adds it, Wan makes silent clips.
  const [sound, setSound] = useState<boolean | null>(null);
  const [presetId, setPresetId] = useState('');
  const [castIds, setCastIds] = useState<string[]>([]);
  const [generationId, setGenerationId] = useState<string | null>(null);
  const tracked = useTrackedJob();
  // True after a user edit; a snap caused by a route change clears it, so that snap cannot start another one.
  const snapArmed = useRef(true);
  const framesLabel = useId();
  const framesHint = useId();

  /** Wrap a setter of a field the user edits. */
  const edit =
    <T,>(set: (value: T) => void) =>
    (value: T) => {
      snapArmed.current = true;
      set(value);
    };

  const capabilityOptions = useMemo(() => {
    const offered = new Set((capabilities.data?.items ?? []).map((entry) => entry.capability));
    const allowed = medium ? ALL_CAPABILITIES.filter((cap) => MEDIUM_CAPABILITIES[medium].has(cap)) : ALL_CAPABILITIES;
    const list = allowed.filter((cap) => offered.has(cap));
    return list.length > 0 ? list : allowed;
  }, [capabilities.data, medium]);
  const selectedCapability: Capability = capability || capabilityOptions[0] || 't2v';
  const stillImage = IMAGE_CAPABILITIES.has(selectedCapability);
  const needsImage = IMAGE_INPUT_CAPABILITIES.has(selectedCapability);
  const imageLabel = selectedCapability === 'i2v' ? 'Start image' : 'Input image';

  const modelOptions = useMemo(
    () => (models.data?.items ?? []).filter((model) => model.capabilities.includes(selectedCapability)),
    [models.data, selectedCapability],
  );
  const pinned = modelOptions.some((model) => model.id === modelId) ? modelId : '';
  // The presets of the chosen capability that run with a registry model, and with the pinned model while one is pinned.
  const visiblePresets: PresetSummary[] = useMemo(
    () =>
      (presets.data?.items ?? []).filter(
        (preset) => preset.capability === selectedCapability && (preset.models ?? []).length > 0 && (!pinned || (preset.models ?? []).includes(pinned)),
      ),
    [presets.data, selectedCapability, pinned],
  );
  const activePreset = visiblePresets.find((preset) => preset.id === presetId) ?? null;

  // The model whose limits the fields offer: the pinned one, else the one the latest estimate routed to.
  const limitsModelId = pinned || (routed?.capability === selectedCapability ? routed.modelId : '');
  const limitsEntry = useMemo(
    () => (capabilities.data?.items ?? []).find((entry) => entry.capability === selectedCapability && entry.model_id === limitsModelId),
    [capabilities.data, selectedCapability, limitsModelId],
  );
  const limits = limitsEntry?.limits ?? null;
  const grid = useMemo(() => (limits ? frameGrid(limits) : null), [limits]);
  // Length buttons: seconds at the model's frame rate, snapped to its frame grid; empty while no model is known.
  const lengthFrames = (seconds: number): string => {
    const rate = Number(fps) || limits?.fps?.[0];
    return grid && rate ? String(snapFrames(seconds * rate + 1, grid)) : '';
  };
  const [advancedOpen, setAdvancedOpen] = useState(false);
  const engineName = estimate.status === 'done' && estimate.estimate.route ? (modelOptions.find((m) => m.id === estimate.estimate.route?.model_id)?.name ?? estimate.estimate.route.model_id) : '';

  const seed = parseSeed(seedText);
  const frames = parseFrames(framesText);
  let framesBlocker: string | null = null; // still images have no frames
  if (!stillImage && (frames === undefined || framesUnreadable)) framesBlocker = 'Frames must be a whole number';
  else if (!stillImage && typeof frames === 'number' && grid && !onGrid(frames, grid)) framesBlocker = `Frames must be ${describeGrid(grid)}`;
  else if (!stillImage && frames === 0) framesBlocker = 'Frames must be 1 or more'; // no grid known (JobParams: frames >= 1)
  const trimmedPrompt = prompt.trim();
  // An end frame (#148): offered for image-to-video when the pinned model takes one, or with Auto when any model does.
  const endFrameOffered =
    selectedCapability === 'i2v' &&
    (capabilities.data?.items ?? []).some((entry) => entry.capability === 'i2v' && entry.end_frame && (!pinned || entry.model_id === pinned));
  // End frames that passed the visual QA (#241): Auto takes such a model first and runs it at its tier; the others often
  // fake the motion to the end image (a crossfade or a cut), so the field says so.
  const endEntries = (capabilities.data?.items ?? []).filter(
    (entry) => entry.capability === 'i2v' && entry.end_frame && (!pinned || entry.model_id === pinned),
  );
  const checkedEnd = endEntries.find((entry) => !entry.end_frame_experimental && (entry.hosts ?? []).length > 0) ?? null;
  const checkedTier = checkedEnd?.end_frame_qa ? ` at ${tierLabel(checkedEnd.end_frame_qa)} or above` : '';
  const endNote = checkedEnd
    ? pinned
      ? null
      : `With an end image, Auto takes ${checkedEnd.model_name}${checkedTier}.`
    : 'Experimental: the models here often fake the motion to the end image with a crossfade or a cut.';
  const armSnap = () => {
    snapArmed.current = true;
  };
  const start = useInputImage(dataClass, needsImage, armSnap);
  const end = useInputImage(dataClass, endFrameOffered, armSnap);
  const { image, setImage, uploading, error: imageError, tooLoose: imageTooLoose, choose: chooseImage, remove: removeImage } = start;
  const endImage = endFrameOffered ? end.image : null;

  // The chosen entries that still exist (one deleted meanwhile drops out instead of refusing the request).
  const castEntries = castList.data?.items ?? [];
  const activeCast = useMemo(
    () => castIds.filter((id) => (castList.data?.items ?? []).some((entry) => entry.id === id)),
    [castIds, castList.data],
  );

  // Extend (#148): a clip as the start of image-to-video, which continues it from its last frame. The prompt stays when
  // one is written; otherwise the clip's own prompt is the starting point. An end image from before does not carry over.
  const extendClip = (clip: Asset) => {
    armSnap();
    setCapability('i2v');
    setImage({ asset: clip, file: null, dataClass: clip.data_class });
    end.setImage(null);
    setDataClass((current) => stricter(current, clip.data_class));
    setPrompt((current) => (current.trim() ? current : (clip.provenance.prompt ?? '')));
  };

  const request: JobRequest | null = useMemo(() => {
    // A frame count off the grid stops the estimate rather than being snapped again (no route loop).
    if (!trimmedPrompt || seed === undefined || framesBlocker) return null;
    // A preset that starts on an image is refused without one: estimate it once the image is there.
    if (activePreset?.needs_start_frame && !(needsImage && image)) return null;
    const params: Schemas['JobParams'] = { seed };
    if (resolution) params.resolution = resolution;
    if (!stillImage) {
      if (typeof frames === 'number') params.frames = frames;
      if (fps) params.fps = Number(fps);
      if (sound !== null) params.audio = sound;
    }
    return {
      capability: selectedCapability,
      prompt: trimmedPrompt,
      model: pinned || null,
      quant: keptQuant && pinned === keptQuant.model ? keptQuant.quant : null,
      priority,
      data_class: dataClass,
      inputs: needsImage && image
        ? [{ sha256: image.asset.sha256, role: 'start' }, ...(endImage ? [{ sha256: endImage.asset.sha256, role: 'end' as const }] : [])]
        : [],
      params,
      quality, // tier picker and variations arrive with the Create workspace (#144)
      aspect,
      count,
      candidates: 1, // the quality loop (#16) is offered over MCP for now
      cast_loras: true, // a cast entry's trained LoRA (#15) applies where it fits
      recipe: activePreset ? activePreset.recipe : null,
      cast: activeCast,
    };
  }, [
    activeCast,
    trimmedPrompt,
    seed,
    framesBlocker,
    resolution,
    stillImage,
    frames,
    fps,
    selectedCapability,
    pinned,
    priority,
    dataClass,
    needsImage,
    image,
    endImage,
    quality,
    aspect,
    count,
    keptQuant,
    activePreset,
    sound,
  ]);

  // Remix (the request that made a Library asset, with a new seed) or Animate (an image as the start of image-to-video):
  // fill the form once from the hash the Library links to. The image comes from the Library, not from a file.
  useEffect(() => {
    // Home hands its prompt and chips over as `?prompt=&quality=&aspect=&capability=` (#145).
    const query = new URLSearchParams(window.location.hash.split('?')[1] ?? '');
    const handed = query.get('prompt');
    if (handed) setPrompt(handed);
    const tier = query.get('quality');
    if (tier && TIERS.some((item) => item.id === tier)) setQuality(tier as Schemas['QualityTier']);
    const shape = query.get('aspect');
    if (shape && ASPECTS.includes(shape as Schemas['Aspect'])) setAspect(shape as Schemas['Aspect']);
    const wanted = query.get('capability');
    if (wanted && wanted in CAPABILITIES) setCapability(wanted as Capability);
    // The Presets view links here with `?preset=<id>&capability=<its capability>`.
    const preset = query.get('preset');
    if (preset) setPresetId(preset);
    // The Cast view links here with `?cast=<id>`.
    const member = query.get('cast');
    if (member && /^[0-9a-f]{32}$/.test(member)) setCastIds([member]);
    const { remix, animate, extend } = startFrom();
    if (!remix && !animate && !extend) return;
    const controller = new AbortController();
    if (extend) {
      api
        .asset(extend, controller.signal)
        .then(extendClip)
        .catch((error: unknown) => {
          if (!isAbort(error)) setStartError(error);
        });
      return () => controller.abort();
    }
    const useImage = (sha256: string) =>
      api.asset(sha256, controller.signal).then((asset) => {
        setImage({ asset, file: null, dataClass: asset.data_class });
        setDataClass((current) => stricter(current, asset.data_class));
      });
    const started = remix
      ? Promise.all([api.remixRequest(remix, controller.signal), api.asset(remix, controller.signal)]).then(([request, made]) => {
          const params = request.params ?? {};
          setPrompt(request.prompt);
          setCapability(request.capability);
          // Explicit fields need their model's limits to stay: pin the model that made the asset when the request did not.
          const explicit = params.resolution != null || params.frames != null || params.fps != null;
          setModelId(request.model ?? (explicit ? (made.provenance.model?.id ?? '') : ''));
          setKeptQuant(request.model && request.quant ? { model: request.model, quant: request.quant } : null);
          setResolution(params.resolution ?? '');
          setFramesText(params.frames != null ? String(params.frames) : '');
          setFps(params.fps != null ? String(params.fps) : '');
          setSound(params.audio ?? null);
          setPriority(request.priority ?? 'interactive');
          setDataClass(request.data_class ?? 'private');
          setQuality(request.quality ?? 'balanced');
          setAspect(request.aspect ?? null);
          setCastIds(request.cast ?? []);
          const startInput = (request.inputs ?? []).find((item) => item.role === 'start');
          const endInput = (request.inputs ?? []).find((item) => item.role === 'end');
          const ended = endInput
            ? api.asset(endInput.sha256, controller.signal).then((asset) => {
                end.setImage({ asset, file: null, dataClass: asset.data_class });
                setDataClass((current) => stricter(current, asset.data_class));
              })
            : undefined;
          return Promise.all([startInput ? useImage(startInput.sha256) : undefined, ended]);
        })
      : (setCapability('i2v'), useImage(animate as string));
    started.catch((error: unknown) => {
      if (!isAbort(error)) setStartError(error);
    });
    return () => controller.abort();
  }, []);
  const requestKey = request ? JSON.stringify(request) : '';

  useEffect(() => {
    if (!request) {
      setEstimate({ status: 'idle' });
      return;
    }
    const controller = new AbortController();
    setEstimate({ status: 'loading' });
    const timer = window.setTimeout(() => {
      api
        .estimate(request, controller.signal, true)
        .then((result) => {
          setEstimate({ status: 'done', estimate: result });
          if (result.feasible && result.route) setRouted({ capability: request.capability, modelId: result.route.model_id });
        })
        .catch((error: unknown) => {
          if (isAbort(error)) return;
          const infeasible = asEstimate(error);
          setEstimate(infeasible ? { status: 'done', estimate: infeasible } : { status: 'error', error });
        });
    }, ESTIMATE_DELAY_MS);
    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
    // requestKey captures every field of the request.
  }, [requestKey]);

  // When the fields' model changes, drop choices it does not offer. Resolution and frame rate fall back to the model
  // default, which every model accepts, so they settle at once. Frames snap to the new grid at most once per user edit.
  // With no model known (a pin removed before any estimate routed) the fields are disabled, so nothing kept from the
  // previous model may stay in the request: the user could neither see nor clear it.
  const limitsKey = limits ? `${selectedCapability}:${limitsModelId}` : '';
  useEffect(() => {
    if (!limits) {
      setResolution('');
      setFramesText('');
      setFramesUnreadable(false);
      setFps('');
      return;
    }
    setResolution((value) => (value && !(limits.resolutions ?? []).includes(value) ? '' : value));
    setFps((value) => (value && !(limits.fps ?? []).includes(Number(value)) ? '' : value));
    if (!snapArmed.current || stillImage || !grid) return;
    const value = parseFrames(framesText);
    if (typeof value !== 'number' || onGrid(value, grid)) return;
    snapArmed.current = false;
    setFramesText(String(snapFrames(value, grid)));
    // Only a change of the model (or of its limits) snaps; edits snap when the user leaves the field.
  }, [limitsKey, limits]);

  // Another capability has other models, and its fields stay disabled until an estimate names one: a value kept from
  // the previous capability could make every model refuse the request while the user cannot clear it.
  const changeCapability = (value: Capability) => {
    snapArmed.current = true;
    setCapability(value);
    setResolution('');
    setFramesText('');
    setFramesUnreadable(false);
    setFps('');
  };

  const commitFrames = () => {
    const value = parseFrames(framesText);
    if (typeof value === 'number' && grid && !onGrid(value, grid)) setFramesText(String(snapFrames(value, grid)));
  };

  let blocker: string | null = null;
  if (!trimmedPrompt) blocker = 'Enter a prompt';
  else if (seed === undefined) blocker = 'Seed must be a whole number';
  else if (framesBlocker) blocker = framesBlocker;
  else if (needsImage && image && !image.file && imageTooLoose)
    blocker = `Choose the ${imageLabel.toLowerCase()} file to store it as ${dataClass}`; // a Library image has no file to send again
  else if (needsImage && (uploading !== null || imageTooLoose)) blocker = `Uploading the ${imageLabel.toLowerCase()}`;
  else if (needsImage && !image) blocker = `Add ${selectedCapability === 'i2v' ? 'a start' : 'an input'} image`;
  else if (endImage && !endImage.file && end.tooLoose) blocker = `Choose the end image file to store it as ${dataClass}`;
  else if (endFrameOffered && (end.uploading !== null || end.tooLoose)) blocker = 'Uploading the end image';
  else if (submitting) blocker = 'Submitting';
  else if (estimate.status === 'loading' || estimate.status === 'idle') blocker = 'Estimating';
  else if (estimate.status === 'error') blocker = 'Estimate unavailable';
  else if (!estimate.estimate.feasible) blocker = 'No model can run this request';

  const submit = (event: FormEvent) => {
    event.preventDefault();
    if (!request || blocker) return;
    submitRequest(request);
  };

  /** Run a local alternative (#142): the request with its patch, as a new job; for a failed job, the request it ran. */
  const runAlternative = (base: JobRequest | null) => (alternative: Alternative) => {
    if (base && !submitting) submitRequest(applyPatch(base, alternative.patch));
  };

  const submitRequest = (sent: JobRequest) => {
    lastSubmitted.current = sent;
    setSubmitting(true);
    setSubmitError(undefined);
    tracked.begin();
    api
      .submitJob(sent)
      .then((job) => {
        setGenerationId((sent.count ?? 1) > 1 || job.step ? job.generation_id : null); // a step: best's render shows while its upscale waits
        tracked.track(job);
      })
      .catch((error: unknown) => {
        tracked.abandon();
        const infeasible = asEstimate(error);
        if (infeasible) setEstimate({ status: 'done', estimate: infeasible });
        else setSubmitError(error);
      })
      .finally(() => setSubmitting(false));
  };

  let limitsNote = 'Pin a model, or enter a prompt so the router picks one; the choices follow its limits.';
  if (limitsEntry) limitsNote = pinned ? `Choices of ${limitsEntry.model_name}.` : `Choices of ${limitsEntry.model_name}, the model the router picked.`;
  else if (trimmedPrompt) limitsNote = 'Pin a model to set these; no estimate has named a model yet.';

  // What the estimate waits for while there is no request, in the button's order.
  let requestHint: string | undefined;
  if (!trimmedPrompt) requestHint = 'Enter a prompt to get an estimate.';
  else if (seed === undefined) requestHint = 'Seed must be a whole number, 0 or more.';
  else if (framesBlocker) requestHint = `${framesBlocker}.`;
  else if (activePreset?.needs_start_frame && !image) requestHint = `Add a start image to estimate ${activePreset.name}.`;

  return (
    <div className="view">
      <header className="view__head">
        <div>
          <h1 className="view__title">Create</h1>
          <p className="cw-muted">Settings on the left, the prompt and results on the right. Every result can be remixed.</p>
        </div>
        <nav className="seg" aria-label="Medium">
          {(['image', 'video', 'audio'] as const).map((value) => (
            <a key={value} href={`#/create/${value}`} aria-current={(medium ?? 'video') === value ? 'page' : undefined}>
              {value[0]?.toUpperCase() + value.slice(1)}
            </a>
          ))}
        </nav>
      </header>

      {capabilities.error ? <ErrorBanner title="Could not load capabilities" error={capabilities.error} /> : null}
      {models.error ? <ErrorBanner title="Could not load models" error={models.error} /> : null}
      {startError ? <ErrorBanner title="Could not start from the Library asset" error={startError} /> : null}

      <form className="create" onSubmit={submit} noValidate>
        <aside className="panel stack create__settings" aria-label="Settings">
          <div className="cw-field">
            <span className="cw-field__label">Engine</span>
            <div className="pick">
              <span className="pick__text">
                <span className="text-label">{pinned ? (modelOptions.find((m) => m.id === pinned)?.name ?? pinned) : `Auto${engineName ? ` · ${engineName}` : ''}`}</span>
                <span className="text-caption cw-muted">{pinned ? 'Pinned in Advanced' : 'Auto picks the best fit for these settings'}</span>
              </span>
            </div>
          </div>
          {needsImage ? (
            <ImageInputField
              label={imageLabel}
              image={image?.asset ?? null}
              uploading={uploading}
              error={imageError}
              onChoose={chooseImage}
              onRemove={removeImage}
            />
          ) : null}
          {needsImage && endFrameOffered ? (
            <ImageInputField
              label="End image"
              image={end.image?.asset ?? null}
              uploading={end.uploading}
              error={end.error}
              onChoose={end.choose}
              onRemove={end.remove}
            >
              {endNote ? <p className="cw-field__hint">{endNote}</p> : null}
            </ImageInputField>
          ) : null}

          {visiblePresets.length > 0 ? (
            <fieldset className="choice">
              <legend className="cw-field__label">Preset</legend>
              <div className="preset-row">
                {visiblePresets.map((preset) => (
                  <PresetTile
                    key={preset.id}
                    preset={preset}
                    pressed={preset.id === activePreset?.id}
                    onPress={() => edit(setPresetId)(preset.id === activePreset?.id ? '' : preset.id)}
                  />
                ))}
              </div>
              <span className="cw-field__hint">
                {activePreset?.description ?? 'A camera move or a look, added to your prompt.'} <a href="#/presets">All presets</a>
              </span>
            </fieldset>
          ) : null}

          {castEntries.length > 0 ? (
            <fieldset className="choice">
              <legend className="cw-field__label">Cast</legend>
              <div className="seg">
                {castEntries.map((entry) => {
                  const pressed = activeCast.includes(entry.id);
                  return (
                    <button
                      key={entry.id}
                      type="button"
                      aria-pressed={pressed}
                      disabled={!pressed && activeCast.length >= MAX_CAST}
                      onClick={() => edit(setCastIds)(pressed ? activeCast.filter((id) => id !== entry.id) : [...activeCast, entry.id])}
                    >
                      {entry.name}
                    </button>
                  );
                })}
              </div>
              <span className="cw-field__hint">
                {activeCast.some((id) => castEntries.find((entry) => entry.id === id)?.data_class === 'biometric')
                  ? 'A real person is Biometric: this job stays on this PC.'
                  : `Up to ${MAX_CAST} cast members; their descriptions join your prompt.`}{' '}
                <a href="#/cast">All cast</a>
              </span>
            </fieldset>
          ) : null}

          <fieldset className="choice">
            <legend className="cw-field__label">Aspect ratio</legend>
            <div className="seg">
              {ASPECTS.map((value) => (
                <button key={value ?? 'auto'} type="button" aria-pressed={aspect === value} onClick={() => edit(setAspect)(value)}>
                  {value ?? 'Model'}
                </button>
              ))}
            </div>
          </fieldset>
          {stillImage ? null : (
            <fieldset className="choice">
              <legend className="cw-field__label">Length</legend>
              <div className="seg">
                {LENGTHS.map((seconds) => {
                  const value = seconds === null ? '' : lengthFrames(seconds);
                  return (
                    <button
                      key={seconds ?? 'default'}
                      type="button"
                      disabled={seconds !== null && value === ''}
                      aria-pressed={framesText === value}
                      onClick={() => edit(setFramesText)(value)}
                    >
                      {seconds === null ? 'Model' : `${seconds} s`}
                    </button>
                  );
                })}
              </div>
            </fieldset>
          )}
          {stillImage ? null : (
            <fieldset className="choice">
              <legend className="cw-field__label">Sound</legend>
              <div className="seg">
                {SOUNDS.map((choice) => (
                  <button key={choice.label} type="button" aria-pressed={sound === choice.value} onClick={() => edit(setSound)(choice.value)}>
                    {choice.label}
                  </button>
                ))}
              </div>
            </fieldset>
          )}
          <fieldset className="choice">
            <legend className="cw-field__label">Quality</legend>
            <div className="tiers">
              {TIERS.map((tier) => {
                const tierEstimate = estimate.status === 'done' ? estimate.estimate.tiers?.find((t) => t.quality === tier.id) : undefined;
                return (
                  <label key={tier.id} className="tier" data-checked={quality === tier.id ? 'true' : undefined}>
                    <input type="radio" name="quality" value={tier.id} checked={quality === tier.id} onChange={() => edit(setQuality)(tier.id)} />
                    <span className="tier__text">
                      <span className="text-label">{tier.label}</span>
                      <span className="text-caption cw-muted">{tierEstimate?.params?.resolution ?? tier.hint}</span>
                    </span>
                    <span className="text-value">{tierEstimate ? (tierEstimate.feasible ? formatDuration(tierEstimate.eta_seconds) : "Won't run") : DASH}</span>
                  </label>
                );
              })}
            </div>
            <span className="cw-field__hint">Times are measured on this PC by calibration; a dash means not measured yet.</span>
          </fieldset>
          <label className="cw-field">
            <span className="cw-field__label">Variations</span>
            <select className="cw-select" value={count} onChange={(e) => edit(setCount)(Number(e.target.value))}>
              {[1, 2, 3, 4].map((n) => (
                <option key={n} value={n}>
                  {n === 1 ? '1 result' : `${n} variations, consecutive seeds`}
                </option>
              ))}
            </select>
          </label>
          <details className="advanced" open={advancedOpen} onToggle={(e) => setAdvancedOpen((e.currentTarget as HTMLDetailsElement).open)}>
            <summary>Advanced: model, data class, resolution, seed</summary>
            <div className="stack">
              <div className="form-row">
                <label className="cw-field">
                  <span className="cw-field__label">Capability</span>
                  <select
                    className="cw-select cw-input--mono"
                    value={selectedCapability}
                    onChange={(e) => changeCapability(e.target.value as Capability)}
                  >
                    {capabilityOptions.map((cap) => (
                      <option key={cap} value={cap}>
                        {cap}
                      </option>
                    ))}
                  </select>
                </label>

                <label className="cw-field field-grow">
                  <span className="cw-field__label">Model</span>
                  <select className="cw-select" value={pinned} onChange={(e) => edit(setModelId)(e.target.value)}>
                    <option value="">Router chooses</option>
                    {modelOptions.map((model) => (
                      <option key={model.id} value={model.id}>
                        {model.name}
                      </option>
                    ))}
                  </select>
                  <span className="cw-field__hint">Pin a model or let the router pick one.</span>
                </label>
              </div>

              <fieldset className="choice">
                <legend className="cw-field__label">Data class</legend>
                <div className="choice__options">
                  {DATA_CLASS_ORDER.map((value) => (
                    <label key={value} className="choice__option">
                      <input type="radio" name="data-class" value={value} checked={dataClass === value} onChange={() => edit(setDataClass)(value)} />
                      <DataClassTag value={value} />
                    </label>
                  ))}
                </div>
                <span className="cw-field__hint">{DATA_CLASSES[dataClass].hint}</span>
              </fieldset>

              <div className="stack stack--tight">
                <div className="form-row">
                  <label className="cw-field">
                    <span className="cw-field__label">Resolution</span>
                    <select
                      className="cw-select cw-input--mono"
                      value={resolution}
                      disabled={!limits}
                      onChange={(e) => edit(setResolution)(e.target.value)}
                    >
                      <option value="">Model default</option>
                      {(limits?.resolutions ?? []).map((value) => (
                        <option key={value} value={value}>
                          {value}
                        </option>
                      ))}
                    </select>
                  </label>

                  {stillImage ? null : (
                    <>
                      <label className="cw-field" data-invalid={framesBlocker ? 'true' : undefined}>
                        <span className="cw-field__label" id={framesLabel}>
                          Frames
                        </span>
                        <input
                          aria-labelledby={framesLabel}
                          aria-describedby={framesHint}
                          className="cw-input cw-input--mono number-input"
                          type="number"
                          inputMode="numeric"
                          value={framesText}
                          min={grid?.min}
                          max={grid?.max ?? undefined}
                          step={grid?.step}
                          disabled={!limits}
                          aria-invalid={framesBlocker !== null}
                          onChange={(e) => {
                            setFramesUnreadable(e.target.validity.badInput);
                            edit(setFramesText)(e.target.value);
                          }}
                          onBlur={commitFrames}
                          onKeyDown={(e) => {
                            if (e.key === 'Enter') commitFrames();
                          }}
                        />
                        <span className="cw-field__hint" id={framesHint}>
                          {grid ? `${describeGrid(grid)}; empty = model default` : 'Empty = model default'}
                        </span>
                      </label>

                      <label className="cw-field">
                        <span className="cw-field__label">Frame rate</span>
                        <select className="cw-select cw-input--mono" value={fps} disabled={!limits} onChange={(e) => edit(setFps)(e.target.value)}>
                          <option value="">Model default</option>
                          {(limits?.fps ?? []).map((value) => (
                            <option key={value} value={String(value)}>
                              {value} fps
                            </option>
                          ))}
                        </select>
                      </label>
                    </>
                  )}
                </div>
                <p className="cw-field__hint">{limitsNote}</p>
              </div>

              <div className="form-row">
                <label className="cw-field">
                  <span className="cw-field__label">Priority</span>
                  <select className="cw-select" value={priority} onChange={(e) => edit(setPriority)(e.target.value as Priority)}>
                    <option value="interactive">Interactive</option>
                    <option value="batch">Batch</option>
                  </select>
                  <span className="cw-field__hint">Interactive jobs run first and interrupt a running batch job, which starts again later.</span>
                </label>

                <label className="cw-field" data-invalid={seed === undefined ? 'true' : undefined}>
                  <span className="cw-field__label">Seed</span>
                  <input
                    className="cw-input cw-input--mono seed-input"
                    inputMode="numeric"
                    value={seedText}
                    placeholder="2814033"
                    onChange={(e) => edit(setSeedText)(e.target.value)}
                    aria-invalid={seed === undefined}
                  />
                  <span className="cw-field__hint">{seed === undefined ? 'Whole number, 0 or more' : 'Empty = random'}</span>
                </label>
              </div>

            </div>
          </details>
        </aside>
        <div className="stack create__main">
          <div className="panel stack composer">
              <label className="cw-field">
                <span className="cw-field__label">Prompt</span>
                <textarea
                  className="cw-input prompt-input"
                  value={prompt}
                  maxLength={4000}
                  rows={4}
                  placeholder="Harbour at night, fog, neon reflections"
                  onChange={(e) => edit(setPrompt)(e.target.value)}
                />
                <span className="cw-field__hint">Translated into the model's prompt dialect.</span>
              </label>

              {submitError ? <ErrorBanner title="The job was not submitted" error={submitError} /> : null}

              <div>
                <button type="submit" className="cw-btn cw-btn--primary" disabled={blocker !== null}>
                  {blocker === null ? <Play strokeWidth={1.5} aria-hidden="true" /> : null}
                  {blocker ?? 'Generate'}
                </button>
              </div>
          </div>
          <EstimatePanel state={estimate} hasRequest={request !== null} hint={requestHint} onAlternative={runAlternative(request)} />
          {/* Present before any job, so the first announcement ("Job queued") is read. */}
          <p className="sr-only" role="status">
            {tracked.job ? jobAnnouncement(tracked.job) : ''}
          </p>
          {tracked.job ? <JobPanel job={tracked.job} onAlternative={runAlternative(lastSubmitted.current)} onExtend={extendClip} /> : null}
          {generationId ? <GenerationStrip key={generationId} generationId={generationId} /> : null}
        </div>
      </form>
    </div>
  );
}

/** Exported for the component tests. `hint` says what the estimate waits for while there is no request. */
export function EstimatePanel({
  state,
  hasRequest,
  hint = 'Enter a prompt to get an estimate.',
  onAlternative,
}: {
  state: EstimateState;
  hasRequest: boolean;
  hint?: string;
  onAlternative?: (alternative: Alternative) => void;
}) {
  // The only live text: the outcome, not the whole panel (cost and ETA change with every keystroke).
  let outcome = '';
  if (state.status === 'error') outcome = 'Estimate unavailable';
  else if (hasRequest && state.status === 'done') outcome = state.estimate.feasible ? 'Estimate ready: can run' : 'Estimate ready: no model can run this request';
  return (
    <section className="panel stack" aria-labelledby="estimate-title">
      <h2 id="estimate-title" className="panel__title">
        Estimate
      </h2>
      <p className="sr-only" role="status">
        {outcome}
      </p>
      {!hasRequest ? <p className="cw-muted">{hint}</p> : null}
      {hasRequest && state.status === 'loading' ? <p className="cw-muted">Estimating</p> : null}
      {state.status === 'error' ? <ErrorBanner title="Estimate unavailable" error={state.error} /> : null}
      {state.status === 'done' ? <EstimateDetails estimate={state.estimate} /> : null}
      {state.status === 'done' && !state.estimate.feasible && onAlternative ? (
        <Alternatives alternatives={state.estimate.alternatives ?? []} onPick={onAlternative} />
      ) : null}
    </section>
  );
}

/** The warnings the router adds to its reasons ("…; warning: <text>"), such as a cast entry without a description (#14). */
export function routeWarnings(reasons: readonly string[]): string[] {
  return reasons.flatMap((reason) => {
    const at = reason.indexOf('; warning: ');
    return at < 0 ? [] : [reason.slice(at + '; warning: '.length)];
  });
}

function EstimateDetails({ estimate }: { estimate: Estimate }) {
  const route = estimate.route;
  const reasons = estimate.reasons ?? [];
  const warnings = routeWarnings(reasons);
  return (
    <>
      {warnings.map((warning) => (
        <div key={warning} className="cw-banner" role="status">
          <svg viewBox="0 0 18 18" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinejoin="round" aria-hidden="true">
            <path d="M9 2.5 16 15H2z" />
            <path d="M9 7.5v3.5M9 13v.01" strokeLinecap="round" />
          </svg>
          <div className="cw-banner__text">
            <p className="cw-banner__title">Check the cast</p>
            <p className="cw-banner__body">{warning.charAt(0).toUpperCase() + warning.slice(1)}.</p>
          </div>
        </div>
      ))}
      {estimate.requires_approval ? (
        <div className="cw-banner" role="status">
          <svg viewBox="0 0 18 18" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinejoin="round" aria-hidden="true">
            <path d="M9 2.5 16 15H2z" />
            <path d="M9 7.5v3.5M9 13v.01" strokeLinecap="round" />
          </svg>
          <div className="cw-banner__text">
            <p className="cw-banner__title">Approval needed</p>
            <p className="cw-banner__body">The estimated cost is above the approval threshold; the job waits until someone approves it.</p>
          </div>
        </div>
      ) : null}
      {estimate.feasible ? <Light state="ok" word="Can run" /> : <Light state="fail" word="No model can run this request" />}
      <dl className="kv">
        <dt>Model</dt>
        <dd>{route ? `${route.model_id} · ${route.quant}` : DASH}</dd>
        <dt>Host</dt>
        <dd>{route?.host_id ?? DASH}</dd>
        <dt>Engine</dt>
        <dd>{route?.engine ?? DASH}</dd>
        <dt>Cost</dt>
        <dd>{formatEur(estimate.cost_eur)}</dd>
        {estimate.params?.audio != null ? (
          <>
            <dt>Sound</dt>
            <dd>{estimate.params.audio ? 'With sound' : 'Silent'}</dd>
          </>
        ) : null}
      </dl>
      <div>
        <div className="text-caption cw-muted">ETA</div>
        <div className="text-value-lg estimate__eta">{formatDuration(estimate.eta_seconds)}</div>
      </div>
      {reasons.length > 0 ? (
        <div>
          <div className="text-caption cw-muted">Router decisions</div>
          <ol className="reasons">
            {reasons.map((reason, index) => (
              <li key={index}>{reason}</li>
            ))}
          </ol>
        </div>
      ) : null}
    </>
  );
}
