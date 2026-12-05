// Apps (#150, design/concepts/content-first/Apps.dc.html): ready-made workflows, each a recipe with typed inputs, the
// text it asks for, typed parameters and an output description (`GET /apps`). `#/apps` shows the featured app large and
// the others as a grid; `#/apps/<id>` opens an app's form, which sends the app's recipe to `POST /jobs` like any recipe
// run, so estimate, queue, Library and provenance treat it the same way. An input that takes a cast entry (#14) can be
// filled with the entry's cover image; the entry then joins the request's cast.

import { ArrowLeft, Clapperboard, Contact, LayoutGrid, Maximize2, Play, Repeat, Upload, type LucideIcon } from 'lucide-react';
import { useEffect, useMemo, useRef, useState, type FormEvent } from 'react';

import {
  UPLOAD_CLIP_TYPES,
  UPLOAD_IMAGE_TYPES,
  api,
  isAbort,
  type AppSummary,
  type Asset,
  type CastSummary,
  type JobRequest,
  type Schemas,
} from '../api/client';
import { EmptyState, ErrorBanner, RetryButton } from '../components/Feedback';
import { ImageInputField } from '../components/ImageInputField';
import { JobPanel, jobAnnouncement, useTrackedJob } from '../components/JobPanel';
import { formatDuration } from '../lib/format';
import { useHashSegments } from '../lib/route';
import { useApi } from '../lib/useApi';
import { stricter, useInputImage, type InputImage } from '../lib/useInputImage';
import { EstimatePanel, asEstimate, type EstimateState } from './GenerateView';
import { readText } from './PresetsView';

type Category = Schemas['AppCategory'];
type ParameterValue = boolean | number | string;

const CATEGORY_LABELS: Record<Category, string> = {
  film: 'Film',
  social: 'Social',
  marketing: 'Marketing',
  audio: 'Audio',
  utility: 'Utility',
};
const ICONS: Readonly<Record<string, LucideIcon>> = {
  clapperboard: Clapperboard,
  repeat: Repeat,
  maximize: Maximize2,
  contact: Contact,
};
const CAPABILITY_LABELS: Readonly<Record<string, string>> = {
  t2i: 'image from text',
  i2i: 'image editing',
  t2v: 'video from text',
  i2v: 'image to video',
  upscale: 'upscaling',
};
const ESTIMATE_DELAY_MS = 300;
const MAX_FILE_BYTES = 256 * 1024;

function AppIcon({ app }: { app: AppSummary }) {
  const Icon = (app.icon ? ICONS[app.icon] : undefined) ?? LayoutGrid;
  return <Icon strokeWidth={1.5} aria-hidden="true" />;
}

/** "Runs on this PC", or what is missing: a model for each capability no installed model offers. */
function statusText(app: AppSummary): string {
  if (app.runs_here) return 'Runs on this PC';
  const missing = (app.missing ?? []).map((capability) => CAPABILITY_LABELS[capability] ?? capability);
  return missing.length > 0 ? `Needs a model for ${missing.join(' and ')}` : 'Needs a LoRA';
}

function bring(app: AppSummary): string {
  const items = (app.inputs ?? []).map((input) => input.label);
  if (app.prompt.label) items.push(app.prompt.default ? `${app.prompt.label.toLowerCase()} (optional)` : app.prompt.label.toLowerCase());
  return items.length > 0 ? items.join(', ') : 'Nothing';
}

function AppCard({ app, featured = false }: { app: AppSummary; featured?: boolean }) {
  return (
    <li className={`panel stack app-card${featured ? ' app-card--featured' : ''}`}>
      <div className="cw-preset__frame">
        <AppIcon app={app} />
      </div>
      <div className="stack stack--tight">
        {featured ? <span className="text-caption cw-muted">Featured</span> : null}
        <h2 className={featured ? 'text-heading' : 'panel__title'}>{app.name}</h2>
        {app.description ? <p>{app.description}</p> : null}
        <dl className="kv">
          <dt>You bring</dt>
          <dd>{bring(app)}</dd>
          <dt>You get</dt>
          <dd>{app.output.description}</dd>
        </dl>
        <p className={`text-caption${app.runs_here ? '' : ' cw-muted'}`}>
          {statusText(app)}
          {app.usage_count > 0 ? ` · used ${app.usage_count}×` : ''}
        </p>
        <div className="form-row">
          <a className={`cw-btn ${app.runs_here ? 'cw-btn--primary' : 'cw-btn--secondary'} cw-btn--sm`} href={`#/apps/${app.id}`}>
            <Play strokeWidth={1.5} aria-hidden="true" />
            {app.runs_here ? 'Start' : 'Open'}
          </a>
          {!app.runs_here ? (
            <a className="cw-btn cw-btn--ghost cw-btn--sm" href="#/system/models">
              Install a model
            </a>
          ) : null}
        </div>
      </div>
    </li>
  );
}

export function AppsView() {
  const segments = useHashSegments();
  const apps = useApi((signal) => api.apps(signal));
  const openId = segments[0] === 'apps' ? (segments[1] ?? '') : '';
  const open = openId ? (apps.data?.items ?? []).find((app) => app.id === openId) : undefined;

  if (openId) {
    if (apps.error) return <AppsError error={apps.error} reload={apps.reload} />;
    if (apps.loading && !apps.data) return <div className="view" />;
    if (!open)
      return (
        <div className="view">
          <a className="text-label" href="#/apps">
            <ArrowLeft strokeWidth={1.5} aria-hidden="true" /> All apps
          </a>
          <EmptyState title="This app does not exist">
            <p>It may have been removed from the data folder&apos;s recipes.</p>
          </EmptyState>
        </div>
      );
    return <AppRunner key={`${open.id}-${open.recipe.version}`} app={open} />;
  }
  return <AppGrid items={apps.data?.items ?? []} loading={apps.loading} error={apps.error} reload={apps.reload} />;
}

function AppsError({ error, reload }: { error: unknown; reload: () => void }) {
  return (
    <div className="view">
      <ErrorBanner title="Could not load the apps" error={error} action={<RetryButton onClick={reload} />} />
    </div>
  );
}

function AppGrid({ items, loading, error, reload }: { items: AppSummary[]; loading: boolean; error: unknown; reload: () => void }) {
  const [category, setCategory] = useState<Category | null>(null);
  const [importing, setImporting] = useState(false);
  const [importError, setImportError] = useState<unknown>();
  const [imported, setImported] = useState<string | null>(null);
  const fileInput = useRef<HTMLInputElement>(null);
  const categories = useMemo(() => [...new Set(items.map((app) => app.category))], [items]);
  const shown = items.filter((app) => category === null || app.category === category);
  const featured = category === null ? shown.find((app) => app.featured) : undefined;
  const rest = shown.filter((app) => app !== featured);

  const importFile = (file: File) => {
    setImportError(undefined);
    setImported(null);
    if (file.size > MAX_FILE_BYTES) {
      setImportError(new Error(`${file.name} is larger than 256 KiB, so it is no app file; it was not imported.`));
      return;
    }
    setImporting(true);
    readText(file)
      .then((text) => api.importRecipe(text))
      .then((result) => {
        setImported(`Imported ${result.recipe.name} as ${result.file}.`);
        reload();
      })
      .catch((failure: unknown) => setImportError(failure))
      .finally(() => setImporting(false));
  };

  return (
    <div className="view">
      <header className="view__head">
        <div>
          <h1 className="view__title">Apps</h1>
          <p className="cw-muted">Ready-made workflows. Bring your material and get a finished piece.</p>
        </div>
        <div>
          <button type="button" className="cw-btn cw-btn--secondary" disabled={importing} onClick={() => fileInput.current?.click()}>
            <Upload strokeWidth={1.5} aria-hidden="true" />
            {importing ? 'Importing' : 'Import an app file'}
          </button>
          <input
            ref={fileInput}
            type="file"
            accept=".yaml,.yml"
            hidden
            aria-label="App file"
            onChange={(event) => {
              const file = event.target.files?.[0];
              event.target.value = '';
              if (file) importFile(file);
            }}
          />
        </div>
      </header>

      {categories.length > 1 ? (
        <nav className="seg" aria-label="Category">
          <button type="button" aria-pressed={category === null} onClick={() => setCategory(null)}>
            All {items.length}
          </button>
          {categories.map((item) => (
            <button key={item} type="button" aria-pressed={category === item} onClick={() => setCategory(item)}>
              {CATEGORY_LABELS[item] ?? item}
            </button>
          ))}
        </nav>
      ) : null}

      <p className="sr-only" role="status">
        {imported ?? ''}
      </p>
      {imported ? <p className="cw-muted">{imported}</p> : null}
      {importError ? <ErrorBanner title="The file was not imported" error={importError} /> : null}
      {error ? <ErrorBanner title="Could not load the apps" error={error} action={<RetryButton onClick={reload} />} /> : null}
      {!loading && !error && items.length === 0 ? (
        <EmptyState title="No apps">
          <p>Import an app file someone shared with you.</p>
        </EmptyState>
      ) : null}

      {featured ? (
        <ul className="app-featured" aria-label="Featured app">
          <AppCard app={featured} featured />
        </ul>
      ) : null}
      {rest.length > 0 ? (
        <ul className="preset-grid" aria-label="Apps">
          {rest.map((app) => (
            <AppCard key={`${app.id}-${app.recipe.version}`} app={app} />
          ))}
        </ul>
      ) : null}
    </div>
  );
}

/** The value a form field holds for a parameter, as typed: text fields keep their text until it is sent. */
function initialValues(app: AppSummary): Record<string, ParameterValue> {
  return Object.fromEntries((app.parameters ?? []).map((parameter) => [parameter.name, parameter.default]));
}

/** A number field's text as a number within the parameter's bounds, or undefined when it is none. */
function parseNumber(text: string, parameter: Schemas['AppParameter']): number | undefined {
  if (text.trim() === '') return undefined;
  const value = Number(text);
  if (!Number.isFinite(value) || (parameter.kind === 'integer' && !Number.isInteger(value))) return undefined;
  if (parameter.minimum != null && value < parameter.minimum) return undefined;
  if (parameter.maximum != null && value > parameter.maximum) return undefined;
  return value;
}

interface FilledInput {
  image: InputImage | null;
  castId: string | null;
  busy: boolean;
}

function AppRunner({ app }: { app: AppSummary }) {
  const [prompt, setPrompt] = useState('');
  const [values, setValues] = useState<Record<string, ParameterValue>>(() => initialValues(app));
  const [texts, setTexts] = useState<Record<string, string>>(() =>
    Object.fromEntries(Object.entries(initialValues(app)).map(([name, value]) => [name, String(value)])),
  );
  const [inputs, setInputs] = useState<Record<string, FilledInput>>({});
  const [estimate, setEstimate] = useState<EstimateState>({ status: 'idle' });
  const [submitting, setSubmitting] = useState(false);
  const [submitError, setSubmitError] = useState<unknown>();
  const tracked = useTrackedJob();
  const cast = useApi((signal) => (app.inputs ?? []).some((input) => input.cast) ? api.cast(signal) : Promise.resolve(null));

  const trimmed = prompt.trim();
  const promptText = trimmed || app.prompt.default || '';
  const numbersInvalid = (app.parameters ?? []).some(
    (parameter) => (parameter.kind === 'integer' || parameter.kind === 'number') && parseNumber(texts[parameter.name] ?? '', parameter) === undefined,
  );
  const missingInput = (app.inputs ?? []).find((input) => !inputs[input.role]?.image);
  const busyInput = (app.inputs ?? []).find((input) => inputs[input.role]?.busy);

  const request: JobRequest | null = useMemo(() => {
    if (!promptText || missingInput || busyInput || numbersInvalid) return null;
    const filled = (app.inputs ?? []).map((input) => inputs[input.role] as FilledInput);
    const castIds = [...new Set(filled.map((item) => item.castId).filter((id): id is string => id !== null))];
    const dataClass = filled.reduce((current, item) => stricter(current, item.image?.dataClass ?? 'private'), 'private' as Schemas['DataClass']);
    return {
      capability: app.capability,
      prompt: promptText,
      inputs: (app.inputs ?? []).map((input) => ({ sha256: (inputs[input.role] as FilledInput).image?.asset.sha256 ?? '', role: input.role })),
      recipe: { id: app.recipe.id, version: app.recipe.version, params: values },
      data_class: dataClass,
      quality: 'balanced',
      priority: 'interactive',
      count: 1,
      candidates: 1,
      cast: castIds,
    } as JobRequest;
  }, [app, promptText, inputs, values, missingInput, busyInput, numbersInvalid]);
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
        .estimate(request, controller.signal)
        .then((result) => setEstimate({ status: 'done', estimate: result }))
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

  let blocker: string | null = null;
  if (!promptText) blocker = `Enter ${app.prompt.label?.toLowerCase() ?? 'a prompt'}`;
  else if (busyInput) blocker = `Uploading the ${busyInput.label.toLowerCase()}`;
  else if (missingInput) blocker = `Add the ${missingInput.label.toLowerCase()}`;
  else if (numbersInvalid) blocker = 'Check the numbers';
  else if (submitting) blocker = 'Submitting';
  else if (estimate.status === 'loading' || estimate.status === 'idle') blocker = 'Estimating';
  else if (estimate.status === 'error') blocker = 'Estimate unavailable';
  else if (!estimate.estimate.feasible) blocker = 'No model can run this app';

  const submit = (event: FormEvent) => {
    event.preventDefault();
    if (!request || blocker) return;
    setSubmitting(true);
    setSubmitError(undefined);
    tracked.begin();
    api
      .submitJob(request)
      .then((job) => tracked.track(job))
      .catch((error: unknown) => {
        tracked.abandon();
        const infeasible = asEstimate(error);
        if (infeasible) setEstimate({ status: 'done', estimate: infeasible });
        else setSubmitError(error);
      })
      .finally(() => setSubmitting(false));
  };

  const setParameter = (name: string, value: ParameterValue) => setValues((current) => ({ ...current, [name]: value }));

  return (
    <div className="view">
      <a className="text-label" href="#/apps">
        <ArrowLeft strokeWidth={1.5} aria-hidden="true" /> All apps
      </a>
      <header className="view__head">
        <div>
          <h1 className="view__title">{app.name}</h1>
          {app.description ? <p className="cw-muted">{app.description}</p> : null}
        </div>
      </header>
      {!app.runs_here ? (
        <p className="cw-muted">
          {statusText(app)}. Install one under <a href="#/system/models">System, Models</a>; the estimate below names what is missing.
        </p>
      ) : null}

      <form className="create" onSubmit={submit} noValidate>
        <aside className="panel stack create__settings" aria-label="Your material">
          {(app.inputs ?? []).map((input) => (
            <AppInputControl
              key={input.role}
              input={input}
              castEntries={cast.data?.items ?? []}
              upscale={app.capability === 'upscale'}
              onChange={(filled) => setInputs((current) => ({ ...current, [input.role]: filled }))}
            />
          ))}
          {(app.parameters ?? []).map((parameter) => (
            <ParameterField
              key={parameter.name}
              parameter={parameter}
              value={values[parameter.name] ?? parameter.default}
              text={texts[parameter.name] ?? ''}
              onText={(text) => {
                setTexts((current) => ({ ...current, [parameter.name]: text }));
                const value = parseNumber(text, parameter);
                if (value !== undefined) setParameter(parameter.name, value);
              }}
              onValue={(value) => setParameter(parameter.name, value)}
            />
          ))}
          <dl className="kv">
            <dt>You get</dt>
            <dd>{app.output.description}</dd>
            {app.duration_s != null ? (
              <>
                <dt>Length</dt>
                <dd>{formatDuration(app.duration_s)}</dd>
              </>
            ) : null}
          </dl>
        </aside>
        <div className="stack create__main">
          <div className="panel stack composer">
            {app.prompt.label ? (
              <label className="cw-field">
                <span className="cw-field__label">{app.prompt.label}</span>
                <textarea
                  className="cw-input prompt-input"
                  value={prompt}
                  maxLength={4000}
                  rows={3}
                  placeholder={app.prompt.placeholder ?? undefined}
                  onChange={(event) => setPrompt(event.target.value)}
                />
                <span className="cw-field__hint">{app.prompt.default ? 'Optional.' : 'Required.'}</span>
              </label>
            ) : null}
            {submitError ? <ErrorBanner title="The app did not start" error={submitError} /> : null}
            <div>
              <button type="submit" className="cw-btn cw-btn--primary" disabled={blocker !== null}>
                {blocker === null ? <Play strokeWidth={1.5} aria-hidden="true" /> : null}
                {blocker ?? 'Start'}
              </button>
            </div>
          </div>
          <EstimatePanel
            state={estimate}
            hasRequest={request !== null}
            hint={missingInput ? `Add the ${missingInput.label.toLowerCase()} to get an estimate.` : 'Fill in the form to get an estimate.'}
          />
          <p className="sr-only" role="status">
            {tracked.job ? jobAnnouncement(tracked.job) : ''}
          </p>
          {tracked.job ? <JobPanel job={tracked.job} /> : null}
        </div>
      </form>
    </div>
  );
}

function ParameterField({
  parameter,
  value,
  text,
  onText,
  onValue,
}: {
  parameter: Schemas['AppParameter'];
  value: ParameterValue;
  text: string;
  onText: (text: string) => void;
  onValue: (value: ParameterValue) => void;
}) {
  const hint = parameter.description ? <span className="cw-field__hint">{parameter.description}</span> : null;
  if (parameter.kind === 'toggle')
    return (
      <label className="check">
        <input type="checkbox" checked={value === true} onChange={(event) => onValue(event.target.checked)} />
        {parameter.label}
      </label>
    );
  if (parameter.kind === 'choice') {
    const choices = parameter.choices ?? [];
    return (
      <label className="cw-field">
        <span className="cw-field__label">{parameter.label}</span>
        <select
          className="cw-select"
          value={String(choices.indexOf(value))}
          onChange={(event) => {
            const chosen = choices[Number(event.target.value)];
            if (chosen !== undefined) onValue(chosen);
          }}
        >
          {choices.map((choice, index) => (
            <option key={String(choice)} value={String(index)}>
              {typeof choice === 'number' && parameter.name === 'scale' ? `x${choice}` : String(choice)}
            </option>
          ))}
        </select>
        {hint}
      </label>
    );
  }
  if (parameter.kind === 'integer' || parameter.kind === 'number') {
    const invalid = parseNumber(text, parameter) === undefined;
    return (
      <label className="cw-field" data-invalid={invalid ? 'true' : undefined}>
        <span className="cw-field__label">{parameter.label}</span>
        <input
          className="cw-input cw-input--mono number-input"
          inputMode={parameter.kind === 'integer' ? 'numeric' : 'decimal'}
          value={text}
          aria-invalid={invalid}
          onChange={(event) => onText(event.target.value)}
        />
        {hint}
      </label>
    );
  }
  return (
    <label className="cw-field">
      <span className="cw-field__label">{parameter.label}</span>
      <input className="cw-input" value={String(value)} maxLength={500} onChange={(event) => onValue(event.target.value)} />
      {hint}
    </label>
  );
}

/** One input of an app: a file (an image, or also a clip where the app takes one) or, where allowed, a cast entry's cover. */
function AppInputControl({
  input,
  castEntries,
  upscale,
  onChange,
}: {
  input: Schemas['AppInput'];
  castEntries: CastSummary[];
  /** The app enlarges the input itself, so a clip is shown as a clip, not by its last frame. */
  upscale: boolean;
  onChange: (filled: FilledInput) => void;
}) {
  const clips = (input.media ?? []).includes('video');
  const [castId, setCastId] = useState<string | null>(null);
  const [castError, setCastError] = useState<unknown>();
  const state = useInputImage('private', true, () => setCastId(null), clips);
  const usable = castEntries.filter((entry) => (entry.references ?? []).length > 0);

  useEffect(() => {
    onChange({ image: state.image, castId: state.image ? castId : null, busy: state.uploading !== null || state.tooLoose });
    // onChange is a new closure on every render of the form; these values decide what the form holds.
  }, [state.image, state.uploading, state.tooLoose, castId]);

  const useCast = (id: string) => {
    const entry = usable.find((item) => item.id === id);
    const cover = entry?.references?.[0];
    if (!entry || !cover) return;
    setCastError(undefined);
    api
      .asset(cover)
      .then((asset: Asset) => {
        state.setImage({ asset, file: null, dataClass: asset.data_class });
        state.setError(undefined);
        setCastId(entry.id);
      })
      .catch((error: unknown) => setCastError(error));
  };

  const entry = castId ? usable.find((item) => item.id === castId) : undefined;
  const accept = clips ? [...UPLOAD_IMAGE_TYPES, ...UPLOAD_CLIP_TYPES] : UPLOAD_IMAGE_TYPES;
  const hint = entry
    ? `The cover image of ${entry.name}; the cast entry joins the job.`
    : clips
      ? 'PNG, JPEG or WebP, or an MP4 or WebM clip, stored in the Library.'
      : 'PNG, JPEG or WebP, stored in the Library.';
  return (
    <>
      <ImageInputField
        label={input.label}
        image={state.image?.asset ?? null}
        uploading={state.uploading}
        error={state.error ?? castError}
        onChoose={state.choose}
        onRemove={state.remove}
        accept={accept}
        hint={hint}
        clipNote={upscale ? 'Enlarged with its frames and sound' : null}
      >
        {input.cast && usable.length > 0 ? (
          <select
            className="cw-select"
            aria-label={`${input.label} from Cast`}
            value=""
            onChange={(event) => {
              if (event.target.value) useCast(event.target.value);
            }}
          >
            <option value="">Or take one from Cast</option>
            {usable.map((item) => (
              <option key={item.id} value={item.id}>
                {item.name}
              </option>
            ))}
          </select>
        ) : null}
      </ImageInputField>
    </>
  );
}
