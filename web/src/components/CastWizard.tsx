// The guided way to a consistent cast member (#14, #15): create, variants, choose, train, try it. Each step sends the same
// requests as the manual way (Create with a start image and the entry, Photos, Train a LoRA, Create with the entry), so
// nothing here bypasses the core's checks; the guide only puts them in order and keeps its place per entry.

import { Check, Columns2, Images, Sparkles, Wand2 } from 'lucide-react';
import { useEffect, useRef, useState, type ReactNode } from 'react';

import { api, assetContentUrl, isAbort, type CastSummary, type Estimate, type Job } from '../api/client';
import { photoCount, references, trainingRequest } from '../lib/castPhotos';
import { ANGLES, FRESH, MIN_TRAINING_PHOTOS, STEPS, loadWizard, saveWizard, testRequest, variantRequest, type WizardState } from '../lib/castWizard';
import { useDropTarget } from '../lib/dragAsset';
import { formatDuration } from '../lib/format';
import { CastCompare, GridSizeControl, useGridSize, type PhotoState } from './CastCompare';
import { ErrorBanner } from './Feedback';
import { isTerminal } from './JobRow';

const POLL_MS = 3000;

/** The jobs with these ids, loaded at once and then every few seconds until each has ended. */
function useJobs(ids: readonly string[]): { jobs: Record<string, Job>; error: unknown } {
  const [jobs, setJobs] = useState<Record<string, Job>>({});
  const [error, setError] = useState<unknown>();
  const known = useRef<Record<string, Job>>({});
  const key = ids.join(',');
  useEffect(() => {
    const controller = new AbortController();
    let timer: number | undefined;
    const tick = () => {
      const open = ids.filter((id) => {
        const job = known.current[id];
        return !job || !isTerminal(job);
      });
      if (open.length === 0) return;
      Promise.all(open.map((id) => api.job(id, controller.signal)))
        .then((loaded) => {
          known.current = { ...known.current, ...Object.fromEntries(loaded.map((job) => [job.id, job])) };
          setJobs(known.current);
          setError(undefined);
          timer = window.setTimeout(tick, POLL_MS);
        })
        .catch((failure: unknown) => {
          if (isAbort(failure)) return;
          setError(failure);
          timer = window.setTimeout(tick, POLL_MS * 3);
        });
    };
    tick();
    return () => {
      controller.abort();
      window.clearTimeout(timer);
    };
    // `key` names the ids, so the effect restarts only when they change.
  }, [key]);
  return { jobs, error };
}

function progressText(job: Job | undefined): string {
  if (!job) return 'Loading';
  if (job.state === 'succeeded') return 'Done';
  if (job.state === 'failed') return job.error?.message ?? 'Failed';
  if (job.state === 'cancelled') return 'Cancelled';
  if (job.state === 'running' && job.progress) {
    const steps = job.progress.step != null && job.progress.total_steps ? ` · step ${job.progress.step} of ${job.progress.total_steps}` : '';
    const eta = job.eta_seconds != null ? ` · about ${formatDuration(job.eta_seconds)} left` : '';
    return `${Math.round(job.progress.percent)} %${steps}${eta}`;
  }
  return job.state === 'awaiting_approval' ? 'Waiting for approval' : 'Waiting for the GPU';
}

function Variants({ entry, state, update }: { entry: CastSummary; state: WizardState; update: (next: Partial<WizardState>) => void }) {
  const { jobs, error: loadError } = useJobs(state.variants);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>();
  const round = state.variants.slice(-ANGLES.length);
  const ended = round.filter((id) => jobs[id] && isTerminal(jobs[id]));
  const made = state.variants.filter((id) => jobs[id]?.state === 'succeeded').length;
  const running = round.length > 0 && ended.length < round.length;

  const start = () => {
    setBusy(true);
    setError(undefined);
    Promise.all(ANGLES.map((angle) => api.submitJob(variantRequest(entry, angle))))
      .then((submitted) => update({ variants: [...state.variants, ...submitted.map((job) => job.id)] }))
      .catch((failure: unknown) => setError(failure))
      .finally(() => setBusy(false));
  };

  return (
    <div className="stack stack--tight">
      <p className="cw-muted">
        An image-edit model turns the cover photo of {entry.name} into {ANGLES.length} images from different angles and in different
        light. In the next step you keep only the ones that look like {entry.name}.
      </p>
      {round.length === 0 ? (
        <div className="form-row">
          <button type="button" className="cw-btn cw-btn--primary cw-btn--sm" disabled={busy} onClick={start}>
            <Wand2 strokeWidth={1.5} aria-hidden="true" />
            Make {ANGLES.length} variants
          </button>
        </div>
      ) : (
        <>
          <ul className="stack stack--tight" aria-label="Variants">
            {round.map((id, index) => (
              <li key={id} className="text-caption">
                <span className="text-label">{ANGLES[index] ?? `Variant ${index + 1}`}</span>
                <span className="cw-muted"> · {progressText(jobs[id])}</span>
              </li>
            ))}
          </ul>
          <p className="text-caption cw-muted" role="status">
            {running ? `${ended.length} of ${round.length} variants ready` : `${made} variants made`}
          </p>
          <div className="form-row">
            <button type="button" className="cw-btn cw-btn--primary cw-btn--sm" disabled={running || made === 0} onClick={() => update({ step: 'choose' })}>
              <Images strokeWidth={1.5} aria-hidden="true" />
              Choose photos
            </button>
            {!running ? (
              <button type="button" className="cw-btn cw-btn--ghost cw-btn--sm" disabled={busy} onClick={start}>
                Make {ANGLES.length} more
              </button>
            ) : null}
          </div>
        </>
      )}
      {loadError ? <ErrorBanner title="Could not load the variants" error={loadError} /> : null}
      {error ? <ErrorBanner title="The variants were not started" error={error} /> : null}
    </div>
  );
}

function Choose({
  entry,
  state,
  update,
  onChanged,
}: {
  entry: CastSummary;
  state: WizardState;
  update: (next: Partial<WizardState>) => void;
  onChanged: (entry: CastSummary) => void;
}) {
  const { jobs } = useJobs(state.variants);
  const photos = references(entry);
  const outputs = state.variants.flatMap((id) => (jobs[id]?.state === 'succeeded' ? (jobs[id]?.outputs ?? []) : []));
  const [uploaded, setUploaded] = useState<string[]>([]);
  const candidates = [...new Set([...photos, ...outputs, ...uploaded])];
  const [chosen, setChosen] = useState<Set<string>>(() => new Set(photos));
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>();
  const [dropped, setDropped] = useState<Set<string>>(() => new Set());
  const [size, setSize] = useGridSize();
  const [comparing, setComparing] = useState<{ items: string[]; start: string } | null>(null);
  const count = chosen.size;
  const enough = count >= MIN_TRAINING_PHOTOS;
  // Photos dragged in from the desktop (or a Library item from another window) join the choice, chosen.
  const drop = useDropTarget(({ asset, files }) => {
    const add = (hashes: string[]) => {
      setUploaded((current) => [...current, ...hashes]);
      setChosen((current) => new Set([...current, ...hashes]));
    };
    if (asset) add([asset.sha256]);
    else if (files.length > 0) {
      setBusy(true);
      setError(undefined);
      Promise.all(files.map((file) => api.uploadImage(file, entry.data_class)))
        .then((assets) => add(assets.map((item) => item.sha256)))
        .catch((failure: unknown) => setError(failure))
        .finally(() => setBusy(false));
    }
  });
  const photoState = (sha256: string): PhotoState => (chosen.has(sha256) ? 'chosen' : dropped.has(sha256) ? 'dropped' : 'open');
  const decide = (sha256: string, keep: boolean) => {
    setChosen((current) => {
      const next = new Set(current);
      if (keep) next.add(sha256);
      else next.delete(sha256);
      return next;
    });
    setDropped((current) => {
      const next = new Set(current);
      if (keep) next.delete(sha256);
      else next.add(sha256);
      return next;
    });
  };

  const toggle = (sha256: string) =>
    setChosen((current) => {
      const next = new Set(current);
      if (next.has(sha256)) next.delete(sha256);
      else next.add(sha256);
      return next;
    });
  const save = () => {
    // The cover stays first when it is kept; the others keep the order they are shown in.
    const list = candidates.filter((sha256) => chosen.has(sha256)).slice(0, 20);
    setBusy(true);
    setError(undefined);
    api
      .updateCast(entry.id, { references: list })
      .then((updated) => {
        onChanged(updated);
        update({ step: 'train' });
      })
      .catch((failure: unknown) => setError(failure))
      .finally(() => setBusy(false));
  };

  return (
    <div className="stack stack--tight">
      <p className="cw-muted">
        Pick the photos where {entry.name} looks right: same face, hair, clothes and colours. Leave out any that drift. They become the
        reference photos; the others stay in the Library.
      </p>
      <div className="form-row">
        <GridSizeControl size={size} onChange={setSize} />
        <button
          type="button"
          className="cw-btn cw-btn--secondary cw-btn--sm"
          disabled={candidates.length < 2}
          onClick={() => setComparing({ items: candidates, start: candidates.find((sha256) => !photos.includes(sha256)) ?? candidates[0] ?? '' })}
        >
          <Columns2 strokeWidth={1.5} aria-hidden="true" />
          Compare side by side
        </button>
        <span className="text-caption cw-muted">Double-click a photo to compare it large with the cover. Drag in photos of your own.</span>
      </div>
      <ul
        className={`asset-grid asset-grid--${size} drop-target${drop.active ? ' drop-target--active' : ''}`}
        aria-label="Photos to choose from"
        {...drop.props}
      >
        {candidates.map((sha256) => {
          const original = photos.includes(sha256);
          const label = original ? `Photo ${sha256.slice(0, 8)}` : `Variant ${sha256.slice(0, 8)}`;
          return (
            <li key={sha256} className="asset">
              <button
                type="button"
                className="asset__frame"
                aria-pressed={chosen.has(sha256)}
                aria-label={label}
                onClick={() => toggle(sha256)}
                onDoubleClick={() => setComparing({ items: candidates, start: sha256 })}
              >
                <img src={assetContentUrl(sha256)} alt="" />
                {chosen.has(sha256) ? <Check className="cast-pick" strokeWidth={2} aria-hidden="true" /> : null}
              </button>
            </li>
          );
        })}
      </ul>
      <p className="text-caption cw-muted" role="status">
        {count} chosen · training needs at least {MIN_TRAINING_PHOTOS}
      </p>
      <div className="form-row">
        <button
          type="button"
          className="cw-btn cw-btn--primary cw-btn--sm"
          disabled={busy || !enough}
          title={enough ? undefined : `Choose at least ${MIN_TRAINING_PHOTOS} photos`}
          onClick={save}
        >
          Use {count} photos and continue
        </button>
        <button type="button" className="cw-btn cw-btn--ghost cw-btn--sm" disabled={busy} onClick={() => update({ step: 'variants' })}>
          Make more variants
        </button>
      </div>
      {error ? <ErrorBanner title="The photos were not saved" error={error} /> : null}
      {comparing ? (
        <CastCompare
          name={entry.name}
          items={comparing.items}
          anchors={photos}
          start={comparing.start}
          state={photoState}
          onDecide={decide}
          summary={`${count} chosen · training needs at least ${MIN_TRAINING_PHOTOS}`}
          onClose={() => setComparing(null)}
        />
      ) : null}
    </div>
  );
}

function Train({ entry, state, update }: { entry: CastSummary; state: WizardState; update: (next: Partial<WizardState>) => void }) {
  const [estimate, setEstimate] = useState<Estimate | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>();
  const { jobs, error: loadError } = useJobs(state.training ? [state.training] : []);
  const job = state.training ? jobs[state.training] : undefined;

  useEffect(() => {
    if (state.training) return;
    const controller = new AbortController();
    api
      .estimate(trainingRequest(entry), controller.signal)
      .then(setEstimate)
      .catch((failure: unknown) => {
        if (!isAbort(failure)) setError(failure);
      });
    return () => controller.abort();
  }, [entry, state.training]);

  const start = () => {
    setBusy(true);
    setError(undefined);
    api
      .submitJob(trainingRequest(entry))
      .then((submitted) => update({ training: submitted.id }))
      .catch((failure: unknown) => setError(failure))
      .finally(() => setBusy(false));
  };

  if (state.training) {
    const failed = job?.state === 'failed' || job?.state === 'cancelled';
    return (
      <div className="stack stack--tight">
        <p className="cw-muted">
          The LoRA learns {entry.name} from the {photoCount(references(entry).length)}. Create jobs go first; you can leave the guide and come
          back.
        </p>
        <p className="text-caption" role="status">
          Training · {progressText(job)}
        </p>
        <div className="form-row">
          {job?.state === 'succeeded' ? (
            <button type="button" className="cw-btn cw-btn--primary cw-btn--sm" onClick={() => update({ step: 'test' })}>
              <Sparkles strokeWidth={1.5} aria-hidden="true" />
              Try it
            </button>
          ) : null}
          {failed ? (
            <button type="button" className="cw-btn cw-btn--secondary cw-btn--sm" onClick={() => update({ training: null })}>
              Try again
            </button>
          ) : null}
        </div>
        {loadError ? <ErrorBanner title="Could not load the training" error={loadError} /> : null}
      </div>
    );
  }
  return (
    <div className="stack stack--tight">
      {estimate === null && !error ? <p className="text-caption cw-muted">Checking where the training can run</p> : null}
      {estimate?.feasible && estimate.route ? (
        <>
          <p className="cw-muted">
            Trains for {estimate.route.model_id} on the {photoCount(references(entry).length)}, on this PC
            {estimate.eta_seconds != null ? `, about ${formatDuration(estimate.eta_seconds)}` : ''}.
          </p>
          <div className="form-row">
            <button type="button" className="cw-btn cw-btn--primary cw-btn--sm" disabled={busy} onClick={start}>
              Start training
            </button>
          </div>
        </>
      ) : null}
      {estimate && !estimate.feasible ? (
        <div className="notice stack stack--tight" role="status">
          <p className="notice__head">Training is not possible here yet</p>
          <p className="notice__body">{estimate.reasons?.[estimate.reasons.length - 1] ?? 'No model can train this entry.'}</p>
          <div className="form-row">
            <button type="button" className="cw-btn cw-btn--secondary cw-btn--sm" onClick={() => update({ step: 'choose' })}>
              Back to choosing
            </button>
          </div>
        </div>
      ) : null}
      {error ? <ErrorBanner title="The training was not started" error={error} /> : null}
    </div>
  );
}

function TryIt({ entry, state, update, onFinish }: { entry: CastSummary; state: WizardState; update: (next: Partial<WizardState>) => void; onFinish: () => void }) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>();
  const { jobs } = useJobs(state.test ? [state.test] : []);
  const job = state.test ? jobs[state.test] : undefined;

  const start = () => {
    setBusy(true);
    setError(undefined);
    api
      .submitJob(testRequest(entry))
      .then((submitted) => update({ test: submitted.id }))
      .catch((failure: unknown) => setError(failure))
      .finally(() => setBusy(false));
  };

  return (
    <div className="stack stack--tight">
      <p className="cw-muted">A test image of {entry.name} in a new scene, with the trained LoRA.</p>
      {state.test ? (
        <p className="text-caption" role="status">
          Test image · {progressText(job)}
        </p>
      ) : null}
      {job?.state === 'succeeded' ? (
        <ul className="asset-grid" aria-label="Test image">
          {(job.outputs ?? []).map((sha256) => (
            <li key={sha256} className="asset">
              <a className="asset__frame" href={`#/library/${sha256}`}>
                <img src={assetContentUrl(sha256)} alt={`Test image ${sha256.slice(0, 8)}`} />
              </a>
            </li>
          ))}
        </ul>
      ) : null}
      <div className="form-row">
        {!state.test || (job && isTerminal(job)) ? (
          <button type="button" className="cw-btn cw-btn--secondary cw-btn--sm" disabled={busy} onClick={start}>
            <Sparkles strokeWidth={1.5} aria-hidden="true" />
            {state.test ? 'Make another' : 'Make a test image'}
          </button>
        ) : null}
        <a className="cw-btn cw-btn--primary cw-btn--sm" href={`#/create/image?cast=${encodeURIComponent(entry.id)}`} onClick={onFinish}>
          Continue in Create
        </a>
        <button type="button" className="cw-btn cw-btn--ghost cw-btn--sm" onClick={onFinish}>
          Finish
        </button>
      </div>
      {error ? <ErrorBanner title="The test image was not started" error={error} /> : null}
    </div>
  );
}

/**
 * The guide for `entry`, or with no entry yet its first step, `create` (the new-entry form, which hands the saved entry
 * back to the parent). `onClose` leaves the guide and keeps its place; finishing forgets it.
 */
export function CastWizard({
  entry,
  create,
  onChanged,
  onClose,
}: {
  entry: CastSummary | null;
  create: ReactNode;
  onChanged: (entry: CastSummary) => void;
  onClose: () => void;
}) {
  const [state, setState] = useState<WizardState>(() => (entry ? loadWizard(entry.id) : FRESH));
  const entryId = entry?.id ?? null;
  useEffect(() => {
    setState(entryId ? loadWizard(entryId) : FRESH);
  }, [entryId]);
  const update = (next: Partial<WizardState>) =>
    setState((current) => {
      const merged = { ...current, ...next };
      if (entryId) saveWizard(entryId, merged);
      return merged;
    });
  const finish = () => {
    if (entryId) saveWizard(entryId, null);
    onClose();
  };
  const current = entry ? state.step : 'create';
  const index = STEPS.findIndex((step) => step.id === current);

  return (
    <section className="panel stack" aria-label="Guided cast member">
      <div className="form-row">
        <h2 className="panel__title">{entry ? `Guided: ${entry.name}` : 'Guided: new cast member'}</h2>
        {entry ? (
          <button type="button" className="cw-btn cw-btn--ghost cw-btn--sm" onClick={onClose}>
            Leave the guide
          </button>
        ) : null}
      </div>
      <ol className="wizard-steps" aria-label="Steps">
        {STEPS.map((step, position) => (
          <li key={step.id} aria-current={position === index ? 'step' : undefined} className={position < index ? 'is-done' : undefined}>
            {position + 1}. {step.label}
          </li>
        ))}
      </ol>
      {!entry ? create : null}
      {entry && current === 'variants' ? <Variants entry={entry} state={state} update={update} /> : null}
      {entry && current === 'choose' ? <Choose entry={entry} state={state} update={update} onChanged={onChanged} /> : null}
      {entry && current === 'train' ? <Train entry={entry} state={state} update={update} /> : null}
      {entry && current === 'test' ? <TryIt entry={entry} state={state} update={update} onFinish={finish} /> : null}
    </section>
  );
}
