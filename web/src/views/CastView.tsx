// Cast (#14): characters, real people, products, pets, places and styles that stay the same in every shot. Each entry has reference
// photos and a description; Create adds entries to a job. A real person's entry needs their consent (the core keeps it as
// its own record with the text version) and is Biometric, so its photos and jobs stay on this PC. Photos upload when
// the entry is created, with the entry's data class. An entry can train a LoRA (#15) on its photos: a batch job on this
// PC that makes way for Create jobs; later jobs with the entry apply the newest LoRA of the routed model's family.

import { ImagePlus, Sparkles, Trash2, UserPlus } from 'lucide-react';
import { useRef, useState, type FormEvent } from 'react';

import {
  api,
  assetContentUrl,
  type CastKind,
  type CastLora,
  type CastSummary,
  type DataClass,
  type Estimate,
  type JobRequest,
} from '../api/client';
import { ConfirmDialog } from '../components/ConfirmDialog';
import { DataClassTag } from '../components/DataClassTag';
import { EmptyState, ErrorBanner, RetryButton } from '../components/Feedback';
import { useApi } from '../lib/useApi';

export const KINDS: readonly { id: CastKind; label: string }[] = [
  { id: 'person', label: 'Person' },
  { id: 'fictional', label: 'Fictional' },
  { id: 'product', label: 'Product' },
  { id: 'pet', label: 'Pet' },
  { id: 'place', label: 'Place' },
  { id: 'style', label: 'Style' },
];
const KIND_WORDS: Record<CastKind, string> = { person: 'Real person', fictional: 'Fictional', product: 'Product', pet: 'Pet', place: 'Place', style: 'Style' };
const MAX_PHOTOS = 20;

/** "Real person · in 14 shots" */
export function castMeta(entry: CastSummary): string {
  const shots = entry.shots === 1 ? 'in 1 shot' : `in ${entry.shots ?? 0} shots`;
  return `${KIND_WORDS[entry.kind]} · ${shots}`;
}

/** "FLUX.2 Klein 4B · 1500 steps · 6 photos" */
export function loraMeta(lora: CastLora): string {
  const photos = lora.images === 1 ? '1 photo' : `${lora.images} photos`;
  return `${lora.family} · ${lora.steps} steps · ${photos}`;
}

/** The request that trains a LoRA for `entry`: its photos, its name and description as the caption, the model's defaults. */
export function trainingRequest(entry: CastSummary): JobRequest {
  return {
    capability: 'lora_training',
    prompt: entry.description ? `${entry.name}, ${entry.description}` : entry.name,
    cast: [entry.id],
    priority: 'batch',
    data_class: entry.data_class,
    quality: 'balanced',
    count: 1,
    candidates: 1,
    cast_loras: false,
  };
}

function Training({ entry, onDone }: { entry: CastSummary; onDone: () => void }) {
  const [estimate, setEstimate] = useState<Estimate | null>(null);
  const [state, setState] = useState<'idle' | 'checking' | 'starting' | 'queued'>('idle');
  const [error, setError] = useState<unknown>();

  const check = () => {
    setState('checking');
    setError(undefined);
    api
      .estimate(trainingRequest(entry))
      .then((answer) => setEstimate(answer))
      .catch((failure: unknown) => setError(failure))
      .finally(() => setState('idle'));
  };
  const start = () => {
    setState('starting');
    setError(undefined);
    api
      .submitJob(trainingRequest(entry))
      .then(() => {
        setState('queued');
        setEstimate(null);
        onDone();
      })
      .catch((failure: unknown) => {
        setError(failure);
        setState('idle');
      });
  };

  if (state === 'queued') {
    return (
      <p className="text-caption cw-muted" role="status">
        Training queued. It runs when the GPU is free; follow it in the <a href="#/queue">Queue</a>.
      </p>
    );
  }
  const photos = entry.references?.length ?? 0;
  return (
    <div className="stack stack--tight" aria-label={`Train ${entry.name}`}>
      {estimate === null ? (
        <div className="form-row">
          <button type="button" className="cw-btn cw-btn--secondary cw-btn--sm" disabled={state !== 'idle'} onClick={check}>
            <Sparkles strokeWidth={1.5} aria-hidden="true" />
            Train a LoRA
          </button>
        </div>
      ) : estimate.feasible && estimate.route ? (
        <>
          <p className="text-caption">
            Trains for {estimate.route.model_id} on {photos === 1 ? '1 photo' : `${photos} photos`}, on this PC. Create jobs go first.
          </p>
          <div className="form-row">
            <button type="button" className="cw-btn cw-btn--primary cw-btn--sm" disabled={state !== 'idle'} onClick={start}>
              Start training
            </button>
            <button type="button" className="cw-btn cw-btn--ghost cw-btn--sm" onClick={() => setEstimate(null)}>
              Cancel
            </button>
          </div>
        </>
      ) : (
        <div className="notice stack stack--tight" role="status">
          <p className="notice__head">Training is not possible here yet</p>
          <p className="notice__body">{estimate.reasons?.[estimate.reasons.length - 1] ?? 'No model can train this entry.'}</p>
          <div className="form-row">
            <button type="button" className="cw-btn cw-btn--ghost cw-btn--sm" onClick={() => setEstimate(null)}>
              Close
            </button>
          </div>
        </div>
      )}
      {error ? <ErrorBanner title="The training did not start" error={error} /> : null}
    </div>
  );
}

interface Draft {
  name: string;
  kind: CastKind;
  description: string;
  dataClass: DataClass;
  photos: File[];
  subject: string;
  consented: boolean;
}

const EMPTY: Draft = { name: '', kind: 'fictional', description: '', dataClass: 'private', photos: [], subject: '', consented: false };

function NewEntry({ onCreated, onCancel }: { onCreated: () => void; onCancel: () => void }) {
  const consent = useApi((signal) => api.castConsent(signal));
  const [draft, setDraft] = useState<Draft>(EMPTY);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<unknown>();
  const photoInput = useRef<HTMLInputElement>(null);
  const person = draft.kind === 'person';

  let blocker: string | null = null;
  if (draft.name.trim() === '') blocker = 'Name the cast member';
  else if (draft.photos.length === 0) blocker = 'Add at least one photo';
  else if (person && (!draft.consented || draft.subject.trim() === '')) blocker = 'Confirm the consent';
  else if (person && !consent.data) blocker = 'Loading the consent text';
  else if (saving) blocker = 'Saving';

  const update = <K extends keyof Draft>(key: K, value: Draft[K]) => setDraft((current) => ({ ...current, [key]: value }));

  const submit = (event: FormEvent) => {
    event.preventDefault();
    if (blocker) return;
    setSaving(true);
    setError(undefined);
    const dataClass: DataClass = person ? 'biometric' : draft.dataClass;
    Promise.all(draft.photos.map((file) => api.uploadImage(file, dataClass)))
      .then((assets) =>
        api.createCast({
          kind: draft.kind,
          name: draft.name.trim(),
          description: draft.description.trim() || null,
          references: [...new Set(assets.map((asset) => asset.sha256))],
          data_class: person ? null : draft.dataClass,
          consent: person && consent.data ? { subject: draft.subject.trim(), text_version: consent.data.version, confirmed: true } : null,
        }),
      )
      .then(() => onCreated())
      .catch((failure: unknown) => setError(failure))
      .finally(() => setSaving(false));
  };

  return (
    <form className="panel stack" aria-label="New cast member" onSubmit={submit}>
      <h2 className="panel__title">New cast member</h2>
      <label className="cw-field">
        <span className="cw-field__label">Name</span>
        <input className="cw-input" value={draft.name} maxLength={80} onChange={(event) => update('name', event.target.value)} />
      </label>
      <div className="cw-field">
        <span className="cw-field__label">Kind</span>
        <nav className="seg" aria-label="Kind">
          {KINDS.map((kind) => (
            <button key={kind.id} type="button" aria-pressed={draft.kind === kind.id} onClick={() => update('kind', kind.id)}>
              {kind.label}
            </button>
          ))}
        </nav>
        <span className="cw-field__hint">Person means a real person. A made-up character is Fictional.</span>
      </div>
      <label className="cw-field">
        <span className="cw-field__label">Description</span>
        <textarea
          className="cw-input"
          rows={2}
          maxLength={1000}
          value={draft.description}
          placeholder="What stays the same: face, hair, clothes, colours"
          onChange={(event) => update('description', event.target.value)}
        />
        <span className="cw-field__hint">
          Added to the prompt of every job with this cast member. Recommended: models that use the photos keep the look reliably only
          when the description names it.
        </span>
      </label>
      {!person ? (
        <div className="cw-field">
          <span className="cw-field__label">Data class</span>
          <nav className="seg" aria-label="Data class">
            {(['private', 'public'] as const).map((value) => (
              <button key={value} type="button" aria-pressed={draft.dataClass === value} onClick={() => update('dataClass', value)}>
                {value === 'private' ? 'Private' : 'Public'}
              </button>
            ))}
          </nav>
        </div>
      ) : null}
      <div className="cw-field">
        <span className="cw-field__label">Photos</span>
        <span className="cw-field__hint">
          Different angles and light, the subject clearly visible, one subject per photo. {draft.photos.length} of up to {MAX_PHOTOS} photos.
        </span>
        {draft.photos.length > 0 ? (
          <ul className="text-caption cw-muted" aria-label="Chosen photos">
            {draft.photos.map((file, index) => (
              <li key={`${file.name}-${index}`}>{file.name}</li>
            ))}
          </ul>
        ) : null}
        <div className="form-row">
          <button type="button" className="cw-btn cw-btn--secondary cw-btn--sm" onClick={() => photoInput.current?.click()}>
            <ImagePlus strokeWidth={1.5} aria-hidden="true" />
            Add photos
          </button>
          {draft.photos.length > 0 ? (
            <button type="button" className="cw-btn cw-btn--ghost cw-btn--sm" onClick={() => update('photos', [])}>
              Clear
            </button>
          ) : null}
        </div>
        <input
          ref={photoInput}
          type="file"
          accept="image/png,image/jpeg,image/webp"
          multiple
          hidden
          aria-label="Photos"
          onChange={(event) => {
            const files = Array.from(event.target.files ?? []);
            event.target.value = '';
            setDraft((current) => ({ ...current, photos: [...current.photos, ...files].slice(0, MAX_PHOTOS) }));
          }}
        />
      </div>
      {person ? (
        <div className="notice stack stack--tight" aria-label="Consent">
          <p className="notice__head">This is a real person's face</p>
          <p className="notice__body">{consent.data?.text ?? 'Loading the consent text.'}</p>
          <label className="cw-field">
            <span className="cw-field__label">Who agreed</span>
            <input className="cw-input" value={draft.subject} maxLength={200} onChange={(event) => update('subject', event.target.value)} />
          </label>
          <label className="check">
            <input type="checkbox" checked={draft.consented} onChange={(event) => update('consented', event.target.checked)} />
            I have {draft.subject.trim() || 'this person'}'s consent to create and use this likeness.
          </label>
          {consent.error ? <ErrorBanner title="Could not load the consent text" error={consent.error} action={<RetryButton onClick={consent.reload} />} /> : null}
        </div>
      ) : null}
      {error ? <ErrorBanner title="The cast member was not saved" error={error} /> : null}
      <div className="form-actions">
        <button type="button" className="cw-btn cw-btn--ghost" onClick={onCancel}>
          Cancel
        </button>
        <button type="submit" className="cw-btn cw-btn--primary" disabled={blocker !== null} title={blocker ?? undefined}>
          {person ? 'Confirm consent and save' : 'Save'}
        </button>
      </div>
    </form>
  );
}

export function CastView() {
  const cast = useApi((signal) => api.cast(signal));
  const [adding, setAdding] = useState(false);
  const [confirm, setConfirm] = useState<CastSummary | null>(null);
  const [confirmLora, setConfirmLora] = useState<{ entry: CastSummary; lora: CastLora } | null>(null);
  const [deleteError, setDeleteError] = useState<unknown>();
  const items = cast.data?.items ?? [];

  const remove = (entry: CastSummary) => {
    setConfirm(null);
    setDeleteError(undefined);
    api
      .deleteCast(entry.id)
      .then(() => cast.reload())
      .catch((error: unknown) => setDeleteError(error));
  };
  const removeLora = ({ entry, lora }: { entry: CastSummary; lora: CastLora }) => {
    setConfirmLora(null);
    setDeleteError(undefined);
    api
      .deleteCastLora(entry.id, lora.id)
      .then(() => cast.reload())
      .catch((error: unknown) => setDeleteError(error));
  };

  return (
    <div className="view">
      <header className="view__head">
        <div>
          <h1 className="view__title">Cast</h1>
          <p className="cw-muted">Characters, faces, pets, products, places and looks that stay the same in every shot.</p>
        </div>
        {!adding ? (
          <button type="button" className="cw-btn cw-btn--primary" onClick={() => setAdding(true)}>
            <UserPlus strokeWidth={1.5} aria-hidden="true" />
            New cast member
          </button>
        ) : null}
      </header>

      {adding ? (
        <NewEntry
          onCancel={() => setAdding(false)}
          onCreated={() => {
            setAdding(false);
            cast.reload();
          }}
        />
      ) : null}
      {cast.error ? <ErrorBanner title="Could not load the cast" error={cast.error} action={<RetryButton onClick={cast.reload} />} /> : null}
      {deleteError ? <ErrorBanner title="The cast member was not deleted" error={deleteError} /> : null}

      {!cast.loading && !cast.error && items.length === 0 && !adding ? (
        <EmptyState title="No cast members yet">
          <p>Add a character, a person, a product, a pet, a place or a look with a few pictures, then pick it in Create.</p>
        </EmptyState>
      ) : null}

      <ul className="preset-grid" aria-label="Cast members">
        {items.map((entry) => (
          <li key={entry.id} className="panel stack">
            <div className="cw-preset__frame">
              {entry.references?.[0] ? <img src={assetContentUrl(entry.references[0])} alt="" className="cast__cover" /> : null}
            </div>
            <div className="form-row">
              <h2 className="panel__title">{entry.name}</h2>
              <DataClassTag value={entry.data_class} />
            </div>
            <p className="text-caption cw-muted">{castMeta(entry)}</p>
            {entry.description ? (
              <p>{entry.description}</p>
            ) : (
              <p className="text-caption cw-muted">No description: models that use the photos may not keep the look.</p>
            )}
            {entry.consent ? <p className="text-caption cw-muted">Consent of {entry.consent.subject}</p> : null}
            {entry.loras && entry.loras.length > 0 ? (
              <ul className="stack stack--tight" aria-label={`LoRAs of ${entry.name}`}>
                {entry.loras.map((lora, index) => (
                  <li key={lora.id} className="form-row">
                    <span className="text-caption">
                      LoRA: {loraMeta(lora)}
                      {entry.loras?.findIndex((other) => other.family === lora.family) === index ? '' : ' (older)'}
                    </span>
                    <button
                      type="button"
                      className="cw-btn cw-btn--ghost cw-btn--sm"
                      aria-label={`Delete LoRA ${loraMeta(lora)}`}
                      onClick={() => setConfirmLora({ entry, lora })}
                    >
                      <Trash2 strokeWidth={1.5} aria-hidden="true" />
                    </button>
                  </li>
                ))}
              </ul>
            ) : null}
            <Training entry={entry} onDone={cast.reload} />
            <div className="form-row">
              <button type="button" className="cw-btn cw-btn--ghost cw-btn--sm" onClick={() => setConfirm(entry)}>
                <Trash2 strokeWidth={1.5} aria-hidden="true" />
                Delete
              </button>
            </div>
          </li>
        ))}
      </ul>

      {confirm ? (
        <ConfirmDialog title={`Delete ${confirm.name}?`} confirmLabel="Delete" onConfirm={() => remove(confirm)} onCancel={() => setConfirm(null)}>
          <p>
            The entry goes; its photos stay in the Library and the shots made with it keep their record.
            {confirm.consent ? ' The consent record stays, marked withdrawn.' : ''}
            {confirm.loras && confirm.loras.length > 0 ? ' Its trained LoRAs are deleted.' : ''}
          </p>
        </ConfirmDialog>
      ) : null}
      {confirmLora ? (
        <ConfirmDialog
          title={`Delete this LoRA of ${confirmLora.entry.name}?`}
          confirmLabel="Delete"
          onConfirm={() => removeLora(confirmLora)}
          onCancel={() => setConfirmLora(null)}
        >
          <p>
            Later shots with {confirmLora.entry.name} use an older LoRA of the same model family, or none. Shots made with it keep their
            record.
          </p>
        </ConfirmDialog>
      ) : null}
    </div>
  );
}
