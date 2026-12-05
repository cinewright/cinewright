// Cast (#14): characters, real people, products, pets, places and styles that stay the same in every shot. Each entry has reference
// photos and a description; Create adds entries to a job. A real person's entry needs their consent (the core keeps it as
// its own record with the text version) and is Biometric, so its photos and jobs stay on this PC. Photos upload when
// the entry is created, with the entry's data class. An entry can train a LoRA (#15) on its photos: a batch job on this
// PC that makes way for Create jobs; later jobs with the entry apply the newest LoRA of the routed model's family.
// An entry can start from a Library item (`#/cast?from=<sha256>&t=<seconds>`): an image becomes its first photo as it is, a
// clip gives the frame its player shows when the entry is saved. The consent and the description work as for uploads, and an
// item's data class bounds the entry's: a Biometric item makes a Person entry, a Private one no Public entry.
// Each entry links to the Library filtered to it: its photos and the shots made with it.
// "Photos" (`#/cast?entry=<id>`) curates an entry's reference photos: remove one, make one the cover, upload more, or take over
// shots made with the entry. Only reference photos count for models that use photos and for LoRA training.

import { Images, ImagePlus, Sparkles, Trash2, UserCheck, UserPlus, Wand2 } from 'lucide-react';
import { useEffect, useRef, useState, type FormEvent, type RefObject } from 'react';

import {
  api,
  assetContentUrl,
  isSha256,
  type Asset,
  type CastKind,
  type CastLora,
  type CastSummary,
  type DataClass,
  type Estimate,
} from '../api/client';
import { CastPhotos } from '../components/CastPhotos';
import { CastWizard } from '../components/CastWizard';
import { ConfirmDialog } from '../components/ConfirmDialog';
import { DataClassTag } from '../components/DataClassTag';
import { EmptyState, ErrorBanner, RetryButton } from '../components/Feedback';
import { needsMorePhotos, photoCount, trainingRequest } from '../lib/castPhotos';
import { useDropTarget } from '../lib/dragAsset';
import { captureFrame, frameTime } from '../lib/frame';
import { hashQuery, replaceHash } from '../lib/route';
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

/** The Library filtered to the entry: its photos and the shots made with it. */
export const libraryHref = (entry: Pick<CastSummary, 'id'>) => `#/library?cast=${encodeURIComponent(entry.id)}`;


function Training({ entry, onDone, onPhotos }: { entry: CastSummary; onDone: () => void; onPhotos: () => void }) {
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
          <span className="text-caption cw-muted">Trains on the {photoCount(photos)}</span>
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
          {needsMorePhotos(estimate) ? (
            <p className="notice__body">
              Only reference photos count, not the images made with {entry.name}. Open Photos to use your best shots as references or to
              upload more.
            </p>
          ) : null}
          <div className="form-row">
            {needsMorePhotos(estimate) ? (
              <button type="button" className="cw-btn cw-btn--secondary cw-btn--sm" onClick={onPhotos}>
                <UserCheck strokeWidth={1.5} aria-hidden="true" />
                Choose photos
              </button>
            ) : null}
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

/** A Library item a new entry starts from, and for a clip the time of the frame to show first. */
export interface CastSource {
  sha256: string;
  time: number;
}

/** The Library item a `#/cast?from=<sha256>&t=<seconds>` link names, or null. */
export function linkedSource(query: URLSearchParams = hashQuery()): CastSource | null {
  const from = query.get('from');
  if (!from || !isSha256(from)) return null;
  const time = Number(query.get('t') ?? 0);
  return { sha256: from, time: Number.isFinite(time) && time > 0 ? time : 0 };
}

const isImage = (asset: Asset) => asset.media_type.startsWith('image/');
const isClip = (asset: Asset) => asset.media_type.startsWith('video/');

/** The Library item as the new entry's first photo: the image itself, or the clip's frame shown now, uploaded. */
async function sourceReference(asset: Asset, video: HTMLVideoElement | null, dataClass: DataClass): Promise<string> {
  if (isImage(asset)) return asset.sha256;
  if (!video) throw new Error('The clip is not shown; open it again from the Library.');
  video.pause();
  const file = await captureFrame(video, `${asset.sha256.slice(0, 8)}-${frameTime(video.currentTime)}s.png`);
  return (await api.uploadImage(file, dataClass)).sha256;
}

function SourcePreview({ asset, time, video }: { asset: Asset; time: number; video: RefObject<HTMLVideoElement> }) {
  const url = assetContentUrl(asset.sha256);
  return (
    <div className="cw-field" aria-label="From the Library">
      <span className="cw-field__label">From the Library</span>
      <div className="asset__frame asset__frame--large">
        {isClip(asset) ? (
          <video
            ref={video}
            src={url}
            controls
            muted
            playsInline
            preload="auto"
            aria-label={`Clip ${asset.sha256.slice(0, 8)}`}
            onLoadedMetadata={(event) => {
              if (time > 0) event.currentTarget.currentTime = Math.min(time, event.currentTarget.duration || time);
            }}
          />
        ) : (
          <img src={url} alt={`Image ${asset.sha256.slice(0, 8)}`} />
        )}
      </div>
      <span className="cw-field__hint">
        {isClip(asset)
          ? 'The first photo is the frame the player shows when you save: pause where the subject is clearly visible.'
          : 'This image becomes the first photo, the cover. Add more photos from other angles if you have them.'}
      </span>
    </div>
  );
}

function NewEntry({ source, onCreated, onCancel }: { source: CastSource | null; onCreated: (entry: CastSummary) => void; onCancel: () => void }) {
  const consent = useApi((signal) => api.castConsent(signal));
  const item = useApi(async (signal) => (source ? api.asset(source.sha256, signal) : null), [source?.sha256]);
  const [draft, setDraft] = useState<Draft>(EMPTY);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<unknown>();
  const photoInput = useRef<HTMLInputElement>(null);
  const video = useRef<HTMLVideoElement>(null);
  const person = draft.kind === 'person';
  const origin = item.data ?? null;
  // A Biometric item shows a real person (for example a shot made with a person's entry): only a Person entry, with
  // that person's consent, may use it, and the core refuses any other. A Private item makes no Public entry.
  const biometricSource = origin?.data_class === 'biometric';
  const privateSource = origin !== null && origin.data_class !== 'public';
  const maxPhotos = source ? MAX_PHOTOS - 1 : MAX_PHOTOS;
  useEffect(() => {
    if (biometricSource) setDraft((current) => ({ ...current, kind: 'person' }));
  }, [biometricSource]);

  let blocker: string | null = null;
  if (draft.name.trim() === '') blocker = 'Name the cast member';
  else if (source && item.error) blocker = 'The Library item could not be loaded';
  else if (source && !origin) blocker = 'Loading the Library item';
  else if (origin && !isImage(origin) && !isClip(origin)) blocker = 'Only an image or a clip can be a photo';
  else if (biometricSource && !person) blocker = 'A Biometric item needs a Person entry';
  else if (!source && draft.photos.length === 0) blocker = 'Add at least one photo';
  else if (person && (!draft.consented || draft.subject.trim() === '')) blocker = 'Confirm the consent';
  else if (person && !consent.data) blocker = 'Loading the consent text';
  else if (saving) blocker = 'Saving';

  const update = <K extends keyof Draft>(key: K, value: Draft[K]) => setDraft((current) => ({ ...current, [key]: value }));
  const dropPhotos = useDropTarget(({ files }) => {
    if (files.length > 0) setDraft((current) => ({ ...current, photos: [...current.photos, ...files].slice(0, maxPhotos) }));
  });

  const submit = (event: FormEvent) => {
    event.preventDefault();
    if (blocker) return;
    setSaving(true);
    setError(undefined);
    const dataClass: DataClass = person ? 'biometric' : privateSource && draft.dataClass === 'public' ? 'private' : draft.dataClass;
    const first = origin ? sourceReference(origin, video.current, dataClass).then((sha256) => [sha256]) : Promise.resolve([]);
    Promise.all([first, ...draft.photos.map((file) => api.uploadImage(file, dataClass).then((asset) => [asset.sha256]))])
      .then((hashes) =>
        api.createCast({
          kind: draft.kind,
          name: draft.name.trim(),
          description: draft.description.trim() || null,
          references: [...new Set(hashes.flat())],
          data_class: person ? null : dataClass,
          consent: person && consent.data ? { subject: draft.subject.trim(), text_version: consent.data.version, confirmed: true } : null,
        }),
      )
      .then((created) => onCreated(created))
      .catch((failure: unknown) => setError(failure))
      .finally(() => setSaving(false));
  };

  return (
    <form className="panel stack" aria-label="New cast member" onSubmit={submit}>
      <h2 className="panel__title">New cast member</h2>
      {origin && (isImage(origin) || isClip(origin)) && source ? <SourcePreview asset={origin} time={source.time} video={video} /> : null}
      {item.error ? <ErrorBanner title="Could not load the Library item" error={item.error} action={<RetryButton onClick={item.reload} />} /> : null}
      <label className="cw-field">
        <span className="cw-field__label">Name</span>
        <input className="cw-input" value={draft.name} maxLength={80} onChange={(event) => update('name', event.target.value)} />
      </label>
      <div className="cw-field">
        <span className="cw-field__label">Kind</span>
        <nav className="seg" aria-label="Kind">
          {KINDS.map((kind) => (
            <button
              key={kind.id}
              type="button"
              aria-pressed={draft.kind === kind.id}
              disabled={biometricSource && kind.id !== 'person'}
              onClick={() => update('kind', kind.id)}
            >
              {kind.label}
            </button>
          ))}
        </nav>
        <span className="cw-field__hint">
          {biometricSource
            ? "The Library item is Biometric: it shows a real person, so the entry is a Person and needs that person's consent."
            : 'Person means a real person. A made-up character is Fictional.'}
        </span>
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
              <button
                key={value}
                type="button"
                aria-pressed={draft.dataClass === value}
                disabled={value === 'public' && privateSource}
                onClick={() => update('dataClass', value)}
              >
                {value === 'private' ? 'Private' : 'Public'}
              </button>
            ))}
          </nav>
          {privateSource ? <span className="cw-field__hint">The Library item is Private, so the entry is too.</span> : null}
        </div>
      ) : null}
      <div className={`cw-field drop-target${dropPhotos.active ? ' drop-target--active' : ''}`} aria-label="Photos drop area" {...dropPhotos.props}>
        <span className="cw-field__label">{source ? 'More photos' : 'Photos'}</span>
        <span className="cw-field__hint">
          Different angles and light, the subject clearly visible, one subject per photo. Drop files here or add them. {draft.photos.length} of up to {maxPhotos} photos{source ? ' besides the Library item' : ''}.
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
            setDraft((current) => ({ ...current, photos: [...current.photos, ...files].slice(0, maxPhotos) }));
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
  const [source, setSource] = useState<CastSource | null>(() => linkedSource());
  const [adding, setAdding] = useState(() => source !== null);
  const [confirm, setConfirm] = useState<CastSummary | null>(null);
  const [confirmLora, setConfirmLora] = useState<{ entry: CastSummary; lora: CastLora } | null>(null);
  const [deleteError, setDeleteError] = useState<unknown>();
  const [open, setOpen] = useState<string | null>(() => hashQuery().get('entry'));
  const [changed, setChanged] = useState<Record<string, CastSummary>>({});
  // An entry the Photos panel changed shows its new state until the list reloads.
  const items = (cast.data?.items ?? []).map((entry) => changed[entry.id] ?? entry);
  const opened = items.find((entry) => entry.id === open) ?? null;
  const showPhotos = (entry: CastSummary | null) => {
    setGuided(null);
    setOpen(entry?.id ?? null);
    replaceHash(entry ? `#/cast?entry=${encodeURIComponent(entry.id)}` : '#/cast');
  };
  // The guide (`#/cast?guided=new` or `?guided=<id>`): the same steps as the manual way, in order.
  const [guided, setGuided] = useState<string | null>(() => hashQuery().get('guided'));
  const guidedEntry = guided && guided !== 'new' ? (items.find((entry) => entry.id === guided) ?? null) : null;
  const guide = (id: string | null) => {
    setOpen(null);
    setAdding(false);
    setGuided(id);
    replaceHash(id ? `#/cast?guided=${encodeURIComponent(id)}` : '#/cast');
  };
  const remember = (entry: CastSummary) => setChanged((current) => ({ ...current, [entry.id]: entry }));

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
        {!adding && guided === null ? (
          <div className="form-row">
            <button type="button" className="cw-btn cw-btn--secondary" onClick={() => guide('new')}>
              <Wand2 strokeWidth={1.5} aria-hidden="true" />
              New, guided
            </button>
            <button type="button" className="cw-btn cw-btn--primary" onClick={() => setAdding(true)}>
              <UserPlus strokeWidth={1.5} aria-hidden="true" />
              New cast member
            </button>
          </div>
        ) : null}
      </header>

      {adding ? (
        <NewEntry
          source={source}
          onCancel={() => {
            setAdding(false);
            setSource(null);
            replaceHash('#/cast');
          }}
          onCreated={() => {
            setAdding(false);
            setSource(null);
            replaceHash('#/cast');
            cast.reload();
          }}
        />
      ) : null}
      {guided === 'new' || guidedEntry ? (
        <CastWizard
          entry={guidedEntry}
          create={
            <NewEntry
              source={null}
              onCancel={() => guide(null)}
              onCreated={(entry) => {
                remember(entry);
                guide(entry.id);
                cast.reload();
              }}
            />
          }
          onChanged={remember}
          onClose={() => {
            guide(null);
            cast.reload();
          }}
        />
      ) : null}
      {opened ? <CastPhotos entry={opened} onChanged={remember} onClose={() => showPhotos(null)} /> : null}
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
            <a className="cw-preset__frame" href={libraryHref(entry)} aria-label={`Show ${entry.name} in the Library`}>
              {entry.references?.[0] ? <img src={assetContentUrl(entry.references[0])} alt="" className="cast__cover" /> : null}
            </a>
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
            <Training key={`${entry.id}-${entry.version}`} entry={entry} onDone={cast.reload} onPhotos={() => showPhotos(entry)} />
            <div className="form-row">
              <button type="button" className="cw-btn cw-btn--secondary cw-btn--sm" aria-pressed={open === entry.id} onClick={() => showPhotos(entry)}>
                <UserCheck strokeWidth={1.5} aria-hidden="true" />
                Photos · {entry.references?.length ?? 0}
              </button>
              <button type="button" className="cw-btn cw-btn--secondary cw-btn--sm" aria-pressed={guided === entry.id} onClick={() => guide(entry.id)}>
                <Wand2 strokeWidth={1.5} aria-hidden="true" />
                Guide
              </button>
              <a className="cw-btn cw-btn--secondary cw-btn--sm" href={libraryHref(entry)}>
                <Images strokeWidth={1.5} aria-hidden="true" />
                Show in Library
              </a>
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
