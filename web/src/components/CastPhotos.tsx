// The photos of one cast entry (#14, #15): the reference photos models with reference images use and LoRA training trains
// on, and below them the shots made with the entry, which the user can take over as references. Shots never count on
// their own: whatever the Library shows under the entry, only the references here count. A click on a photo, or
// "Compare side by side", opens the large comparison, where photos are kept or dropped one after the other.

import { Columns2, ImagePlus, ScanFace, Star, Trash2, UserCheck } from 'lucide-react';
import { useRef, useState } from 'react';

import { api, assetContentUrl, type CastSummary } from '../api/client';
import { MAX_REFERENCES, asCover, isReference, movedReference, photoCount, references, withoutReference, withReference } from '../lib/castPhotos';
import { startAssetDrag, useDropTarget } from '../lib/dragAsset';
import { useApi } from '../lib/useApi';
import { likenessDigit, useLikeness } from '../lib/useLikeness';
import { CastCompare, GridSizeControl, useGridSize, type PhotoState } from './CastCompare';
import { ErrorBanner, RetryButton } from './Feedback';

export function CastPhotos({ entry, onChanged, onClose }: { entry: CastSummary; onChanged: (entry: CastSummary) => void; onClose: () => void }) {
  const shots = useApi((signal) => api.assets(undefined, signal, { cast: entry.id, media: 'image' }), [entry.id]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>();
  const upload = useRef<HTMLInputElement>(null);
  const photos = references(entry);
  const likeness = useLikeness(entry.id);
  const [byLikeness, setByLikeness] = useState(false);
  const unsorted = (shots.data?.items ?? []).filter((asset) => !isReference(entry, asset.sha256));
  const made = byLikeness
    ? [...unsorted].sort((a, b) => (likeness.scores.get(b.sha256) ?? -1) - (likeness.scores.get(a.sha256) ?? -1))
    : unsorted;
  const full = photos.length >= MAX_REFERENCES;
  const [size, setSize] = useGridSize();
  // The compare view pages through the photos as they were when it opened, so a decision does not move the others.
  const [comparing, setComparing] = useState<{ items: string[]; start: string } | null>(null);
  const [dropped, setDropped] = useState<Set<string>>(() => new Set());
  const compare = (start: string) => setComparing({ items: [...photos, ...made.map((asset) => asset.sha256)], start });
  const photoState = (sha256: string): PhotoState => (isReference(entry, sha256) ? 'chosen' : dropped.has(sha256) ? 'dropped' : 'open');
  const decide = (sha256: string, keep: boolean) => {
    if (keep) {
      setDropped((current) => {
        const next = new Set(current);
        next.delete(sha256);
        return next;
      });
      if (!isReference(entry, sha256)) save(withReference(entry, sha256));
    } else if (isReference(entry, sha256)) {
      save(withoutReference(entry, sha256));
    } else {
      setDropped((current) => new Set(current).add(sha256));
    }
  };

  const save = (next: string[] | null) => {
    if (!next) return;
    setBusy(true);
    setError(undefined);
    api
      .updateCast(entry.id, { references: next })
      .then((updated) => onChanged(updated))
      .catch((failure: unknown) => setError(failure))
      .finally(() => setBusy(false));
  };
  const addFiles = (files: File[]) => {
    const room = MAX_REFERENCES - photos.length;
    if (files.length === 0 || room <= 0) return;
    setBusy(true);
    setError(undefined);
    Promise.all(files.slice(0, room).map((file) => api.uploadImage(file, entry.data_class)))
      .then((assets) => api.updateCast(entry.id, { references: [...new Set([...photos, ...assets.map((asset) => asset.sha256)])] }))
      .then((updated) => onChanged(updated))
      .catch((failure: unknown) => setError(failure))
      .finally(() => setBusy(false));
  };

  // Drag and drop: files or a shot onto the references add them, a reference onto another moves it there (onto the
  // cover: it becomes the cover), and a reference onto "Made with" removes it.
  const intoReferences = useDropTarget(({ asset, files }) => {
    if (files.length > 0) addFiles(files);
    else if (asset && !isReference(entry, asset.sha256)) save(withReference(entry, asset.sha256));
  });
  const outOfReferences = useDropTarget(({ asset, files }) => {
    if (files.length > 0) addFiles(files);
    else if (asset && isReference(entry, asset.sha256)) save(withoutReference(entry, asset.sha256));
  });
  const dropOn = (index: number) => (event: React.DragEvent) => {
    const raw = event.dataTransfer.getData('application/x-cinewright-asset');
    if (!raw) return;
    try {
      const { sha256 } = JSON.parse(raw) as { sha256: string };
      if (isReference(entry, sha256)) {
        event.preventDefault();
        event.stopPropagation();
        save(movedReference(entry, sha256, index));
      }
    } catch {
      // not a cast photo: the list's own target takes it
    }
  };

  return (
    <section className="panel stack" aria-label={`Photos of ${entry.name}`}>
      <div className="form-row">
        <h2 className="panel__title">Photos of {entry.name}</h2>
        <GridSizeControl size={size} onChange={setSize} />
        <button
          type="button"
          className="cw-btn cw-btn--secondary cw-btn--sm"
          disabled={photos.length + made.length < 2}
          onClick={() => compare(made[0]?.sha256 ?? photos[0] ?? '')}
        >
          <Columns2 strokeWidth={1.5} aria-hidden="true" />
          Compare side by side
        </button>
        <button
          type="button"
          className="cw-btn cw-btn--secondary cw-btn--sm"
          disabled={likeness.running || photos.length + made.length === 0}
          title="The local vision-language model rates how closely each photo shows the subject of the first reference photos"
          onClick={() => likeness.check([...made.map((asset) => asset.sha256), ...photos])}
        >
          <ScanFace strokeWidth={1.5} aria-hidden="true" />
          {likeness.running ? 'Checking likeness' : 'Check likeness'}
        </button>
        <button type="button" className="cw-btn cw-btn--ghost cw-btn--sm" onClick={onClose}>
          Close
        </button>
      </div>

      <div
        className={`stack stack--tight drop-target${intoReferences.active ? ' drop-target--active' : ''}`}
        aria-label="Reference photos drop area"
        {...intoReferences.props}
      >
        <h3 className="text-label">Reference photos · {photos.length} of up to {MAX_REFERENCES}</h3>
        <p className="text-caption cw-muted">
          These count: models that keep a look from photos use them, and a LoRA trains on them. Keep only photos where the subject looks the
          way it should, from different angles. The first is the cover. Drag photos from the desktop or shots from below here; drag one
          onto the cover to make it the cover, or down to remove it.
        </p>
        <ul className={`asset-grid asset-grid--${size}`} aria-label="Reference photos">
          {photos.map((sha256, index) => (
            <li key={sha256} className="asset" onDrop={dropOn(index)}>
              <button
                type="button"
                className="asset__frame"
                draggable
                aria-label={`Compare reference photo ${index + 1}`}
                onDragStart={(event) => startAssetDrag(event, sha256, 'reference')}
                onClick={() => compare(sha256)}
              >
                <img src={assetContentUrl(sha256)} alt={`Reference photo ${index + 1}`} />
              </button>
              <span className="form-row">
                <LikenessBadge score={likeness.scores.get(sha256)} />
                {index === 0 ? (
                  <span className="cast-badge">Cover</span>
                ) : (
                  <button type="button" className="cw-btn cw-btn--ghost cw-btn--sm" disabled={busy} onClick={() => save(asCover(entry, sha256))}>
                    <Star strokeWidth={1.5} aria-hidden="true" />
                    Make cover
                  </button>
                )}
                <button
                  type="button"
                  className="cw-btn cw-btn--ghost cw-btn--sm"
                  disabled={busy || photos.length <= 1}
                  title={photos.length <= 1 ? 'An entry keeps at least one photo' : undefined}
                  aria-label={`Remove reference photo ${index + 1}`}
                  onClick={() => save(withoutReference(entry, sha256))}
                >
                  <Trash2 strokeWidth={1.5} aria-hidden="true" />
                  Remove
                </button>
              </span>
            </li>
          ))}
        </ul>
        <div className="form-row">
          <button type="button" className="cw-btn cw-btn--secondary cw-btn--sm" disabled={busy || full} onClick={() => upload.current?.click()}>
            <ImagePlus strokeWidth={1.5} aria-hidden="true" />
            Upload photos
          </button>
          <span className="text-caption cw-muted">A removed photo stays in the Library.</span>
        </div>
        <input
          ref={upload}
          type="file"
          accept="image/png,image/jpeg,image/webp"
          multiple
          hidden
          aria-label="Upload reference photos"
          onChange={(event) => {
            const files = Array.from(event.target.files ?? []);
            event.target.value = '';
            addFiles(files);
          }}
        />
      </div>

      <div
        className={`stack stack--tight drop-target${outOfReferences.active ? ' drop-target--active' : ''}`}
        aria-label="Made with drop area"
        {...outOfReferences.props}
      >
        <div className="form-row">
          <h3 className="text-label">Made with {entry.name}</h3>
          {likeness.scores.size > 0 ? (
            <label className="check">
              <input type="checkbox" checked={byLikeness} onChange={(event) => setByLikeness(event.target.checked)} />
              Most alike first
            </label>
          ) : null}
        </div>
        <p className="text-caption cw-muted">
          Images made with this entry. They do not count until you use one as a reference: pick the ones that look most like {entry.name}.
        </p>
        {shots.error ? <ErrorBanner title="Could not load the shots" error={shots.error} action={<RetryButton onClick={shots.reload} />} /> : null}
        {!shots.loading && !shots.error && made.length === 0 ? (
          <p className="text-caption cw-muted">No images made with {entry.name} yet. Pick it in Create to make some.</p>
        ) : null}
        <ul className={`asset-grid asset-grid--${size}`} aria-label={`Made with ${entry.name}`}>
          {made.map((asset) => (
            <li key={asset.sha256} className={`asset${dropped.has(asset.sha256) ? ' asset--dropped' : ''}`}>
              <button
                type="button"
                className="asset__frame"
                draggable
                aria-label={`Compare shot ${asset.sha256.slice(0, 8)}`}
                onDragStart={(event) => startAssetDrag(event, asset.sha256, 'shot')}
                onClick={() => compare(asset.sha256)}
              >
                <img src={assetContentUrl(asset.sha256)} alt={`Shot ${asset.sha256.slice(0, 8)}`} />
              </button>
              <button
                type="button"
                className="cw-btn cw-btn--secondary cw-btn--sm"
                disabled={busy || full}
                title={full ? `An entry holds up to ${MAX_REFERENCES} photos` : undefined}
                aria-label={`Use shot ${asset.sha256.slice(0, 8)} as a reference`}
                onClick={() => save(withReference(entry, asset.sha256))}
              >
                <UserCheck strokeWidth={1.5} aria-hidden="true" />
                Use as reference
              </button>
              <LikenessBadge score={likeness.scores.get(asset.sha256)} />
            </li>
          ))}
        </ul>
        {shots.data?.next_cursor ? (
          <p className="text-caption cw-muted">
            More in the <a href={`#/library?cast=${encodeURIComponent(entry.id)}`}>Library</a>, where each image has the same action.
          </p>
        ) : null}
      </div>
      <p className="text-caption cw-muted" role="status">
        {photoCount(photos.length)}
        {busy ? ' · Saving' : ''}
      </p>
      {error ? <ErrorBanner title="The photos were not changed" error={error} /> : null}
      {likeness.error ? <ErrorBanner title="The likeness was not checked" error={likeness.error} /> : null}
      {comparing ? (
        <CastCompare
          name={entry.name}
          items={comparing.items}
          anchors={photos}
          start={comparing.start}
          state={photoState}
          onDecide={decide}
          canDrop={(sha256) => !isReference(entry, sha256) || photos.length > 1}
          summary={`${photoCount(photos.length)}${busy ? ' · Saving' : ''}`}
          busy={busy}
          score={(sha256) => likeness.scores.get(sha256)}
          onClose={() => setComparing(null)}
        />
      ) : null}
    </section>
  );
}

/** A likeness score as the model's digit, 0 to 9; nothing before a check. */
export function LikenessBadge({ score }: { score: number | undefined }) {
  if (score === undefined) return null;
  const digit = likenessDigit(score);
  return (
    <span className={`likeness likeness--${digit >= 7 ? 'high' : digit >= 4 ? 'mid' : 'low'}`} title="Likeness as the local model rates it; your eye decides">
      Likeness {digit}/9
    </span>
  );
}
