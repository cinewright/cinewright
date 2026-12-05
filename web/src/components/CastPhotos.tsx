// The photos of one cast entry (#14, #15): the reference photos models with reference images use and LoRA training trains
// on, and below them the shots made with the entry, which the user can take over as references. Shots never count on
// their own: whatever the Library shows under the entry, only the references here count.

import { ImagePlus, Star, Trash2, UserCheck } from 'lucide-react';
import { useRef, useState } from 'react';

import { api, assetContentUrl, type CastSummary } from '../api/client';
import { MAX_REFERENCES, asCover, isReference, photoCount, references, withoutReference, withReference } from '../lib/castPhotos';
import { useApi } from '../lib/useApi';
import { ErrorBanner, RetryButton } from './Feedback';

export function CastPhotos({ entry, onChanged, onClose }: { entry: CastSummary; onChanged: (entry: CastSummary) => void; onClose: () => void }) {
  const shots = useApi((signal) => api.assets(undefined, signal, { cast: entry.id, media: 'image' }), [entry.id]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>();
  const upload = useRef<HTMLInputElement>(null);
  const photos = references(entry);
  const made = (shots.data?.items ?? []).filter((asset) => !isReference(entry, asset.sha256));
  const full = photos.length >= MAX_REFERENCES;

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

  return (
    <section className="panel stack" aria-label={`Photos of ${entry.name}`}>
      <div className="form-row">
        <h2 className="panel__title">Photos of {entry.name}</h2>
        <button type="button" className="cw-btn cw-btn--ghost cw-btn--sm" onClick={onClose}>
          Close
        </button>
      </div>

      <div className="stack stack--tight">
        <h3 className="text-label">Reference photos · {photos.length} of up to {MAX_REFERENCES}</h3>
        <p className="text-caption cw-muted">
          These count: models that keep a look from photos use them, and a LoRA trains on them. Keep only photos where the subject looks the
          way it should, from different angles. The first is the cover.
        </p>
        <ul className="asset-grid" aria-label="Reference photos">
          {photos.map((sha256, index) => (
            <li key={sha256} className="asset">
              <span className="asset__frame">
                <img src={assetContentUrl(sha256)} alt={`Reference photo ${index + 1}`} />
              </span>
              <span className="form-row">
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

      <div className="stack stack--tight">
        <h3 className="text-label">Made with {entry.name}</h3>
        <p className="text-caption cw-muted">
          Images made with this entry. They do not count until you use one as a reference: pick the ones that look most like {entry.name}.
        </p>
        {shots.error ? <ErrorBanner title="Could not load the shots" error={shots.error} action={<RetryButton onClick={shots.reload} />} /> : null}
        {!shots.loading && !shots.error && made.length === 0 ? (
          <p className="text-caption cw-muted">No images made with {entry.name} yet. Pick it in Create to make some.</p>
        ) : null}
        <ul className="asset-grid" aria-label={`Made with ${entry.name}`}>
          {made.map((asset) => (
            <li key={asset.sha256} className="asset">
              <span className="asset__frame">
                <img src={assetContentUrl(asset.sha256)} alt={`Shot ${asset.sha256.slice(0, 8)}`} />
              </span>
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
    </section>
  );
}
