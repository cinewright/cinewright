// A Library image's place in the cast (#14, #15): which entries hold it as a reference photo, which it was made with, and
// the actions to take it over as a reference or to remove it from an entry's references. Only reference photos count for
// models that keep a look from photos and for LoRA training.

import { UserCheck, UserMinus } from 'lucide-react';
import { useState } from 'react';

import { api, type Asset, type CastSummary } from '../api/client';
import { isReference, madeWith, withoutReference, withReference } from '../lib/castPhotos';
import { ErrorBanner } from './Feedback';

/** The grid badge of an asset: "Reference" when an entry holds it, "Shot" when it was made with a cast entry, else null. */
export function castBadge(asset: Asset, cast: readonly CastSummary[]): { label: string; title: string; reference: boolean } | null {
  const holders = cast.filter((entry) => isReference(entry, asset.sha256));
  if (holders.length > 0) {
    return { label: 'Reference', title: `Reference photo of ${holders.map((entry) => entry.name).join(', ')}`, reference: true };
  }
  const makers = cast.filter((entry) => madeWith(asset).includes(entry.id));
  if (makers.length > 0) return { label: 'Shot', title: `Made with ${makers.map((entry) => entry.name).join(', ')}`, reference: false };
  return null;
}

export function CastReferenceActions({ asset, cast, onChanged }: { asset: Asset; cast: readonly CastSummary[]; onChanged: () => void }) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>();
  if (!asset.media_type.startsWith('image/')) return null;
  const holders = cast.filter((entry) => isReference(entry, asset.sha256));
  const makers = cast.filter((entry) => !isReference(entry, asset.sha256) && madeWith(asset).includes(entry.id));
  if (holders.length === 0 && makers.length === 0) return null;

  const save = (entry: CastSummary, next: string[] | null) => {
    if (!next) return;
    setBusy(true);
    setError(undefined);
    api
      .updateCast(entry.id, { references: next })
      .then(() => onChanged())
      .catch((failure: unknown) => setError(failure))
      .finally(() => setBusy(false));
  };

  return (
    <div className="stack stack--tight" aria-label="Cast">
      <div className="library__actions">
        {makers.map((entry) => {
          const next = withReference(entry, asset.sha256);
          return (
            <button
              key={`use-${entry.id}`}
              type="button"
              className="cw-btn cw-btn--secondary cw-btn--sm"
              disabled={busy || next === null}
              title={next === null ? `${entry.name} holds the most photos already` : `Training and photo-based models use it for ${entry.name}`}
              onClick={() => save(entry, next)}
            >
              <UserCheck strokeWidth={1.5} aria-hidden="true" />
              Use as reference of {entry.name}
            </button>
          );
        })}
        {holders.map((entry) => {
          const next = withoutReference(entry, asset.sha256);
          return (
            <button
              key={`remove-${entry.id}`}
              type="button"
              className="cw-btn cw-btn--secondary cw-btn--sm"
              disabled={busy || next === null}
              title={next === null ? `It is the only photo of ${entry.name}` : 'The image stays in the Library'}
              onClick={() => save(entry, next)}
            >
              <UserMinus strokeWidth={1.5} aria-hidden="true" />
              Remove from {entry.name}'s references
            </button>
          );
        })}
      </div>
      {error ? <ErrorBanner title="The cast member was not changed" error={error} /> : null}
    </div>
  );
}
