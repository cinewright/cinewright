// Upscale (#147): the Library's action that enlarges an image or a clip with an upscaler from the registry. It queues an
// `upscale` job with the asset as its start input and lets the router choose the upscaler; the factor list is the union
// of the factors the upscalers offer (`limits.scales`), without x1. The job ends like any other: its output appears in
// the Library, and a refusal (no upscaler installed, a factor no installed upscaler offers) shows its reason here.

import { Maximize2 } from 'lucide-react';
import { useEffect, useState } from 'react';

import { api, type Asset, type Schemas } from '../api/client';
import { ErrorBanner } from './Feedback';

/** The factors the upscalers offer above x1, smallest first; empty when the registry has no upscaler. */
export function upscaleFactors(entries: readonly Schemas['CapabilityEntry'][]): number[] {
  const factors = new Set<number>();
  for (const entry of entries) {
    if (entry.capability !== 'upscale') continue;
    for (const scale of entry.limits.scales ?? []) if (scale > 1) factors.add(scale);
  }
  return [...factors].sort((a, b) => a - b);
}

/** x2 when offered, as the upscalers' usual default, else the smallest factor. */
function defaultFactor(factors: readonly number[]): number | undefined {
  return factors.includes(2) ? 2 : factors[0];
}

export function UpscaleAction({ asset, factors }: { asset: Asset; factors: readonly number[] }) {
  const [factor, setFactor] = useState(() => defaultFactor(factors));
  const [submitting, setSubmitting] = useState(false);
  const [queued, setQueued] = useState<{ sha256: string; factor: number } | null>(null);
  const [error, setError] = useState<{ sha256: string; error: unknown }>();

  useEffect(() => {
    if (factor === undefined || !factors.includes(factor)) setFactor(defaultFactor(factors));
  }, [factors, factor]);

  if (factor === undefined) return null;

  const submit = () => {
    setSubmitting(true);
    setError(undefined);
    setQueued(null);
    api
      .submitJob({
        capability: 'upscale',
        // The API asks every job for a prompt; an upscaler ignores it, so it names the job in the queue and provenance.
        prompt: `Upscale x${factor}`,
        inputs: [{ sha256: asset.sha256, role: 'start' }],
        params: { scale: factor },
        data_class: asset.data_class,
        // An upscaler has no quality tiers; the router keeps the input's size times the factor.
        quality: 'balanced',
        priority: 'interactive',
        count: 1,
        candidates: 1,
        cast_loras: true,
      })
      .then(() => setQueued({ sha256: asset.sha256, factor }))
      .catch((caught: unknown) => setError({ sha256: asset.sha256, error: caught }))
      .finally(() => setSubmitting(false));
  };

  return (
    <div className="upscale">
      <div className="upscale__controls">
        <select
          className="cw-select upscale__factor"
          aria-label="Upscale factor"
          value={factor}
          onChange={(event) => setFactor(Number(event.target.value))}
          disabled={submitting}
        >
          {factors.map((value) => (
            <option key={value} value={value}>
              x{value}
            </option>
          ))}
        </select>
        <button type="button" className="cw-btn cw-btn--secondary cw-btn--sm" onClick={submit} disabled={submitting}>
          <Maximize2 strokeWidth={1.5} aria-hidden="true" />
          {submitting ? 'Queuing' : 'Upscale'}
        </button>
      </div>
      {queued && queued.sha256 === asset.sha256 ? (
        <p className="cw-muted" role="status">
          Upscale x{queued.factor} queued. The result appears in the Library. <a href="#/queue">Open queue</a>
        </p>
      ) : null}
      {error && error.sha256 === asset.sha256 ? <ErrorBanner title="Could not upscale" error={error.error} /> : null}
    </div>
  );
}
