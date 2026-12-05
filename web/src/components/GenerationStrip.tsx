// The variations of one generation side by side (#139, #144): each variation's state, and its result once it is done.
// The first variation also has the Job panel with its progress and preview; this strip covers all of them.

import { useEffect, useRef, useState } from 'react';

import { api, type Job } from '../api/client';
import { useJobEvents } from '../api/events';
import { AssetMedia } from './AssetMedia';

const RELOAD_DELAY_MS = 300;
const STATE_WORDS: Record<Job['state'], string> = {
  awaiting_approval: 'Waiting for approval',
  queued: 'Queued',
  leased: 'Starting',
  running: 'Running',
  succeeded: 'Done',
  failed: 'Failed',
  cancelled: 'Cancelled',
};

function Result({ sha256 }: { sha256: string }) {
  const [asset, setAsset] = useState<Awaited<ReturnType<typeof api.asset>> | null>(null);
  useEffect(() => {
    const controller = new AbortController();
    api
      .asset(sha256, controller.signal)
      .then(setAsset)
      .catch(() => setAsset(null));
    return () => controller.abort();
  }, [sha256]);
  return asset ? <AssetMedia key={asset.sha256} asset={asset} controls={false} /> : null;
}

export function GenerationStrip({ generationId }: { generationId: string }) {
  const [jobs, setJobs] = useState<Job[]>([]);
  const [tick, setTick] = useState(0);
  const timer = useRef<number>();
  const ids = useRef(new Set<string>());
  ids.current = new Set(jobs.map((job) => job.id));
  useJobEvents((event) => {
    if (event.kind !== 'state' || (ids.current.size > 0 && !ids.current.has(event.job_id))) return;
    window.clearTimeout(timer.current);
    timer.current = window.setTimeout(() => setTick((value) => value + 1), RELOAD_DELAY_MS);
  });
  useEffect(() => () => window.clearTimeout(timer.current), []);
  useEffect(() => {
    const controller = new AbortController();
    api
      .generation(generationId, controller.signal)
      .then((page) => setJobs([...page.items].sort((a, b) => (a.variation ?? 0) - (b.variation ?? 0))))
      .catch(() => undefined);
    return () => controller.abort();
  }, [generationId, tick]);
  if (jobs.length < 2) return null;
  // Tier best with an upscaler (#147): the upscale steps follow the renders, one per variation.
  const renders = jobs.filter((job) => job.step !== 'upscale').length;
  const label = (job: Job) =>
    job.step === 'upscale' ? `Variation ${(job.variation ?? 0) - renders + 1}, upscaled` : `Variation ${(job.variation ?? 0) + 1}`;
  return (
    <section className="panel stack" aria-label="Variations">
      <h2 className="panel__title">Variations</h2>
      <div className="variations">
        {jobs.map((job) => {
          const output = job.state === 'succeeded' ? job.outputs?.[0] : undefined;
          return (
            <div key={job.id} className="variation">
              <span className="asset__frame">{output ? <Result sha256={output} /> : null}</span>
              <span className="variation__meta">
                <span className="text-label">{label(job)}</span>
                <span className="text-caption cw-muted">{STATE_WORDS[job.state]}</span>
              </span>
              {output ? <a href={`#/library/${output}`}>Open in Library</a> : null}
            </div>
          );
        })}
      </div>
    </section>
  );
}
