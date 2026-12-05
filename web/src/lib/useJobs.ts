// Jobs followed by polling (#14, #15): the cast guide and the likeness check follow a few jobs of their own, without
// the event stream (the Cast view may render without it).

import { useEffect, useRef, useState } from 'react';

import { api, isAbort, type Job } from '../api/client';
import { isTerminal } from '../components/JobRow';

const POLL_MS = 3000;

/** The jobs with these ids, loaded at once and then every few seconds until each has ended. */
export function useJobs(ids: readonly string[]): { jobs: Record<string, Job>; error: unknown } {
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

