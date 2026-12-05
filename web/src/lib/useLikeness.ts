// Likeness scores of a cast entry (#14): the local vision-language model rates how closely images show the entry,
// compared with its first reference photos. A hint shown beside the photos; the person decides by eye.

import { useEffect, useState } from 'react';

import { api } from '../api/client';
import { isTerminal } from '../components/JobRow';
import { useApi } from './useApi';
import { useJobs } from './useJobs';

/** A score from 0 to 1 as the digit the model answers in, 0 to 9. */
export const likenessDigit = (score: number) => Math.round(score * 9);

export function useLikeness(entryId: string) {
  const list = useApi((signal) => api.castLikeness(entryId, signal), [entryId]);
  const [jobId, setJobId] = useState<string | null>(null);
  const [error, setError] = useState<unknown>();
  const [starting, setStarting] = useState(false);
  const { jobs } = useJobs(jobId ? [jobId] : []);
  const job = jobId ? jobs[jobId] : undefined;
  const running = starting || (jobId !== null && (!job || !isTerminal(job)));

  useEffect(() => {
    if (job && isTerminal(job)) {
      if (job.state !== 'succeeded') setError(new Error(job.error?.message ?? 'The likeness check did not finish.'));
      list.reload();
    }
    // Reload once per finished check.
  }, [job?.state]);

  const scores = new Map((list.data?.items ?? []).map((item) => [item.sha256, item.score]));
  const check = (candidates: readonly string[]) => {
    const wanted = [...new Set(candidates)].slice(0, 40);
    if (wanted.length === 0) return;
    setStarting(true);
    setError(undefined);
    api
      .checkLikeness(entryId, wanted)
      .then((started) => setJobId(started.id))
      .catch((failure: unknown) => setError(failure))
      .finally(() => setStarting(false));
  };
  return { scores, check, running, error, listError: list.error };
}
