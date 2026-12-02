import { describe, expect, it } from 'vitest';

import type { JobEvent } from '../api/client';
import { applyEvent, type TrackedJob } from './JobPanel';

const RUNNING: TrackedJob = {
  id: 'job-1',
  state: 'running',
  progress: { phase: 'inference', step: 4, total_steps: 8, percent: 50 },
  error: null,
  outputs: [],
  preview: 'data:image/png;base64,AAAA',
  lastSeq: 7,
  lastStateSeq: 2,
  lastProgressSeq: 7,
};

function stateEvent(seq: number, data: Record<string, unknown>): JobEvent {
  return { job_id: 'job-1', seq, kind: 'state', created_at: '2026-12-02T08:00:00Z', data };
}

describe('applyEvent', () => {
  it('drops the progress and preview of a run that went back to the queue', () => {
    // A preempted batch job (or a retry) starts again from its first step; its old 50 % and frame no longer apply.
    const job = applyEvent(RUNNING, stateEvent(8, { state: 'queued', reason: 'preempted' }));
    expect(job.state).toBe('queued');
    expect(job.progress).toBeNull();
    expect(job.preview).toBeNull();
    expect(job.lastProgressSeq).toBe(8); // a reload answered with the old progress does not bring it back
  });

  it('keeps the progress and preview on other state changes', () => {
    const job = applyEvent(RUNNING, stateEvent(8, { state: 'running' }));
    expect(job.progress).toEqual(RUNNING.progress);
    expect(job.preview).toBe(RUNNING.preview);
  });
});
