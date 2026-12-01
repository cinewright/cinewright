// Quit Cinewright from the header (#42). With jobs running, a confirmation says that they return to the queue; without,
// the click quits at once. The core answers before it stops, then the app shows only the sentence of `StoppedPage`.

import { Power } from 'lucide-react';
import { useState } from 'react';

import { api } from '../api/client';
import { ConfirmDialog } from './ConfirmDialog';
import { EmptyState, ErrorBanner } from './Feedback';

type Step = { kind: 'idle' } | { kind: 'checking' } | { kind: 'confirm'; running: number } | { kind: 'quitting' } | { kind: 'failed'; error: unknown };

/** Jobs a worker holds right now; queued jobs simply wait for the next start. */
async function runningJobs(): Promise<number> {
  const [running, leased] = await Promise.all([api.jobsInState('running'), api.jobsInState('leased')]);
  return running.items.length + leased.items.length;
}

export function QuitControl({ onStopped }: { onStopped: () => void }) {
  const [step, setStep] = useState<Step>({ kind: 'idle' });

  const quit = async () => {
    setStep({ kind: 'quitting' });
    try {
      await api.shutdown();
      onStopped();
    } catch (error) {
      setStep({ kind: 'failed', error });
    }
  };

  const start = async () => {
    setStep({ kind: 'checking' });
    let running: number;
    try {
      running = await runningJobs();
    } catch (error) {
      setStep({ kind: 'failed', error });
      return;
    }
    if (running > 0) setStep({ kind: 'confirm', running });
    else await quit();
  };

  const busy = step.kind === 'checking' || step.kind === 'quitting';
  return (
    <>
      <button type="button" className="cw-btn cw-btn--ghost" onClick={() => void start()} disabled={busy}>
        <Power strokeWidth={1.5} aria-hidden="true" />
        {step.kind === 'quitting' ? 'Quitting…' : 'Quit'}
      </button>
      {step.kind === 'confirm' ? (
        <ConfirmDialog title="Quit Cinewright?" confirmLabel="Quit Cinewright" onConfirm={() => void quit()} onCancel={() => setStep({ kind: 'idle' })}>
          <p>
            {step.running === 1 ? 'A job is running.' : `${step.running} jobs are running.`} Quitting stops{' '}
            {step.running === 1 ? 'it' : 'them'} and returns {step.running === 1 ? 'it' : 'them'} to the queue; {step.running === 1 ? 'it starts' : 'they start'}{' '}
            again from the beginning after the next start of Cinewright.
          </p>
        </ConfirmDialog>
      ) : null}
      {step.kind === 'failed' ? (
        <div className="shell__notice">
          <ErrorBanner
            title="Could not quit Cinewright"
            error={step.error}
            action={
              <button type="button" className="cw-btn cw-btn--secondary cw-btn--sm" onClick={() => setStep({ kind: 'idle' })}>
                Dismiss
              </button>
            }
          />
        </div>
      ) : null}
    </>
  );
}

export function StoppedPage() {
  return (
    <main className="stopped">
      <EmptyState title="Cinewright has stopped." display>
        <p>Start it again from the Start menu.</p>
      </EmptyState>
    </main>
  );
}
