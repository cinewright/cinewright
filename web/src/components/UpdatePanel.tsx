// Settings' Updates panel (#9): the running version, the last check for a newer stable release, and a ready update with
// "Install update", which starts the verified installer's normal setup wizard.

import { useEffect, useRef, useState } from 'react';

import { api, type Schemas } from '../api/client';
import { formatTimestamp } from '../lib/format';
import { useApi } from '../lib/useApi';
import { ErrorBanner, RetryButton } from './Feedback';

type UpdateStatus = Schemas['UpdateStatus'];
type UpdateCheckResult = Schemas['UpdateCheckResult'];

const CHECK_RESULTS: Record<UpdateCheckResult, string> = {
  up_to_date: 'Up to date',
  ready: 'Update downloaded and verified',
  refused: 'Update refused',
  failed: 'Check failed',
};

/** How often the panel asks again while the update check runs, so a check that finishes after Settings opened shows up. */
const REFRESH_MS = 20_000;

type SystemInfo = Schemas['SystemInfo'];

/** `before` is the status loaded before the start; any later one carries the core's own `setup_running`. */
type Install =
  | { kind: 'idle' }
  | { kind: 'starting' }
  | { kind: 'started'; version: string; before: SystemInfo | undefined }
  | { kind: 'failed'; error: unknown };

function lastCheck(update: UpdateStatus): string {
  if (!update.last_check_at) return update.enabled ? 'Not checked yet' : 'Never';
  // A ready update from before a restart: the first check verifies it again before Install update appears.
  if (!update.last_check_result) return `${update.enabled ? 'Checking again' : 'No current result'} · ${formatTimestamp(update.last_check_at)}`;
  return `${CHECK_RESULTS[update.last_check_result]} · ${formatTimestamp(update.last_check_at)}`;
}

export function UpdatePanel({ refreshMs = REFRESH_MS }: { refreshMs?: number }) {
  const system = useApi((signal) => api.system(signal));
  const [install, setInstall] = useState<Install>({ kind: 'idle' });
  const update = system.data?.update;
  const enabled = update?.enabled ?? false;
  const { reload } = system;
  // The latest loaded status, so a start compares against what was on screen when the core answered.
  const latest = useRef(system.data);
  latest.current = system.data;

  useEffect(() => {
    if (!enabled) return undefined;
    const timer = window.setInterval(reload, refreshMs);
    return () => window.clearInterval(timer);
  }, [enabled, reload, refreshMs]);

  const startInstall = async () => {
    setInstall({ kind: 'starting' });
    try {
      const started = await api.installUpdate();
      setInstall({ kind: 'started', version: started.version, before: latest.current });
      system.reload(); // `setup_running` keeps the button disabled, also after a reload of Settings
    } catch (error) {
      setInstall({ kind: 'failed', error });
      system.reload(); // a refused installer is now the last check's result
    }
  };
  // The core knows whether the wizard it started still runs; this survives a reload or a second tab.
  const setupRunning = update?.setup_running ?? false;
  // Once a status loaded after the start says the wizard has ended (finished or cancelled), the core accepts another
  // install, so the panel offers it again instead of holding on to "is starting".
  const startedAndEnded = install.kind === 'started' && system.data !== undefined && system.data !== install.before && !setupRunning;
  useEffect(() => {
    if (startedAndEnded) setInstall({ kind: 'idle' });
  }, [startedAndEnded]);

  return (
    <section className="panel stack" aria-labelledby="updates-title">
      <h2 id="updates-title" className="panel__title">
        Updates
      </h2>
      {system.error ? <ErrorBanner title="Could not load the update status" error={system.error} action={<RetryButton onClick={system.reload} />} /> : null}
      {system.data && update ? (
        <>
          <div className="form-row">
            <div className="cw-field">
              <span className="cw-field__label">Version</span>
              <span className="readonly">{system.data.version}</span>
              <span className="cw-field__hint">
                {update.enabled
                  ? 'Cinewright checks for new stable releases at start and then daily, and verifies their origin.'
                  : 'The update check runs only in the installed app on Windows.'}
              </span>
            </div>
            <div className="cw-field">
              <span className="cw-field__label">Last check</span>
              <span className="readonly">{lastCheck(update)}</span>
              {update.detail ? <span className="cw-field__hint">{update.detail}</span> : null}
            </div>
          </div>
          {update.ready_version ? (
            <div className="stack">
              <p>
                <strong>{`Update ready: ${update.ready_version}`}</strong>
              </p>
              <p className="cw-muted">
                Install update opens the normal setup wizard. Setup closes Cinewright first; running jobs return to the queue. Models and Library items stay.
              </p>
              <div className="form-actions">
                <button
                  type="button"
                  className="cw-btn cw-btn--primary"
                  onClick={() => void startInstall()}
                  disabled={install.kind === 'starting' || install.kind === 'started' || setupRunning}
                >
                  {install.kind === 'starting' ? 'Starting setup…' : 'Install update'}
                </button>
                {install.kind === 'started' ? (
                  <span className="cw-muted" role="status">
                    {`The setup of Cinewright ${install.version} is starting.`}
                  </span>
                ) : setupRunning ? (
                  <span className="cw-muted" role="status">
                    The setup wizard is already open; it may be behind this window.
                  </span>
                ) : null}
              </div>
            </div>
          ) : null}
          {install.kind === 'failed' ? <ErrorBanner title="The update was not started" error={install.error} /> : null}
        </>
      ) : null}
    </section>
  );
}
