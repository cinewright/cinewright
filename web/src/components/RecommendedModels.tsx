// Recommended models for this computer (GET /recommendations, #44), the third step of the Setup view's first start: what
// suits the hardware per capability and why, the total download and the free disk, and one primary button that installs
// them all. Too little free disk names the shortfall and starts nothing. Install progress follows `model` events; once
// calibration measured a recommended model, its result replaces "Recommended (not measured)".

import { useState } from 'react';

import { api, type CalibrationResult, type HostRecommendation, type ModelInstall, type Schemas } from '../api/client';
import { useSystemEvents } from '../api/events';
import { DASH, formatBytes } from '../lib/format';
import type { ApiState } from '../lib/useApi';
import { CapabilityChip } from './DataClassTag';
import { ErrorBanner, RetryButton } from './Feedback';
import { bestResult } from './ModelCard';
import { Light, PendingLight, StatusLight } from './StatusLight';

type Install = HostRecommendation['installs'][number];

const ENDED: ReadonlySet<Schemas['InstallState']> = new Set(['installed', 'failed', 'absent']);
const keyOf = (modelId: string, quant: string) => `${modelId}/${quant}`;

/** Whether the host's recommended models still need installing: false once all are installed or nothing is recommended. */
export function recommendationPending(recommendation: HostRecommendation | undefined): boolean {
  return (recommendation?.installs ?? []).some((install) => !install.installed);
}

/** The latest `model` event is newer than the recommendation, which knows installs that run or wait for another download. */
function stateOf(install: Install, live: ModelInstall | undefined): Schemas['InstallState'] {
  return install.installed ? 'installed' : (live?.install_state ?? install.install_state ?? 'absent');
}

function InstallStatus({ install, live }: { install: Install; live: ModelInstall | undefined }) {
  const state = stateOf(install, live);
  if (state === 'installed') return <Light state="ok" word="Installed" />;
  if (state === 'failed') return <Light state="fail" word="Install failed" detail={live?.error?.message ?? null} />;
  if (state === 'downloading') {
    const percent = live?.progress?.percent;
    return <PendingLight word={percent != null ? `Downloading · ${Math.round(percent)} %` : 'Downloading'} />;
  }
  return <span className="cw-status cw-muted">Not installed</span>;
}

/** `state` is GET /recommendations; `hostId` names the local host; `results` are the calibration results, which replace
 * the recommendation once they exist; only the host's own results count. */
export function RecommendedModels({
  state,
  hostId,
  results,
}: {
  state: ApiState<Schemas['RecommendationList']>;
  hostId: string;
  results: CalibrationResult[];
}) {
  const [live, setLive] = useState<ReadonlyMap<string, ModelInstall>>(new Map());
  const [installing, setInstalling] = useState(false);
  const [installError, setInstallError] = useState<unknown>();
  const recommendation = state.data?.items.find((item) => item.host_id === hostId);
  const { reload } = state;

  useSystemEvents((event) => {
    const install = event.kind === 'model' ? event.model : null;
    if (!install) return;
    setLive((current) => new Map(current).set(keyOf(install.model_id, install.quant), install));
    // Installed state, the download left to do and free disk change when an install ends.
    if (ENDED.has(install.install_state)) reload();
  });

  const liveOf = (install: Install) => live.get(keyOf(install.model_id, install.quant));
  // An install that runs, or waits behind another download, needs no new request.
  const toInstall = (recommendation?.installs ?? []).filter((install) => {
    const state = stateOf(install, liveOf(install));
    return state !== 'installed' && state !== 'downloading';
  });
  const shortfall = recommendation?.shortfall_bytes ?? 0;

  const installAll = async () => {
    if (!recommendation || shortfall > 0) return;
    setInstalling(true);
    setInstallError(undefined);
    try {
      // Each install is checked and started in the background (202); its progress follows as `model` events.
      for (const install of toInstall) await api.installModel(install.model_id, install.quant);
    } catch (error) {
      setInstallError(error);
    } finally {
      setInstalling(false);
      reload();
    }
  };

  return (
    <section className="panel" aria-labelledby="recommended-title">
      <h2 id="recommended-title" className="panel__title">
        Recommended models
      </h2>
      {state.error && !state.data ? (
        <ErrorBanner title="Could not load the recommended models" error={state.error} action={<RetryButton onClick={reload} />} />
      ) : null}
      {!state.data && state.loading ? <p className="cw-muted">Loading recommended models</p> : null}
      {state.data && !recommendation ? (
        <p className="cw-muted">No recommendation yet: it needs this computer&apos;s hardware profile.</p>
      ) : null}
      {recommendation ? (
        <div className="stack">
          <div className="table-wrap">
            <table className="table" aria-label="Recommended model per capability">
              <thead>
                <tr>
                  <th scope="col">Capability</th>
                  <th scope="col">Model</th>
                  <th scope="col">Status</th>
                </tr>
              </thead>
              <tbody>
                {recommendation.capabilities.map((choice) => {
                  const install = recommendation.installs.find((item) => item.model_id === choice.model_id);
                  const measured = bestResult(
                    results.filter((r) => r.host_id === hostId && r.model_id === choice.model_id && r.quant === choice.quant),
                  );
                  return (
                    <tr key={choice.capability}>
                      <td>
                        <CapabilityChip value={choice.capability} />
                      </td>
                      <td>
                        <div className="table__strong">
                          {install ? `${install.model_name} ` : choice.model_id ? `${choice.model_id} ` : DASH}
                          {choice.quant ? <span className="cw-mono">{choice.quant}</span> : null}
                        </div>
                        <p className="text-caption cw-muted">{choice.reason}</p>
                      </td>
                      <td>{choice.model_id ? <StatusLight status={measured?.status} recommended /> : DASH}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          {recommendation.installs.length > 0 ? (
            <ul className="notes" aria-label="Recommended installs">
              {recommendation.installs.map((install) => (
                <li key={keyOf(install.model_id, install.quant)}>
                  {install.model_name} <span className="cw-mono">{install.quant}</span> · {formatBytes(install.size_bytes)} ·{' '}
                  <InstallStatus install={install} live={liveOf(install)} />
                </li>
              ))}
            </ul>
          ) : null}

          <dl className="kv" aria-label="Download and free disk">
            <dt>Download</dt>
            <dd>{formatBytes(recommendation.download_bytes)}</dd>
            <dt>Free disk</dt>
            <dd>{formatBytes(recommendation.free_disk_bytes)}</dd>
            <dt>Text encoder</dt>
            <dd>
              <span className="cw-mono">{recommendation.text_encoder_variant}</span>
              <p className="text-caption cw-muted">{recommendation.text_encoder_reason}</p>
            </dd>
          </dl>

          {shortfall > 0 ? (
            <ErrorBanner
              title="Not enough free disk for the recommended models"
              error={
                `The download needs ${formatBytes(recommendation.download_bytes)}, and ${formatBytes(recommendation.free_disk_bytes)} ` +
                `are free on the drive of the model store. Free up ${formatBytes(shortfall)} more there (Cinewright keeps some ` +
                'space free after the download), then check again. Nothing was downloaded.'
              }
              action={
                <button type="button" className="cw-btn cw-btn--secondary cw-btn--sm" onClick={reload}>
                  Check again
                </button>
              }
            />
          ) : null}
          {installError ? <ErrorBanner title="Could not install the recommended models" error={installError} /> : null}

          {toInstall.length > 0 ? (
            <div className="form-actions">
              <button type="button" className="cw-btn cw-btn--primary" onClick={() => void installAll()} disabled={installing || shortfall > 0}>
                {installing ? 'Starting installs' : 'Install recommended models'}
              </button>
            </div>
          ) : null}
          {recommendation.installs.length > 0 && !recommendationPending(recommendation) ? (
            <p className="text-caption cw-muted">The recommended models are installed: calibrate them to measure how they run here.</p>
          ) : null}
          <p className="text-caption cw-muted">
            Estimated from this computer&apos;s hardware and the model sizes, not measured: calibration replaces it. Other models and
            quantizations can be installed in Models.
          </p>
        </div>
      ) : null}
    </section>
  );
}
