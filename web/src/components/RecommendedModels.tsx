// Recommended models for this computer (GET /recommendations, #44), the third step of the Setup view's first start: what
// suits the hardware per capability and why, the total download and the free disk, and one primary button that installs
// them all once the engine is set up. Too little free disk, or a model store quota too small for them, names the
// shortfall and starts nothing. Install progress follows `model` events; once calibration measured a recommended model,
// its result replaces "Recommended (not measured)". When no video model can be offered for lack of memory, free disk or
// quota, a notice says so in plain words with how much is missing; dismissing it is stored in the core's settings
// (`dismissed_video_notice`), so it stays away across reloads and restarts until the reason changes.

import { useEffect, useRef, useState } from 'react';

import { api, type CalibrationResult, type HostRecommendation, type ModelInstall, type Schemas } from '../api/client';
import { useEventsConnected, useSystemEvents } from '../api/events';
import { DASH, formatBytes } from '../lib/format';
import type { ApiState } from '../lib/useApi';
import { CapabilityChip } from './DataClassTag';
import { ErrorBanner, RetryButton } from './Feedback';
import { lightResult } from './ModelCard';
import { Light, PendingLight, StatusLight } from './StatusLight';

type Install = HostRecommendation['installs'][number];
type Notice = NonNullable<HostRecommendation['video_notice']>;
/** The latest `model` event of an install, or an install this view just started; `fresh` while the recommendation has not
 * loaded since. */
type Live = { install: ModelInstall; fresh: boolean };

const ENDED: ReadonlySet<Schemas['InstallState']> = new Set(['installed', 'failed', 'absent']);
const keyOf = (modelId: string, quant: string) => `${modelId}/${quant}`;

const GIB = 1024 ** 3;

/** A shortfall in plain words: gigabytes with one decimal, never "0.0". */
function aboutGb(bytes: number): string {
  return `about ${Math.max(0.1, Math.round((bytes / GIB) * 10) / 10).toFixed(1)} GB`;
}

/** The notice's title: memory keeps video away for good on this computer; disk and quota only until there is room. */
function noticeTitle(notice: Notice): string {
  return notice.limit === 'ram' || notice.limit === 'vram' ? 'No video model for this computer' : 'Video cannot be installed yet';
}

/** Why no video model is offered, and what would change that, without technical terms. `imagesOffered`: an image model is
 * recommended. */
function noticeText(notice: Notice, imagesOffered: boolean): string {
  const amount = aboutGb(notice.missing_bytes);
  const images = imagesOffered ? ', so it recommends images for now' : '';
  switch (notice.limit) {
    case 'ram':
      return (
        `Video needs more working memory (RAM) than this computer has: ${amount} is missing. Cinewright only offers ` +
        `models that run here${images}. With more RAM, video can be offered.`
      );
    case 'vram':
      return (
        `Video needs more memory on the graphics card than this one has: ${amount} is missing. Cinewright only offers ` +
        `models that run here${images}. With a graphics card with more memory, video can be offered.`
      );
    case 'disk':
      return (
        `The recommended models, video included, need ${amount} more free space on the drive where Cinewright keeps its ` +
        'models. Free up space there, then video can be installed.'
      );
    case 'quota':
      return (
        `The recommended models, video included, do not fit into the storage limit for models set in Settings: ${amount} ` +
        'is missing. Raise or remove the limit in Settings, then video can be installed.'
      );
  }
}

/** The notice that no video model is offered, until it is dismissed for this reason. */
function VideoNotice({ notice, imagesOffered, onDismissed }: { notice: Notice; imagesOffered: boolean; onDismissed: () => void }) {
  const [hidden, setHidden] = useState<Notice['limit']>();
  const [error, setError] = useState<unknown>();
  // `hidden` only bridges the time until the core confirms the dismissal. Once it does, or the reason changes, the
  // core's `dismissed` decides alone, so a reason that returns later shows again.
  useEffect(() => {
    if (notice.dismissed || (hidden !== undefined && hidden !== notice.limit)) setHidden(undefined);
  }, [notice.dismissed, notice.limit]);
  if (notice.dismissed || hidden === notice.limit) return null;
  const dismiss = () => {
    setError(undefined);
    setHidden(notice.limit);
    api
      .updateSettings({ dismissed_video_notice: notice.limit })
      .then(onDismissed)
      .catch((reason: unknown) => {
        setHidden(undefined);
        setError(reason);
      });
  };
  return (
    <>
      <div className="cw-banner" role="region" aria-labelledby="video-notice-title">
        <div className="cw-banner__text stack">
          <p id="video-notice-title" className="cw-banner__title">
            {noticeTitle(notice)}
          </p>
          <p className="cw-banner__body">{noticeText(notice, imagesOffered)}</p>
        </div>
        <div className="cw-banner__actions">
          <button type="button" className="cw-btn cw-btn--secondary cw-btn--sm" onClick={dismiss}>
            Dismiss
          </button>
        </div>
      </div>
      {error ? <ErrorBanner title="Could not dismiss the notice" error={error} /> : null}
    </>
  );
}

/** Whether the host's recommended models still need installing: false once all are installed or nothing is recommended. */
export function recommendationPending(recommendation: HostRecommendation | undefined): boolean {
  return (recommendation?.installs ?? []).some((install) => !install.installed);
}

/** A `model` event (or an install this view just started) since the recommendation last loaded is newer than it. Once
 * the recommendation loads again, its state wins: it knows installs that run or wait for another download and send no
 * event, such as one retried after a failure, and installs whose end the view missed. */
function stateOf(install: Install, live: Live | undefined): Schemas['InstallState'] {
  if (install.installed) return 'installed';
  return live?.fresh ? live.install.install_state : (install.install_state ?? 'absent');
}

function InstallStatus({ install, live }: { install: Install; live: Live | undefined }) {
  const state = stateOf(install, live);
  // The failure's reason and the download's progress come from the event, while it says the same as the state shown.
  const event = live?.install.install_state === state ? live.install : undefined;
  if (state === 'installed') return <Light state="ok" word="Installed" />;
  if (state === 'failed') return <Light state="fail" word="Install failed" detail={event?.error?.message ?? null} />;
  if (state === 'downloading') {
    const percent = event?.progress?.percent;
    return <PendingLight word={percent != null ? `Downloading · ${Math.round(percent)} %` : 'Downloading'} />;
  }
  return <span className="cw-status cw-muted">Not installed</span>;
}

/** `state` is GET /recommendations; `hostId` names the local host; `results` are the calibration results, which replace
 * the recommendation once they exist; only the host's own results count. `engineReady`: installing waits for the engine
 * setup, the step before it, which checks each model against the engine. */
export function RecommendedModels({
  state,
  hostId,
  results,
  engineReady,
}: {
  state: ApiState<Schemas['RecommendationList']>;
  hostId: string;
  results: CalibrationResult[];
  engineReady: boolean;
}) {
  const [live, setLive] = useState<ReadonlyMap<string, Live>>(new Map());
  const [installing, setInstalling] = useState(false);
  const [installError, setInstallError] = useState<unknown>();
  const recommendation = state.data?.items.find((item) => item.host_id === hostId);
  const { reload } = state;

  useSystemEvents((event) => {
    const install = event.kind === 'model' ? event.model : null;
    if (!install) return;
    setLive((current) => new Map(current).set(keyOf(install.model_id, install.quant), { install, fresh: true }));
    // Installed state, the download left to do and free disk change when an install ends.
    if (ENDED.has(install.install_state)) reload();
  });

  // A loaded recommendation is newer than the events before it: an install retried after a failure may wait behind
  // another download and send no event, so its old `failed` must not outlive the answer that says `downloading`.
  useEffect(() => {
    setLive((current) => new Map([...current].map(([key, entry]) => [key, { ...entry, fresh: false }])));
  }, [state.data]);

  // `model` events are never replayed, so an install may have ended while the stream was closed: load it again.
  const connected = useEventsConnected();
  const wasConnected = useRef(connected);
  useEffect(() => {
    const opened = connected && !wasConnected.current;
    wasConnected.current = connected;
    if (opened) reload();
  }, [connected]);

  const liveOf = (install: Install) => live.get(keyOf(install.model_id, install.quant));
  // An install that runs, or waits behind another download, needs no new request.
  const toInstall = (recommendation?.installs ?? []).filter((install) => {
    const state = stateOf(install, liveOf(install));
    return state !== 'installed' && state !== 'downloading';
  });
  const shortfall = recommendation?.shortfall_bytes ?? 0;
  const quotaShortfall = recommendation?.quota_shortfall_bytes ?? 0;
  const blocked = shortfall > 0 || quotaShortfall > 0 || !engineReady;

  const installAll = async () => {
    if (!recommendation || blocked) return;
    setInstalling(true);
    setInstallError(undefined);
    try {
      // Each install is checked and started in the background (202); its progress follows as `model` events. Until the
      // recommendation loads again, an accepted install counts as downloading, so the button does not offer it again.
      for (const install of toInstall) {
        await api.installModel(install.model_id, install.quant);
        const started: ModelInstall = { model_id: install.model_id, quant: install.quant, install_state: 'downloading' };
        setLive((current) => new Map(current).set(keyOf(install.model_id, install.quant), { install: started, fresh: true }));
      }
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
          {recommendation.video_notice ? (
            <VideoNotice
              notice={recommendation.video_notice}
              imagesOffered={recommendation.capabilities.some((choice) => choice.capability === 't2i' && choice.model_id != null)}
              onDismissed={reload}
            />
          ) : null}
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
                  const measured = lightResult(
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
              {/* The variant the installs use and the download is sized with; the recommended one only while none is in use. */}
              <span className="cw-mono">{recommendation.applied_text_encoder_variant}</span>
              {recommendation.applied_text_encoder_variant === recommendation.text_encoder_variant ? (
                <p className="text-caption cw-muted">{recommendation.text_encoder_reason}</p>
              ) : (
                <p className="text-caption cw-muted">
                  Installs use {recommendation.applied_text_encoder_variant}, the variant already in use on this computer, and the download
                  is sized with it. Recommended is {recommendation.text_encoder_variant}: {recommendation.text_encoder_reason} You can
                  switch it in the Models view.
                </p>
              )}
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
          {quotaShortfall > 0 && recommendation.quota_bytes != null ? (
            <ErrorBanner
              title="The recommended models exceed the model store quota"
              error={
                `The recommended models need ${formatBytes(recommendation.quota_bytes + quotaShortfall)}, and the model store quota is ` +
                `${formatBytes(recommendation.quota_bytes)}. Raise the quota in Settings by ${formatBytes(quotaShortfall)} or remove ` +
                'it, then check again: otherwise installing one recommended model would remove another. Nothing was downloaded.'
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
              <button type="button" className="cw-btn cw-btn--primary" onClick={() => void installAll()} disabled={installing || blocked}>
                {installing ? 'Starting installs' : 'Install recommended models'}
              </button>
              {!engineReady ? (
                <p className="text-caption cw-muted">Installing starts once the engine above is set up: each model is checked against it.</p>
              ) : null}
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
