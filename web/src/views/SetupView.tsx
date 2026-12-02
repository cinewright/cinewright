// Setup and calibration, in the order of the first start: hardware profile with "Detect again" and driver guidance,
// engine provisioning (state from /system, live progress from `engine` events), the models recommended for this
// hardware with one "Install recommended models" button (#44), then model status lights from /capabilities and
// calibration runs (POST /calibration/runs, followed through the job events of its benchmark jobs). The Calibrate button
// becomes the primary action once the recommended models are installed.

import { RefreshCw } from 'lucide-react';
import { Fragment, useEffect, useRef, useState } from 'react';

import { api, type CalibrationResult, type EngineInfo, type HardwareProfile } from '../api/client';
import { useEventsConnected, useJobEvents, useSystemEvents } from '../api/events';
import { CopyValue } from '../components/CopyValue';
import { CapabilityChip } from '../components/DataClassTag';
import { ErrorBanner, RetryButton } from '../components/Feedback';
import { lightResult } from '../components/ModelCard';
import { RecommendedModels, recommendationPending } from '../components/RecommendedModels';
import { FailShape, Light, PendingLight, StatusLight } from '../components/StatusLight';
import { DASH, formatMb, formatSecondsPerStep, formatTimestamp, truncateMiddle } from '../lib/format';
import { useApi } from '../lib/useApi';

const ENGINE_ID = 'wan2gp';

function EngineStatus({ engine, onRetry, retrying }: { engine: EngineInfo; onRetry: () => void; retrying: boolean }) {
  const progress = engine.progress;
  if (engine.state === 'ready') {
    return (
      <dl className="kv">
        <dt>{engine.name}</dt>
        <dd>
          <Light state="ok" word="Ready" />
        </dd>
        <dt>Version</dt>
        <dd className={engine.version ? 'cw-mono has-copy' : 'cw-mono'}>
          {engine.version ? <CopyValue text={truncateMiddle(engine.version)} value={engine.version} label={`Copy ${engine.name} version`} /> : DASH}
        </dd>
      </dl>
    );
  }
  if (engine.state === 'provisioning') {
    const percent = progress?.percent ?? 0;
    const label = progress
      ? [progress.step && progress.total_steps ? `Step ${progress.step} of ${progress.total_steps}` : null, progress.phase].filter(Boolean).join(' · ')
      : 'Starting';
    return (
      <div className="stack">
        <PendingLight word={`Setting up ${engine.name}`} />
        <div>
          <div className="cw-progress" role="progressbar" aria-label={label} aria-valuenow={Math.round(percent)} aria-valuemin={0} aria-valuemax={100}>
            <span style={{ width: `${percent}%` }} />
          </div>
          <div className="cw-progress__label">
            <span>{label}</span>
            <span>{Math.round(percent)} %</span>
          </div>
        </div>
        <p className="text-caption cw-muted">
          Cinewright downloads the engine, its Python environment and ffmpeg once and checks every file against its pinned hash. This
          takes a while; the other views stay usable.
        </p>
      </div>
    );
  }
  if (engine.state === 'failed') {
    const action =
      engine.error?.action === 'retry' ? (
        retrying ? (
          <button type="button" className="cw-btn cw-btn--secondary cw-btn--sm" disabled>
            Starting
          </button>
        ) : (
          <RetryButton onClick={onRetry} />
        )
      ) : undefined;
    return <ErrorBanner title={`${engine.name} setup failed`} error={engine.error?.message ?? 'The setup failed.'} action={action} />;
  }
  return (
    <div className="stack">
      <span className="cw-status cw-muted">Not installed</span>
      <p className="cw-muted">{engine.error?.message ?? `${engine.name} is set up in the background when Cinewright starts.`}</p>
    </div>
  );
}

/** The engine's provisioning: loaded from /system, then kept current by `engine` events (full snapshots) and loaded
 * again whenever the event stream opens. `onReady` hears whether the engine is ready, whenever that changes. */
export function EnginePanel({ onReady }: { onReady?: (ready: boolean) => void } = {}) {
  const system = useApi((signal) => api.system(signal));
  const [live, setLive] = useState<EngineInfo>();
  const [retrying, setRetrying] = useState(false);
  const [retryError, setRetryError] = useState<unknown>();
  const events = useRef(0);

  useSystemEvents((event) => {
    if (event.kind === 'engine' && event.engine?.id === ENGINE_ID) {
      events.current += 1;
      setLive(event.engine);
    }
  });

  // Engine events are never replayed, so one may have been missed before the stream (re)opened: load the state again.
  const connected = useEventsConnected();
  const wasConnected = useRef(connected);
  useEffect(() => {
    const opened = connected && !wasConnected.current;
    wasConnected.current = connected;
    if (!opened) return;
    const controller = new AbortController();
    const seen = events.current;
    api
      .system(controller.signal)
      .then((info) => {
        const current = info.engines.find((candidate) => candidate.id === ENGINE_ID);
        // An event that arrived meanwhile is newer than this answer.
        if (current && events.current === seen) setLive(current);
      })
      .catch(() => undefined); // the shown state stays; the next event corrects it
    return () => controller.abort();
  }, [connected]);

  const retry = () => {
    const seen = events.current;
    setRetrying(true);
    setRetryError(undefined);
    api
      .provisionEngine(ENGINE_ID)
      // An event that arrived meanwhile is newer than this answer.
      .then((engine) => events.current === seen && setLive(engine))
      .catch(setRetryError)
      .finally(() => setRetrying(false));
  };

  const engine = live ?? system.data?.engines.find((candidate) => candidate.id === ENGINE_ID);
  const ready = engine?.state === 'ready';
  useEffect(() => onReady?.(ready), [ready]);
  return (
    <section className="panel" aria-labelledby="engine-title">
      <h2 id="engine-title" className="panel__title">
        Engine
      </h2>
      {system.error && !engine ? (
        <ErrorBanner title="Could not load the engine state" error={system.error} action={<RetryButton onClick={system.reload} />} />
      ) : null}
      {!engine && system.loading ? <p className="cw-muted">Loading engine state</p> : null}
      {engine ? <EngineStatus engine={engine} onRetry={retry} retrying={retrying} /> : null}
      {retryError ? <ErrorBanner title="Could not start the setup again" error={retryError} /> : null}
    </section>
  );
}

/** macOS reports itself as Darwin; it has no CUDA, so Cinewright cannot generate there. */
function isMacos(hardware: HardwareProfile): boolean {
  return hardware.os.startsWith('Darwin');
}

/** Guidance when the driver is too old (`cuda_driver_ok` false): detected and required version, what to update, and
 * what works until then. */
function DriverGuidance({ hardware }: { hardware: HardwareProfile }) {
  const detected = [...new Set(hardware.gpus.map((gpu) => gpu.driver_version).filter(Boolean))].join(', ') || 'unknown';
  const required = hardware.required_driver;
  return (
    <div className="cw-banner" data-tone="fail" role="region" aria-labelledby="driver-guidance-title">
      <FailShape />
      <div className="cw-banner__text stack">
        <p id="driver-guidance-title" className="cw-banner__title">
          Update the NVIDIA driver
        </p>
        <dl className="kv">
          <dt>Detected driver</dt>
          <dd className="cw-mono">{detected}</dd>
          <dt>Required driver</dt>
          <dd className="cw-mono">{required ? `${required} or newer` : 'newer than the detected one'}</dd>
        </dl>
        <p className="cw-banner__body">
          What to update: install the current NVIDIA driver for your GPU (Game Ready or Studio, from NVIDIA&apos;s driver
          download page or the NVIDIA App), restart the PC if the installer asks for it, then click &quot;Detect again&quot;.
          Cinewright does not install the driver itself.
        </p>
        <p className="cw-banner__body">
          Until the driver is updated, nothing GPU-bound works: calibration and generation need it.
        </p>
        <p className="cw-banner__body">
          What works meanwhile: the engine setup, installing models in Models, the Library and Settings. The engine
          setup can only test SageAttention, its faster attention, once the driver is updated; it tests it again at
          the first start of Cinewright after the update.
        </p>
      </div>
    </div>
  );
}

export function HardwareList({ hardware }: { hardware: HardwareProfile }) {
  return (
    <dl className="kv">
      <dt>Host</dt>
      <dd>{hardware.host_id}</dd>
      <dt>Operating system</dt>
      <dd>{hardware.os}</dd>
      <dt>CPU</dt>
      <dd>{hardware.cpu ?? DASH}</dd>
      <dt>RAM</dt>
      <dd>{formatMb(hardware.ram_total_mb)}</dd>
      <dt>Free disk</dt>
      <dd>{formatMb(hardware.disk_free_mb)}</dd>
      {hardware.gpus.length === 0 ? (
        <>
          <dt>GPU</dt>
          <dd>{isMacos(hardware) ? 'None usable: macOS is not supported (no CUDA)' : 'No GPU found'}</dd>
        </>
      ) : (
        hardware.gpus.map((gpu) => (
          <Fragment key={gpu.index}>
            <dt>GPU {gpu.index}</dt>
            <dd>
              {[
                gpu.name,
                `${formatMb(gpu.vram_total_mb)} VRAM`,
                gpu.driver_version && `driver ${gpu.driver_version}`,
                gpu.compute_capability && `compute ${gpu.compute_capability}`,
                gpu.pcie_link,
              ]
                .filter(Boolean)
                .join(' · ')}
            </dd>
          </Fragment>
        ))
      )}
    </dl>
  );
}

function detailFor(results: CalibrationResult[], modelId: string, quant: string): string | null {
  const result = lightResult(results.filter((r) => r.model_id === modelId && r.quant === quant));
  if (!result) return null;
  // A model that won't run shows the reason; otherwise the measurements, or the detail when nothing was measured.
  if (result.status === 'wont_run') return result.detail ?? null;
  const measured = [
    result.seconds_per_step != null ? formatSecondsPerStep(result.seconds_per_step) : null,
    result.peak_vram_mb != null ? `peak VRAM ${formatMb(result.peak_vram_mb)}` : null,
  ].filter(Boolean);
  return measured.length > 0 ? measured.join(' · ') : (result.detail ?? null);
}

const ENDED = new Set(['succeeded', 'failed', 'cancelled']);

/**
 * The calibration run the view follows: started here or found running (GET /calibration `running`), its benchmark jobs
 * followed through job events. A job that is no longer running when the calibration report loads again (the stream
 * reopened, so an event may have been missed) counts as ended. Once every job ended, `onEnd` reloads the status lights.
 */
function useCalibrationRun(running: string[] | undefined, reloadReport: () => void, onEnd: () => void) {
  const [jobs, setJobs] = useState<string[]>([]);
  const [ended, setEnded] = useState<ReadonlySet<string>>(new Set());
  const [current, setCurrent] = useState<{ jobId: string; percent: number }>();

  const endJobs = (ids: string[]) =>
    setEnded((previous) => (ids.every((id) => previous.has(id)) ? previous : new Set([...previous, ...ids])));

  useEffect(() => {
    if (running === undefined) return;
    if (jobs.length === 0) {
      if (running.length > 0) {
        setJobs(running);
        // A benchmark that ended between this report and following its jobs sent an event the view dropped; the next
        // report no longer lists it, so this effect ends it then, as after the calibrate button.
        reloadReport();
      }
      return;
    }
    endJobs(jobs.filter((id) => !running.includes(id)));
    // Only a new report decides; the followed jobs are read as they are now.
  }, [running]);

  useJobEvents((event) => {
    if (!jobs.includes(event.job_id)) return;
    if (event.kind === 'state' && ENDED.has(String(event.data.state))) endJobs([event.job_id]);
    if (event.kind === 'progress' && typeof event.data.percent === 'number') setCurrent({ jobId: event.job_id, percent: event.data.percent });
  });

  const connected = useEventsConnected();
  const wasConnected = useRef(connected);
  useEffect(() => {
    const opened = connected && !wasConnected.current;
    wasConnected.current = connected;
    if (opened && jobs.length > 0) reloadReport();
  }, [connected]);

  const done = jobs.filter((id) => ended.has(id)).length;
  useEffect(() => {
    if (jobs.length === 0 || done < jobs.length) return;
    setJobs([]);
    setEnded(new Set());
    setCurrent(undefined);
    onEnd();
  }, [jobs, done]);

  const follow = (ids: string[]) => {
    setEnded(new Set());
    setCurrent(undefined);
    setJobs(ids);
  };
  const share = current && jobs.includes(current.jobId) && !ended.has(current.jobId) ? current.percent / 100 : 0;
  const percent = jobs.length > 0 ? (100 * (done + share)) / jobs.length : 0;
  return { active: jobs.length > 0, total: jobs.length, done, percent, follow };
}

export function SetupView() {
  const hardware = useApi((signal) => api.hardware(signal));
  const capabilities = useApi((signal) => api.capabilities(signal));
  const calibration = useApi((signal) => api.calibration(signal));
  const recommendations = useApi((signal) => api.recommendations(signal));
  const [detecting, setDetecting] = useState(false);
  const [detectError, setDetectError] = useState<unknown>();
  const [starting, setStarting] = useState(false);
  const [calibrateError, setCalibrateError] = useState<unknown>();
  const [skipped, setSkipped] = useState<string[]>([]);
  const [engineReady, setEngineReady] = useState(false);
  const run = useCalibrationRun(calibration.data?.running, calibration.reload, () => {
    capabilities.reload();
    calibration.reload();
  });

  const calibrate = () => {
    setStarting(true);
    setCalibrateError(undefined);
    setSkipped([]);
    api
      .startCalibration()
      .then((started) => {
        run.follow(started.jobs);
        setSkipped(started.skipped ?? []);
        calibration.reload(); // its `running` now names these jobs
      })
      .catch(setCalibrateError)
      .finally(() => setStarting(false));
  };

  const detect = () => {
    setDetecting(true);
    setDetectError(undefined);
    api
      .detectHardware()
      .then((detected) => {
        hardware.setData(detected);
        recommendations.reload(); // it follows the hardware
      })
      .catch(setDetectError)
      .finally(() => setDetecting(false));
  };

  const profile = hardware.data;
  const entries = capabilities.data?.items ?? [];
  const results = calibration.data?.items ?? [];
  const hostId = profile?.host_id ?? 'local';
  // One primary action at a time: installing the recommended models comes before calibrating them.
  const installFirst = recommendationPending(recommendations.data?.items.find((item) => item.host_id === hostId));

  return (
    <div className="view">
      <header className="view__head">
        <h1 className="view__title">Setup and calibration</h1>
        <button
          type="button"
          className={installFirst ? 'cw-btn cw-btn--secondary' : 'cw-btn cw-btn--primary'}
          onClick={calibrate}
          disabled={starting || run.active}
        >
          {run.active ? 'Calibrating' : starting ? 'Starting' : 'Calibrate'}
        </button>
      </header>

      <section className="panel" aria-labelledby="hardware-title">
        <div className="panel__head">
          <h2 id="hardware-title" className="panel__title">
            Hardware
          </h2>
          <button type="button" className="cw-btn cw-btn--secondary cw-btn--sm" onClick={detect} disabled={detecting}>
            <RefreshCw strokeWidth={1.5} aria-hidden="true" />
            {detecting ? 'Detecting' : 'Detect again'}
          </button>
        </div>
        {detectError ? <ErrorBanner title="Hardware detection failed" error={detectError} /> : null}
        {hardware.error && !profile ? <ErrorBanner title="Could not load the hardware profile" error={hardware.error} /> : null}
        {!profile && hardware.loading ? <p className="cw-muted">Loading hardware profile</p> : null}
        {profile ? (
          <div className="stack">
            <HardwareList hardware={profile} />
            {profile.cuda_driver_ok === true ? <Light state="ok" word="Driver supports the GPU" /> : null}
            {profile.cuda_driver_ok === false ? <Light state="fail" word="Driver too old for the GPU" /> : null}
            {profile.cuda_driver_ok === false ? <DriverGuidance hardware={profile} /> : null}
            {isMacos(profile) ? <Light state="fail" word="macOS is not supported" /> : null}
            {(profile.notes ?? []).length > 0 ? (
              <ul className="notes">
                {(profile.notes ?? []).map((note) => (
                  <li key={note}>{note}</li>
                ))}
              </ul>
            ) : null}
            <p className="text-caption cw-muted">
              Detected at <span className="cw-mono">{formatTimestamp(profile.detected_at)}</span>
            </p>
          </div>
        ) : null}
      </section>

      <EnginePanel onReady={setEngineReady} />

      <RecommendedModels state={recommendations} hostId={hostId} results={results} engineReady={engineReady} />

      <section className="panel" aria-labelledby="models-title">
        <h2 id="models-title" className="panel__title">
          Model status
        </h2>
        {capabilities.error ? (
          <ErrorBanner title="Could not load capabilities" error={capabilities.error} action={<RetryButton onClick={capabilities.reload} />} />
        ) : null}
        {calibration.error ? <ErrorBanner title="Could not load calibration results" error={calibration.error} /> : null}
        {calibrateError ? <ErrorBanner title="Calibration did not start" error={calibrateError} /> : null}
        {run.active ? (
          <div className="stack">
            <div>
              <div
                className="cw-progress"
                role="progressbar"
                aria-label={`Calibrating: benchmark ${Math.min(run.done + 1, run.total)} of ${run.total}`}
                aria-valuenow={Math.round(run.percent)}
                aria-valuemin={0}
                aria-valuemax={100}
              >
                <span style={{ width: `${run.percent}%` }} />
              </div>
              <div className="cw-progress__label">
                <span>
                  Benchmark {Math.min(run.done + 1, run.total)} of {run.total}
                </span>
                <span>{Math.round(run.percent)} %</span>
              </div>
            </div>
            <p className="text-caption cw-muted">
              Each installed model runs a short test generation on this computer. Your own jobs go first; the queue shows each
              benchmark, and you can cancel one there.
            </p>
          </div>
        ) : null}
        {skipped.length > 0 ? (
          <ul className="notes">
            {skipped.map((note) => (
              <li key={note}>{note}</li>
            ))}
          </ul>
        ) : null}
        {!capabilities.loading && !capabilities.error && entries.length === 0 ? (
          <p className="cw-muted">No models in the registry.</p>
        ) : null}
        {entries.length > 0 ? (
          <div className="table-wrap">
            <table className="table">
              <thead>
                <tr>
                  <th scope="col">Model</th>
                  <th scope="col">Quant</th>
                  <th scope="col">Capability</th>
                  <th scope="col">Status</th>
                  <th scope="col">Hosts</th>
                </tr>
              </thead>
              <tbody>
                {entries.map((entry) => (
                  <tr key={`${entry.model_id}/${entry.quant}/${entry.capability}`}>
                    <td className="table__strong">{entry.model_name}</td>
                    <td className="cw-mono">{entry.quant}</td>
                    <td>
                      <CapabilityChip value={entry.capability} />
                    </td>
                    <td>
                      <StatusLight status={entry.status} detail={entry.status ? detailFor(results, entry.model_id, entry.quant) : null} />
                    </td>
                    <td className="cw-mono">{(entry.hosts ?? []).join(', ') || DASH}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : null}
      </section>
    </div>
  );
}
