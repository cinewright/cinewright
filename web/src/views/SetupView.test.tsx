import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';

import type { CalibrationResult, CapabilityEntry, EngineInfo, HardwareProfile, HostRecommendation } from '../api/client';
import { EventsProvider } from '../api/events';
import { ProblemAnswer, StatusAnswer, stubApi } from '../test/api';
import { stubClipboard } from '../test/clipboard';
import { EnginePanel, SetupView } from './SetupView';

const COMMIT = '38758d3c73366422efcf609abb63cab8385f3552';
const ENGINE: EngineInfo = { id: 'wan2gp', name: 'WanGP (Wan2GP)', version: null, state: 'not_installed', notice: null };
const UV_MISSING =
  "No uv.exe lies in Cinewright's installation folder, so WanGP cannot be set up here (only the installed app brings it); " +
  'reinstall Cinewright if this is the installed app.';

/** An EventSource whose named events the test emits by hand. */
class FakeEventSource {
  static readonly CONNECTING = 0;
  static readonly OPEN = 1;
  static readonly CLOSED = 2;
  static instances: FakeEventSource[] = [];

  readonly url: string;
  readyState = FakeEventSource.CONNECTING;
  onopen: ((event: Event) => void) | null = null;
  onerror: ((event: Event) => void) | null = null;
  onmessage: ((event: MessageEvent) => void) | null = null;
  private readonly listeners = new Map<string, ((event: MessageEvent) => void)[]>();

  constructor(url: string) {
    this.url = url;
    FakeEventSource.instances.push(this);
  }

  addEventListener(kind: string, listener: (event: MessageEvent) => void): void {
    this.listeners.set(kind, [...(this.listeners.get(kind) ?? []), listener]);
  }

  close(): void {
    this.readyState = FakeEventSource.CLOSED;
  }

  emit(kind: string, data: unknown): void {
    const message = new MessageEvent(kind, { data: JSON.stringify(data) });
    for (const listener of this.listeners.get(kind) ?? []) listener(message);
  }
}

function engineEvent(engine: EngineInfo) {
  return { kind: 'engine', engine, created_at: '2026-11-24T12:00:00Z' };
}

/** `initial` is the engine GET /system reports; a function answers with its current result on every request. */
function renderPanel(initial: EngineInfo | (() => EngineInfo), provisioned: EngineInfo) {
  FakeEventSource.instances = [];
  vi.stubGlobal('EventSource', FakeEventSource);
  const engine = typeof initial === 'function' ? initial : () => initial;
  const calls = stubApi({
    'GET /api/v1/system': () => ({ name: 'Cinewright', version: '0.0.1', api_version: '1', data_dir: 'C:/data', bind: '127.0.0.1:8737', engines: [engine()] }),
    'POST /api/v1/engines/wan2gp/provision': () => provisioned,
  });
  render(
    <EventsProvider>
      <EnginePanel />
    </EventsProvider>,
  );
  return { calls, source: FakeEventSource.instances[0] as FakeEventSource };
}

describe('EnginePanel', () => {
  it('follows provisioning progress from engine events until the engine is ready', async () => {
    const { source } = renderPanel(ENGINE, ENGINE);
    await screen.findByText('Not installed');

    act(() =>
      source.emit(
        'engine',
        engineEvent({ ...ENGINE, state: 'provisioning', progress: { phase: 'Downloading WanGP', step: 1, total_steps: 6, percent: 4.2 } }),
      ),
    );
    const bar = screen.getByRole('progressbar', { name: 'Step 1 of 6 · Downloading WanGP' });
    expect(bar.getAttribute('aria-valuenow')).toBe('4');

    act(() => source.emit('engine', engineEvent({ ...ENGINE, state: 'ready', version: COMMIT })));
    expect(screen.getByText('Ready')).toBeTruthy();
    expect(screen.getByTitle(COMMIT).textContent).toBe(`${COMMIT.slice(0, 8)}…${COMMIT.slice(-8)}`);
    expect(screen.queryByRole('progressbar')).toBeNull();

    const writes = stubClipboard();
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Copy WanGP (Wan2GP) version' }));
    });
    expect(writes).toEqual([COMMIT]);
  });

  it('loads the engine state again when the event stream reopens, because a missed engine event is never replayed', async () => {
    const installing: EngineInfo = { ...ENGINE, state: 'provisioning', progress: { phase: 'Installing packages', step: 5, total_steps: 6, percent: 40 } };
    let reported = installing;
    const { calls, source } = renderPanel(() => reported, ENGINE);
    const systemCalls = () => calls.filter((call) => call.method === 'GET' && call.path === '/api/v1/system').length;
    await screen.findByRole('progressbar', { name: 'Step 5 of 6 · Installing packages' });

    act(() => {
      source.readyState = FakeEventSource.OPEN;
      source.onopen?.(new Event('open'));
    });
    await waitFor(() => expect(systemCalls()).toBe(2)); // an event may have come before the stream opened

    // The stream drops; the browser reconnects on its own. Meanwhile setup finishes, and its `ready` event is lost.
    act(() => {
      source.readyState = FakeEventSource.CONNECTING;
      source.onerror?.(new Event('error'));
    });
    reported = { ...ENGINE, state: 'ready', version: COMMIT };
    expect(screen.getByRole('progressbar')).toBeTruthy();

    act(() => {
      source.readyState = FakeEventSource.OPEN;
      source.onopen?.(new Event('open'));
    });
    await screen.findByText('Ready');
    expect(systemCalls()).toBe(3);
    expect(screen.getByTitle(COMMIT)).toBeTruthy();
    expect(screen.queryByRole('progressbar')).toBeNull();
  });

  it('shows a failure with its one action and retries through the API', async () => {
    const failed: EngineInfo = {
      ...ENGINE,
      state: 'failed',
      error: {
        code: 'hash_mismatch',
        message: 'The WanGP download from github.com did not match its pinned SHA-256, so it was deleted and the engine is not installed.',
        action: 'retry',
      },
    };
    const provisioning: EngineInfo = { ...ENGINE, state: 'provisioning', progress: { phase: 'Downloading WanGP', step: 1, total_steps: 6, percent: 0 } };
    const { calls } = renderPanel(failed, provisioning);

    const alert = await screen.findByRole('alert');
    expect(alert.textContent).toContain('WanGP (Wan2GP) setup failed');
    expect(alert.textContent).toContain('did not match its pinned SHA-256');
    fireEvent.click(screen.getByRole('button', { name: 'Try again' }));

    await screen.findByRole('progressbar', { name: 'Step 1 of 6 · Downloading WanGP' });
    expect(calls.filter((call) => call.method === 'POST').map((call) => call.path)).toStrictEqual(['/api/v1/engines/wan2gp/provision']);
    expect(screen.queryByRole('alert')).toBeNull();
  });

  it('offers no retry where retrying cannot help', async () => {
    renderPanel(
      { ...ENGINE, error: { code: 'uv_missing', message: UV_MISSING, action: null } },
      ENGINE,
    );
    await screen.findByText(UV_MISSING);
    expect(screen.queryByRole('button')).toBeNull();
  });
});

const HARDWARE: HardwareProfile = {
  host_id: 'local',
  os: 'Windows 11',
  ram_total_mb: 65536,
  disk_free_mb: 500000,
  gpus: [{ index: 0, name: 'NVIDIA GeForce RTX 5080', vram_total_mb: 16303 }],
  cuda_driver_ok: true,
  detected_at: '2026-12-01T10:00:00Z',
};
const Z_IMAGE: CapabilityEntry = {
  capability: 't2i',
  model_id: 'z-image-turbo',
  model_name: 'Z-Image Turbo 6B',
  quant: 'int8',
  limits: { resolutions: ['1024x1024'] },
  status: null,
  hosts: ['local'],
  sound: false,
  end_frame: false,
  end_frame_experimental: false,
  reference_images: 0,
};
const MEASURED: CalibrationResult = {
  host_id: 'local',
  model_id: 'z-image-turbo',
  quant: 'int8',
  resolution: '1024x1024',
  status: 'runs',
  peak_vram_mb: 9216,
  seconds_per_step: 0.82,
  ram_offload_mb: 12000,
  detail: '0.82 s per step, peak VRAM 9.0 GB',
  engine: 'wan2gp',
  engine_version: '38758d3',
  measured_at: '2026-12-01T10:05:00Z',
};

function jobEvent(jobId: string, seq: number, kind: string, data: Record<string, unknown>) {
  return { job_id: jobId, seq, kind, data, created_at: '2026-12-01T10:04:00Z' };
}

/** The Setup view against a core whose calibration state the test changes between requests. */
function renderSetup(state: { running: string[]; calibrated: boolean }, start: () => unknown) {
  FakeEventSource.instances = [];
  vi.stubGlobal('EventSource', FakeEventSource);
  const calls = stubApi({
    'GET /api/v1/system': () => ({ name: 'Cinewright', version: '0.4.0', api_version: '1', data_dir: 'C:/data', bind: '127.0.0.1:8737', engines: [ENGINE] }),
    'GET /api/v1/hardware': () => HARDWARE,
    'GET /api/v1/capabilities': () => ({ items: [{ ...Z_IMAGE, status: state.calibrated ? 'runs' : null }] }),
    'GET /api/v1/calibration': () => ({ items: state.calibrated ? [MEASURED] : [], running: state.running }),
    'POST /api/v1/calibration/runs': start,
    'GET /api/v1/recommendations': () => ({ items: [] }),
  });
  render(
    <EventsProvider>
      <SetupView />
    </EventsProvider>,
  );
  const count = (method: string, path: string) => calls.filter((call) => call.method === method && call.path === path).length;
  return { calls, count, source: FakeEventSource.instances[0] as FakeEventSource };
}

describe('SetupView calibration', () => {
  it('starts a run with the calibrate button, shows its progress and refreshes the status lights when it ends', async () => {
    const state = { running: [] as string[], calibrated: false };
    const { count, source } = renderSetup(state, () => {
      state.running = ['bench-1', 'bench-2'];
      return { jobs: ['bench-1', 'bench-2'], skipped: [] };
    });
    await screen.findByText('Not calibrated');
    expect(count('GET', '/api/v1/capabilities')).toBe(1);

    fireEvent.click(screen.getByRole('button', { name: 'Calibrate' }));
    const bar = await screen.findByRole('progressbar', { name: 'Calibrating: benchmark 1 of 2' });
    expect(bar.getAttribute('aria-valuenow')).toBe('0');
    expect(count('POST', '/api/v1/calibration/runs')).toBe(1);
    expect((screen.getByRole('button', { name: 'Calibrating' }) as HTMLButtonElement).disabled).toBe(true);

    act(() => source.emit('progress', jobEvent('bench-1', 2, 'progress', { phase: 'inference', step: 2, total_steps: 4, percent: 50 })));
    expect(screen.getByRole('progressbar').getAttribute('aria-valuenow')).toBe('25');
    act(() => source.emit('state', jobEvent('bench-1', 3, 'state', { state: 'succeeded' })));
    expect(screen.getByRole('progressbar', { name: 'Calibrating: benchmark 2 of 2' }).getAttribute('aria-valuenow')).toBe('50');
    act(() => source.emit('progress', jobEvent('other-job', 1, 'progress', { phase: 'inference', percent: 90 }))); // not a benchmark
    expect(screen.getByRole('progressbar').getAttribute('aria-valuenow')).toBe('50');

    state.running = [];
    state.calibrated = true;
    act(() => source.emit('state', jobEvent('bench-2', 3, 'state', { state: 'succeeded' })));
    await screen.findByText('Runs');
    expect(screen.getByText('· 0.8 s/step · peak VRAM 9.0 GB')).toBeTruthy();
    expect(count('GET', '/api/v1/capabilities')).toBe(2);
    expect(screen.queryByRole('progressbar')).toBeNull();
    expect((screen.getByRole('button', { name: 'Calibrate' }) as HTMLButtonElement).disabled).toBe(false);
  });

  it('follows a run that was already going when the view opened', async () => {
    const state = { running: ['bench-1'], calibrated: false };
    const { count, source } = renderSetup(state, () => new ProblemAnswer(409, 'Conflict', 'A calibration run is still going.'));
    await screen.findByRole('progressbar', { name: 'Calibrating: benchmark 1 of 1' });
    expect((screen.getByRole('button', { name: 'Calibrating' }) as HTMLButtonElement).disabled).toBe(true);

    state.running = [];
    state.calibrated = true;
    act(() => source.emit('state', jobEvent('bench-1', 5, 'state', { state: 'cancelled' })));
    await screen.findByText('Runs');
    expect(count('GET', '/api/v1/capabilities')).toBe(2);
  });

  it('ends a benchmark of an adopted run that finished before the view followed it', async () => {
    // The first report names both benchmarks, but bench-1 ends right after the core built it: its end event arrives
    // before the view follows the run's jobs, and the next report no longer lists it.
    let first = true;
    let later = ['bench-2'];
    const state = {
      calibrated: false,
      get running() {
        if (!first) return later;
        first = false;
        return ['bench-1', 'bench-2'];
      },
    };
    const { source } = renderSetup(state, () => new ProblemAnswer(409, 'Conflict', 'A calibration run is still going.'));
    act(() => source.emit('state', jobEvent('bench-1', 5, 'state', { state: 'succeeded' })));
    await screen.findByRole('progressbar', { name: 'Calibrating: benchmark 2 of 2' });

    later = [];
    state.calibrated = true;
    act(() => source.emit('state', jobEvent('bench-2', 5, 'state', { state: 'succeeded' })));
    await screen.findByText('Runs');
    expect(screen.queryByRole('progressbar')).toBeNull();
    expect((screen.getByRole('button', { name: 'Calibrate' }) as HTMLButtonElement).disabled).toBe(false);
  });

  it('shows why a run did not start', async () => {
    const detail = 'No model is installed, so there is nothing to calibrate; install one in the Models view first.';
    renderSetup({ running: [], calibrated: false }, () => new ProblemAnswer(409, 'Conflict', detail, { code: 'nothing_installed' }));
    fireEvent.click(await screen.findByRole('button', { name: 'Calibrate' }));
    const alert = await screen.findByRole('alert');
    expect(alert.textContent).toContain('Calibration did not start');
    expect(alert.textContent).toContain(detail);
    expect(screen.queryByRole('progressbar')).toBeNull();
  });
});

const PROFILE: HardwareProfile = {
  host_id: 'local',
  os: 'Windows 11 (10.0.26100)',
  cpu: 'AMD Ryzen 9 9950X',
  ram_total_mb: 65536,
  disk_free_mb: 500000,
  gpus: [{ index: 0, name: 'NVIDIA GeForce RTX 4090', vram_total_mb: 24564, driver_version: '579.12', compute_capability: '8.9', pcie_link: 'Gen4 x16' }],
  cuda_driver_ok: false,
  required_driver: '580',
  notes: ['Driver 579.12 is older than 580, the oldest driver the pinned engine build runs on.'],
  detected_at: '2026-12-01T09:00:00Z',
};
const GUIDANCE = { name: 'Update the NVIDIA driver' };

function renderHardware(profile: HardwareProfile, detected: HardwareProfile = profile) {
  FakeEventSource.instances = [];
  vi.stubGlobal('EventSource', FakeEventSource);
  const calls = stubApi({
    'GET /api/v1/system': () => ({ name: 'Cinewright', version: '0.0.1', api_version: '1', data_dir: 'C:/data', bind: '127.0.0.1:8737', engines: [ENGINE] }),
    'GET /api/v1/hardware': () => profile,
    'POST /api/v1/hardware/detect': () => detected,
    'GET /api/v1/capabilities': () => ({ items: [] }),
    'GET /api/v1/calibration': () => ({ items: [], running: [] }),
    'GET /api/v1/recommendations': () => ({ items: [] }),
  });
  render(
    <EventsProvider>
      <SetupView />
    </EventsProvider>,
  );
  return calls;
}

describe('SetupView hardware', () => {
  it('explains what to update and what works meanwhile when the driver is too old', async () => {
    renderHardware(PROFILE);
    const guidance = await screen.findByRole('region', GUIDANCE);
    const text = guidance.textContent ?? '';
    expect(screen.getByText('Driver too old for the GPU')).toBeTruthy();
    expect(within(guidance).getByText('579.12')).toBeTruthy();
    expect(within(guidance).getByText('580 or newer')).toBeTruthy();
    expect(text).toContain('What to update: install the current NVIDIA driver for your GPU');
    expect(text).toContain('nothing GPU-bound works: calibration and generation need it');
    expect(text).toContain('What works meanwhile: the engine setup, installing models in Models, the Library and Settings.');
    expect(text).toContain('The engine setup can only test SageAttention, its faster attention, once the driver is updated');
    expect(text).toContain('it tests it again at the first start of Cinewright after the update.');
    expect(screen.queryByText('Driver supports the GPU')).toBeNull();
  });

  it('drops the guidance once "Detect again" finds a new enough driver', async () => {
    const updated: HardwareProfile = { ...PROFILE, gpus: PROFILE.gpus.map((gpu) => ({ ...gpu, driver_version: '581.57' })), cuda_driver_ok: true, notes: [] };
    const calls = renderHardware(PROFILE, updated);
    await screen.findByRole('region', GUIDANCE);

    fireEvent.click(screen.getByRole('button', { name: 'Detect again' }));
    await screen.findByText('Driver supports the GPU');
    expect(screen.queryByRole('region', GUIDANCE)).toBeNull();
    expect(screen.getByText(/driver 581\.57/)).toBeTruthy();
    expect(calls.filter((call) => call.method === 'POST').map((call) => call.path)).toStrictEqual(['/api/v1/hardware/detect']);
  });

  it('says that macOS is not supported instead of only that no GPU was found', async () => {
    renderHardware({
      ...PROFILE,
      os: 'Darwin 24.1.0 (Darwin Kernel Version 24.1.0)',
      gpus: [],
      cuda_driver_ok: null,
      required_driver: null,
      notes: ["macOS is not supported: Cinewright's local engines need an NVIDIA GPU with CUDA, which macOS does not offer."],
    });
    await screen.findByText('macOS is not supported');
    expect(screen.getByText('None usable: macOS is not supported (no CUDA)')).toBeTruthy();
    expect(screen.queryByText('No GPU found')).toBeNull();
    expect(screen.queryByRole('region', GUIDANCE)).toBeNull();
  });
});

const GB = 1024 ** 3;
const RECOMMENDATION: HostRecommendation = {
  host_id: 'local',
  host_name: 'Local',
  capabilities: [
    { capability: 't2i', model_id: 'z-image-turbo', quant: 'bf16', offload: false, reason: 'Z-Image Turbo 6B bf16, in VRAM: its weights fit.' },
    { capability: 't2v', model_id: 'ltx-2.3-distilled-22b', quant: 'bf16', offload: true, reason: 'LTX bf16, with offloading.' },
    { capability: 'i2v', model_id: 'ltx-2.3-distilled-22b', quant: 'bf16', offload: true, reason: 'LTX bf16, with offloading.' },
  ],
  installs: [
    {
      model_id: 'ltx-2.3-distilled-22b',
      model_name: 'LTX-2 2.3 Distilled 1.0 22B',
      quant: 'bf16',
      capabilities: ['t2v', 'i2v'],
      size_bytes: 56.5 * GB,
      installed: false,
      install_state: 'absent',
    },
    {
      model_id: 'z-image-turbo',
      model_name: 'Z-Image Turbo 6B',
      quant: 'bf16',
      capabilities: ['t2i'],
      size_bytes: 15.7 * GB,
      installed: false,
      install_state: 'absent',
    },
  ],
  text_encoder_variant: 'int8',
  text_encoder_reason: 'The largest bf16 text encoder does not fit into the VRAM, so int8.',
  applied_text_encoder_variant: 'int8',
  download_bytes: 72.2 * GB,
  free_disk_bytes: 500 * GB,
  free_disk_measured: true,
  shortfall_bytes: 0,
  quota_bytes: null,
  quota_shortfall_bytes: 0,
};

const READY: EngineInfo = { ...ENGINE, state: 'ready', version: COMMIT };

/** The Setup view against a core that recommends `recommendation()` (asked again on every request), with a ready engine
 * unless `engine` says otherwise. */
function renderRecommended(recommendation: () => HostRecommendation, calibrated: CalibrationResult[] = [], engine: EngineInfo = READY) {
  FakeEventSource.instances = [];
  vi.stubGlobal('EventSource', FakeEventSource);
  const calls = stubApi({
    'GET /api/v1/system': () => ({ name: 'Cinewright', version: '0.4.0', api_version: '1', data_dir: 'C:/data', bind: '127.0.0.1:8737', engines: [engine] }),
    'GET /api/v1/hardware': () => HARDWARE,
    'GET /api/v1/capabilities': () => ({ items: [] }),
    'GET /api/v1/calibration': () => ({ items: calibrated, running: [] }),
    'GET /api/v1/recommendations': () => ({ items: [recommendation()] }),
    'POST /api/v1/models/ltx-2.3-distilled-22b/install': () => new StatusAnswer(202),
    'POST /api/v1/models/z-image-turbo/install': () => new StatusAnswer(202),
  });
  render(
    <EventsProvider>
      <SetupView />
    </EventsProvider>,
  );
  const installs = () =>
    calls.filter((call) => call.method === 'POST' && call.path.endsWith('/install')).map((call) => `${call.path} ${String(call.query.quant)}`);
  return { calls, installs, source: FakeEventSource.instances[0] as FakeEventSource };
}

function modelEvent(model: Record<string, unknown>) {
  return { kind: 'model', model, created_at: '2026-12-01T10:00:00Z' };
}

describe('SetupView recommended models', () => {
  it('lists the recommended models with the total download and free disk after hardware and engine', async () => {
    renderRecommended(() => RECOMMENDATION);
    const panel = await screen.findByRole('region', { name: 'Recommended models' });
    const headings = screen.getAllByRole('heading', { level: 2 }).map((heading) => heading.textContent);
    expect(headings.slice(0, 4)).toStrictEqual(['Hardware', 'Engine', 'Recommended models', 'Model status']);

    await within(panel).findByText('72.2 GB');
    expect(within(panel).getByText('500.0 GB')).toBeTruthy();
    expect(within(panel).getAllByText('Recommended (not measured)')).toHaveLength(3);
    expect(within(panel).getByText('Z-Image Turbo 6B bf16, in VRAM: its weights fit.')).toBeTruthy();
    // Installing comes first, so Calibrate is not the primary action yet.
    expect(screen.getByRole('button', { name: 'Install recommended models' }).className).toContain('cw-btn--primary');
    expect(screen.getByRole('button', { name: 'Calibrate' }).className).toContain('cw-btn--secondary');
  });

  it('installs every recommended model with one button, then makes Calibrate the primary action', async () => {
    let installed = false;
    const { installs, source } = renderRecommended(() => ({
      ...RECOMMENDATION,
      installs: RECOMMENDATION.installs.map((install) => ({ ...install, installed, install_state: installed ? ('installed' as const) : ('absent' as const) })),
      download_bytes: installed ? 0 : RECOMMENDATION.download_bytes,
    }));
    fireEvent.click(await screen.findByRole('button', { name: 'Install recommended models' }));
    await waitFor(() =>
      expect(installs()).toStrictEqual(['/api/v1/models/ltx-2.3-distilled-22b/install bf16', '/api/v1/models/z-image-turbo/install bf16']),
    );

    act(() => source.emit('model', modelEvent({ model_id: 'z-image-turbo', quant: 'bf16', install_state: 'downloading', progress: { phase: 'download', percent: 40 } })));
    expect(await screen.findByText('Downloading · 40 %')).toBeTruthy();

    installed = true;
    act(() => source.emit('model', modelEvent({ model_id: 'z-image-turbo', quant: 'bf16', install_state: 'installed' })));
    await screen.findByText('The recommended models are installed: calibrate them to measure how they run here.');
    expect(screen.queryByRole('button', { name: 'Install recommended models' })).toBeNull();
    expect(screen.getByRole('button', { name: 'Calibrate' }).className).toContain('cw-btn--primary');
  });

  it('makes Calibrate the primary action when an installed quantization satisfies every recommended capability', async () => {
    // LTX-2.3 Q8_0 was installed before; the core recommends it instead of another download of bf16.
    const reason = 'LTX-2 2.3 Distilled 1.0 22B Q8_0 is installed and expected to run, with offloading.';
    const { installs } = renderRecommended(() => ({
      ...RECOMMENDATION,
      capabilities: RECOMMENDATION.capabilities.map((choice) => (choice.model_id === 'ltx-2.3-distilled-22b' ? { ...choice, quant: 'Q8_0', reason } : choice)),
      installs: RECOMMENDATION.installs.map((install) => ({
        ...install,
        quant: install.model_id === 'ltx-2.3-distilled-22b' ? 'Q8_0' : install.quant,
        installed: true,
        install_state: 'installed' as const,
      })),
      download_bytes: 0,
    }));

    const panel = await screen.findByRole('region', { name: 'Recommended models' });
    expect(await within(panel).findAllByText(reason)).toHaveLength(2); // t2v and i2v
    expect(within(panel).getByText('The recommended models are installed: calibrate them to measure how they run here.')).toBeTruthy();
    expect(screen.queryByRole('button', { name: 'Install recommended models' })).toBeNull();
    expect(screen.getByRole('button', { name: 'Calibrate' }).className).toContain('cw-btn--primary');
    expect(installs()).toStrictEqual([]);
  });

  it('shows the text encoder variant the installs use, and the recommended one when it differs', async () => {
    renderRecommended(() => ({
      ...RECOMMENDATION,
      text_encoder_variant: 'bf16',
      text_encoder_reason: 'The bf16 text encoders fit into VRAM, RAM and the free disk with room to spare, so the more precise bf16.',
      applied_text_encoder_variant: 'int8',
    }));

    const panel = await screen.findByRole('region', { name: 'Recommended models' });
    const encoder = (await within(panel).findByText('Text encoder', { selector: 'dt' })).nextElementSibling;
    expect(encoder?.querySelector('.cw-mono')?.textContent).toBe('int8');
    expect(encoder?.textContent).toContain('Installs use int8, the variant already in use on this computer, and the download is sized with it.');
    expect(encoder?.textContent).toContain('Recommended is bf16: The bf16 text encoders fit');
  });

  it('names the shortfall and starts no download when the free disk is too small', async () => {
    const { installs } = renderRecommended(() => ({ ...RECOMMENDATION, free_disk_bytes: 40 * GB, shortfall_bytes: 42.2 * GB }));

    const alert = await screen.findByRole('alert');
    expect(alert.textContent).toContain('Not enough free disk for the recommended models');
    expect(alert.textContent).toContain('The download needs 72.2 GB, and 40.0 GB are free on the drive of the model store.');
    expect(alert.textContent).toContain('Free up 42.2 GB more there');
    const button = screen.getByRole('button', { name: 'Install recommended models' }) as HTMLButtonElement;
    expect(button.disabled).toBe(true);
    fireEvent.click(button);
    await act(async () => undefined);
    expect(installs()).toStrictEqual([]);
  });

  it('names a model store quota too small for the recommended models and starts no download', async () => {
    const { installs } = renderRecommended(() => ({ ...RECOMMENDATION, quota_bytes: 60 * GB, quota_shortfall_bytes: 12.2 * GB }));

    const alert = await screen.findByRole('alert');
    expect(alert.textContent).toContain('The recommended models exceed the model store quota');
    expect(alert.textContent).toContain('The recommended models need 72.2 GB, and the model store quota is 60.0 GB.');
    expect(alert.textContent).toContain('Raise the quota in Settings by 12.2 GB');
    const button = screen.getByRole('button', { name: 'Install recommended models' }) as HTMLButtonElement;
    expect(button.disabled).toBe(true);
    fireEvent.click(button);
    await act(async () => undefined);
    expect(installs()).toStrictEqual([]);
  });

  it('waits for the engine setup before installing the recommended models', async () => {
    const { installs } = renderRecommended(() => RECOMMENDATION, [], { ...ENGINE, state: 'provisioning' });

    await screen.findByText('Installing starts once the engine above is set up: each model is checked against it.');
    const button = screen.getByRole('button', { name: 'Install recommended models' }) as HTMLButtonElement;
    expect(button.disabled).toBe(true);
    fireEvent.click(button);
    await act(async () => undefined);
    expect(installs()).toStrictEqual([]);
  });

  it('shows a retried install as downloading, not its earlier failure, when it waits behind another download', async () => {
    const failed = (model_id: string, message: string) =>
      modelEvent({ model_id, quant: 'bf16', install_state: 'failed', error: { code: 'download_failed', message, action: 'retry' } });
    let started = false;
    const { installs, source } = renderRecommended(() => ({
      ...RECOMMENDATION,
      installs: RECOMMENDATION.installs.map((install) => ({ ...install, install_state: started ? ('downloading' as const) : ('failed' as const) })),
    }));
    const panel = await screen.findByRole('region', { name: 'Recommended models' });
    act(() => source.emit('model', failed('ltx-2.3-distilled-22b', 'old error LTX')));
    act(() => source.emit('model', failed('z-image-turbo', 'old error Z')));
    await within(panel).findByText(/old error Z/);

    // The core accepts both again; Z-Image waits behind the LTX-2.3 download and sends no event.
    started = true;
    fireEvent.click(screen.getByRole('button', { name: 'Install recommended models' }));
    await waitFor(() =>
      expect(installs()).toStrictEqual(['/api/v1/models/ltx-2.3-distilled-22b/install bf16', '/api/v1/models/z-image-turbo/install bf16']),
    );
    act(() => source.emit('model', modelEvent({ model_id: 'ltx-2.3-distilled-22b', quant: 'bf16', install_state: 'downloading', progress: { phase: 'download', percent: 10 } })));

    await within(panel).findByText('Downloading · 10 %');
    await waitFor(() => expect(within(panel).queryByText(/old error Z/)).toBeNull());
    expect(within(panel).getAllByText(/^Downloading/)).toHaveLength(2);
    expect(screen.queryByRole('button', { name: 'Install recommended models' })).toBeNull();
    expect(installs()).toHaveLength(2);
  });

  it('offers an install again whose end the view missed once the recommendation loads again', async () => {
    let failed = false;
    const { source } = renderRecommended(() => ({
      ...RECOMMENDATION,
      installs: RECOMMENDATION.installs.map((install) => ({ ...install, install_state: failed ? ('failed' as const) : ('downloading' as const) })),
    }));
    const panel = await screen.findByRole('region', { name: 'Recommended models' });
    act(() => source.emit('model', modelEvent({ model_id: 'z-image-turbo', quant: 'bf16', install_state: 'downloading', progress: { phase: 'download', percent: 40 } })));
    await within(panel).findByText('Downloading · 40 %');
    expect(screen.queryByRole('button', { name: 'Install recommended models' })).toBeNull();

    // Both downloads failed while the stream was closed; it opens again and the view loads the recommendation again.
    failed = true;
    act(() => {
      source.readyState = FakeEventSource.OPEN;
      source.onopen?.(new Event('open'));
    });
    await waitFor(() => expect(within(panel).getAllByText('Install failed')).toHaveLength(2));
    expect(screen.getByRole('button', { name: 'Install recommended models' })).toBeTruthy();
  });

  it('shows the calibration result instead of the recommendation once a recommended model was measured', async () => {
    renderRecommended(() => ({ ...RECOMMENDATION, installs: RECOMMENDATION.installs.map((install) => ({ ...install, installed: true, install_state: 'installed' as const })) }), [
      { ...MEASURED, quant: 'bf16' },
    ]);
    const panel = await screen.findByRole('region', { name: 'Recommended models' });
    await within(panel).findByText('Runs');
    expect(within(panel).getAllByText('Recommended (not measured)')).toHaveLength(2); // LTX-2.3 was never measured
  });

  it('replaces the recommendation only with calibration results of its own host', async () => {
    renderRecommended(() => ({ ...RECOMMENDATION, installs: RECOMMENDATION.installs.map((install) => ({ ...install, installed: true, install_state: 'installed' as const })) }), [
      { ...MEASURED, host_id: 'workstation', quant: 'bf16' }, // Z-Image bf16, measured on another host
      { ...MEASURED, model_id: 'ltx-2.3-distilled-22b', quant: 'bf16' },
    ]);
    const panel = await screen.findByRole('region', { name: 'Recommended models' });
    expect(await within(panel).findAllByText('Runs')).toHaveLength(2); // LTX-2.3 for t2v and i2v
    expect(within(panel).getAllByText('Recommended (not measured)')).toHaveLength(1); // Z-Image, measured elsewhere only
  });
});

describe('SetupView recommended models opened during an install', () => {
  it('installs only what is not downloading yet, also when the download sent no event since the view opened', async () => {
    // LTX-2.3 waits behind another download, which sends no progress events; Z-Image is not installed.
    const { installs } = renderRecommended(() => ({
      ...RECOMMENDATION,
      installs: RECOMMENDATION.installs.map((install) =>
        install.model_id === 'ltx-2.3-distilled-22b' ? { ...install, install_state: 'downloading' as const } : install,
      ),
    }));
    const panel = await screen.findByRole('region', { name: 'Recommended models' });
    await within(panel).findByText('Downloading');

    fireEvent.click(screen.getByRole('button', { name: 'Install recommended models' }));
    await waitFor(() => expect(installs()).toStrictEqual(['/api/v1/models/z-image-turbo/install bf16']));
  });

  it('offers no install while every recommended model is downloading', async () => {
    const { installs } = renderRecommended(() => ({
      ...RECOMMENDATION,
      installs: RECOMMENDATION.installs.map((install) => ({ ...install, install_state: 'downloading' as const })),
    }));
    const panel = await screen.findByRole('region', { name: 'Recommended models' });
    expect(await within(panel).findAllByText('Downloading')).toHaveLength(2);
    expect(screen.queryByRole('button', { name: 'Install recommended models' })).toBeNull();
    expect(installs()).toStrictEqual([]);
    // Calibrating waits for the downloads.
    expect(screen.getByRole('button', { name: 'Calibrate' }).className).toContain('cw-btn--secondary');
  });
});

describe('SetupView video notice', () => {
  const MISSING = 553 * 1024 ** 2; // 8 GB of VRAM with 32 GB of RAM: LTX-2.3 Q4_K_M offloaded lacks this much RAM
  const IMAGES_ONLY: HostRecommendation = {
    ...RECOMMENDATION,
    capabilities: [
      RECOMMENDATION.capabilities[0]!,
      { capability: 't2v', model_id: null, quant: null, offload: false, reason: 'No model that offers t2v is expected to run here.', limit: 'ram', missing_bytes: MISSING },
      { capability: 'i2v', model_id: null, quant: null, offload: false, reason: 'No model that offers i2v is expected to run here.', limit: 'ram', missing_bytes: MISSING },
    ],
    installs: RECOMMENDATION.installs.filter((install) => install.model_id === 'z-image-turbo'),
    download_bytes: 15.7 * GB,
  };

  /** The Setup view against a core that keeps `settings.dismissed_video_notice` across renders, as the core keeps it in its
   * database across reloads and restarts. */
  function renderNotice(settings: { dismissed: string | null }, limit: () => 'ram' | 'vram' | 'disk' | 'quota' = () => 'ram') {
    FakeEventSource.instances = [];
    vi.stubGlobal('EventSource', FakeEventSource);
    const calls = stubApi({
      'GET /api/v1/system': () => ({ name: 'Cinewright', version: '0.4.0', api_version: '1', data_dir: 'C:/data', bind: '127.0.0.1:8737', engines: [READY] }),
      'GET /api/v1/hardware': () => HARDWARE,
      'GET /api/v1/capabilities': () => ({ items: [] }),
      'GET /api/v1/calibration': () => ({ items: [], running: [] }),
      'GET /api/v1/recommendations': () => ({
        items: [{ ...IMAGES_ONLY, video_notice: { limit: limit(), missing_bytes: MISSING, dismissed: settings.dismissed === limit() } }],
      }),
      'PATCH /api/v1/settings': (body) => {
        settings.dismissed = (body as { dismissed_video_notice: string }).dismissed_video_notice;
        return { country: 'DE', dismissed_video_notice: settings.dismissed };
      },
      'POST /api/v1/models/z-image-turbo/install': () => new StatusAnswer(202),
    });
    const view = render(
      <EventsProvider>
        <SetupView />
      </EventsProvider>,
    );
    return { calls, view };
  }

  it('explains in plain words why no video model is offered and how much is missing, next to the image recommendation', async () => {
    renderNotice({ dismissed: null });

    const notice = await screen.findByRole('region', { name: 'No video model for this computer' });
    expect(notice.textContent).toContain('Video needs more working memory (RAM) than this computer has: about 0.5 GB is missing.');
    expect(notice.textContent).toContain('Cinewright only offers models that run here, so it recommends images for now.');
    expect(notice.textContent).toContain('With more RAM, video can be offered.');
    // Images are still recommended and installable.
    const button = screen.getByRole('button', { name: 'Install recommended models' }) as HTMLButtonElement;
    expect(button.disabled).toBe(false);
  });

  it('stays dismissed after a reload, because the core stores the dismissal', async () => {
    const settings = { dismissed: null as string | null };
    const { calls, view } = renderNotice(settings);
    const notice = await screen.findByRole('region', { name: 'No video model for this computer' });

    await act(async () => {
      fireEvent.click(within(notice).getByRole('button', { name: 'Dismiss' }));
    });
    expect(screen.queryByRole('region', { name: 'No video model for this computer' })).toBeNull();
    expect(calls.filter((call) => call.method === 'PATCH' && call.path === '/api/v1/settings').map((call) => call.body)).toStrictEqual([
      { dismissed_video_notice: 'ram' },
    ]);

    // A reload renders the view anew; the notice stays away.
    view.unmount();
    renderNotice(settings);
    await screen.findByText('Z-Image Turbo 6B bf16, in VRAM: its weights fit.');
    expect(screen.queryByRole('region', { name: 'No video model for this computer' })).toBeNull();
  });

  it('shows again when a dismissed reason goes away and later returns, without a reload', async () => {
    const settings = { dismissed: null as string | null };
    let limit: 'ram' | 'disk' = 'ram';
    renderNotice(settings, () => limit);
    const source = FakeEventSource.instances[0] as FakeEventSource;
    const notice = await screen.findByRole('region', { name: 'No video model for this computer' });
    await act(async () => {
      fireEvent.click(within(notice).getByRole('button', { name: 'Dismiss' }));
    });
    await waitFor(() => expect(screen.queryByRole('region', { name: 'No video model for this computer' })).toBeNull());

    // Another reason: the core forgets the dismissal of the old one.
    limit = 'disk';
    settings.dismissed = null;
    act(() => source.emit('model', modelEvent({ model_id: 'z-image-turbo', quant: 'bf16', install_state: 'installed' })));
    await screen.findByRole('region', { name: 'Video cannot be installed yet' });

    // The first reason returns and shows again.
    limit = 'ram';
    act(() => source.emit('model', modelEvent({ model_id: 'z-image-turbo', quant: 'bf16', install_state: 'installed' })));
    expect(await screen.findByRole('region', { name: 'No video model for this computer' })).toBeTruthy();
  });

  it('comes back when the reason changes', async () => {
    renderNotice({ dismissed: 'ram' }, () => 'disk');

    const notice = await screen.findByRole('region', { name: 'Video cannot be installed yet' });
    expect(notice.textContent).toContain(
      'The recommended models, video included, need about 0.5 GB more free space on the drive where Cinewright keeps its models.',
    );
  });
});
