import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';

import type { EngineInfo, HardwareProfile } from '../api/client';
import { EventsProvider } from '../api/events';
import { stubApi } from '../test/api';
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

function renderSetup(profile: HardwareProfile, detected: HardwareProfile = profile) {
  FakeEventSource.instances = [];
  vi.stubGlobal('EventSource', FakeEventSource);
  const calls = stubApi({
    'GET /api/v1/system': () => ({ name: 'Cinewright', version: '0.0.1', api_version: '1', data_dir: 'C:/data', bind: '127.0.0.1:8737', engines: [ENGINE] }),
    'GET /api/v1/hardware': () => profile,
    'POST /api/v1/hardware/detect': () => detected,
    'GET /api/v1/capabilities': () => ({ items: [] }),
    'GET /api/v1/calibration': () => ({ items: [] }),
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
    renderSetup(PROFILE);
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
    const calls = renderSetup(PROFILE, updated);
    await screen.findByRole('region', GUIDANCE);

    fireEvent.click(screen.getByRole('button', { name: 'Detect again' }));
    await screen.findByText('Driver supports the GPU');
    expect(screen.queryByRole('region', GUIDANCE)).toBeNull();
    expect(screen.getByText(/driver 581\.57/)).toBeTruthy();
    expect(calls.filter((call) => call.method === 'POST').map((call) => call.path)).toStrictEqual(['/api/v1/hardware/detect']);
  });

  it('says that macOS is not supported instead of only that no GPU was found', async () => {
    renderSetup({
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
