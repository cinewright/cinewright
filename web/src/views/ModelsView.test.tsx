import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { afterEach, beforeAll, describe, expect, it, vi } from 'vitest';

import type { Host, HostRecommendation, ModelInstall, ModelStoreUsage, ModelSummary, QuotaEviction, Schemas } from '../api/client';
import { EventsProvider } from '../api/events';
import { DASH } from '../lib/format';
import { type ApiCall, ProblemAnswer, callSummary, stubApi } from '../test/api';
import { stubEventSource } from '../test/events';
import { ModelsView } from './ModelsView';

const GiB = 1024 ** 3;
const LICENSE = { name: 'Apache-2.0', commercial_use: true, geo_exclusions: [], url: null };

// The two Wan 2.2 models share a text encoder and a VAE: the store's total counts those once, each model's size again.
function wan(id: string, name: string, capability: Schemas['Capability'], installedGiB: number): ModelSummary {
  return {
    id,
    name,
    vendor: 'Wan-AI',
    family: 'wan2.2',
    capabilities: [capability],
    license: LICENSE,
    installed_bytes: installedGiB * GiB,
    quantizations: [
      { quant: 'bf16', install_state: 'absent', size_bytes: 54 * GiB },
      { quant: 'int8', install_state: 'installed', size_bytes: installedGiB * GiB },
    ],
  };
}

function zImage(state: Schemas['InstallState'], error: string | null = null): ModelSummary {
  const installed = state === 'installed';
  return {
    id: 'z-image-turbo',
    name: 'Z-Image Turbo 6B',
    vendor: 'Tongyi-MAI',
    family: 'z-image',
    capabilities: ['t2i'],
    license: LICENSE,
    installed_bytes: installed ? 10.25 * GiB : 0,
    quantizations: [{ quant: 'int8', install_state: state, size_bytes: installed ? 10.25 * GiB : 6 * GiB, error }],
  };
}

const I2V = wan('wan-2.2-i2v-14b', 'Wan 2.2 Image-to-Video 14B', 'i2v', 30.5);
const T2V = wan('wan-2.2-t2v-14b', 'Wan 2.2 Text-to-Video 14B', 't2v', 28);
const STORE: ModelStoreUsage = { total_bytes: 51.5 * GiB, quota_bytes: 200 * GiB, free_bytes: 812.5 * GiB };

const LOCAL: Host = { id: 'local', name: 'This computer', kind: 'local', online: true, allowed_data_classes: ['public', 'private'] };

interface Server {
  models: ModelSummary[];
  store: ModelStoreUsage;
  variant: Host['text_encoder_variant'];
  switch?: Host['text_encoder_switch'];
}

function renderView(server: Server, routes: Record<string, (body: unknown) => unknown> = {}) {
  const source = stubEventSource();
  const calls = stubApi({
    'GET /api/v1/models': () => ({ items: server.models, store: server.store }),
    'GET /api/v1/hosts': () => ({ items: [{ ...LOCAL, text_encoder_variant: server.variant, text_encoder_switch: server.switch ?? null }] }),
    ...routes,
  });
  render(
    <EventsProvider>
      <ModelsView />
    </EventsProvider>,
  );
  return { calls, source };
}

function modelEvent(install: ModelInstall) {
  return { kind: 'model', model: install, created_at: '2026-11-25T12:00:00Z' };
}

/** The value next to `term` in the model store's list. */
function storeValue(term: string): string | null {
  const store = screen.getByRole('region', { name: 'Model store' });
  return within(store).getByText(term, { selector: 'dt' }).nextElementSibling?.textContent ?? null;
}

/** Model, quantizations and size of each row of the installed-models table. */
function installedRows(): string[][] {
  const table = screen.getByRole('table', { name: 'Installed models' });
  return within(table)
    .getAllByRole('row')
    .slice(1)
    .map((row) => within(row).getAllByRole('cell').map((cell) => cell.textContent ?? ''));
}

function card(name: string): HTMLElement {
  return screen.getByRole('article', { name });
}

/** The installed int8 quantization of a Wan 2.2 model, as the quota lists it. */
function evicted(model: ModelSummary): QuotaEviction {
  return { model_id: model.id, quant: 'int8', name: model.name, size_bytes: model.installed_bytes };
}

/** A 409 `eviction_needed` refusal listing `evictions`, as the core answers an install the drive holds only after them. */
function evictionNeeded(evictions: QuotaEviction[], freesBytes: number): ProblemAnswer {
  const named = evictions.map((item) => `${item.name} ${item.quant}`).join(' and ');
  const detail = `Z-Image Turbo 6B int8 fits on the drive of the model store only after removing ${named}, so nothing was installed or removed.`;
  return new ProblemAnswer(409, 'Conflict', detail, { code: 'eviction_needed', evictions, frees_bytes: freesBytes });
}

const installPosts = (calls: ApiCall[]) =>
  calls.filter((call) => call.method === 'POST' && call.path === '/api/v1/models/z-image-turbo/install').map((call) => call.query);

const removedT2V = (): ModelSummary => ({
  ...T2V,
  installed_bytes: 0,
  quantizations: T2V.quantizations.map((quant) => ({ ...quant, install_state: 'absent' as const })),
});

beforeAll(() => {
  // jsdom has no modal dialogs.
  HTMLDialogElement.prototype.showModal = function showModal(this: HTMLDialogElement) {
    this.setAttribute('open', '');
  };
  HTMLDialogElement.prototype.close = function close(this: HTMLDialogElement) {
    this.removeAttribute('open');
    this.dispatchEvent(new Event('close'));
  };
});

afterEach(() => {
  vi.useRealTimers();
});

describe('ModelsView', () => {
  it('shows the installed size per model, the total, the quota and free disk', async () => {
    renderView({ models: [I2V, T2V, zImage('absent')], store: STORE, variant: 'int8' });

    await screen.findByRole('table', { name: 'Installed models' });
    expect(installedRows()).toStrictEqual([
      ['Wan 2.2 Image-to-Video 14B', 'int8', '30.5 GB'],
      ['Wan 2.2 Text-to-Video 14B', 'int8', '28.0 GB'],
    ]);
    // Smaller than 30.5 GB + 28.0 GB: the shared text encoder and VAE count once.
    expect(storeValue('Installed')).toBe('51.5 GB');
    expect(storeValue('Quota')).toBe('200.0 GB');
    expect(storeValue('Free disk')).toBe('812.5 GB');
  });

  it("lights a quantization with its balanced tier's measurement, not its best one", async () => {
    const row = (resolution: string, status: Schemas['CalibrationStatus'], tiers: Schemas['QualityTier'][]) => ({
      host_id: 'local',
      model_id: 'z-image-turbo',
      quant: 'int8',
      resolution,
      status,
      engine: 'wan2gp',
      measured_at: '2026-12-02T08:00:00Z',
      tiers,
    });
    const base = zImage('installed');
    const [quant] = base.quantizations;
    const model: ModelSummary = {
      ...base,
      quantizations: [{ ...quant!, calibration: [row('720x720', 'runs', ['draft']), row('1024x1024', 'wont_run', ['balanced'])] }],
    };
    renderView({ models: [model], store: STORE, variant: 'int8' });
    const light = await screen.findByRole('article', { name: 'Z-Image Turbo 6B int8' });
    expect(within(light).getByText("Won't run")).toBeTruthy();
  });

  it('says so when no quota is set and nothing is installed', async () => {
    renderView({ models: [zImage('absent')], store: { total_bytes: 0, quota_bytes: null, free_bytes: 96 * GiB }, variant: null });

    await screen.findByText('No model installed yet.');
    expect(storeValue('Installed')).toBe('0 B');
    expect(storeValue('Quota')).toBe('No quota set');
    expect(storeValue('Free disk')).toBe('96.0 GB');
    expect(screen.queryByRole('table', { name: 'Installed models' })).toBeNull();
  });

  it('installs a quantization, follows its progress from model events and reloads the store when it ends', async () => {
    const server: Server = { models: [I2V, zImage('absent')], store: STORE, variant: 'int8' };
    const { calls, source } = renderView(server, {
      'POST /api/v1/models/z-image-turbo/install': () => {
        server.models = [I2V, zImage('downloading')];
        return null;
      },
    });
    const modelLoads = () => calls.filter((call) => call.method === 'GET' && call.path === '/api/v1/models').length;

    fireEvent.click(await screen.findByRole('button', { name: 'Install Z-Image Turbo 6B int8' }));
    const bar = await within(card('Z-Image Turbo 6B int8')).findByRole('progressbar', { name: 'Downloading Z-Image Turbo 6B int8' });
    expect(calls.filter((call) => call.method === 'POST').map(callSummary)).toStrictEqual([
      { method: 'POST', path: '/api/v1/models/z-image-turbo/install', query: { quant: 'int8' }, body: undefined },
    ]);
    // Waiting: indeterminate, so no value that reads as 0 %.
    expect(bar.getAttribute('aria-valuenow')).toBeNull();
    expect(bar.getAttribute('aria-valuetext')).toBe('Waiting for the download');
    expect(within(card('Z-Image Turbo 6B int8')).getByText('Waiting for the download')).toBeTruthy();

    const downloading = { model_id: 'z-image-turbo', quant: 'int8', install_state: 'downloading' } as const;
    act(() =>
      source().emit(
        'model',
        modelEvent({ ...downloading, progress: { phase: 'download', percent: 25 }, downloaded_bytes: 1.5 * GiB, total_bytes: 6 * GiB }),
      ),
    );
    expect(bar.getAttribute('aria-valuenow')).toBe('25');
    expect(within(card('Z-Image Turbo 6B int8')).getByText('1.5 GB of 6.0 GB')).toBeTruthy();
    const loadsWhileDownloading = modelLoads();

    server.models = [I2V, zImage('installed')];
    server.store = { ...STORE, total_bytes: 61.75 * GiB, free_bytes: 806.5 * GiB };
    act(() => source().emit('model', modelEvent({ ...downloading, install_state: 'installed' })));

    await waitFor(() => expect(storeValue('Installed')).toBe('61.8 GB'));
    expect(modelLoads()).toBe(loadsWhileDownloading + 1);
    expect(storeValue('Free disk')).toBe('806.5 GB');
    expect(installedRows()).toContainEqual(['Z-Image Turbo 6B', 'int8', '10.3 GB']);
    expect(within(card('Z-Image Turbo 6B int8')).getByText('Installed')).toBeTruthy();
    expect(within(card('Z-Image Turbo 6B int8')).queryByRole('progressbar')).toBeNull();
    expect(screen.getByRole('button', { name: 'Remove Z-Image Turbo 6B int8' })).toBeTruthy();
    expect(screen.getByRole('status').textContent).toBe('Z-Image Turbo 6B int8 is installed.');
  });

  it('loads the list again when the event stream opens, since model events are never replayed', async () => {
    const server: Server = { models: [I2V, zImage('absent')], store: STORE, variant: 'int8' };
    const { calls, source } = renderView(server);
    const modelLoads = () => calls.filter((call) => call.method === 'GET' && call.path === '/api/v1/models').length;
    await screen.findByRole('button', { name: 'Install Z-Image Turbo 6B int8' });
    const downloading = { model_id: 'z-image-turbo', quant: 'int8', install_state: 'downloading' } as const;
    act(() => source().emit('model', modelEvent({ ...downloading, progress: { phase: 'download', percent: 10 }, total_bytes: 6 * GiB })));
    await within(card('Z-Image Turbo 6B int8')).findByRole('progressbar');
    const before = modelLoads();

    server.models = [I2V, zImage('installed')]; // the install ended while the stream was down
    act(() => source().open());

    await within(card('Z-Image Turbo 6B int8')).findByText('Installed');
    expect(modelLoads()).toBe(before + 1);
    expect(within(card('Z-Image Turbo 6B int8')).queryByRole('progressbar')).toBeNull(); // the stale event is dropped
  });

  it('shows the reason of an install that fails while the view is open', async () => {
    const mismatch = 'Qwen3/tokenizer.json of Z-Image Turbo 6B int8 did not match its pinned SHA-256 and size, so it was deleted.';
    const server: Server = { models: [zImage('downloading')], store: STORE, variant: 'int8' };
    const { source } = renderView(server);
    await screen.findByRole('progressbar', { name: 'Downloading Z-Image Turbo 6B int8' });
    server.models = [zImage('failed', mismatch)];

    act(() =>
      source().emit(
        'model',
        modelEvent({
          model_id: 'z-image-turbo',
          quant: 'int8',
          install_state: 'failed',
          error: { code: 'hash_mismatch', message: mismatch, action: null },
        }),
      ),
    );

    // At once from the event, before the list loads again.
    expect(within(card('Z-Image Turbo 6B int8')).getByText(mismatch)).toBeTruthy();
    expect(within(card('Z-Image Turbo 6B int8')).getByText('Install failed')).toBeTruthy();
    expect(screen.getByRole('status').textContent).toBe(`The install of Z-Image Turbo 6B int8 failed. ${mismatch}`);
    await within(card('Z-Image Turbo 6B int8')).findByRole('button', { name: 'Try again Z-Image Turbo 6B int8' });
    expect(within(card('Z-Image Turbo 6B int8')).getByText(mismatch)).toBeTruthy();
  });

  it('shows a refused install with the reason from the core', async () => {
    const shortfall =
      'Installing Z-Image Turbo 6B int8 needs 2.5 GB more free space on the drive of the model store: it downloads 6.0 GB, and only 3.5 GB are free.';
    renderView({ models: [zImage('absent')], store: STORE, variant: 'int8' }, {
      'POST /api/v1/models/z-image-turbo/install': () => new ProblemAnswer(409, 'Conflict', shortfall),
    });

    fireEvent.click(await screen.findByRole('button', { name: 'Install Z-Image Turbo 6B int8' }));
    const alert = await screen.findByRole('alert');
    expect(alert.textContent).toContain('Could not install Z-Image Turbo 6B int8');
    expect(alert.textContent).toContain(shortfall);
    expect(screen.getByRole('button', { name: 'Install Z-Image Turbo 6B int8' })).toBeTruthy();
  });

  it('asks before an install removes the models the drive needs the room of, and confirms exactly those', async () => {
    const server: Server = { models: [I2V, T2V, zImage('absent')], store: STORE, variant: 'int8' };
    let calls: ApiCall[] = [];
    // The shared text encoder and VAE stay until both go, so removing both frees less than the sum of their sizes.
    const refusal = evictionNeeded([evicted(I2V), evicted(T2V)], 40 * GiB);
    ({ calls } = renderView(server, {
      'POST /api/v1/models/z-image-turbo/install': () => {
        if (!calls[calls.length - 1]?.query.evict) return refusal;
        server.models = [zImage('downloading')];
        return null;
      },
    }));

    fireEvent.click(await screen.findByRole('button', { name: 'Install Z-Image Turbo 6B int8' }));
    let dialog = await screen.findByRole('dialog', { name: 'Remove models to install Z-Image Turbo 6B int8?' });
    const listed = within(within(dialog).getByRole('list', { name: 'Models to remove' })).getAllByRole('listitem');
    expect(listed.map((item) => item.textContent)).toStrictEqual([
      'Wan 2.2 Image-to-Video 14B int8 · 30.5 GB',
      'Wan 2.2 Text-to-Video 14B int8 · 28.0 GB',
    ]);
    expect(dialog.textContent).toContain('used least recently');
    expect(dialog.textContent).toContain(
      'This frees 40.0 GB. They are removed before the download starts and stay removed if the download fails or is cancelled; ' +
        'using them again means downloading them again.',
    );
    // A screen reader reads the list and the consequence as the dialog opens, not only the title and the focused Cancel.
    expect(screen.getByRole('dialog', { description: /Wan 2\.2 Text-to-Video 14B int8 · 28\.0 GB.*stay removed if the download fails/ })).toBe(
      dialog,
    );
    expect(screen.queryByRole('alert')).toBeNull(); // a question, not an error

    fireEvent.click(within(dialog).getByRole('button', { name: 'Cancel' }));
    expect(screen.queryByRole('dialog')).toBeNull();
    expect(installPosts(calls)).toStrictEqual([{ quant: 'int8' }]);

    fireEvent.click(screen.getByRole('button', { name: 'Install Z-Image Turbo 6B int8' }));
    dialog = await screen.findByRole('dialog', { name: 'Remove models to install Z-Image Turbo 6B int8?' });
    fireEvent.click(within(dialog).getByRole('button', { name: 'Remove and install' }));

    await screen.findByRole('progressbar', { name: 'Downloading Z-Image Turbo 6B int8' });
    expect(screen.queryByRole('dialog')).toBeNull();
    expect(installPosts(calls)).toStrictEqual([
      { quant: 'int8' },
      { quant: 'int8' },
      { quant: 'int8', evict: ['wan-2.2-i2v-14b:int8', 'wan-2.2-t2v-14b:int8'] },
    ]);
  });

  it('asks again with the new list when the core plans other removals by the time the user confirms', async () => {
    const server: Server = { models: [I2V, T2V, zImage('absent')], store: STORE, variant: 'int8' };
    let calls: ApiCall[] = [];
    ({ calls } = renderView(server, {
      'POST /api/v1/models/z-image-turbo/install': () => {
        const evict = calls[calls.length - 1]?.query.evict;
        if (!evict) return evictionNeeded([evicted(T2V)], 28 * GiB);
        // A job queued meanwhile needs Wan 2.2 Text-to-Video, so the plan now names the next least recently used model.
        if (evict === 'wan-2.2-t2v-14b:int8') return evictionNeeded([evicted(I2V)], 30.5 * GiB);
        server.models = [T2V, zImage('downloading')];
        return null;
      },
    }));

    fireEvent.click(await screen.findByRole('button', { name: 'Install Z-Image Turbo 6B int8' }));
    let dialog = await screen.findByRole('dialog', { name: 'Remove a model to install Z-Image Turbo 6B int8?' });
    expect(dialog.textContent).toContain('Wan 2.2 Text-to-Video 14B int8 · 28.0 GB');
    expect(dialog.textContent).toContain('It is removed before the download starts and stays removed if the download fails or is cancelled');
    fireEvent.click(within(dialog).getByRole('button', { name: 'Remove and install' }));

    await waitFor(() => expect(installPosts(calls)).toHaveLength(2));
    dialog = await screen.findByRole('dialog', { name: 'Remove a model to install Z-Image Turbo 6B int8?' });
    expect(dialog.textContent).toContain('Wan 2.2 Image-to-Video 14B int8 · 30.5 GB');
    expect(dialog.textContent).not.toContain('Text-to-Video');
    fireEvent.click(within(dialog).getByRole('button', { name: 'Remove and install' }));

    await screen.findByRole('progressbar', { name: 'Downloading Z-Image Turbo 6B int8' });
    expect(installPosts(calls)).toStrictEqual([
      { quant: 'int8' },
      { quant: 'int8', evict: 'wan-2.2-t2v-14b:int8' },
      { quant: 'int8', evict: 'wan-2.2-i2v-14b:int8' },
    ]);
  });

  it('asks about a second install refused meanwhile only once the first question is answered', async () => {
    const server: Server = { models: [I2V, T2V, zImage('absent')], store: STORE, variant: 'int8' };
    const answers: Record<string, (answer: unknown) => void> = {};
    const held = (name: string) => () => new Promise((resolve) => (answers[name] = resolve));
    const { calls } = renderView(server, {
      'POST /api/v1/models/z-image-turbo/install': held('z-image'),
      'POST /api/v1/models/wan-2.2-t2v-14b/install': held('t2v'),
    });

    // Both installs are sent before either answer arrives.
    fireEvent.click(await screen.findByRole('button', { name: 'Install Z-Image Turbo 6B int8' }));
    fireEvent.click(screen.getByRole('button', { name: 'Install Wan 2.2 Text-to-Video 14B bf16' }));
    await waitFor(() => expect(Object.keys(answers)).toHaveLength(2));
    answers['z-image']?.(evictionNeeded([evicted(T2V)], 28 * GiB));
    const first = await screen.findByRole('dialog', { name: 'Remove a model to install Z-Image Turbo 6B int8?' });
    answers['t2v']?.(evictionNeeded([evicted(I2V)], 30.5 * GiB));
    await waitFor(() => expect(calls.filter((call) => call.method === 'POST')).toHaveLength(2));
    await act(async () => {}); // the second refusal is handled

    expect(screen.getByRole('dialog')).toBe(first); // still the question the user is answering, with its own list
    expect(first.textContent).toContain('Wan 2.2 Text-to-Video 14B int8 · 28.0 GB');
    fireEvent.click(within(first).getByRole('button', { name: 'Cancel' }));

    const second = await screen.findByRole('dialog', { name: 'Remove a model to install Wan 2.2 Text-to-Video 14B bf16?' });
    expect(second.textContent).toContain('Wan 2.2 Image-to-Video 14B int8 · 30.5 GB');
    fireEvent.click(within(second).getByRole('button', { name: 'Remove and install' }));

    await waitFor(() => expect(calls.filter((call) => call.method === 'POST')).toHaveLength(3));
    expect(screen.queryByRole('dialog')).toBeNull();
    expect(calls.filter((call) => call.method === 'POST').map(callSummary)).toStrictEqual([
      { method: 'POST', path: '/api/v1/models/z-image-turbo/install', query: { quant: 'int8' }, body: undefined },
      { method: 'POST', path: '/api/v1/models/wan-2.2-t2v-14b/install', query: { quant: 'bf16' }, body: undefined },
      { method: 'POST', path: '/api/v1/models/wan-2.2-t2v-14b/install', query: { quant: 'bf16', evict: 'wan-2.2-i2v-14b:int8' }, body: undefined },
    ]);
  });

  it('shows an eviction refusal without a list of models in the error banner', async () => {
    const detail = 'Z-Image Turbo 6B int8 fits on the drive of the model store only after removing models, so nothing was installed.';
    renderView({ models: [zImage('absent')], store: STORE, variant: 'int8' }, {
      'POST /api/v1/models/z-image-turbo/install': () => new ProblemAnswer(409, 'Conflict', detail, { code: 'eviction_needed' }),
    });

    fireEvent.click(await screen.findByRole('button', { name: 'Install Z-Image Turbo 6B int8' }));

    expect((await screen.findByRole('alert')).textContent).toContain(detail);
    expect(screen.queryByRole('dialog')).toBeNull();
  });

  it('says which models the quota removed last, also once the events that removed them have passed', async () => {
    const server: Server = { models: [I2V, T2V, zImage('downloading')], store: STORE, variant: 'int8' };
    const { source } = renderView(server);
    const panel = await screen.findByRole('region', { name: 'Model store' });
    expect(within(panel).queryByText(/Removed to make room/)).toBeNull();

    // The install ends; the quota removes the least recently used model, and the core keeps that for GET /models.
    server.models = [I2V, removedT2V(), zImage('installed')];
    const last_eviction = { model_id: 'z-image-turbo', quant: 'int8', evicted: [evicted(T2V)], at: '2026-11-25T12:00:00Z' };
    server.store = { ...STORE, last_eviction };
    act(() => source().emit('model', modelEvent({ model_id: 'z-image-turbo', quant: 'int8', install_state: 'installed' })));
    act(() => source().emit('model', modelEvent({ model_id: 'wan-2.2-t2v-14b', quant: 'int8', install_state: 'absent' })));

    const line = await within(panel).findByText(/Removed to make room/);
    const reason = 'Removed to make room for Z-Image Turbo 6B int8 within the quota: Wan 2.2 Text-to-Video 14B int8 · 28.0 GB.';
    expect(line.textContent).toBe(reason);
    // The removal's event follows the install's at once; one announcement keeps both, then the reason from the reload.
    await waitFor(() =>
      expect(screen.getByRole('status').textContent).toBe(
        `Z-Image Turbo 6B int8 is installed. Wan 2.2 Text-to-Video 14B int8 was removed. ${reason}`,
      ),
    );
  });

  it('names the install by its id when the model list no longer has it', async () => {
    const last_eviction = { model_id: 'ltx-2.3-22b-distilled', quant: 'Q4_K_M', evicted: [evicted(I2V), evicted(T2V)], at: '2026-11-25T12:00:00Z' };
    renderView({ models: [zImage('absent')], store: { ...STORE, last_eviction }, variant: 'int8' });

    const panel = await screen.findByRole('region', { name: 'Model store' });
    expect((await within(panel).findByText(/Removed to make room/)).textContent).toBe(
      'Removed to make room for ltx-2.3-22b-distilled Q4_K_M within the quota: Wan 2.2 Image-to-Video 14B int8 · 30.5 GB, ' +
        'Wan 2.2 Text-to-Video 14B int8 · 28.0 GB.',
    );
    expect(screen.getByRole('status').textContent).toBe(''); // an earlier removal is shown, not announced as news
  });

  it('shows why an install failed and offers to try again or remove its downloads', async () => {
    const mismatch = 'umt5-xxl/models_t5_umt5-xxl-enc-quanto_int8.safetensors did not match its pinned SHA-256, so it was deleted.';
    renderView({ models: [zImage('failed', mismatch)], store: STORE, variant: 'int8' });

    const failed = await screen.findByRole('article', { name: 'Z-Image Turbo 6B int8' });
    await within(failed).findByText(mismatch);
    expect(within(failed).getByText('Install failed')).toBeTruthy();
    expect(within(failed).getByRole('button', { name: 'Try again Z-Image Turbo 6B int8' })).toBeTruthy();
    expect(within(failed).getByRole('button', { name: 'Remove Z-Image Turbo 6B int8' })).toBeTruthy();
  });

  it('removes a quantization only after confirmation', async () => {
    const server: Server = { models: [I2V, T2V], store: STORE, variant: 'int8' };
    const { calls } = renderView(server, {
      'DELETE /api/v1/models/wan-2.2-t2v-14b': () => {
        server.models = [I2V, { ...T2V, installed_bytes: 0, quantizations: T2V.quantizations.map((q) => ({ ...q, install_state: 'absent' as const })) }];
        server.store = { ...STORE, total_bytes: 30.5 * GiB };
        return null;
      },
    });
    const deletes = () => calls.filter((call) => call.method === 'DELETE').map(callSummary);

    fireEvent.click(await screen.findByRole('button', { name: 'Remove Wan 2.2 Text-to-Video 14B int8' }));
    let dialog = screen.getByRole('dialog', { name: 'Remove Wan 2.2 Text-to-Video 14B int8?' });
    expect(dialog.textContent).toContain('frees up to 28.0 GB');
    fireEvent.click(within(dialog).getByRole('button', { name: 'Cancel' }));
    expect(screen.queryByRole('dialog')).toBeNull();
    expect(deletes()).toHaveLength(0);

    fireEvent.click(screen.getByRole('button', { name: 'Remove Wan 2.2 Text-to-Video 14B int8' }));
    dialog = screen.getByRole('dialog', { name: 'Remove Wan 2.2 Text-to-Video 14B int8?' });
    fireEvent.click(within(dialog).getByRole('button', { name: 'Remove model' }));

    await waitFor(() => expect(storeValue('Installed')).toBe('30.5 GB'));
    expect(deletes()).toStrictEqual([{ method: 'DELETE', path: '/api/v1/models/wan-2.2-t2v-14b', query: { quant: 'int8' }, body: undefined }]);
    expect(installedRows()).toStrictEqual([['Wan 2.2 Image-to-Video 14B', 'int8', '30.5 GB']]);
    expect(screen.getByRole('button', { name: 'Install Wan 2.2 Text-to-Video 14B int8' })).toBeTruthy();
  });

  it('switches the text encoder of the local host and blocks installs until the host reports the new variant', async () => {
    vi.useFakeTimers({ toFake: ['setInterval', 'clearInterval'] });
    const server: Server = { models: [I2V, zImage('absent')], store: STORE, variant: null };
    const { calls } = renderView(server, {
      'PATCH /api/v1/hosts/local': () => {
        server.switch = { variant: 'bf16', error: null };
        return null;
      },
    });

    const panel = await screen.findByRole('region', { name: 'Text encoder' });
    expect(within(panel).getByText(/Not chosen yet, so int8/)).toBeTruthy();
    expect(within(panel).getByRole('radio', { name: /int8/ })).toHaveProperty('checked', true);
    expect(within(panel).getByRole('button', { name: 'Choose another variant' })).toHaveProperty('disabled', true);

    fireEvent.click(within(panel).getByRole('radio', { name: /bf16/ }));
    fireEvent.click(within(panel).getByRole('button', { name: 'Switch to bf16' }));

    await within(panel).findByRole('button', { name: 'Switching to bf16' });
    expect(calls.filter((call) => call.method === 'PATCH').map(callSummary)).toStrictEqual([
      { method: 'PATCH', path: '/api/v1/hosts/local', query: {}, body: { text_encoder_variant: 'bf16' } },
    ]);
    expect(screen.getByRole('status').textContent).toBe('Switching the text encoder to bf16.');
    // The core refuses installs and removals during a switch.
    const install = within(card('Z-Image Turbo 6B int8')).getByRole('button', { name: 'Switch in progress' });
    expect(install).toHaveProperty('disabled', true);

    server.variant = 'bf16';
    server.switch = null;
    act(() => {
      vi.advanceTimersByTime(5000);
    });
    await within(panel).findByRole('button', { name: 'Choose another variant' });
    expect(within(panel).getByRole('radio', { name: /bf16/ })).toHaveProperty('checked', true);
    expect(within(panel).queryByText(/Not chosen yet/)).toBeNull();
    expect(screen.getByRole('button', { name: 'Install Z-Image Turbo 6B int8' })).toHaveProperty('disabled', false);
    expect(screen.getByRole('status').textContent).toBe('The text encoder is switched to bf16.');
  });

  it('shows why a text encoder switch failed and offers installs and the switch again', async () => {
    vi.useFakeTimers({ toFake: ['setInterval', 'clearInterval'] });
    const server: Server = { models: [zImage('absent')], store: STORE, variant: 'int8', switch: { variant: 'bf16', error: null } };
    renderView(server);

    // A switch started before the view loaded shows too.
    const panel = await screen.findByRole('region', { name: 'Text encoder' });
    await within(panel).findByRole('button', { name: 'Switching to bf16' });
    expect(within(card('Z-Image Turbo 6B int8')).getByRole('button', { name: 'Switch in progress' })).toHaveProperty('disabled', true);

    const mismatch = 'Qwen3/qwen3_bf16.safetensors of the bf16 text encoder did not match its pinned SHA-256 and size, so it was deleted.';
    server.switch = { variant: 'bf16', error: { code: 'hash_mismatch', message: mismatch, action: null } };
    act(() => {
      vi.advanceTimersByTime(5000);
    });

    await within(panel).findByText(mismatch);
    expect(within(panel).getByText('Switch to bf16 failed')).toBeTruthy();
    expect(within(panel).getByText(/int8 stays in use/)).toBeTruthy();
    expect(screen.getByRole('status').textContent).toBe(`The switch to bf16 failed. ${mismatch}`);
    expect(screen.getByRole('button', { name: 'Install Z-Image Turbo 6B int8' })).toHaveProperty('disabled', false);
    fireEvent.click(within(panel).getByRole('radio', { name: /bf16/ }));
    expect(within(panel).getByRole('button', { name: 'Switch to bf16' })).toHaveProperty('disabled', false);
  });

  it('shows a refused text encoder switch and offers it again', async () => {
    const running = 'A job is running on this computer, so the text encoder was not switched; switch it once the job ended.';
    renderView({ models: [zImage('installed')], store: STORE, variant: 'int8' }, {
      'PATCH /api/v1/hosts/local': () => new ProblemAnswer(409, 'Conflict', running),
    });

    const panel = await screen.findByRole('region', { name: 'Text encoder' });
    fireEvent.click(within(panel).getByRole('radio', { name: /bf16/ }));
    fireEvent.click(within(panel).getByRole('button', { name: 'Switch to bf16' }));

    const alert = await screen.findByRole('alert');
    expect(alert.textContent).toContain('Could not switch the text encoder to bf16');
    expect(alert.textContent).toContain(running);
    expect(within(panel).getByRole('button', { name: 'Switch to bf16' })).toHaveProperty('disabled', false);
    expect(screen.getByRole('button', { name: 'Remove Z-Image Turbo 6B int8' })).toHaveProperty('disabled', false);
  });

  it('does not offer a switch while a model is being installed', async () => {
    renderView({ models: [I2V, zImage('downloading')], store: STORE, variant: 'int8' });

    const panel = await screen.findByRole('region', { name: 'Text encoder' });
    await within(card('Z-Image Turbo 6B int8')).findByRole('progressbar');
    fireEvent.click(within(panel).getByRole('radio', { name: /bf16/ }));
    expect(within(panel).getByRole('button', { name: 'Wait for the install to finish' })).toHaveProperty('disabled', true);
  });
});

function recommendation(hostId: string, hostName: string, variant: 'int8' | 'bf16', applied = variant): HostRecommendation {
  return {
    host_id: hostId,
    host_name: hostName,
    capabilities: [
      { capability: 't2i', model_id: 'z-image-turbo', quant: 'int8', offload: false, reason: 'Z-Image Turbo 6B int8, in VRAM.' },
      { capability: 't2v', model_id: 'wan-2.2-t2v-14b', quant: 'int8', offload: true, reason: 'Wan 2.2 int8, with offloading.' },
      { capability: 'i2v', model_id: null, quant: null, offload: false, reason: 'No model that offers i2v is expected to run here.' },
    ],
    installs: [
      { model_id: 'wan-2.2-t2v-14b', model_name: T2V.name, quant: 'int8', capabilities: ['t2v'], size_bytes: 28 * GiB, installed: true, install_state: 'installed' },
      { model_id: 'z-image-turbo', model_name: 'Z-Image Turbo 6B', quant: 'int8', capabilities: ['t2i'], size_bytes: 10 * GiB, installed: false, install_state: 'absent' },
    ],
    text_encoder_variant: variant,
    text_encoder_reason: `The text encoders fit, so ${variant}.`,
    applied_text_encoder_variant: applied,
    download_bytes: 10 * GiB,
    free_disk_bytes: 812.5 * GiB,
    free_disk_measured: hostId === 'local',
    shortfall_bytes: 0,
    quota_bytes: null,
    quota_shortfall_bytes: 0,
  };
}

describe('ModelsView recommendations', () => {
  it('marks recommended cards until calibration measures them, and the recommended text encoder variant per host', async () => {
    const measuredT2V: ModelSummary = {
      ...T2V,
      quantizations: T2V.quantizations.map((quant) =>
        quant.quant === 'int8'
          ? {
              ...quant,
              calibration: [
                {
                  host_id: 'local',
                  model_id: T2V.id,
                  quant: 'int8',
                  resolution: '832x480',
                  status: 'slow',
                  engine: 'wan2gp',
                  measured_at: '2026-12-01T10:00:00Z',
                },
              ],
            }
          : quant,
      ),
    };
    renderView({ models: [I2V, measuredT2V, zImage('absent')], store: STORE, variant: null }, {
      'GET /api/v1/recommendations': () => ({ items: [recommendation('local', 'This computer', 'bf16'), recommendation('workstation', 'Workstation', 'int8')] }),
    });

    const recommendedCard = await screen.findByRole('article', { name: 'Z-Image Turbo 6B int8' });
    await within(recommendedCard).findByText('Recommended (not measured)');
    // Never measured: its measured values stay a dash next to the recommendation.
    const measuredValue = (term: string) => within(recommendedCard).getByText(term, { selector: 'dt' }).nextElementSibling?.textContent;
    expect(measuredValue('VRAM')).toBe(DASH);
    expect(measuredValue('s/step')).toBe(DASH);
    // Measured: the calibration result replaces the recommendation; not recommended: no mark.
    expect(within(card(`${T2V.name} int8`)).getByText('Runs slowly')).toBeTruthy();
    expect(within(card(`${T2V.name} int8`)).queryByText('Recommended (not measured)')).toBeNull();
    expect(within(card(`${I2V.name} int8`)).getByText('Not calibrated')).toBeTruthy();

    // No variant chosen yet: the recommended one applies.
    const encoder = screen.getByRole('region', { name: 'Text encoder' });
    expect((within(encoder).getByRole('radio', { name: /bf16/ }) as HTMLInputElement).checked).toBe(true);
    expect(within(encoder).getByText('recommended')).toBeTruthy();
    expect(encoder.textContent).toContain('Not chosen yet, so bf16, the variant recommended for this computer, applies.');
    expect(encoder.textContent).toContain('Recommended: The text encoders fit, so bf16.');

    const other = screen.getByRole('region', { name: 'Recommended on other hosts' });
    const workstation = within(other).getByLabelText('Recommended on Workstation');
    expect(workstation.textContent).toContain(`${T2V.name} int8`);
    expect(workstation.textContent).toContain('Z-Image Turbo 6B int8');
    expect(within(workstation).getByText('int8')).toBeTruthy();
  });

  it('switches to the variant that is not recommended while none is chosen', async () => {
    const server: Server = { models: [I2V, zImage('absent')], store: STORE, variant: null };
    const { calls } = renderView(server, {
      'GET /api/v1/recommendations': () => ({ items: [recommendation('local', 'This computer', 'bf16')] }),
      'PATCH /api/v1/hosts/local': () => {
        server.switch = { variant: 'int8', error: null };
        return null;
      },
    });

    const panel = await screen.findByRole('region', { name: 'Text encoder' });
    await waitFor(() => expect(within(panel).getByRole('radio', { name: /bf16/ })).toHaveProperty('checked', true));
    fireEvent.click(within(panel).getByRole('radio', { name: /int8/ }));
    fireEvent.click(within(panel).getByRole('button', { name: 'Switch to int8' }));

    await within(panel).findByRole('button', { name: 'Switching to int8' });
    expect(calls.filter((call) => call.method === 'PATCH').map(callSummary)).toStrictEqual([
      { method: 'PATCH', path: '/api/v1/hosts/local', query: {}, body: { text_encoder_variant: 'int8' } },
    ]);
  });

  it('shows the variant an install in progress uses as in use, not the recommended one', async () => {
    renderView({ models: [I2V, zImage('absent')], store: STORE, variant: null }, {
      'GET /api/v1/recommendations': () => ({ items: [recommendation('local', 'This computer', 'int8', 'bf16')] }),
    });

    const panel = await screen.findByRole('region', { name: 'Text encoder' });
    await waitFor(() => expect(within(panel).getByRole('radio', { name: /bf16/ })).toHaveProperty('checked', true));
    expect(within(panel).getByRole('radio', { name: /bf16/ }).closest('label')?.textContent).toContain('in use');
    expect(within(panel).getByRole('radio', { name: /int8/ }).closest('label')?.textContent).toBe('int8recommended');
    expect(panel.textContent).toContain('Not chosen yet, so bf16 applies: the install in progress uses it');
  });
});
