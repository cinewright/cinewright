import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { describe, expect, it } from 'vitest';

import type { PresetSummary } from '../api/client';
import { EventsProvider } from '../api/events';
import { ProblemAnswer, stubApi, type Routes } from '../test/api';
import { stubEventSource } from '../test/events';
import { createLink, PresetsView } from './PresetsView';

function preset(id: string, fields: Partial<PresetSummary> = {}): PresetSummary {
  return {
    id,
    name: id[0]?.toUpperCase() + id.slice(1),
    recipe: { id, version: 1 },
    description: null,
    category: 'camera',
    capability: 'i2v',
    needs_start_frame: true,
    models: ['wan-2.2-i2v-14b'],
    loras: [],
    model_here: true,
    runs_here: true,
    usage_count: 0,
    bundled: true,
    ...fields,
  };
}

const ORBIT_LORA = {
  id: 'remade-360-orbit',
  name: '360 Orbit',
  vendor: 'Remade-AI',
  family: 'Wan2.2',
  models: ['wan-2.2-i2v-14b'],
  default_weight: 1,
  license: { name: 'Apache-2.0', commercial_use: true, geo_exclusions: [], url: null },
  size_bytes: 359257680,
  install_state: 'absent',
};

function renderView(routes: Routes) {
  const source = stubEventSource();
  const calls = stubApi({ 'GET /api/v1/loras': () => ({ items: [] }), ...routes });
  render(
    <EventsProvider>
      <PresetsView />
    </EventsProvider>,
  );
  act(() => source().open());
  return { calls, source };
}

describe('PresetsView', () => {
  it('shows the presets that run on this PC, and all of them once the filter is off', async () => {
    renderView({ 'GET /api/v1/presets': () => ({ items: [preset('dolly'), preset('orbit', { model_here: false, runs_here: false }), preset('noir', { category: 'style', capability: 't2i' })] }) });
    expect(await screen.findByRole('heading', { name: 'Dolly' })).toBeTruthy();
    expect(screen.queryByRole('heading', { name: 'Orbit' })).toBeNull();
    fireEvent.click(screen.getByRole('checkbox', { name: 'Runs on this PC' }));
    expect(screen.getByRole('heading', { name: 'Orbit' })).toBeTruthy();
    fireEvent.click(screen.getByRole('button', { name: 'Style' }));
    expect(screen.queryByRole('heading', { name: 'Dolly' })).toBeNull();
    expect(screen.getByRole('heading', { name: 'Noir' })).toBeTruthy();
    expect(screen.getByRole('link', { name: 'Use in Create' }).getAttribute('href')).toBe('#/create/image?preset=noir&capability=t2i');
    expect(screen.getByRole('link', { name: 'Export' }).getAttribute('href')).toBe('/api/v1/recipes/noir/versions/1/file');
  });

  it('says why nothing shows when no preset runs here', async () => {
    renderView({ 'GET /api/v1/presets': () => ({ items: [preset('orbit', { model_here: false, runs_here: false })] }) });
    expect(await screen.findByText('No preset runs on this PC yet')).toBeTruthy();
    fireEvent.click(screen.getByRole('button', { name: 'Show all presets' }));
    expect(screen.getByRole('heading', { name: 'Orbit' })).toBeTruthy();
  });

  it('imports a file and lists its preset; a refusal shows the reason', async () => {
    let items = [preset('dolly')];
    const { calls } = renderView({
      'GET /api/v1/presets': () => ({ items }),
      'POST /api/v1/recipes': (body) => {
        if ((body as { text: string }).text.includes('again')) return new ProblemAnswer(409, 'Conflict', 'Recipe ink version 1 exists already.');
        items = [...items, preset('ink', { category: 'style', capability: 't2i' })];
        return { recipe: { id: 'ink', version: 1, name: 'Ink' }, file: 'ink-v1.yaml' };
      },
    });
    await screen.findByRole('heading', { name: 'Dolly' });
    const input = screen.getByLabelText('Preset file');
    fireEvent.change(input, { target: { files: [new File(['id: ink\n'], 'ink.yaml')] } });
    expect(await screen.findByRole('heading', { name: 'Ink' })).toBeTruthy();
    expect(calls.find((call) => call.method === 'POST')?.body).toEqual({ text: 'id: ink\n' });
    expect(screen.getAllByText('Imported Ink as ink-v1.yaml.').length).toBeGreaterThan(0);
    fireEvent.change(input, { target: { files: [new File(['again'], 'ink.yaml')] } });
    await waitFor(() => expect(screen.getByRole('alert').textContent).toContain('exists already'));
  });

  it('shows a preset that only lacks a LoRA with the filter on, and installs the LoRA from its card', async () => {
    let lora = ORBIT_LORA;
    let runs = false;
    const { calls, source } = renderView({
      'GET /api/v1/presets': () => ({ items: [preset('orbit', { loras: [ORBIT_LORA.id], runs_here: runs })] }),
      'GET /api/v1/loras': () => ({ items: [lora] }),
      [`POST /api/v1/loras/${ORBIT_LORA.id}/install`]: () => {
        lora = { ...ORBIT_LORA, install_state: 'installed' };
        runs = true;
        return {};
      },
    });
    // Its model is installed, so the filter shows it with the LoRA's install button.
    expect(await screen.findByText('camera · start image · needs a LoRA')).toBeTruthy();
    fireEvent.click(await screen.findByRole('button', { name: /Install 360 Orbit/ }));
    expect(calls.some((call) => call.method === 'POST' && call.path.endsWith('/install'))).toBe(true);
    act(() => source().emit('lora', { kind: 'lora', created_at: '2026-12-03T12:00:00Z', lora: { lora_id: ORBIT_LORA.id, install_state: 'downloading', progress: { phase: 'download', percent: 40 } } }));
    expect(screen.getByRole('button', { name: /Installing 360 Orbit · 40%/ })).toBeTruthy();
    act(() => source().emit('lora', { kind: 'lora', created_at: '2026-12-03T12:00:01Z', lora: { lora_id: ORBIT_LORA.id, install_state: 'installed' } }));
    await waitFor(() => expect(screen.queryByRole('button', { name: /360 Orbit/ })).toBeNull());
    expect(screen.getByText('camera · start image')).toBeTruthy();
  });

  it('links a video preset to Create video', () => {
    expect(createLink(preset('dolly'))).toBe('#/create/video?preset=dolly&capability=i2v');
  });
});
