import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { afterEach, describe, expect, it } from 'vitest';

import { EventsProvider } from '../api/events';
import { stubApi } from '../test/api';
import { stubEventSource } from '../test/events';
import { GenerateView } from './GenerateView';
import { HomeView } from './HomeView';

const ROUTE = { model_id: 'ltx-2.3-distilled-22b', quant: 'int8', host_id: 'local', engine: 'wan2gp', reasons: [] };

afterEach(() => {
  window.location.hash = '';
});

describe('HomeView', () => {
  it('estimates the prompt with its chips and hands it to Create', async () => {
    const calls = stubApi({
      'GET /api/v1/assets': () => ({ items: [], next_cursor: null, totals: { count: 0, size_bytes: 0 } }),
      'POST /api/v1/estimate': () => ({ feasible: true, route: ROUTE, eta_seconds: 48, peak_vram_mb: 9216, requires_approval: false, reasons: [] }),
    });
    render(<HomeView />);
    expect(screen.getByRole('button', { name: 'Generate' }).hasAttribute('disabled')).toBe(true);

    fireEvent.change(screen.getByRole('textbox', { name: 'Prompt' }), { target: { value: 'A lighthouse at dusk' } });
    fireEvent.change(screen.getByRole('combobox', { name: 'Quality' }), { target: { value: 'draft' } });
    fireEvent.change(screen.getByRole('combobox', { name: 'Aspect ratio' }), { target: { value: '9:16' } });
    expect(await screen.findByText('Runs on this PC')).toBeTruthy();
    expect(screen.getByText('00:48')).toBeTruthy();
    await waitFor(() =>
      expect(calls.filter((call) => call.path === '/api/v1/estimate').at(-1)?.body).toMatchObject({
        capability: 't2v',
        prompt: 'A lighthouse at dusk',
        quality: 'draft',
        aspect: '9:16',
      }),
    );

    fireEvent.click(screen.getByRole('button', { name: 'Generate' }));
    expect(window.location.hash).toBe('#/create/video?prompt=A+lighthouse+at+dusk&quality=draft&aspect=9%3A16');

    // Image switches the capability the estimate asks about; the camera moves and apps wait for their phases.
    fireEvent.click(within(screen.getByRole('group', { name: 'Medium' })).getByRole('button', { name: 'Image' }));
    await waitFor(() => expect((calls.filter((call) => call.path === '/api/v1/estimate').at(-1)?.body as { capability: string }).capability).toBe('t2i'));
    expect(screen.getByText(/arrive as presets in phase 2/)).toBeTruthy();
  });

  it('opens Create with what Home handed over', async () => {
    window.location.hash = '#/create/video?prompt=A+lighthouse+at+dusk&quality=draft&aspect=9%3A16';
    const source = stubEventSource();
    stubApi({
      'GET /api/v1/capabilities': () => ({ items: [] }),
      'GET /api/v1/models': () => ({ items: [] }),
      'POST /api/v1/estimate': () => ({ feasible: true, route: ROUTE, requires_approval: false, reasons: [] }),
    });
    render(
      <EventsProvider>
        <GenerateView medium="video" />
      </EventsProvider>,
    );
    act(() => source().open());
    await waitFor(() => expect((screen.getByRole('textbox', { name: /^Prompt/ }) as HTMLTextAreaElement).value).toBe('A lighthouse at dusk'));
    expect((screen.getByRole('radio', { name: /Draft/ }) as HTMLInputElement).checked).toBe(true);
    expect(within(screen.getByRole('group', { name: 'Aspect ratio' })).getByRole('button', { name: '9:16' }).getAttribute('aria-pressed')).toBe('true');
  });
});
