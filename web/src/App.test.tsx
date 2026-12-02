import { render, screen, waitFor, within } from '@testing-library/react';
import { afterEach, describe, expect, it } from 'vitest';

import { App, ThemeSelect, routeOf } from './App';
import { movedHash } from './lib/route';
import { stubApi } from './test/api';
import { stubEventSource } from './test/events';

describe('ThemeSelect', () => {
  it('has the accessible name "Theme"', () => {
    render(<ThemeSelect />);

    // Exact match: a select without a name, or with any other name, fails here.
    const select = screen.getByRole('combobox', { name: 'Theme' });
    expect(select.tagName).toBe('SELECT');
    // The select sits inside its own label, where browsers may append the selected option to the
    // name ("Theme System"). The explicit aria-label pins the name; jsdom's name computation already
    // returns "Theme" without it, so check the attribute too.
    expect(select.getAttribute('aria-label')).toBe('Theme');
  });
});

describe('routes', () => {
  it('maps every route of the content-first shell to its view', () => {
    const keys = (path: string) => routeOf(path.split('/')).key;
    expect(keys('home')).toBe('home');
    expect(keys('create/image')).toBe('create/image');
    expect(keys('create/video')).toBe('create/video');
    expect(keys('create/audio')).toBe('create/audio');
    expect(keys('create')).toBe('create/video');
    expect(keys('presets')).toBe('presets');
    expect(keys('apps')).toBe('apps');
    expect(keys('cast')).toBe('cast');
    expect(keys(`library/${'a'.repeat(64)}`)).toBe('library');
    expect(keys('queue')).toBe('queue');
    for (const tab of ['setup', 'models', 'hosts', 'settings']) expect(keys(`system/${tab}`)).toBe(`system/${tab}`);
    expect(keys('system')).toBe('system/setup');
    expect(keys('nowhere')).toBe('home');
  });

  it('moves every route of the earlier navigation to its new place, keeping the sub-path and the query', () => {
    expect(movedHash('#/generate')).toBe('#/create/video');
    expect(movedHash(`#/generate?remix=${'b'.repeat(64)}`)).toBe(`#/create/video?remix=${'b'.repeat(64)}`);
    expect(movedHash('#/setup')).toBe('#/system/setup');
    expect(movedHash('#/models')).toBe('#/system/models');
    expect(movedHash('#/hosts')).toBe('#/system/hosts');
    expect(movedHash('#/settings')).toBe('#/system/settings');
    expect(movedHash('#/recipes')).toBe('#/presets');
    for (const current of ['#/home', '#/library', `#/library/${'c'.repeat(64)}`, '#/queue', '#/cast', '#/create/video', '']) {
      expect(movedHash(current)).toBeNull();
    }
  });
});

describe('App', () => {
  afterEach(() => {
    window.location.hash = '';
  });

  function serve(engineState: string, installed: boolean) {
    stubEventSource();
    return stubApi({
      'GET /api/v1/system': () => ({
        name: 'Cinewright',
        version: '0.4.0',
        api_version: 'v1',
        data_dir: 'C:/data',
        bind: '127.0.0.1:8737',
        engines: [{ id: 'wan2gp', name: 'WanGP', version: null, state: engineState }],
      }),
      'GET /api/v1/models': () => ({
        items: [
          {
            id: 'z-image-turbo',
            name: 'Z-Image Turbo',
            vendor: 'Tongyi',
            family: 'z-image',
            capabilities: ['t2i'],
            license: { name: 'Apache-2.0', commercial_use: true, geo_exclusions: [] },
            installed_bytes: 0,
            quantizations: [{ quant: 'int8', install_state: installed ? 'installed' : 'absent' }],
          },
        ],
        store: { total_bytes: 0, quota_bytes: null, free_bytes: 0 },
      }),
      'GET /api/v1/assets': () => ({ items: [], next_cursor: null, totals: { count: 12, size_bytes: 0 } }),
      'GET /api/v1/jobs': () => ({ items: [], next_cursor: null }),
    });
  }

  it('lands a fresh installation on Setup and an installation that can generate on Home', async () => {
    serve('provisioning', false);
    const { unmount } = render(<App />);
    await waitFor(() => expect(window.location.hash).toBe('#/system/setup'));
    unmount();

    window.location.hash = '';
    serve('ready', true);
    render(<App />);
    await waitFor(() => expect(window.location.hash).toBe('#/home'));
    expect(await screen.findByRole('heading', { name: 'What do you want to make?' })).toBeTruthy();
  });

  it('redirects an old route and shows the rail with the current item and the Library count', async () => {
    window.location.hash = '#/models';
    serve('ready', true);
    render(<App />);
    expect(window.location.hash).toBe('#/system/models');
    const rail = screen.getByRole('navigation', { name: 'Main' });
    expect(within(rail).getByRole('link', { name: /System/ }).getAttribute('aria-current')).toBe('page');
    expect(within(screen.getByRole('navigation', { name: 'System' })).getByRole('link', { name: 'Models' }).getAttribute('aria-current')).toBe(
      'page',
    );
    await waitFor(() => expect(within(rail).getByRole('link', { name: /Library/ }).textContent).toBe('Library12'));
    for (const name of ['Home', 'Image', 'Video', 'Audio', 'Presets', 'Apps', 'Cast', 'Queue']) {
      expect(within(rail).getByRole('link', { name: new RegExp(`^${name}`) })).toBeTruthy();
    }
    // Theme, About and Quit stay reachable in the top bar.
    expect(screen.getByRole('combobox', { name: 'Theme' })).toBeTruthy();
    expect(screen.getByRole('button', { name: 'About' })).toBeTruthy();
  });
});
