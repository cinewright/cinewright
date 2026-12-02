import { fireEvent, render, screen } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';

import type { Schemas } from '../api/client';
import { ProblemAnswer, stubApi } from '../test/api';
import { UpdatePanel } from './UpdatePanel';

const READY: Schemas['SystemInfo'] = {
  name: 'Cinewright',
  version: '0.3.0',
  api_version: '1',
  data_dir: 'C:\\Users\\me\\AppData\\Local\\Cinewright',
  bind: '127.0.0.1:8737',
  engines: [],
  update: {
    enabled: true,
    last_check_at: '2026-12-02T10:00:00.123456+00:00',
    last_check_result: 'ready',
    detail: 'Cinewright 0.4.0 is downloaded and verified; Install update starts its setup.',
    latest_version: '0.4.0',
    ready_version: '0.4.0',
    setup_running: false,
  },
};

const REFUSED_DETAIL = 'The downloaded installer of Cinewright 0.4.0 has changed since it was verified, so it was not started. The next check, within an hour, downloads it again.';

describe('UpdatePanel', () => {
  it('shows the version, the last check and the ready update', async () => {
    stubApi({ 'GET /api/v1/system': () => READY });
    render(<UpdatePanel />);

    expect(await screen.findByText('0.3.0')).toBeTruthy();
    expect(screen.getByText('Update downloaded and verified · 2026-12-02T10:00:00+00:00')).toBeTruthy();
    expect(screen.getByText('Update ready: 0.4.0')).toBeTruthy();
    expect(screen.getByRole('button', { name: 'Install update' })).toBeTruthy();
  });

  it('asks again while the check runs, so an update that becomes ready shows without a click', async () => {
    let system: Schemas['SystemInfo'] = {
      ...READY,
      update: { enabled: true, last_check_at: null, last_check_result: null, detail: null, latest_version: null, ready_version: null, setup_running: false },
    };
    stubApi({ 'GET /api/v1/system': () => system });
    render(<UpdatePanel refreshMs={20} />);

    expect(await screen.findByText('Not checked yet')).toBeTruthy();
    system = READY;
    expect(await screen.findByText('Update ready: 0.4.0')).toBeTruthy();
  });

  it('shows a ready update from before a restart as checked again, without Install update', async () => {
    const detail = 'Cinewright checks the update it verified before the restart again; Install update appears once that check finishes.';
    stubApi({ 'GET /api/v1/system': () => ({ ...READY, update: { ...READY.update, last_check_result: null, detail, ready_version: null } }) });
    render(<UpdatePanel />);

    expect(await screen.findByText('Checking again · 2026-12-02T10:00:00+00:00')).toBeTruthy();
    expect(screen.getByText(detail)).toBeTruthy();
    expect(screen.queryByRole('button', { name: 'Install update' })).toBeNull();
  });

  it('starts the setup with an empty JSON body', async () => {
    let system = READY;
    const calls = stubApi({
      'GET /api/v1/system': () => system,
      'POST /api/v1/system/update/install': () => {
        system = { ...READY, update: { ...READY.update, setup_running: true } };
        return { version: '0.4.0' };
      },
    });
    render(<UpdatePanel />);

    fireEvent.click(await screen.findByRole('button', { name: 'Install update' }));

    expect(await screen.findByText('The setup of Cinewright 0.4.0 is starting.')).toBeTruthy();
    const posts = calls.filter((call) => call.method === 'POST');
    expect(posts.map((call) => [call.path, call.body])).toStrictEqual([['/api/v1/system/update/install', {}]]);
    await vi.waitFor(() => expect(calls.filter((call) => call.method === 'GET').length).toBe(2));
    expect(screen.getByText('The setup of Cinewright 0.4.0 is starting.')).toBeTruthy();
    expect((screen.getByRole('button', { name: 'Install update' }) as HTMLButtonElement).disabled).toBe(true);
  });

  it('offers Install update again once the core reports that the setup wizard was cancelled', async () => {
    let system = READY;
    const calls = stubApi({
      'GET /api/v1/system': () => system,
      'POST /api/v1/system/update/install': () => {
        system = { ...READY, update: { ...READY.update, setup_running: true } };
        return { version: '0.4.0' };
      },
    });
    render(<UpdatePanel refreshMs={50} />);

    fireEvent.click(await screen.findByRole('button', { name: 'Install update' }));
    expect(await screen.findByText('The setup of Cinewright 0.4.0 is starting.')).toBeTruthy();
    // A status loaded after the start, which reports the wizard as running, is on screen.
    await vi.waitFor(() => expect(calls.slice(calls.findIndex((call) => call.method === 'POST') + 1).some((call) => call.method === 'GET')).toBe(true));
    await new Promise((resolve) => window.setTimeout(resolve, 0));
    expect(screen.getByText('The setup of Cinewright 0.4.0 is starting.')).toBeTruthy(); // the core says it runs
    expect((screen.getByRole('button', { name: 'Install update' }) as HTMLButtonElement).disabled).toBe(true);
    system = READY; // the user cancelled the wizard; the core no longer reports it as running

    await vi.waitFor(() => expect((screen.getByRole('button', { name: 'Install update' }) as HTMLButtonElement).disabled).toBe(false));
    expect(screen.queryByText('The setup of Cinewright 0.4.0 is starting.')).toBeNull();
  });

  it('keeps Install update disabled after a reload while the setup wizard it started runs', async () => {
    const calls = stubApi({ 'GET /api/v1/system': () => ({ ...READY, update: { ...READY.update, setup_running: true } }) });
    render(<UpdatePanel />);

    const button = (await screen.findByRole('button', { name: 'Install update' })) as HTMLButtonElement;
    expect(button.disabled).toBe(true);
    expect(screen.getByText('The setup wizard is already open; it may be behind this window.')).toBeTruthy();
    fireEvent.click(button);
    expect(calls.filter((call) => call.method === 'POST')).toStrictEqual([]);
  });

  it('says so when the installer changed and was refused', async () => {
    let system = READY;
    stubApi({
      'GET /api/v1/system': () => system,
      'POST /api/v1/system/update/install': () => {
        system = {
          ...READY,
          update: { ...READY.update, last_check_result: 'refused', detail: REFUSED_DETAIL, ready_version: null },
        };
        return new ProblemAnswer(409, 'Conflict', REFUSED_DETAIL);
      },
    });
    render(<UpdatePanel />);

    fireEvent.click(await screen.findByRole('button', { name: 'Install update' }));

    expect(await screen.findByText('The update was not started')).toBeTruthy();
    await vi.waitFor(() => expect(screen.queryByRole('button', { name: 'Install update' })).toBeNull());
    expect(screen.getByText(/^Update refused · /)).toBeTruthy();
    expect(screen.getAllByText(REFUSED_DETAIL).length).toBeGreaterThan(0);
  });

  it('says when the update check does not run', async () => {
    stubApi({ 'GET /api/v1/system': () => ({ ...READY, update: { enabled: false } }) });
    render(<UpdatePanel />);

    expect(await screen.findByText('The update check runs only in the installed app on Windows.')).toBeTruthy();
    expect(screen.getByText('Never')).toBeTruthy();
    expect(screen.queryByRole('button', { name: 'Install update' })).toBeNull();
  });
});
