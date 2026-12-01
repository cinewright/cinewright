import { fireEvent, render, screen } from '@testing-library/react';
import { beforeAll, describe, expect, it, vi } from 'vitest';

import type { Job } from '../api/client';
import { ProblemAnswer, stubApi } from '../test/api';
import { QuitControl } from './QuitControl';

const RUNNING = { id: 'j1', state: 'running' } as Job;

function routes(running: Job[], shutdown: () => unknown = () => ({ requeued: running.length })) {
  return {
    'GET /api/v1/jobs': () => ({ items: running, next_cursor: null }),
    'POST /api/v1/system/shutdown': shutdown,
  };
}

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

describe('QuitControl', () => {
  it('quits at once when no job runs and sends an empty JSON body', async () => {
    const calls = stubApi(routes([]));
    const onStopped = vi.fn();
    render(<QuitControl onStopped={onStopped} />);

    fireEvent.click(screen.getByRole('button', { name: 'Quit' }));

    await vi.waitFor(() => expect(onStopped).toHaveBeenCalledOnce());
    const posts = calls.filter((call) => call.method === 'POST');
    expect(posts.map((call) => [call.path, call.body])).toStrictEqual([['/api/v1/system/shutdown', {}]]);
    expect(screen.queryByRole('dialog')).toBeNull();
  });

  it('asks first while jobs run, and Cancel keeps Cinewright running', async () => {
    const calls = stubApi(routes([RUNNING]));
    const onStopped = vi.fn();
    render(<QuitControl onStopped={onStopped} />);

    fireEvent.click(screen.getByRole('button', { name: 'Quit' }));
    const dialog = await screen.findByRole('dialog', { name: 'Quit Cinewright?' });
    // The stub answers the same job for both states, running and leased, so it counts two.
    expect(dialog.textContent).toMatch(/2 jobs are running/);
    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }));

    expect(onStopped).not.toHaveBeenCalled();
    expect(calls.some((call) => call.method === 'POST')).toBe(false);
  });

  it('quits after the confirmation', async () => {
    stubApi(routes([RUNNING]));
    const onStopped = vi.fn();
    render(<QuitControl onStopped={onStopped} />);

    fireEvent.click(screen.getByRole('button', { name: 'Quit' }));
    await screen.findByRole('dialog', { name: 'Quit Cinewright?' });
    fireEvent.click(screen.getByRole('button', { name: 'Quit Cinewright' }));

    await vi.waitFor(() => expect(onStopped).toHaveBeenCalledOnce());
  });

  it('shows why the core refused, and keeps the app', async () => {
    stubApi(routes([], () => new ProblemAnswer(409, 'Conflict', 'This Cinewright was not started by its launcher.')));
    const onStopped = vi.fn();
    render(<QuitControl onStopped={onStopped} />);

    fireEvent.click(screen.getByRole('button', { name: 'Quit' }));

    expect((await screen.findByRole('alert')).textContent).toMatch(/not started by its launcher/);
    expect(onStopped).not.toHaveBeenCalled();
  });
});
