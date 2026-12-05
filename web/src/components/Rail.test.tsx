import { act, render, screen, waitFor } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';

import { EventsProvider } from '../api/events';
import { stubApi } from '../test/api';
import { stubEventSource } from '../test/events';
import { Rail, VRAM_POLL_MS } from './Rail';

function renderRail(running: boolean) {
  let used = 3_200;
  const source = stubEventSource();
  const calls = stubApi({
    'GET /api/v1/jobs': () => ({ items: running ? [{ id: 'j1' }] : [] }),
    'GET /api/v1/hardware': () => ({ gpus: [{ name: 'Test GPU', vram_total_mb: 16_000 }] }),
    'GET /api/v1/hosts': () => ({ items: [{ id: 'local', kind: 'local', worker_health: { vram_used_mb: used, vram_total_mb: 16_000 } }] }),
    'GET /api/v1/system': () => ({ engines: [] }),
  });
  render(
    <EventsProvider>
      <Rail route={['home']} libraryCount={null} />
    </EventsProvider>,
  );
  act(() => source().open());
  const hostReads = () => calls.filter((call) => call.path === '/api/v1/hosts').length;
  return { hostReads, setUsed: (mb: number) => (used = mb) };
}

/**
 * Let the stubbed fetches and the state updates after them settle. Each round waits for a macrotask (only the intervals
 * are faked), which runs every pending microtask first: a fixed number of microtask turns was too few on a loaded CI runner.
 */
async function settle() {
  await act(async () => {
    for (let round = 0; round < 5; round += 1) await new Promise((resolve) => setTimeout(resolve, 0));
  });
}

describe('Rail GPU card', () => {
  afterEach(() => {
    vi.useRealTimers();
  });

  it('reads the video memory again while a job runs', async () => {
    vi.useFakeTimers({ toFake: ['setInterval', 'clearInterval'] });
    const { setUsed } = renderRail(true);
    expect(await screen.findByText('1 running')).toBeTruthy();
    expect(screen.getByRole('progressbar', { name: 'Video memory in use' }).getAttribute('aria-valuenow')).toBe('20');
    // "1 running" can render before React ran the effect that starts the poll; let it run before the clock moves.
    await settle();
    setUsed(12_000);
    act(() => {
      vi.advanceTimersByTime(VRAM_POLL_MS);
    });
    // The reload's fetch and state updates may take more than a few macrotasks on a loaded CI runner: wait for the value.
    await waitFor(() => expect(screen.getByRole('progressbar', { name: 'Video memory in use' }).getAttribute('aria-valuenow')).toBe('75'));
  });

  it('does not poll while no job runs', async () => {
    vi.useFakeTimers({ toFake: ['setInterval', 'clearInterval'] });
    const { hostReads } = renderRail(false);
    await screen.findByText('Test GPU');
    await settle();
    const before = hostReads();
    act(() => {
      vi.advanceTimersByTime(VRAM_POLL_MS * 3);
    });
    await settle();
    expect(hostReads()).toBe(before);
  });
});
