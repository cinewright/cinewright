// The browser's tabs share one event stream (#248): only the tab holding the lock opens it, the
// others get its events and state over the channel, and the next tab takes over when it leaves.

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { stubEventSource, FakeEventSource } from '../test/events';
import { connectEvents, type StreamHandlers } from './events';

/** The Web Locks API for one exclusive lock name at a time, granted in request order. */
class FakeLocks {
  private held = new Set<string>();
  private waiting: { name: string; grant: () => void }[] = [];

  request(name: string, options: { signal?: AbortSignal }, callback: () => unknown): Promise<unknown> {
    return new Promise((resolve, reject) => {
      const grant = () => {
        Promise.resolve(callback()).then(
          (value) => {
            this.held.delete(name);
            this.next(name);
            resolve(value);
          },
          reject,
        );
      };
      options.signal?.addEventListener('abort', () => {
        const index = this.waiting.findIndex((entry) => entry.grant === grant);
        if (index >= 0) {
          this.waiting.splice(index, 1);
          reject(new DOMException('aborted', 'AbortError'));
        }
      });
      if (this.held.has(name)) this.waiting.push({ name, grant });
      else {
        this.held.add(name);
        queueMicrotask(grant);
      }
    });
  }

  private next(name: string) {
    const index = this.waiting.findIndex((entry) => entry.name === name);
    const entry = this.waiting[index];
    if (!entry) return;
    this.held.add(name);
    this.waiting.splice(index, 1);
    entry.grant();
  }
}

/** BroadcastChannel within one document: delivers to every other open instance of the name. */
class FakeChannel {
  static open: FakeChannel[] = [];
  onmessage: ((message: MessageEvent) => void) | null = null;

  constructor(readonly name: string) {
    FakeChannel.open.push(this);
  }

  postMessage(data: unknown) {
    for (const channel of FakeChannel.open) {
      if (channel !== this && channel.name === this.name) {
        const copy = structuredClone(data);
        queueMicrotask(() => channel.onmessage?.(new MessageEvent('message', { data: copy })));
      }
    }
  }

  close() {
    FakeChannel.open = FakeChannel.open.filter((channel) => channel !== this);
  }
}

interface Tab {
  jobs: unknown[];
  states: boolean[];
  leave: () => void;
}

function openTab(): Tab {
  const tab: Tab = { jobs: [], states: [], leave: () => undefined };
  const handlers: StreamHandlers = {
    job: (raw) => tab.jobs.push(raw),
    system: () => undefined,
    status: (open) => tab.states.push(open),
  };
  tab.leave = connectEvents(handlers);
  return tab;
}

const stream = (index: number): FakeEventSource => {
  const source = FakeEventSource.instances[index];
  if (!source) throw new Error(`No stream ${index}`);
  return source;
};
const openStreams = () => FakeEventSource.instances.filter((source) => source.readyState !== FakeEventSource.CLOSED);

describe('connectEvents', () => {
  beforeEach(() => {
    stubEventSource();
    FakeChannel.open = [];
    vi.stubGlobal('BroadcastChannel', FakeChannel);
    vi.stubGlobal('navigator', { ...navigator, locks: new FakeLocks() });
  });
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('opens one stream for seven tabs and forwards its events to all of them', async () => {
    const tabs = Array.from({ length: 7 }, openTab);
    await vi.waitFor(() => expect(FakeEventSource.instances).toHaveLength(1));

    const source = stream(0);
    source.open();
    source.emit('progress', { job_id: 'j1', seq: 1, kind: 'progress' });

    await vi.waitFor(() => {
      for (const tab of tabs) {
        expect(tab.states.at(-1)).toBe(true);
        expect(tab.jobs).toHaveLength(1);
      }
    });
    expect(FakeEventSource.instances).toHaveLength(1);
    for (const tab of tabs) tab.leave();
  });

  it('hands the stream to the next tab when the leader leaves, so the others reload', async () => {
    const [first, second, third] = [openTab(), openTab(), openTab()];
    await vi.waitFor(() => expect(FakeEventSource.instances).toHaveLength(1));
    stream(0).open();
    await vi.waitFor(() => expect(third.states.at(-1)).toBe(true));

    first.leave();
    await vi.waitFor(() => expect(FakeEventSource.instances).toHaveLength(2));
    expect(openStreams()).toHaveLength(1);
    // The stream reads closed until the new leader's stream opens, which makes the views load again.
    await vi.waitFor(() => expect(third.states.at(-1)).toBe(false));

    stream(1).open();
    await vi.waitFor(() => {
      expect(second.states.at(-1)).toBe(true);
      expect(third.states.at(-1)).toBe(true);
    });
    second.leave();
    third.leave();
    await vi.waitFor(() => expect(openStreams()).toHaveLength(0));
  });

  it('tells a tab that opens later that the stream is already open', async () => {
    const first = openTab();
    await vi.waitFor(() => expect(FakeEventSource.instances).toHaveLength(1));
    stream(0).open();

    const later = openTab();
    await vi.waitFor(() => expect(later.states.at(-1)).toBe(true));
    expect(FakeEventSource.instances).toHaveLength(1);
    first.leave();
    later.leave();
  });

  it('opens a stream per tab without Web Locks', () => {
    vi.stubGlobal('navigator', { ...navigator, locks: undefined });
    const tabs = [openTab(), openTab()];
    expect(openStreams()).toHaveLength(2);
    for (const tab of tabs) tab.leave();
    expect(openStreams()).toHaveLength(0);
  });
});
