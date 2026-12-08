// One EventSource on /api/v1/events per browser, not per tab (#248). The core sends named events
// (`event: state|progress|preview|log`) whose `data:` line is a JobEvent; the browser resends
// Last-Event-ID on reconnect, so events can repeat and listeners must be idempotent.
// System events (`event: engine|model|lora`) carry a SystemEvent with the full new state; they have no id
// and are never replayed, so views load the current state over the API, follow them, and load the
// state again whenever the stream (re)opens (`useEventsConnected` turning true).
//
// Over HTTP/1.1 Chrome allows six connections per origin, so one long-lived stream per tab let six
// tabs starve every poster, image and video request. The tabs of a browser therefore elect a leader
// with the Web Locks API: the tab holding the lock opens the stream and forwards each event and its
// connection state to the other tabs over a BroadcastChannel. When the leader closes, the browser
// grants the lock to the next tab, which reports the stream as closed, opens its own and so makes
// every tab load its state again. Without Web Locks or BroadcastChannel (an insecure context, an old
// browser) each tab opens its own stream as before.

import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState, type ReactNode } from 'react';

import { EVENTS_URL, type EventKind, type JobEvent, type SystemEvent, type SystemEventKind } from './client';

type Listener = (event: JobEvent) => void;
type SystemListener = (event: SystemEvent) => void;

const KINDS = { state: true, progress: true, preview: true, log: true } satisfies Record<EventKind, true>;
const SYSTEM_KINDS = { engine: true, model: true, lora: true } satisfies Record<SystemEventKind, true>;
const RECONNECT_MS = 5000;

interface EventsContextValue {
  subscribe: (listener: Listener) => () => void;
  subscribeSystem: (listener: SystemListener) => () => void;
  connected: boolean;
  /** True once the stream has been open at least once, so a drop reads as "Reconnecting". */
  everConnected: boolean;
}

const EventsContext = createContext<EventsContextValue | null>(null);

function parse(raw: unknown): JobEvent | null {
  if (typeof raw !== 'string') return null;
  try {
    const event = JSON.parse(raw) as Partial<JobEvent>;
    return typeof event.job_id === 'string' && typeof event.seq === 'number' && typeof event.kind === 'string' ? (event as JobEvent) : null;
  } catch {
    return null;
  }
}

function parseSystem(raw: unknown): SystemEvent | null {
  if (typeof raw !== 'string') return null;
  try {
    const event = JSON.parse(raw) as Partial<SystemEvent>;
    return typeof event.kind === 'string' && event.kind in SYSTEM_KINDS ? (event as SystemEvent) : null;
  } catch {
    return null;
  }
}

/** What a stream, or the leader tab's stream, delivers: raw `data:` lines and the connection state. */
export interface StreamHandlers {
  job: (raw: unknown) => void;
  system: (raw: unknown) => void;
  status: (open: boolean) => void;
}

/** This tab's own EventSource, reopened after a refusal; returns the function that closes it. */
function openStream(handlers: StreamHandlers): () => void {
  let source: EventSource | null = null;
  let retry: number | undefined;
  let closed = false;

  const job = (message: MessageEvent) => handlers.job(message.data);
  const system = (message: MessageEvent) => handlers.system(message.data);

  const open = () => {
    source = new EventSource(EVENTS_URL);
    for (const kind of Object.keys(KINDS)) source.addEventListener(kind, job);
    for (const kind of Object.keys(SYSTEM_KINDS)) source.addEventListener(kind, system);
    source.onmessage = job;
    source.onopen = () => handlers.status(true);
    source.onerror = () => {
      handlers.status(false);
      // The browser retries on its own unless the stream was refused; then start over later.
      if (source?.readyState === EventSource.CLOSED && !closed) {
        source.close();
        retry = window.setTimeout(open, RECONNECT_MS);
      }
    };
  };

  open();
  return () => {
    closed = true;
    window.clearTimeout(retry);
    source?.close();
  };
}

export const EVENTS_LOCK = 'cinewright-events';
export const EVENTS_CHANNEL = 'cinewright-events';

type Wire =
  | { type: 'job' | 'system'; data: unknown }
  | { type: 'status'; open: boolean }
  /** A new tab asks the leader for the stream's state. */
  | { type: 'hello' };

/**
 * Deliver the events of the browser's one stream to `handlers`: this tab opens it while it holds the
 * lock, otherwise the leader tab forwards it. Returns the function that leaves (and, as leader,
 * closes the stream, so the next tab takes over).
 */
export function connectEvents(handlers: StreamHandlers): () => void {
  const locks = typeof navigator === 'undefined' ? undefined : navigator.locks;
  if (!locks || typeof BroadcastChannel === 'undefined') return openStream(handlers);

  const channel = new BroadcastChannel(EVENTS_CHANNEL);
  const abort = new AbortController();
  const post = (message: Wire) => channel.postMessage(message);
  let leading = false;
  let streamOpen = false;
  let closeStream: (() => void) | undefined;
  let release: (() => void) | undefined;

  channel.onmessage = (message: MessageEvent<Wire>) => {
    const wire = message.data;
    if (leading) {
      if (wire.type === 'hello') post({ type: 'status', open: streamOpen });
      return;
    }
    if (wire.type === 'job') handlers.job(wire.data);
    else if (wire.type === 'system') handlers.system(wire.data);
    else if (wire.type === 'status') handlers.status(wire.open);
  };
  post({ type: 'hello' });

  locks
    .request(EVENTS_LOCK, { signal: abort.signal }, () => {
      if (abort.signal.aborted) return undefined;
      leading = true;
      // The previous leader's stream is gone (it may have closed without saying so): report it closed,
      // so the open that follows makes every tab load its state again.
      handlers.status(false);
      post({ type: 'status', open: false });
      closeStream = openStream({
        job: (raw) => {
          handlers.job(raw);
          post({ type: 'job', data: raw });
        },
        system: (raw) => {
          handlers.system(raw);
          post({ type: 'system', data: raw });
        },
        status: (open) => {
          streamOpen = open;
          handlers.status(open);
          post({ type: 'status', open });
        },
      });
      return new Promise<void>((resolve) => {
        release = resolve;
      });
    })
    // An abort while waiting for the lock rejects; nothing to do then.
    .catch(() => undefined);

  return () => {
    abort.abort();
    if (leading) {
      closeStream?.();
      post({ type: 'status', open: false });
      release?.();
    }
    channel.close();
  };
}

export function EventsProvider({ children }: { children: ReactNode }) {
  const listeners = useRef(new Set<Listener>());
  const systemListeners = useRef(new Set<SystemListener>());
  const [connected, setConnected] = useState(false);
  const [everConnected, setEverConnected] = useState(false);

  useEffect(
    () =>
      connectEvents({
        job: (raw) => {
          const event = parse(raw);
          if (event) for (const listener of listeners.current) listener(event);
        },
        system: (raw) => {
          const event = parseSystem(raw);
          if (event) for (const listener of systemListeners.current) listener(event);
        },
        status: (open) => {
          setConnected(open);
          if (open) setEverConnected(true);
        },
      }),
    [],
  );

  const subscribe = useCallback((listener: Listener) => {
    listeners.current.add(listener);
    return () => {
      listeners.current.delete(listener);
    };
  }, []);
  const subscribeSystem = useCallback((listener: SystemListener) => {
    systemListeners.current.add(listener);
    return () => {
      systemListeners.current.delete(listener);
    };
  }, []);
  const value = useMemo(
    () => ({ subscribe, subscribeSystem, connected, everConnected }),
    [subscribe, subscribeSystem, connected, everConnected],
  );

  return <EventsContext.Provider value={value}>{children}</EventsContext.Provider>;
}

function useEventsContext(): EventsContextValue {
  const context = useContext(EventsContext);
  if (!context) throw new Error('useJobEvents needs an EventsProvider');
  return context;
}

/** Call `listener` for every job event; the latest listener is used without resubscribing. */
export function useJobEvents(listener: Listener): void {
  const { subscribe } = useEventsContext();
  const latest = useRef(listener);
  latest.current = listener;
  useEffect(() => subscribe((event) => latest.current(event)), [subscribe]);
}

/** Call `listener` for every system event (engine provisioning); the latest listener is used without resubscribing. */
export function useSystemEvents(listener: SystemListener): void {
  const { subscribeSystem } = useEventsContext();
  const latest = useRef(listener);
  latest.current = listener;
  useEffect(() => subscribeSystem((event) => latest.current(event)), [subscribeSystem]);
}

/** Whether the event stream is currently open. */
export function useEventsConnected(): boolean {
  return useEventsContext().connected;
}

/** Whether the stream has ever been open since the app loaded. */
export function useEventsEverConnected(): boolean {
  return useEventsContext().everConnected;
}
