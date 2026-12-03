// The navigation rail of the content-first shell (#143, design/concepts/content-first/Rail.dc.html): Home; Create
// (image, video, audio); Discover (presets, apps); Yours (cast, library); and a footer with the queue, the GPU and System.
// Every number in the footer comes from the core (jobs, hardware, hosts, engine state); without a reading it shows a dash.

import {
  AudioLines,
  ChevronRight,
  Clapperboard,
  Folder,
  Home,
  Image as ImageIcon,
  Layers,
  LayoutGrid,
  ListOrdered,
  Plus,
  SlidersHorizontal,
  Users,
  type LucideIcon,
} from 'lucide-react';
import { useEffect, useRef } from 'react';

import { api, type JobState } from '../api/client';
import { useJobEvents, useSystemEvents } from '../api/events';
import { DASH, formatMb } from '../lib/format';
import { useApi } from '../lib/useApi';
import { Light, type LightState } from './StatusLight';

export interface RailItem {
  /** The route this item opens, as the hash after `#/`. */
  href: string;
  label: string;
  icon: LucideIcon;
  /** True when the current route belongs to this item. */
  current: boolean;
  count?: string | null;
}

const RELOAD_DELAY_MS = 500;
/** While a job runs, the video memory in use is read again this often; the worker reports it with every heartbeat. */
export const VRAM_POLL_MS = 5000;

function Item({ href, label, icon: Icon, current, count }: RailItem) {
  return (
    <li>
      <a className="rail__item" href={`#/${href}`} aria-current={current ? 'page' : undefined}>
        <Icon strokeWidth={1.5} aria-hidden="true" />
        {label}
        {count ? <span className="rail__count">{count}</span> : null}
      </a>
    </li>
  );
}

/** Running and waiting jobs, reloaded shortly after any job changes state. */
function useQueueCount(): { running: number; waiting: number } | null {
  const count = async (state: JobState, signal: AbortSignal) => (await api.jobs(undefined, signal, state)).items.length;
  const queue = useApi(async (signal) => {
    const [running, queued] = await Promise.all([count('running', signal), count('queued', signal)]);
    return { running, waiting: queued };
  });
  const timer = useRef<number>();
  useJobEvents((event) => {
    if (event.kind !== 'state') return;
    window.clearTimeout(timer.current);
    timer.current = window.setTimeout(queue.reload, RELOAD_DELAY_MS);
  });
  useEffect(() => () => window.clearTimeout(timer.current), []);
  return queue.data ?? null;
}

const ENGINE_LIGHTS: Record<string, { state: LightState; word: string }> = {
  ready: { state: 'ok', word: 'Ready' },
  provisioning: { state: 'slow', word: 'Setting up' },
  failed: { state: 'fail', word: 'Setup failed' },
  not_installed: { state: 'fail', word: 'Not set up' },
};

/** The local GPU: its name, the engine's state and the video memory the worker reports in use, read live while a job runs. */
function GpuCard({ busy }: { busy: boolean }) {
  const hardware = useApi((signal) => api.hardware(signal));
  const hosts = useApi((signal) => api.hosts(signal));
  const system = useApi((signal) => api.system(signal));
  const timer = useRef<number>();
  useSystemEvents((event) => {
    if (event.kind === 'engine') system.reload();
  });
  useJobEvents((event) => {
    if (event.kind !== 'state') return;
    window.clearTimeout(timer.current);
    timer.current = window.setTimeout(hosts.reload, RELOAD_DELAY_MS);
  });
  useEffect(() => () => window.clearTimeout(timer.current), []);
  const reloadHosts = hosts.reload;
  useEffect(() => {
    if (!busy) return undefined;
    const interval = window.setInterval(reloadHosts, VRAM_POLL_MS);
    return () => window.clearInterval(interval);
  }, [busy, reloadHosts]);

  const gpu = hardware.data?.gpus?.[0];
  const local = hosts.data?.items.find((host) => host.kind === 'local');
  const total = local?.worker_health?.vram_total_mb ?? gpu?.vram_total_mb ?? null;
  const used = local?.worker_health?.vram_used_mb ?? null;
  const engine = system.data?.engines?.[0];
  const light = engine ? ENGINE_LIGHTS[engine.state] : undefined;
  const percent = used != null && total ? Math.min(100, Math.round((used / total) * 100)) : 0;
  return (
    <div className="gpu" aria-label="GPU">
      <div className="gpu__row">
        <span className="text-label gpu__name">{gpu?.name ?? 'No GPU detected'}</span>
        {light ? <Light state={light.state} word={light.word} /> : null}
      </div>
      <div
        className="cw-progress"
        role="progressbar"
        aria-label="Video memory in use"
        aria-valuenow={percent}
        aria-valuemin={0}
        aria-valuemax={100}
      >
        <span style={{ width: `${percent}%` }} />
      </div>
      <div className="gpu__row">
        <span className="text-caption cw-muted">Video memory</span>
        <span className="text-value cw-muted">
          {used != null ? formatMb(used) : DASH} / {total != null ? formatMb(total) : DASH}
        </span>
      </div>
    </div>
  );
}

export function Rail({ route, libraryCount }: { route: string[]; libraryCount: number | null }) {
  const [first = '', second = ''] = route;
  const queue = useQueueCount();
  const at = (id: string, sub?: string) => first === id && (sub === undefined || second === sub);
  const queueCount = queue ? (queue.running > 0 ? `${queue.running} running` : queue.waiting > 0 ? `${queue.waiting} waiting` : null) : null;
  return (
    <nav className="rail" aria-label="Main">
      <a className="rail__brand" href="#/home">
        <img className="logo logo--dark" src="/logos/cinewright-logo-on-dark.svg" alt="Cinewright" height={22} />
        <img className="logo logo--light" src="/logos/cinewright-logo-on-light.svg" alt="Cinewright" height={22} />
      </a>
      <a className="rail__create" href="#/create/video">
        <Plus strokeWidth={1.5} aria-hidden="true" />
        New creation
      </a>
      <ul className="rail__group">
        <Item href="home" label="Home" icon={Home} current={at('home')} />
      </ul>
      <div>
        <div className="rail__label">Create</div>
        <ul className="rail__group">
          <Item href="create/image" label="Image" icon={ImageIcon} current={at('create', 'image')} />
          <Item href="create/video" label="Video" icon={Clapperboard} current={at('create', 'video')} />
          <Item href="create/audio" label="Audio" icon={AudioLines} current={at('create', 'audio')} />
        </ul>
      </div>
      <div>
        <div className="rail__label">Discover</div>
        <ul className="rail__group">
          <Item href="presets" label="Presets" icon={Layers} current={at('presets')} />
          <Item href="apps" label="Apps" icon={LayoutGrid} current={at('apps')} />
        </ul>
      </div>
      <div>
        <div className="rail__label">Yours</div>
        <ul className="rail__group">
          <Item href="cast" label="Cast" icon={Users} current={at('cast')} />
          <Item href="library" label="Library" icon={Folder} current={at('library')} count={libraryCount != null ? String(libraryCount) : null} />
        </ul>
      </div>
      <div className="rail__foot">
        <ul className="rail__group">
          <Item href="queue" label="Queue" icon={ListOrdered} current={at('queue')} count={queueCount} />
        </ul>
        <GpuCard busy={(queue?.running ?? 0) > 0} />
        <ul className="rail__group">
          <li>
            <a className="rail__item rail__item--system" href="#/system/setup" aria-current={at('system') ? 'page' : undefined}>
              <SlidersHorizontal strokeWidth={1.5} aria-hidden="true" />
              <span className="rail__system">
                <span>System</span>
                <span className="text-caption cw-muted">Setup, models, hosts, settings</span>
              </span>
              <ChevronRight className="rail__count" strokeWidth={1.5} aria-hidden="true" />
            </a>
          </li>
        </ul>
      </div>
    </nav>
  );
}
