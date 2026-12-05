// App shell of the content-first UI (#143, design/concepts/content-first/): the navigation rail on the left, a top bar
// with the Library search, theme, About and Quit, and the view of the hash route (#/create/video), so the core needs no
// history fallback to serve the UI. Routes of the earlier eleven-item navigation redirect to their new place.

import { Info, Search } from 'lucide-react';
import { useEffect, useState, type FormEvent, type ReactNode } from 'react';

import { api } from './api/client';
import { EventsProvider, useJobEvents } from './api/events';
import { AboutDialog } from './components/AboutDialog';
import { QuitControl, StoppedPage } from './components/QuitControl';
import { Rail } from './components/Rail';
import { hashSegments, movedHash, replaceHash } from './lib/route';
import { THEME_CHOICES, applyTheme, readTheme, storeTheme, type ThemeChoice } from './lib/theme';
import { AppsView } from './views/AppsView';
import { CastView } from './views/CastView';
import { GenerateView } from './views/GenerateView';
import { HomeView } from './views/HomeView';
import { LibraryView } from './views/LibraryView';
import { PhaseTwoView } from './views/PhaseTwoView';
import { PresetsView } from './views/PresetsView';
import { QueueView } from './views/QueueView';
import { SYSTEM_TABS, SystemView } from './views/SystemView';

type Medium = 'image' | 'video' | 'audio';
const MEDIA: readonly Medium[] = ['image', 'video', 'audio'];

interface Route {
  /** The view's key: a change remounts the view (the Create medium and the System tab count). */
  key: string;
  title: string;
  render: () => ReactNode;
}

/** The view of a route's segments; an unknown route opens Home. */
export function routeOf(segments: string[]): Route {
  const [first = '', second = ''] = segments;
  switch (first) {
    case 'create': {
      const medium: Medium = MEDIA.includes(second as Medium) ? (second as Medium) : 'video';
      const title = `Create ${medium}`;
      if (medium === 'audio') return { key: 'create/audio', title, render: () => <PhaseTwoView kind="audio" /> };
      return { key: `create/${medium}`, title, render: () => <GenerateView medium={medium} /> };
    }
    case 'presets':
      return { key: 'presets', title: 'Presets', render: () => <PresetsView /> };
    case 'apps':
      return { key: 'apps', title: 'Apps', render: () => <AppsView /> };
    case 'cast':
      return { key: 'cast', title: 'Cast', render: () => <CastView /> };
    case 'library':
      return { key: 'library', title: 'Library', render: () => <LibraryView /> };
    case 'queue':
      return { key: 'queue', title: 'Queue', render: () => <QueueView /> };
    case 'system': {
      const tab = SYSTEM_TABS.find((item) => item.id === second) ?? SYSTEM_TABS[0];
      return { key: `system/${tab?.id}`, title: tab?.label ?? 'System', render: () => <SystemView tab={tab?.id ?? 'setup'} /> };
    }
    default:
      return { key: 'home', title: 'Home', render: () => <HomeView /> };
  }
}

/** The current route's segments; an old route is replaced by its new place first (sub-path and query kept). */
function useSegments(): string[] {
  const read = () => {
    const moved = movedHash();
    if (moved) replaceHash(moved);
    return hashSegments();
  };
  const [segments, setSegments] = useState(read);
  useEffect(() => {
    const onChange = () => setSegments(read());
    window.addEventListener('hashchange', onChange);
    return () => window.removeEventListener('hashchange', onChange);
  }, []);
  return segments;
}

/**
 * Without a route, a fresh installation lands on Setup until the engine is ready and a model is installed, as before the
 * content-first shell (Gate 1 starts there); afterwards Cinewright opens on Home.
 */
function useLanding(): void {
  useEffect(() => {
    if (window.location.hash.replace(/^#\/?/, '') !== '') return;
    const controller = new AbortController();
    Promise.all([api.system(controller.signal), api.models(controller.signal)])
      .then(([system, models]) => {
        const ready = system.engines.some((engine) => engine.state === 'ready');
        const installed = models.items.some((model) => model.quantizations.some((quant) => quant.install_state === 'installed'));
        if (window.location.hash.replace(/^#\/?/, '') === '') replaceHash(ready && installed ? '#/home' : '#/system/setup');
      })
      .catch(() => undefined); // the views report an unreachable core themselves
    return () => controller.abort();
  }, []);
}

/** The Library's size for the rail, reloaded shortly after jobs change state. */
function useLibraryCount(): number | null {
  const [count, setCount] = useState<number | null>(null);
  const [tick, setTick] = useState(0);
  useJobEvents((event) => {
    if (event.kind === 'state') setTick((value) => value + 1);
  });
  useEffect(() => {
    const controller = new AbortController();
    const timer = window.setTimeout(() => {
      api
        .assets(undefined, controller.signal)
        .then((page) => setCount(page.totals?.count ?? null))
        .catch(() => undefined);
    }, 300);
    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [tick]);
  return count;
}

/** Exported for the component tests. */
export function ThemeSelect() {
  const [theme, setTheme] = useState<ThemeChoice>(readTheme);
  const change = (value: ThemeChoice) => {
    setTheme(value);
    storeTheme(value);
    applyTheme(value);
  };
  return (
    <label className="theme-select">
      <span className="text-caption cw-muted">Theme</span>
      <select className="cw-select" aria-label="Theme" value={theme} onChange={(e) => change(e.target.value as ThemeChoice)}>
        {THEME_CHOICES.map((choice) => (
          <option key={choice.value} value={choice.value}>
            {choice.label}
          </option>
        ))}
      </select>
    </label>
  );
}

/** The top bar's search opens the Library with the words as its search. */
function LibrarySearch() {
  const [text, setText] = useState('');
  const submit = (event: FormEvent) => {
    event.preventDefault();
    const words = text.trim();
    window.location.hash = words ? `#/library?q=${encodeURIComponent(words)}` : '#/library';
  };
  return (
    <form className="topbar__search" role="search" onSubmit={submit}>
      <Search strokeWidth={1.5} aria-hidden="true" />
      <input
        type="search"
        aria-label="Search the library"
        placeholder="Search your library"
        value={text}
        onChange={(event) => setText(event.target.value)}
      />
    </form>
  );
}

function Shell({ onStopped }: { onStopped: () => void }) {
  const segments = useSegments();
  const route = routeOf(segments);
  const [aboutOpen, setAboutOpen] = useState(false);
  const libraryCount = useLibraryCount();
  useLanding();
  useEffect(() => {
    document.title = `${route.title} · Cinewright`;
  }, [route.title]);
  return (
    <div className="app">
      <div className="app__rail">
        <Rail route={segments} libraryCount={libraryCount} />
      </div>
      <div className="app__body">
        <header className="topbar">
          <LibrarySearch />
          <div className="topbar__end">
            <ThemeSelect />
            <button type="button" className="cw-btn cw-btn--ghost" onClick={() => setAboutOpen(true)}>
              <Info strokeWidth={1.5} aria-hidden="true" />
              About
            </button>
            <QuitControl onStopped={onStopped} />
          </div>
        </header>
        <main className="app__main" key={route.key}>
          {route.render()}
        </main>
      </div>
      <AboutDialog open={aboutOpen} onClose={() => setAboutOpen(false)} />
    </div>
  );
}

export function App() {
  const [stopped, setStopped] = useState(false);
  if (stopped) return <StoppedPage />; // no EventsProvider: nothing reconnects to the stopped core
  return (
    <EventsProvider>
      <Shell onStopped={() => setStopped(true)} />
    </EventsProvider>
  );
}
