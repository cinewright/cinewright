// Home: where to start and what was made last. The prompt entry, the camera moves and the apps of the content-first
// concept arrive with #145; until then Home links into Create and shows the newest Library items.

import { AudioLines, ChevronRight, Clapperboard, Image as ImageIcon, type LucideIcon } from 'lucide-react';

import { api } from '../api/client';
import { AssetMedia } from '../components/AssetMedia';
import { ErrorBanner } from '../components/Feedback';
import { formatTimestamp } from '../lib/format';
import { useApi } from '../lib/useApi';

const RECENT = 4;

function Entry({ href, icon: Icon, title, caption }: { href: string; icon: LucideIcon; title: string; caption: string }) {
  return (
    <a className="entry" href={href}>
      <span className="entry__icon">
        <Icon strokeWidth={1.5} aria-hidden="true" />
      </span>
      <span className="entry__text">
        <span className="text-heading">{title}</span>
        <span className="text-caption cw-muted">{caption}</span>
      </span>
      <ChevronRight className="entry__arrow" strokeWidth={1.5} aria-hidden="true" />
    </a>
  );
}

export function HomeView() {
  const recent = useApi((signal) => api.assets(undefined, signal));
  const items = (recent.data?.items ?? []).slice(0, RECENT);
  return (
    <div className="view">
      <header>
        <h1 className="text-display home__title">What do you want to make?</h1>
        <p className="cw-muted">Describe it, pick a look, press Generate. Everything runs on this PC.</p>
      </header>
      <section className="stack" aria-labelledby="start-title">
        <h2 id="start-title" className="text-heading">
          Start from
        </h2>
        <div className="entry-grid">
          <Entry href="#/create/video" icon={Clapperboard} title="Video" caption="Describe a shot, or bring a photo to life." />
          <Entry href="#/create/image" icon={ImageIcon} title="Image" caption="A still image from a prompt." />
          <Entry href="#/create/audio" icon={AudioLines} title="Audio" caption="Music and speech arrive with Studio." />
        </div>
      </section>
      <section className="stack" aria-labelledby="recent-title">
        <div className="section__head">
          <h2 id="recent-title" className="text-heading">
            Recently made
          </h2>
          <a className="text-label" href="#/library">
            Open library
          </a>
        </div>
        {recent.error ? <ErrorBanner title="Could not load the library" error={recent.error} /> : null}
        {!recent.loading && !recent.error && items.length === 0 ? <p className="cw-muted">Nothing made yet.</p> : null}
        {items.length > 0 ? (
          <div className="asset-grid">
            {items.map((item) => (
              <a key={item.sha256} className="asset" href={`#/library/${item.sha256}`}>
                <span className="asset__frame">
                  <AssetMedia asset={item} controls={false} />
                </span>
                <span className="asset__meta">
                  <span className="text-caption">{item.provenance.prompt ?? item.media_type}</span>
                </span>
                <span className="text-caption cw-muted cw-mono">{formatTimestamp(item.created_at)}</span>
              </a>
            ))}
          </div>
        ) : null}
      </section>
    </div>
  );
}
