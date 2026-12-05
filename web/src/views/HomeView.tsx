// Home (#145, design/concepts/content-first/Main.dc.html): a prompt with a media switch and settings chips that hands
// over to Create, places to start from, the newest Library items, the camera moves (presets) and the apps (#150), with the
// complex ones that Studio brings.

import {
  AudioLines,
  ChevronRight,
  Clapperboard,
  Contact,
  Image as ImageIcon,
  Maximize2,
  MessageSquare,
  Music,
  Repeat,
  ShoppingBag,
  Sparkles,
  Users,
  type LucideIcon,
} from 'lucide-react';
import { useEffect, useState, type FormEvent } from 'react';

import { api, isAbort, type Capability, type Estimate, type Schemas } from '../api/client';
import { AssetMedia } from '../components/AssetMedia';
import { ErrorBanner } from '../components/Feedback';
import { Light } from '../components/StatusLight';
import { DASH, formatDuration, formatMb, formatTimestamp } from '../lib/format';
import { useApi } from '../lib/useApi';

type Medium = 'image' | 'video' | 'audio';
const RECENT = 4;
const ESTIMATE_DELAY_MS = 400;
const CAPABILITY: Record<Exclude<Medium, 'audio'>, Capability> = { image: 't2i', video: 't2v' };
const ASPECTS: readonly Schemas['Aspect'][] = ['16:9', '9:16', '1:1', '21:9'];
const TIERS: readonly { id: Schemas['QualityTier']; label: string }[] = [
  { id: 'draft', label: 'Draft' },
  { id: 'balanced', label: 'Balanced' },
  { id: 'best', label: 'Best' },
];

function Entry({ href, icon: Icon, title, caption, later }: { href: string; icon: LucideIcon; title: string; caption: string; later?: string }) {
  return (
    <a className="entry" href={href}>
      <span className="entry__icon">
        <Icon strokeWidth={1.5} aria-hidden="true" />
      </span>
      <span className="entry__text">
        <span className="text-heading">{title}</span>
        <span className="text-caption cw-muted">{caption}</span>
      </span>
      {later ? <span className="text-caption cw-muted">{later}</span> : null}
      <ChevronRight className="entry__arrow" strokeWidth={1.5} aria-hidden="true" />
    </a>
  );
}

/** The estimate of what the composer would make, for its summary line; none without a prompt or for audio. */
function useHomeEstimate(medium: Medium, prompt: string, quality: Schemas['QualityTier'], aspect: Schemas['Aspect']): Estimate | null {
  const [estimate, setEstimate] = useState<Estimate | null>(null);
  useEffect(() => {
    if (medium === 'audio' || !prompt.trim()) {
      setEstimate(null);
      return;
    }
    const controller = new AbortController();
    const timer = window.setTimeout(() => {
      const request = { capability: CAPABILITY[medium], prompt: prompt.trim(), quality, aspect, count: 1 } as Schemas['JobRequest'];
      api
        .estimate(request, controller.signal)
        .then(setEstimate)
        .catch((error: unknown) => {
          if (!isAbort(error)) setEstimate(null);
        });
    }, ESTIMATE_DELAY_MS);
    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [medium, prompt, quality, aspect]);
  return estimate;
}

function Composer() {
  const [medium, setMedium] = useState<Medium>('video');
  const [prompt, setPrompt] = useState('');
  const [quality, setQuality] = useState<Schemas['QualityTier']>('balanced');
  const [aspect, setAspect] = useState<Schemas['Aspect']>('16:9');
  const estimate = useHomeEstimate(medium, prompt, quality, aspect);

  // Generate hands the prompt and the chips to Create, which shows the estimate in full and starts the job.
  const submit = (event: FormEvent) => {
    event.preventDefault();
    const query = new URLSearchParams({ prompt: prompt.trim(), quality, aspect });
    window.location.hash = medium === 'audio' ? '#/create/audio' : `#/create/${medium}?${query.toString()}`;
  };
  return (
    <form className="panel stack composer" onSubmit={submit}>
      <div className="seg" role="group" aria-label="Medium">
        {(['image', 'video', 'audio'] as const).map((value) => (
          <button key={value} type="button" aria-pressed={medium === value} onClick={() => setMedium(value)}>
            {value[0]?.toUpperCase() + value.slice(1)}
          </button>
        ))}
      </div>
      <label className="cw-field">
        <span className="sr-only">Prompt</span>
        <textarea
          className="cw-input prompt-input"
          rows={3}
          maxLength={4000}
          value={prompt}
          placeholder="A lighthouse keeper climbs the spiral stairs at dusk, lantern swinging"
          onChange={(event) => setPrompt(event.target.value)}
        />
      </label>
      <div className="composer__bar">
        <label className="chip-select">
          <span className="sr-only">Aspect ratio</span>
          <select className="cw-select" value={aspect} onChange={(event) => setAspect(event.target.value as Schemas['Aspect'])}>
            {ASPECTS.map((value) => (
              <option key={value} value={value}>
                {value}
              </option>
            ))}
          </select>
        </label>
        <label className="chip-select">
          <span className="sr-only">Quality</span>
          <select className="cw-select" value={quality} onChange={(event) => setQuality(event.target.value as Schemas['QualityTier'])}>
            {TIERS.map((tier) => (
              <option key={tier.id} value={tier.id}>
                {tier.label}
              </option>
            ))}
          </select>
        </label>
        <button type="submit" className="cw-btn cw-btn--primary composer__go" disabled={medium !== 'audio' && !prompt.trim()}>
          <Sparkles strokeWidth={1.5} aria-hidden="true" />
          Generate
        </button>
      </div>
      {estimate ? (
        <div className="estimate-line">
          {estimate.feasible ? <Light state="ok" word="Runs on this PC" /> : <Light state="fail" word="Does not run as set" />}
          {estimate.route ? (
            <span className="text-caption cw-muted">
              Engine <b>Auto</b> → {estimate.route.model_id}
            </span>
          ) : null}
          <span className="text-caption cw-muted">
            Ready in <b>{estimate.eta_seconds != null ? formatDuration(estimate.eta_seconds) : DASH}</b>
          </span>
          {estimate.peak_vram_mb != null ? (
            <span className="text-caption cw-muted">
              Peak <b>{formatMb(estimate.peak_vram_mb)}</b>
            </span>
          ) : null}
        </div>
      ) : null}
    </form>
  );
}

export function HomeView() {
  const recent = useApi((signal) => api.assets(undefined, signal));
  const items = (recent.data?.items ?? []).slice(0, RECENT);
  return (
    <div className="view">
      <header className="stack stack--tight">
        <h1 className="text-display home__title">What do you want to make?</h1>
        <p className="cw-muted">Describe it, pick a look, press Generate. Everything runs on this PC.</p>
      </header>
      <Composer />

      <section className="stack" aria-labelledby="start-title">
        <h2 id="start-title" className="text-heading">
          Start from
        </h2>
        <div className="entry-grid">
          <Entry href="#/create/video" icon={Clapperboard} title="Video from text" caption="Describe a shot, get a clip." />
          <Entry href="#/create/video?capability=i2v" icon={ImageIcon} title="Animate a photo" caption="Bring a still image to life." />
          <Entry href="#/create/image" icon={ImageIcon} title="Image from text" caption="A still image from a prompt." />
          <Entry href="#/cast" icon={Users} title="Keep a character" caption="The same face in every shot." />
          <Entry href="#/apps" icon={ShoppingBag} title="Product shot" caption="A studio look for your product." later="Studio" />
          <Entry href="#/create/audio" icon={Music} title="Score a clip" caption="Music and sound for a video." later="Studio" />
        </div>
      </section>

      <section className="stack" aria-labelledby="moves-title">
        <div className="section__head">
          <h2 id="moves-title" className="text-heading">
            Camera moves
          </h2>
          <a className="text-label" href="#/presets">
            All presets
          </a>
        </div>
        <p className="cw-muted">Dolly in, crane up, film noir and watercolor run from Create as presets: choose one under Preset.</p>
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

      <section className="stack" aria-labelledby="apps-title">
        <div className="section__head">
          <h2 id="apps-title" className="text-heading">
            Apps
          </h2>
          <a className="text-label" href="#/apps">
            All apps
          </a>
        </div>
        <div className="entry-grid">
          <Entry href="#/apps/photo-to-clip" icon={Clapperboard} title="Photo to clip" caption="A photo becomes a shot with camera motion." />
          <Entry href="#/apps/loop-for-socials" icon={Repeat} title="Loop for socials" caption="A portrait photo becomes a seamless loop." />
          <Entry href="#/apps/upscale-and-restore" icon={Maximize2} title="Upscale and restore" caption="Sharper and larger, image or clip." />
          <Entry href="#/apps/character-sheet" icon={Contact} title="Character sheet" caption="One reference, every side." />
          <Entry href="#/apps" icon={ShoppingBag} title="Product ad" caption="A photo and one line become a 15 s ad." later="Studio" />
          <Entry href="#/apps" icon={AudioLines} title="Music video" caption="A song becomes cuts that follow the beat." later="Studio" />
          <Entry href="#/apps" icon={MessageSquare} title="Talking portrait" caption="A face that speaks your script." later="Studio" />
        </div>
      </section>
    </div>
  );
}
