// Library: asset grid with media previews and the provenance panel of the selected asset.
// The hash is the selection: `#/library/<sha256>` opens it with that asset selected, loaded by itself when it is not on
// the first page, and selecting a card replaces the hash, so links and clicks take one path.
// Delete asks first, as the design requires for deletions; a deleted asset leaves the list and the selection, and keyboard
// focus moves to the card next to it.
// `#/library?cast=<id>` opens the Library filtered to a cast entry (its photos and the shots made with it), and an image or a
// clip starts a new cast entry (#14): the Cast view takes the item, for a clip the frame at the player's current time.
// Images of the cast carry a badge (Reference: a cast entry holds it as a reference photo; Shot: made with an entry), and the
// detail pane takes a shot over as a reference photo or removes a reference (#15: only reference photos count for training).

import { FastForward, Maximize2, Play, RefreshCw, Star, Trash2, UserPlus } from 'lucide-react';
import { useEffect, useMemo, useRef, useState } from 'react';

import { api, ApiError, isSha256, type Asset, type LibraryFilters, type Schemas } from '../api/client';
import { useJobEvents } from '../api/events';
import { AssetMedia } from '../components/AssetMedia';
import { startAssetDrag } from '../lib/dragAsset';
import { CastReferenceActions, castBadge } from '../components/CastReferenceActions';
import { ConfirmDialog } from '../components/ConfirmDialog';
import { DataClassTag } from '../components/DataClassTag';
import { EmptyState, ErrorBanner, RetryButton } from '../components/Feedback';
import { Hash } from '../components/Hash';
import { canEnlarge, MediaLightbox } from '../components/MediaLightbox';
import { ProvenancePanel } from '../components/ProvenancePanel';
import { UpscaleAction, upscaleFactors } from '../components/UpscaleAction';
import { formatBytes, formatTimestamp, shortHash } from '../lib/format';
import { frameTime } from '../lib/frame';
import { hashQuery, replaceHash, useHashSegments } from '../lib/route';
import { useApi } from '../lib/useApi';

const REFRESH_DELAY_MS = 1000;
const SEARCH_DELAY_MS = 300;

function merge(current: Asset[], incoming: Asset[]): Asset[] {
  const map = new Map(current.map((a) => [a.sha256, a]));
  for (const asset of incoming) map.set(asset.sha256, asset);
  return [...map.values()].sort((a, b) => Date.parse(b.created_at) - Date.parse(a.created_at));
}

/** What the asset is, in the words of its delete action. */
function kind(asset: Asset): string {
  if (asset.media_type.startsWith('image/')) return 'image';
  if (asset.media_type.startsWith('video/')) return 'clip';
  if (asset.media_type.startsWith('audio/')) return 'audio file';
  return 'asset';
}

/** The asset a `#/library/<sha256>` link names: its id, `invalid` for anything but 64 lowercase hex characters, or null. */
function linkedAsset(segments: string[]): string | null {
  const value = segments[0] === 'library' ? segments[1] : undefined;
  if (!value) return null;
  return isSha256(value) ? value : 'invalid';
}

/** Select an asset, or none, by replacing the hash; the hash change selects it. */
function select(sha256: string | null): void {
  replaceHash(sha256 ? `#/library/${sha256}` : '#/library');
}

/** Opens the Cast view with a new entry from `asset`; a clip passes the time its player in the detail pane shows. */
function newCastMember(asset: Asset): void {
  let link = `#/cast?from=${asset.sha256}`;
  if (asset.media_type.startsWith('video/')) {
    const player = document.querySelector<HTMLVideoElement>('.library__detail video');
    if (player) {
      player.pause();
      if (player.currentTime > 0) link += `&t=${frameTime(player.currentTime)}`;
    }
  }
  window.location.hash = link;
}

export function LibraryView() {
  const link = linkedAsset(useHashSegments());
  const selected = link === 'invalid' ? null : link;
  const [assets, setAssets] = useState<Asset[]>([]);
  const [cursor, setCursor] = useState<string | null>(null);
  const [loadingMore, setLoadingMore] = useState(false);
  const [moreError, setMoreError] = useState<unknown>();
  // The asset being loaded by itself, and the failed load; each counts only while that asset is selected, the failed
  // load only while that asset is also missing, as a list page may bring it in after all.
  const [linkLoading, setLinkLoading] = useState<string | null>(null);
  const [linkError, setLinkError] = useState<{ sha256: string; error: unknown }>();
  const requestedLink = useRef<string | null>(null);
  const refreshTimer = useRef<number>();
  const [confirm, setConfirm] = useState<Asset | null>(null);
  const [deleting, setDeleting] = useState<string | null>(null);
  // The asset shown enlarged; it counts only while that asset is still the selected one.
  const [enlarged, setEnlarged] = useState<string | null>(null);
  const frame = useRef<HTMLDivElement>(null);
  /** A refused deletion, shown with the asset it concerns while that asset stays selected. */
  const [deleteError, setDeleteError] = useState<{ sha256: string; title: string; error: unknown }>();
  /** Assets known to be deleted: deleted here, or a parent the core no longer has (404). */
  const [deleted, setDeleted] = useState<ReadonlySet<string>>(() => new Set());
  /** What the last deletion did, for screen readers. */
  const [announcement, setAnnouncement] = useState('');
  // Each deletion takes the next tick and each request for assets notes the current one, so a response to a request sent
  // before a deletion, which may still list the asset, is told apart from one sent after it, which lists it only if it
  // is back (its bytes uploaded again, or a job that had uploaded them succeeding).
  const tick = useRef(0);
  const deletedAt = useRef(new Map<string, number>());
  /** Where keyboard focus goes once the deletion has ended: the deleted card's place in the grid, or the Delete button. */
  const refocus = useRef<number | 'delete' | null>(null);
  const grid = useRef<HTMLDivElement>(null);
  const heading = useRef<HTMLHeadingElement>(null);
  const deleteButton = useRef<HTMLButtonElement>(null);

  /** The assets of a response to a request sent at tick `sent`, without those deleted after it went out. */
  const fresh = (items: Asset[], sent: number) => items.filter((item) => (deletedAt.current.get(item.sha256) ?? 0) <= sent);

  // Filters (#141): the search waits for a pause in typing. Another filter replaces the list; a reload with the same
  // filters merges into it, as before.
  // The top bar's search opens the Library with `?q=`.
  const [search, setSearch] = useState(() => hashQuery().get('q') ?? '');
  const [filters, setFilters] = useState<LibraryFilters>(() => ({ cast: hashQuery().get('cast') || undefined }));
  const filtered = Boolean(filters.q || filters.media || filters.favourite || filters.cast);
  const castList = useApi((signal) => api.cast(signal));
  const castMembers = castList.data?.items ?? [];
  const filterKey = JSON.stringify(filters);
  const listedKey = useRef(filterKey);
  useEffect(() => {
    const timer = window.setTimeout(() => setFilters((current) => ({ ...current, q: search.trim() || undefined })), SEARCH_DELAY_MS);
    return () => window.clearTimeout(timer);
  }, [search]);

  const list = useApi(
    async (signal) => {
      const sent = tick.current;
      const page = await api.assets(undefined, signal, filters);
      const items = fresh(page.items, sent);
      if (listedKey.current !== filterKey) {
        listedKey.current = filterKey;
        setAssets(items);
        setCursor(page.next_cursor ?? null);
      } else {
        setAssets((current) => merge(current, items));
        setCursor((current) => current ?? page.next_cursor ?? null);
      }
      return page;
    },
    [filterKey],
  );
  const totals = list.data?.totals;
  // The upscalers' factors (#147): the Upscale action shows for images and clips once the registry offers one.
  const capabilities = useApi((signal) => api.capabilities(signal));
  const factors = useMemo(() => upscaleFactors(capabilities.data?.items ?? []), [capabilities.data]);

  const toggleFavourite = (item: Asset) => {
    api
      .updateAsset(item.sha256, { favourite: !item.favourite })
      .then((updated) => setAssets((current) => current.map((a) => (a.sha256 === updated.sha256 ? updated : a))))
      .catch(setMoreError);
  };

  // A job that changes state may have produced outputs; pick up new assets shortly after.
  useJobEvents((event) => {
    if (event.kind !== 'state') return;
    window.clearTimeout(refreshTimer.current);
    refreshTimer.current = window.setTimeout(list.reload, REFRESH_DELAY_MS);
  });

  // A selected asset that is not on the first page is loaded by itself (identical bytes keep their first, older
  // record, so a new job's output can sit further down the list). Once per selection: a new list page does not load
  // it again, but selecting it anew, for example by following the same link after another card, does.
  useEffect(() => {
    requestedLink.current = null;
  }, [selected]);

  // A refused deletion concerns the asset that was selected; another selection drops its message.
  useEffect(() => setDeleteError(undefined), [selected]);

  useEffect(() => {
    if (!selected || !list.data || requestedLink.current === selected) return;
    if (assets.some((item) => item.sha256 === selected)) return;
    const sha256 = selected;
    requestedLink.current = sha256;
    setLinkLoading(sha256);
    setLinkError(undefined);
    const sent = tick.current;
    api
      .asset(sha256)
      .then((item) => {
        const items = fresh([item], sent);
        setAssets((current) => merge(current, items));
      })
      .catch((error: unknown) => setLinkError({ sha256, error }))
      .finally(() => setLinkLoading((current) => (current === sha256 ? null : current)));
  }, [selected, list.data]);

  const loadMore = () => {
    if (!cursor) return;
    setLoadingMore(true);
    setMoreError(undefined);
    const sent = tick.current;
    api
      .assets(cursor, undefined, filters)
      .then((page) => {
        const items = fresh(page.items, sent);
        setAssets((current) => merge(current, items));
        setCursor(page.next_cursor ?? null);
      })
      .catch(setMoreError)
      .finally(() => setLoadingMore(false));
  };

  const asset = assets.find((a) => a.sha256 === selected);

  /** Shows the asset enlarged and pauses the detail pane's clip, so only one plays. */
  function enlarge(item: Asset): void {
    frame.current?.querySelector('video')?.pause();
    setEnlarged(item.sha256);
  }
  // An asset in the list is not deleted (any more), whatever was known of it before.
  const deletedParents = useMemo(() => new Set([...deleted].filter((hash) => !assets.some((item) => item.sha256 === hash))), [deleted, assets]);

  // The provenance of an asset keeps the hashes of its parents after they were deleted. A parent that is not in the list
  // is looked up once per selection; only a 404 marks it as deleted, not a failed request.
  useEffect(() => {
    const unknown = (asset?.provenance.parents ?? [])
      .map((parent) => parent.sha256)
      .filter((hash) => isSha256(hash) && !deleted.has(hash) && !assets.some((item) => item.sha256 === hash));
    if (unknown.length === 0) return;
    const controller = new AbortController();
    for (const hash of unknown) {
      api.asset(hash, controller.signal).catch((error: unknown) => {
        if (error instanceof ApiError && error.status === 404) setDeleted((current) => new Set(current).add(hash));
      });
    }
    return () => controller.abort();
  }, [asset?.sha256]);

  /** The asset at `index` in the grid is gone from the core. */
  const gone = (target: Asset, index: number) => {
    deletedAt.current.set(target.sha256, ++tick.current);
    setAssets((current) => current.filter((item) => item.sha256 !== target.sha256));
    setDeleted((current) => new Set(current).add(target.sha256));
    setAnnouncement(`The ${kind(target)} was deleted.`);
    refocus.current = index;
    // The address no longer names it; a selection made while the deletion ran stays.
    if (window.location.hash === `#/library/${target.sha256}`) select(null);
  };

  // Deleting unmounts the asset's players (`deleting`) as the request goes out, which stops their downloads; the core
  // retries for about a second meanwhile, as Windows refuses to delete a file a download still holds open.
  const remove = (target: Asset) => {
    const index = assets.findIndex((item) => item.sha256 === target.sha256);
    setConfirm(null);
    setDeleting(target.sha256);
    setDeleteError(undefined);
    setAnnouncement(''); // so the next announcement changes the live region, even when its text is the same
    api
      .deleteAsset(target.sha256)
      .then(() => gone(target, index))
      .catch((error: unknown) => {
        // Already deleted, for example in another tab: what was asked for is done.
        if (error instanceof ApiError && error.status === 404) return gone(target, index);
        // Shown in the detail pane even when another asset was selected meanwhile, then named by its hash.
        setDeleteError({ sha256: target.sha256, title: `Could not delete the ${kind(target)}`, error });
        setAnnouncement(`The ${kind(target)} was not deleted.`);
        refocus.current = 'delete';
      })
      .finally(() => setDeleting(null));
  };

  // The focused Delete button is disabled while the deletion runs and unmounted when it succeeds, which leaves focus on
  // the page itself. Once the deletion has ended, focus goes to the card that took the deleted one's place (else the
  // heading), or back to Delete after a refusal; a user who has moved focus meanwhile keeps it where it is.
  useEffect(() => {
    const target = refocus.current;
    if (target === null || deleting !== null) return;
    refocus.current = null;
    const focused = document.activeElement;
    if (focused !== null && focused !== document.body) return;
    if (target === 'delete') {
      deleteButton.current?.focus();
      return;
    }
    const cards = grid.current?.querySelectorAll<HTMLButtonElement>('.asset') ?? [];
    (cards[Math.min(target, cards.length - 1)] ?? heading.current)?.focus();
  });

  return (
    <div className="view">
      <header className="view__head">
        <h1 className="view__title" ref={heading} tabIndex={-1}>
          Library
        </h1>
        {totals ? (
          <span className="text-caption cw-muted">
            {totals.count} {totals.count === 1 ? 'item' : 'items'} · {formatBytes(totals.size_bytes)}
          </span>
        ) : null}
      </header>

      <div className="library__filters" role="search">
        <input
          type="search"
          className="cw-input"
          aria-label="Search by prompt"
          placeholder="Search by prompt"
          value={search}
          onChange={(event) => setSearch(event.target.value)}
        />
        <select
          className="cw-select"
          aria-label="Media"
          value={filters.media ?? ''}
          onChange={(event) => setFilters((current) => ({ ...current, media: (event.target.value || undefined) as Schemas['MediaKind'] | undefined }))}
        >
          <option value="">All media</option>
          <option value="image">Images</option>
          <option value="video">Videos</option>
          <option value="audio">Audio</option>
        </select>
        <label className="check">
          <input
            type="checkbox"
            checked={filters.favourite ?? false}
            onChange={(event) => setFilters((current) => ({ ...current, favourite: event.target.checked || undefined }))}
          />
          Favourites
        </label>
        {castMembers.length > 0 || filters.cast ? (
          <select
            className="cw-select"
            aria-label="Cast member"
            value={filters.cast ?? ''}
            onChange={(event) => setFilters((current) => ({ ...current, cast: event.target.value || undefined }))}
          >
            <option value="">All cast</option>
            {castMembers.map((entry) => (
              <option key={entry.id} value={entry.id}>
                {entry.name}
              </option>
            ))}
            {filters.cast && !castMembers.some((entry) => entry.id === filters.cast) ? (
              <option value={filters.cast}>{castList.loading ? 'Loading the cast' : 'A cast member no longer in Cast'}</option>
            ) : null}
          </select>
        ) : null}
      </div>

      <p className="sr-only" role="status">
        {announcement}
      </p>
      {list.error ? <ErrorBanner title="Could not load the library" error={list.error} action={<RetryButton onClick={list.reload} />} /> : null}
      {moreError ? <ErrorBanner title="Could not load more assets" error={moreError} /> : null}
      {link === 'invalid' ? (
        <ErrorBanner title="Could not open the linked asset" error="The link names no asset; an asset id is 64 lowercase hex characters." />
      ) : null}
      {linkError && linkError.sha256 === selected && !asset ? <ErrorBanner title="Could not open the linked asset" error={linkError.error} /> : null}

      {!list.loading && !list.error && linkLoading === null && assets.length === 0 && cursor === null ? (
        filtered ? (
          <EmptyState title="Nothing matches">
            <p>{filters.cast ? 'No photo or shot of this cast member matches the filters yet.' : 'No item matches the filters.'}</p>
          </EmptyState>
        ) : (
          <EmptyState title="No assets yet">
            <p>Finished jobs store their outputs here, each with its provenance record.</p>
          </EmptyState>
        )
      ) : null}

      {assets.length > 0 || cursor !== null ? (
        <div className="library">
          <div className="stack">
            <div className="asset-grid" ref={grid}>
              {assets.map((item) => (
                <button
                  key={item.sha256}
                  type="button"
                  className="asset"
                  aria-pressed={item.sha256 === selected}
                  draggable={item.media_type.startsWith('image/')}
                  onDragStart={(event) => startAssetDrag(event, item.sha256, 'library')}
                  onClick={() => select(item.sha256 === selected ? null : item.sha256)}
                >
                  <span className="asset__frame">
                    {item.sha256 === deleting ? null : <AssetMedia key={item.sha256} asset={item} controls={false} />}
                  </span>
                  <span className="asset__meta">
                    <span className="text-value">
                      {item.media_type} · {formatBytes(item.size_bytes)}
                    </span>
                    <span className="asset__badges">
                      {(() => {
                        const badge = castBadge(item, castMembers);
                        return badge ? (
                          <span className={`cast-badge${badge.reference ? ' cast-badge--reference' : ''}`} title={badge.title}>
                            {badge.label}
                          </span>
                        ) : null;
                      })()}
                      <DataClassTag value={item.data_class} />
                    </span>
                  </span>
                  <span className="text-caption cw-muted cw-mono">{formatTimestamp(item.created_at)}</span>
                </button>
              ))}
            </div>
            {cursor ? (
              <div>
                <button type="button" className="cw-btn cw-btn--secondary" onClick={loadMore} disabled={loadingMore}>
                  {loadingMore ? 'Loading' : 'Load more assets'}
                </button>
              </div>
            ) : null}
          </div>

          <aside className="library__detail" aria-label="Selected asset">
            {asset ? (
              <div className="stack">
                <div
                  ref={frame}
                  className={`asset__frame asset__frame--large${asset.media_type.startsWith('image/') ? ' asset__frame--zoomable' : ''}`}
                  // An image enlarges on a click; a clip keeps its clicks for the player and enlarges from the button.
                  onClick={asset.media_type.startsWith('image/') ? () => enlarge(asset) : undefined}
                >
                  {asset.sha256 === deleting ? null : <AssetMedia key={asset.sha256} asset={asset} controls />}
                  {canEnlarge(asset) && asset.sha256 !== deleting ? (
                    <button
                      type="button"
                      className="cw-btn cw-btn--secondary cw-btn--sm asset__enlarge"
                      aria-label="Enlarge preview"
                      title="Enlarge"
                      onClick={(event) => {
                        event.stopPropagation();
                        enlarge(asset);
                      }}
                    >
                      <Maximize2 strokeWidth={1.5} aria-hidden="true" />
                    </button>
                  ) : null}
                </div>
                {deleteError ? (
                  <ErrorBanner
                    title={deleteError.sha256 === asset.sha256 ? deleteError.title : `${deleteError.title} ${shortHash(deleteError.sha256)}`}
                    error={deleteError.error}
                  />
                ) : null}
                <div className="library__actions">
                  <button
                    type="button"
                    className="cw-btn cw-btn--secondary cw-btn--sm"
                    aria-pressed={asset.favourite}
                    onClick={() => toggleFavourite(asset)}
                  >
                    <Star strokeWidth={1.5} aria-hidden="true" fill={asset.favourite ? 'currentColor' : 'none'} />
                    Favourite
                  </button>
                  {asset.provenance.job_id ? (
                    <a
                      className="cw-btn cw-btn--secondary cw-btn--sm"
                      href={`#/create/${asset.media_type.startsWith('image/') ? 'image' : 'video'}?remix=${asset.sha256}`}
                    >
                      <RefreshCw strokeWidth={1.5} aria-hidden="true" />
                      Remix
                    </a>
                  ) : null}
                  {asset.media_type.startsWith('image/') ? (
                    <a className="cw-btn cw-btn--secondary cw-btn--sm" href={`#/create/video?animate=${asset.sha256}`}>
                      <Play strokeWidth={1.5} aria-hidden="true" />
                      Animate
                    </a>
                  ) : null}
                  {asset.media_type.startsWith('video/') ? (
                    <a className="cw-btn cw-btn--secondary cw-btn--sm" href={`#/create/video?extend=${asset.sha256}`}>
                      <FastForward strokeWidth={1.5} aria-hidden="true" />
                      Extend
                    </a>
                  ) : null}
                  {asset.media_type.startsWith('image/') || asset.media_type.startsWith('video/') ? (
                    <button
                      type="button"
                      className="cw-btn cw-btn--secondary cw-btn--sm"
                      title={asset.media_type.startsWith('video/') ? 'A new cast member with the frame the player shows' : undefined}
                      onClick={() => newCastMember(asset)}
                    >
                      <UserPlus strokeWidth={1.5} aria-hidden="true" />
                      Cast member
                    </button>
                  ) : null}
                  <button
                    ref={deleteButton}
                    type="button"
                    className="cw-btn cw-btn--danger cw-btn--sm"
                    onClick={() => setConfirm(asset)}
                    disabled={deleting !== null}
                  >
                    <Trash2 strokeWidth={1.5} aria-hidden="true" />
                    {deleting === null ? 'Delete' : deleting === asset.sha256 ? 'Deleting' : 'Another deletion running'}
                  </button>
                </div>
                <CastReferenceActions asset={asset} cast={castMembers} onChanged={castList.reload} />
                {factors.length > 0 && (asset.media_type.startsWith('image/') || asset.media_type.startsWith('video/')) ? (
                  <UpscaleAction asset={asset} factors={factors} />
                ) : null}
                <ProvenancePanel provenance={asset.provenance} deletedParents={deletedParents}>
                  <div className="prov__asset">
                    <Hash value={asset.sha256} label="Copy asset hash" />
                    <DataClassTag value={asset.data_class} />
                  </div>
                </ProvenancePanel>
              </div>
            ) : linkLoading !== null && linkLoading === selected ? (
              <p className="cw-muted">Loading the linked asset</p>
            ) : (
              <p className="cw-muted">Select an asset to see its provenance.</p>
            )}
          </aside>
        </div>
      ) : null}

      <MediaLightbox
        asset={asset && asset.sha256 === enlarged && asset.sha256 !== deleting ? asset : null}
        onClose={() => setEnlarged(null)}
      />

      {confirm ? (
        <ConfirmDialog
          title={`Delete this ${kind(confirm)}?`}
          confirmLabel={`Delete ${kind(confirm)}`}
          onConfirm={() => remove(confirm)}
          onCancel={() => setConfirm(null)}
        >
          <p>Its file ({formatBytes(confirm.size_bytes)}) is deleted from the disk and cannot be restored.</p>
          <p>
            Jobs that made or used it keep their history but no longer list it as an output. Assets made from it keep their provenance; the
            Library marks it there as deleted.
          </p>
        </ConfirmDialog>
      ) : null}
    </div>
  );
}
