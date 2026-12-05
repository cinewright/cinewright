// A side-by-side check for a cast entry's photos (#14, #15): a person judges likeness by eye, so a candidate shows large
// next to the cover, or next to all reference photos at once, both whole. The arrow keys page through the candidates;
// Enter keeps the one shown, Delete drops it, and either moves on. A film strip shows every photo with its state.

import { ChevronLeft, ChevronRight, Check, LayoutGrid, Square, X } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';

import { assetContentUrl } from '../api/client';
import { likenessDigit } from '../lib/useLikeness';

export type PhotoState = 'chosen' | 'dropped' | 'open';

const STATE_WORDS: Record<PhotoState, string> = { chosen: 'Reference', dropped: 'Dropped', open: 'Not decided' };

export interface CastCompareProps {
  /** The name of the entry, for labels. */
  name: string;
  /** The photos to page through, in order. */
  items: readonly string[];
  /** The photos to compare with: the reference photos, the cover first. */
  anchors: readonly string[];
  /** Where to start. */
  start: string;
  state: (sha256: string) => PhotoState;
  /** Keep (true) or drop (false) a photo; the view moves on by itself. */
  onDecide: (sha256: string, keep: boolean) => void;
  /** Whether a photo may be dropped (an entry keeps at least one photo). */
  canDrop?: (sha256: string) => boolean;
  /** A line under the photos, such as how many are chosen. */
  summary: string;
  busy?: boolean;
  /** The likeness score of a photo from 0 to 1, when the local model rated it: a hint beside the eye's judgment. */
  score?: (sha256: string) => number | undefined;
  onClose: () => void;
}

export function CastCompare({ name, items, anchors, start, state, onDecide, canDrop, summary, busy = false, score, onClose }: CastCompareProps) {
  const ref = useRef<HTMLDialogElement>(null);
  const [index, setIndex] = useState(() => Math.max(0, items.indexOf(start)));
  const [mode, setMode] = useState<'cover' | 'all'>('cover');
  const [anchor, setAnchor] = useState(0);
  const current = items[Math.min(index, items.length - 1)];

  useEffect(() => {
    const dialog = ref.current;
    if (dialog && !dialog.open) dialog.showModal();
    dialog?.focus(); // not the first button: Enter keeps the photo shown from the start
  }, []);

  // A photo is not compared with itself: with the cover shown, the next reference stands in.
  const others = anchors.filter((sha256) => sha256 !== current);
  const compareWith = others[Math.min(anchor, others.length - 1)] ?? null;
  const go = (step: number) => setIndex((value) => Math.min(items.length - 1, Math.max(0, value + step)));
  const decide = (keep: boolean) => {
    if (!current || busy) return;
    if (!keep && canDrop && !canDrop(current)) return;
    onDecide(current, keep);
    go(1);
  };

  const onKey = (event: React.KeyboardEvent) => {
    // The action buttons do what they say on Enter and Space; elsewhere (the photos, the film strip, the switch) Enter keeps.
    if (event.target instanceof HTMLElement && event.target.closest('[data-own-keys]')) return;
    if (event.key === 'ArrowRight') go(1);
    else if (event.key === 'ArrowLeft') go(-1);
    else if (event.key === 'Enter') decide(true);
    else if (event.key === 'Delete' || event.key === 'Backspace') decide(false);
    else return;
    event.preventDefault();
  };

  if (!current) return null;
  const currentState = state(current);
  const droppable = !canDrop || canDrop(current);
  return (
    <dialog ref={ref} tabIndex={-1} className="compare" aria-label={`Compare photos of ${name}`} onClose={onClose} onKeyDown={onKey}>
      <div className="compare__bar">
        <nav className="seg" aria-label="Compare with">
          <button type="button" aria-pressed={mode === 'cover'} onClick={() => setMode('cover')}>
            <Square strokeWidth={1.5} aria-hidden="true" />
            One reference
          </button>
          <button type="button" aria-pressed={mode === 'all'} onClick={() => setMode('all')}>
            <LayoutGrid strokeWidth={1.5} aria-hidden="true" />
            All references
          </button>
        </nav>
        <span className="text-caption cw-muted">← → page · Enter keep · Delete drop · Esc close</span>
        <button type="button" className="cw-btn cw-btn--ghost cw-btn--sm" aria-label="Close" data-own-keys onClick={() => ref.current?.close()}>
          <X strokeWidth={1.5} aria-hidden="true" />
        </button>
      </div>

      <div className="compare__panes">
        <figure className="compare__pane">
          <figcaption className="text-label">{mode === 'cover' ? (compareWith === anchors[0] ? 'Cover' : 'Reference') : `All references of ${name}`}</figcaption>
          {others.length === 0 ? (
            <p className="cw-muted">No other reference photo to compare with yet.</p>
          ) : mode === 'cover' ? (
            <img className="compare__image" src={assetContentUrl(compareWith ?? '')} alt={`Reference ${(compareWith ?? '').slice(0, 8)}`} />
          ) : (
            <ul className="compare__anchors" aria-label="References">
              {others.map((sha256, position) => (
                <li key={sha256}>
                  <button
                    type="button"
                    aria-label={`Compare with reference ${sha256.slice(0, 8)}`}
                    onClick={() => {
                      setAnchor(position);
                      setMode('cover');
                    }}
                  >
                    <img src={assetContentUrl(sha256)} alt="" />
                  </button>
                </li>
              ))}
            </ul>
          )}
        </figure>
        <figure className="compare__pane">
          <figcaption className="text-label">
            {index + 1} of {items.length} · {STATE_WORDS[currentState]}
            {score?.(current) !== undefined ? ` · likeness ${likenessDigit(score(current) ?? 0)} of 9` : ''}
          </figcaption>
          <img className="compare__image" src={assetContentUrl(current)} alt={`Candidate ${current.slice(0, 8)}`} />
        </figure>
      </div>

      <div className="compare__actions" data-own-keys>
        <button type="button" className="cw-btn cw-btn--ghost" aria-label="Previous photo" disabled={index === 0} onClick={() => go(-1)}>
          <ChevronLeft strokeWidth={1.5} aria-hidden="true" />
        </button>
        <button type="button" className="cw-btn cw-btn--secondary" disabled={busy || !droppable} title={droppable ? undefined : 'An entry keeps at least one photo'} onClick={() => decide(false)}>
          <X strokeWidth={1.5} aria-hidden="true" />
          {currentState === 'chosen' ? 'Remove' : 'Drop'}
        </button>
        <button type="button" className="cw-btn cw-btn--primary" disabled={busy} onClick={() => decide(true)}>
          <Check strokeWidth={1.5} aria-hidden="true" />
          {currentState === 'chosen' ? 'Keep' : 'Use as reference'}
        </button>
        <button type="button" className="cw-btn cw-btn--ghost" aria-label="Next photo" disabled={index >= items.length - 1} onClick={() => go(1)}>
          <ChevronRight strokeWidth={1.5} aria-hidden="true" />
        </button>
        <span className="text-caption" role="status">
          {summary}
        </span>
      </div>

      <ol className="compare__strip" aria-label="All photos">
        {items.map((sha256, position) => (
          <li key={sha256} className={`compare__thumb compare__thumb--${state(sha256)}`}>
            <button type="button" aria-current={position === index ? 'true' : undefined} aria-label={`Photo ${position + 1}: ${STATE_WORDS[state(sha256)]}`} onClick={() => setIndex(position)}>
              <img src={assetContentUrl(sha256)} alt="" />
            </button>
          </li>
        ))}
      </ol>
    </dialog>
  );
}

export type GridSize = 'small' | 'medium' | 'large';
const SIZES: readonly { id: GridSize; label: string }[] = [
  { id: 'small', label: 'S' },
  { id: 'medium', label: 'M' },
  { id: 'large', label: 'L' },
];
const SIZE_KEY = 'cinewright.castGridSize';

/** The photo grid's size, kept across visits. */
export function useGridSize(): [GridSize, (size: GridSize) => void] {
  const [size, setSize] = useState<GridSize>(() => {
    try {
      const stored = window.localStorage.getItem(SIZE_KEY);
      return SIZES.some((item) => item.id === stored) ? (stored as GridSize) : 'medium';
    } catch {
      return 'medium';
    }
  });
  const choose = (next: GridSize) => {
    setSize(next);
    try {
      window.localStorage.setItem(SIZE_KEY, next);
    } catch {
      // Storage off: the size lasts as long as the page.
    }
  };
  return [size, choose];
}

export function GridSizeControl({ size, onChange }: { size: GridSize; onChange: (size: GridSize) => void }) {
  return (
    <nav className="seg" aria-label="Photo size">
      {SIZES.map((item) => (
        <button key={item.id} type="button" aria-pressed={size === item.id} aria-label={`${item.id} photos`} onClick={() => onChange(item.id)}>
          {item.label}
        </button>
      ))}
    </nav>
  );
}
