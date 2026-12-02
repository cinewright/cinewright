// Hash routing (#/queue, #/library/<sha256>, #/create/video), so the core needs no history fallback to serve the UI.

import { useEffect, useState } from 'react';

/** The route's path segments: `#/library/<sha256>` gives `['library', '<sha256>']`. */
export function hashSegments(hash: string = window.location.hash): string[] {
  const path = hash.replace(/^#\/?/, '').split('?')[0] ?? '';
  return path.split('/');
}

/**
 * Replace the current hash without a new history entry, and tell the hash listeners (`replaceState` fires no
 * `hashchange`). For a selection within a view, so a link to the previous hash changes the hash again when followed.
 */
export function replaceHash(hash: string): void {
  if (window.location.hash === hash) return;
  const oldURL = window.location.href;
  window.history.replaceState(window.history.state, '', hash);
  window.dispatchEvent(new HashChangeEvent('hashchange', { oldURL, newURL: window.location.href }));
}

/** The route's path segments, updated on every hash change: a view stays mounted while only its sub-path changes. */
export function useHashSegments(): string[] {
  const [segments, setSegments] = useState(() => hashSegments());
  useEffect(() => {
    const onChange = () => setSegments(hashSegments());
    window.addEventListener('hashchange', onChange);
    return () => window.removeEventListener('hashchange', onChange);
  }, []);
  return segments;
}

/**
 * Routes of the eleven-item navigation before the content-first shell (#143) and where they live now. A redirect keeps
 * the rest of the path and the query, so `#/generate?remix=<sha256>` arrives as `#/create/video?remix=<sha256>`.
 */
const MOVED: Readonly<Record<string, string>> = {
  generate: 'create/video',
  setup: 'system/setup',
  models: 'system/models',
  hosts: 'system/hosts',
  settings: 'system/settings',
  recipes: 'presets',
};

/** The hash an old route moved to, or null for a current one. */
export function movedHash(hash: string = window.location.hash): string | null {
  const [path = '', query] = hash.replace(/^#\/?/, '').split('?');
  const [first = '', ...rest] = path.split('/');
  const target = MOVED[first];
  if (target === undefined) return null;
  const tail = rest.filter(Boolean).join('/');
  return `#/${target}${tail ? `/${tail}` : ''}${query !== undefined ? `?${query}` : ''}`;
}

/** The query of the current hash route (`#/library?q=harbour`). */
export function hashQuery(hash: string = window.location.hash): URLSearchParams {
  return new URLSearchParams(hash.split('?')[1] ?? '');
}
