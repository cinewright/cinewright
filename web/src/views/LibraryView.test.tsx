import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi, type MockInstance } from 'vitest';

import type { Asset } from '../api/client';
import { EventsProvider } from '../api/events';
import { formatTimestamp, shortHash } from '../lib/format';
import { callSummary, ProblemAnswer, StatusAnswer, stubApi, type ApiCall, type Routes } from '../test/api';
import { stubClipboard } from '../test/clipboard';
import { stubEventSource } from '../test/events';
import { LibraryView } from './LibraryView';

const NEW_SHA = '1'.repeat(64);
const OLD_SHA = '2'.repeat(64);
const LINKED_SHA = '3'.repeat(64);
const DERIVED_SHA = '5'.repeat(64);
const GONE_SHA = '6'.repeat(64);

function asset(sha256: string, createdAt: string, params: Asset['provenance']['params'] = null): Asset {
  return {
    sha256,
    media_type: 'video/mp4',
    size_bytes: 4 * 1024 ** 2,
    data_class: 'private',
    job_id: 'job-1',
    created_at: createdAt,
    favourite: false,
    poster: false,
    provenance: {
      schema: 'cinewright.provenance/1',
      asset: { sha256, media_type: 'video/mp4', size_bytes: 4 * 1024 ** 2 },
      model: { id: 'ltx-2.3-distilled-22b', name: 'LTX-2 2.3 Distilled 22B', quant: 'int8', engine: 'wan2gp', engine_version: '38758d3' },
      prompt: 'Harbour at night',
      seed: 2814033,
      params,
      created_at: createdAt,
      job_id: 'job-1',
    },
  };
}

// An identical output keeps its first, older record, so the job's asset is not on the first page.
const LINKED = asset(LINKED_SHA, '2026-11-01T08:00:00Z', {
  resolution: '1280x704',
  frames: 241,
  fps: 24,
  steps: 8,
});
const FIRST_PAGE = [asset(NEW_SHA, '2026-11-25T12:00:00Z'), asset(OLD_SHA, '2026-11-24T12:00:00Z')];

function renderAt(hash: string, routes: Routes = {}): ApiCall[] {
  window.location.hash = hash;
  stubEventSource();
  const calls = stubApi({
    'GET /api/v1/assets': () => ({ items: FIRST_PAGE, next_cursor: 'page-2' }),
    [`GET /api/v1/assets/${LINKED_SHA}`]: () => LINKED,
    ...routes,
  });
  render(
    <EventsProvider>
      <LibraryView />
    </EventsProvider>,
  );
  return calls;
}

/** The value of `term` in the provenance panel of the selected asset; shortened values with copy buttons joined by " · ". */
function provenance(term: string): string | null {
  const detail = screen.getByRole('complementary', { name: 'Selected asset' });
  const value = within(detail).getByText(term, { selector: 'dt' }).nextElementSibling;
  const copied = value ? [...value.querySelectorAll('.copy-value__text')] : [];
  if (copied.length > 0) return copied.map((element) => element.textContent).join(' · ');
  return value?.textContent ?? null;
}

/** The Library's own live region (each copy button has one of its own). */
function libraryStatus(): HTMLElement {
  const element = document.querySelector<HTMLElement>('p.sr-only[role="status"]');
  if (!element) throw new Error('The Library has no live region');
  return element;
}

/** The asset card that shows `timestamp` (the provenance panel may show it too). */
/** The card of the asset created at `created`, found by the time it shows. */
function card(created: string): HTMLElement {
  const timestamp = formatTimestamp(created);
  const button = screen.getAllByRole('button').find((element) => element.classList.contains('asset') && element.textContent?.includes(timestamp));
  if (!button) throw new Error(`No asset card shows ${timestamp}`);
  return button;
}

/** The timestamps of the pressed asset cards. */
function pressedTimestamps(): string[] {
  return screen.queryAllByRole('button', { pressed: true }).map((button) => button.querySelector('.cw-mono')?.textContent ?? '');
}

/** An image made from `parents`. */
function derived(parents: string[]): Asset {
  const base = asset(DERIVED_SHA, '2026-11-26T09:00:00Z');
  const image = { sha256: DERIVED_SHA, media_type: 'image/png', size_bytes: 2048 };
  return { ...base, ...image, provenance: { ...base.provenance, asset: image, parents: parents.map((sha256) => ({ sha256, role: 'start' as const })) } };
}

/** The paths of the asset requests, without the capabilities the Upscale action reads. */
const assetPaths = (calls: ApiCall[]) => calls.map((call) => call.path).filter((path) => path.startsWith('/api/v1/assets'));
const deletes = (calls: ApiCall[]) => calls.filter((call) => call.method === 'DELETE').map(callSummary);

let load: MockInstance<() => void>;
let pause: MockInstance<() => void>;

beforeAll(() => {
  // jsdom has no modal dialogs.
  HTMLDialogElement.prototype.showModal = function showModal(this: HTMLDialogElement) {
    this.setAttribute('open', '');
  };
  HTMLDialogElement.prototype.close = function close(this: HTMLDialogElement) {
    this.removeAttribute('open');
    this.dispatchEvent(new Event('close'));
  };
  // jsdom loads no media; a player that is removed calls load() to stop its download, also at each test's cleanup.
  load = vi.spyOn(HTMLMediaElement.prototype, 'load').mockImplementation(() => undefined);
  pause = vi.spyOn(HTMLMediaElement.prototype, 'pause').mockImplementation(() => undefined);
});

beforeEach(() => {
  load.mockClear();
});

afterEach(() => {
  window.location.hash = '';
});

describe('LibraryView', () => {
  it('opens a linked asset that is not on the first page, with its provenance parameters', async () => {
    const calls = renderAt(`#/library/${LINKED_SHA}`);

    await waitFor(() => expect(provenance('Parameters')).toBe('1280x704 · 241 frames · 24 fps · 8 steps'));
    expect(provenance('Seed')).toBe('2814033');
    expect(calls.filter((call) => call.path === `/api/v1/assets/${LINKED_SHA}`)).toHaveLength(1);
    // The list's first page came first; the asset was then loaded by itself.
    expect(calls.findIndex((call) => call.path === '/api/v1/assets')).toBeLessThan(calls.findIndex((call) => call.path === `/api/v1/assets/${LINKED_SHA}`));
    const pressed = screen.getAllByRole('button', { pressed: true });
    expect(pressed).toHaveLength(1);
    expect(within(pressed[0] as HTMLElement).getByText('2026-11-01 08:00')).toBeTruthy();
  });

  it('searches by prompt, filters favourites, marks a favourite and shows a video by its poster frame', async () => {
    const withPoster = { ...asset(NEW_SHA, '2026-11-25T12:00:00Z'), poster: true };
    let recorded: ApiCall[] = [];
    const lastList = () => recorded.filter((call) => call.path === '/api/v1/assets').at(-1);
    const calls = renderAt('#/library', {
      'GET /api/v1/assets': () =>
        lastList()?.query?.q === 'harbour'
          ? { items: [withPoster], next_cursor: null, totals: { count: 2, size_bytes: 8 * 1024 ** 2 } }
          : { items: [withPoster, asset(OLD_SHA, '2026-11-24T12:00:00Z')], next_cursor: null, totals: { count: 2, size_bytes: 8 * 1024 ** 2 } },
      [`PATCH /api/v1/assets/${NEW_SHA}`]: (body) => ({ ...withPoster, ...(body as object) }),
    });
    recorded = calls;
    expect(await screen.findByText('2 items · 8.0 MB')).toBeTruthy();
    // The grid shows the poster frame, not the clip.
    const poster = await screen.findByRole('img', { name: `video/mp4 ${NEW_SHA.slice(0, 8)}` });
    expect(poster.getAttribute('src')).toBe(`/api/v1/assets/${NEW_SHA}/poster`);

    fireEvent.change(screen.getByRole('searchbox', { name: 'Search by prompt' }), { target: { value: 'harbour' } });
    await waitFor(() => expect(calls.some((call) => call.path === '/api/v1/assets' && call.query?.q === 'harbour')).toBe(true));
    await waitFor(() => expect(screen.getAllByRole('button', { pressed: false }).filter((b) => b.classList.contains('asset'))).toHaveLength(1));

    fireEvent.click(screen.getByRole('checkbox', { name: 'Favourites' }));
    await waitFor(() => expect(calls.some((call) => call.path === '/api/v1/assets' && call.query?.favourite === 'true')).toBe(true));

    fireEvent.click(screen.getAllByRole('button').find((b) => b.classList.contains('asset')) as HTMLElement);
    fireEvent.click(await screen.findByRole('button', { name: 'Favourite', pressed: false }));
    await waitFor(() => expect(calls.some((call) => call.method === 'PATCH' && (call.body as { favourite?: boolean }).favourite === true)).toBe(true));
    expect(await screen.findByRole('button', { name: 'Favourite', pressed: true })).toBeTruthy();
  });

  it('offers Extend for a clip, which opens Create with the clip as the start', async () => {
    renderAt(`#/library/${LINKED_SHA}`);
    const detail = await screen.findByRole('complementary', { name: 'Selected asset' });
    const extend = await within(detail).findByRole('link', { name: 'Extend' });
    expect(extend.getAttribute('href')).toBe(`#/create/video?extend=${LINKED_SHA}`);
    expect(within(detail).queryByRole('link', { name: 'Animate' })).toBeNull();
  });

  it('opens filtered to a cast member from its link and names it in the cast filter', async () => {
    const ROOK = 'a'.repeat(32);
    const calls = renderAt(`#/library?cast=${ROOK}`, {
      'GET /api/v1/assets': () => ({ items: [], next_cursor: null, totals: { count: 2, size_bytes: 8 } }),
      'GET /api/v1/cast': () => ({ items: [{ id: ROOK, name: 'Rook', kind: 'fictional', data_class: 'private', references: [], shots: 0 }] }),
    });
    expect(await screen.findByText('Nothing matches')).toBeTruthy();
    expect(calls.filter((call) => call.path === '/api/v1/assets').every((call) => call.query.cast === ROOK)).toBe(true);
    const select = await screen.findByRole('combobox', { name: 'Cast member' });
    await waitFor(() => expect((select as HTMLSelectElement).selectedOptions[0]?.textContent).toBe('Rook'));
    fireEvent.change(select, { target: { value: '' } });
    await waitFor(() => expect(calls.some((call) => call.path === '/api/v1/assets' && call.query.cast === undefined)).toBe(true));
  });

  it('badges cast images and takes a shot over as a reference photo', async () => {
    const ROOK = 'a'.repeat(32);
    const REF = '7'.repeat(64);
    const SHOT = '8'.repeat(64);
    const image = (sha256: string, cast: boolean): Asset => {
      const base = asset(sha256, '2026-11-25T12:00:00Z');
      return {
        ...base,
        media_type: 'image/png',
        provenance: { ...base.provenance, asset: { ...base.provenance.asset, media_type: 'image/png' }, cast: cast ? [{ id: ROOK, name: 'Rook', kind: 'fictional', version: 1 }] : null },
      } as Asset;
    };
    let patched: unknown;
    let references = [REF];
    renderAt(`#/library/${SHOT}`, {
      'GET /api/v1/assets': () => ({ items: [image(REF, false), image(SHOT, true)], next_cursor: null }),
      [`GET /api/v1/assets/${SHOT}`]: () => image(SHOT, true),
      'GET /api/v1/cast': () => ({ items: [{ id: ROOK, name: 'Rook', kind: 'fictional', data_class: 'private', references, shots: 1, version: 1 }] }),
      [`PATCH /api/v1/cast/${ROOK}`]: (body) => {
        patched = body;
        references = (body as { references: string[] }).references;
        return { id: ROOK, name: 'Rook', references };
      },
    });
    expect(await screen.findByText('Reference')).toBeTruthy();
    expect(screen.getByText('Shot').getAttribute('title')).toBe('Made with Rook');
    const detail = await screen.findByRole('complementary', { name: 'Selected asset' });
    fireEvent.click(await within(detail).findByRole('button', { name: 'Use as reference of Rook' }));
    await waitFor(() => expect(patched).toEqual({ references: [REF, SHOT] }));
    expect(await within(detail).findByRole('button', { name: "Remove from Rook's references" })).toBeTruthy();
  });

  it('starts a cast member from a clip with the time its player shows', async () => {
    renderAt(`#/library/${LINKED_SHA}`);
    const detail = await screen.findByRole('complementary', { name: 'Selected asset' });
    const button = await within(detail).findByRole('button', { name: 'Cast member' });
    const player = detail.querySelector('video') as HTMLVideoElement;
    const pause = vi.spyOn(player, 'pause').mockImplementation(() => undefined);
    Object.defineProperty(player, 'currentTime', { configurable: true, value: 3.456 });
    fireEvent.click(button);
    expect(pause).toHaveBeenCalled();
    expect(window.location.hash).toBe(`#/cast?from=${LINKED_SHA}&t=3.46`);
  });

  it("copies the selected asset's full hash with the icon beside it", async () => {
    const writes = stubClipboard();
    renderAt(`#/library/${LINKED_SHA}`);

    const detail = await screen.findByRole('complementary', { name: 'Selected asset' });
    const button = await within(detail).findByRole('button', { name: 'Copy asset hash' });
    expect(button.textContent).toBe(''); // the icon replaced the "Copy hash" text
    await act(async () => {
      fireEvent.click(button);
    });
    expect(writes).toEqual([LINKED_SHA]);
  });

  it('selects a linked asset from the first page without loading it again', async () => {
    const calls = renderAt(`#/library/${OLD_SHA}`);

    await waitFor(() => expect(screen.getAllByRole('button', { pressed: true })).toHaveLength(1));
    expect(within(screen.getByRole('button', { pressed: true })).getByText('2026-11-24 12:00')).toBeTruthy();
    // Earlier records have no parameters.
    expect(provenance('Parameters')).toBe('–');
    expect(assetPaths(calls)).toStrictEqual(['/api/v1/assets']);
  });

  it('builds no request from a link that is not an asset id', async () => {
    const calls = renderAt(`#/library/${'A'.repeat(64)}`);

    expect((await screen.findByRole('alert')).textContent).toContain('The link names no asset; an asset id is 64 lowercase hex characters.');
    await screen.findByText('Select an asset to see its provenance.');
    expect(assetPaths(calls)).toStrictEqual(['/api/v1/assets']);
  });

  it('says so when the linked asset does not exist', async () => {
    renderAt(`#/library/${'4'.repeat(64)}`);

    const alert = await screen.findByRole('alert');
    expect(within(alert).getByText('Could not open the linked asset')).toBeTruthy();
    expect(screen.queryAllByRole('button', { pressed: true })).toHaveLength(0);
  });

  it('keeps the hash in step with a card click, which clears the banner of a link that failed', async () => {
    const missing = '4'.repeat(64);
    const calls = renderAt(`#/library/${missing}`);
    await screen.findByRole('alert');

    fireEvent.click(card('2026-11-24T12:00:00Z'));
    await waitFor(() => expect(provenance('Seed')).toBe('2814033'));
    expect(window.location.hash).toBe(`#/library/${OLD_SHA}`);
    expect(screen.queryByRole('alert')).toBeNull();
    expect(pressedTimestamps()).toStrictEqual(['2026-11-24 12:00']);

    // Following the failed link again loads the asset again and says so again.
    window.location.hash = `#/library/${missing}`;
    expect(within(await screen.findByRole('alert')).getByText('Could not open the linked asset')).toBeTruthy();
    expect(calls.filter((call) => call.path === `/api/v1/assets/${missing}`)).toHaveLength(2);
    expect(screen.queryAllByRole('button', { pressed: true })).toHaveLength(0);
  });

  it('drops the banner of a link that failed once its asset arrives with the next page', async () => {
    let pages = 0;
    const calls = renderAt(`#/library/${LINKED_SHA}`, {
      'GET /api/v1/assets': () => (pages++ === 0 ? { items: FIRST_PAGE, next_cursor: 'page-2' } : { items: [LINKED], next_cursor: null }),
      [`GET /api/v1/assets/${LINKED_SHA}`]: () => new StatusAnswer(503),
    });
    expect(within(await screen.findByRole('alert')).getByText('Could not open the linked asset')).toBeTruthy();

    fireEvent.click(screen.getByRole('button', { name: 'Load more assets' }));
    await waitFor(() => expect(provenance('Parameters')).toBe('1280x704 · 241 frames · 24 fps · 8 steps'));
    expect(screen.queryByRole('alert')).toBeNull();
    expect(pressedTimestamps()).toStrictEqual(['2026-11-01 08:00']);

    // Selecting it anew neither loads it again nor brings the banner back.
    fireEvent.click(card('2026-11-01T08:00:00Z'));
    await screen.findByText('Select an asset to see its provenance.');
    fireEvent.click(card('2026-11-01T08:00:00Z'));
    await waitFor(() => expect(provenance('Parameters')).toBe('1280x704 · 241 frames · 24 fps · 8 steps'));
    expect(screen.queryByRole('alert')).toBeNull();
    expect(calls.filter((call) => call.path === `/api/v1/assets/${LINKED_SHA}`)).toHaveLength(1);
  });

  it('clears the banner of a link that is not an asset id when a card is selected', async () => {
    renderAt('#/library/not-an-asset');
    await screen.findByRole('alert');

    fireEvent.click(card('2026-11-25T12:00:00Z'));
    await waitFor(() => expect(screen.queryByRole('alert')).toBeNull());
    expect(window.location.hash).toBe(`#/library/${NEW_SHA}`);
    expect(pressedTimestamps()).toStrictEqual(['2026-11-25 12:00']);
  });

  it('selects the linked asset again when its link is followed after another card was selected', async () => {
    const calls = renderAt(`#/library/${LINKED_SHA}`);
    await waitFor(() => expect(provenance('Parameters')).toBe('1280x704 · 241 frames · 24 fps · 8 steps'));
    const historyLength = window.history.length;

    fireEvent.click(card('2026-11-25T12:00:00Z'));
    await waitFor(() => expect(pressedTimestamps()).toStrictEqual(['2026-11-25 12:00']));
    expect(window.location.hash).toBe(`#/library/${NEW_SHA}`);
    expect(provenance('Parameters')).toBe('–');
    expect(window.history.length).toBe(historyLength); // a selection replaces the entry, it adds none

    // "Open in Library" in the Generate view links to the job's output.
    window.location.hash = `#/library/${LINKED_SHA}`;
    await waitFor(() => expect(pressedTimestamps()).toStrictEqual(['2026-11-01 08:00']));
    expect(provenance('Parameters')).toBe('1280x704 · 241 frames · 24 fps · 8 steps');
    // It is in the list by now, so it is not loaded again.
    expect(calls.filter((call) => call.path === `/api/v1/assets/${LINKED_SHA}`)).toHaveLength(1);

    // Clicking the selected card selects none.
    fireEvent.click(card('2026-11-01T08:00:00Z'));
    await screen.findByText('Select an asset to see its provenance.');
    expect(window.location.hash).toBe('#/library');
    expect(screen.queryAllByRole('button', { pressed: true })).toHaveLength(0);
  });

  it('deletes the selected asset only after confirmation, then clears the selection and the address', async () => {
    const calls = renderAt(`#/library/${OLD_SHA}`, { [`DELETE /api/v1/assets/${OLD_SHA}`]: () => new StatusAnswer(204) });
    await waitFor(() => expect(pressedTimestamps()).toStrictEqual(['2026-11-24 12:00']));

    fireEvent.click(screen.getByRole('button', { name: 'Delete' }));
    let dialog = screen.getByRole('dialog', { name: 'Delete this clip?' });
    expect(dialog.textContent).toContain('Its file (4.0 MB) is deleted from the disk and cannot be restored.');
    expect(dialog.textContent).toContain('Jobs that made or used it keep their history but no longer list it as an output.');
    expect(dialog.textContent).toContain('Assets made from it keep their provenance; the Library marks it there as deleted.');
    fireEvent.click(within(dialog).getByRole('button', { name: 'Cancel' }));
    expect(screen.queryByRole('dialog')).toBeNull();
    expect(deletes(calls)).toHaveLength(0);
    expect(pressedTimestamps()).toStrictEqual(['2026-11-24 12:00']);
    expect(window.location.hash).toBe(`#/library/${OLD_SHA}`);
    expect(load).not.toHaveBeenCalled();

    // The browser returns focus to the button that opened the dialog; jsdom's stand-in dialog does not, so it starts there.
    screen.getByRole('button', { name: 'Delete' }).focus();
    fireEvent.click(screen.getByRole('button', { name: 'Delete' }));
    dialog = screen.getByRole('dialog', { name: 'Delete this clip?' });
    fireEvent.click(within(dialog).getByRole('button', { name: 'Delete clip' }));

    await screen.findByText('Select an asset to see its provenance.');
    // Focus moves from the Delete button, which is gone, to the card next to the deleted one.
    await waitFor(() => expect(document.activeElement).toBe(card('2026-11-25T12:00:00Z')));
    expect(deletes(calls)).toStrictEqual([{ method: 'DELETE', path: `/api/v1/assets/${OLD_SHA}`, query: {}, body: undefined }]);
    expect(() => card('2026-11-24T12:00:00Z')).toThrow();
    expect(() => card('2026-11-25T12:00:00Z')).not.toThrow();
    expect(screen.queryAllByRole('button', { pressed: true })).toHaveLength(0);
    expect(window.location.hash).toBe('#/library');
    expect(libraryStatus().textContent).toBe('The clip was deleted.');
    expect(screen.queryByRole('alert')).toBeNull();
    // Both players of the clip, the card's and the panel's, dropped their source, which stops their downloads.
    expect(load).toHaveBeenCalledTimes(2);
    expect(load.mock.contexts.every((element) => element instanceof HTMLVideoElement && !element.hasAttribute('src'))).toBe(true);
  });

  it('shows why an asset in use was not deleted next to Delete, keeps it, and returns focus to Delete', async () => {
    const detail = `This asset is an input of job ${'a'.repeat(32)}, which is still queued, so it was not deleted. Delete it once that job has ended.`;
    let answer: ((value: unknown) => void) | undefined;
    const calls = renderAt(`#/library/${NEW_SHA}`, { [`DELETE /api/v1/assets/${NEW_SHA}`]: () => new Promise((resolve) => (answer = resolve)) });
    await waitFor(() => expect(pressedTimestamps()).toStrictEqual(['2026-11-25 12:00']));

    fireEvent.click(screen.getByRole('button', { name: 'Delete' }));
    fireEvent.click(within(screen.getByRole('dialog', { name: 'Delete this clip?' })).getByRole('button', { name: 'Delete clip' }));
    expect((screen.getByRole('button', { name: 'Deleting' }) as HTMLButtonElement).disabled).toBe(true);
    // Focus is on the page itself, as a browser takes it off a button that becomes disabled (jsdom keeps it there).
    expect(document.activeElement).toBe(document.body);
    act(() => answer?.(new ProblemAnswer(409, 'Conflict', detail)));

    const alert = await screen.findByRole('alert');
    expect(within(alert).getByText('Could not delete the clip')).toBeTruthy();
    expect(within(alert).getByText(detail)).toBeTruthy();
    const detailPane = screen.getByRole('complementary', { name: 'Selected asset' });
    expect(detailPane.contains(alert)).toBe(true);
    expect(deletes(calls)).toHaveLength(1);
    expect(pressedTimestamps()).toStrictEqual(['2026-11-25 12:00']);
    expect(window.location.hash).toBe(`#/library/${NEW_SHA}`);
    // The players are back and Delete can be tried again; it has focus again.
    await waitFor(() => expect(detailPane.querySelector('video')?.getAttribute('src')).toBe(`/api/v1/assets/${NEW_SHA}/content`));
    expect((screen.getByRole('button', { name: 'Delete' }) as HTMLButtonElement).disabled).toBe(false);
    await waitFor(() => expect(document.activeElement).toBe(screen.getByRole('button', { name: 'Delete' })));

    // The message concerns that asset: another selection drops it, and it does not come back with the asset.
    fireEvent.click(card('2026-11-24T12:00:00Z'));
    await waitFor(() => expect(pressedTimestamps()).toStrictEqual(['2026-11-24 12:00']));
    expect(screen.queryByRole('alert')).toBeNull();
    fireEvent.click(card('2026-11-25T12:00:00Z'));
    await waitFor(() => expect(pressedTimestamps()).toStrictEqual(['2026-11-25 12:00']));
    expect(screen.queryByRole('alert')).toBeNull();
  });

  it('shows and announces a refusal that arrives after another asset was selected', async () => {
    const detail = `This asset is an input of job ${'a'.repeat(32)}, which is still queued, so it was not deleted. Delete it once that job has ended.`;
    let answer: ((value: unknown) => void) | undefined;
    renderAt(`#/library/${NEW_SHA}`, { [`DELETE /api/v1/assets/${NEW_SHA}`]: () => new Promise((resolve) => (answer = resolve)) });
    await waitFor(() => expect(pressedTimestamps()).toStrictEqual(['2026-11-25 12:00']));

    fireEvent.click(screen.getByRole('button', { name: 'Delete' }));
    fireEvent.click(within(screen.getByRole('dialog', { name: 'Delete this clip?' })).getByRole('button', { name: 'Delete clip' }));
    fireEvent.click(card('2026-11-24T12:00:00Z'));
    await waitFor(() => expect(pressedTimestamps()).toStrictEqual(['2026-11-24 12:00']));
    act(() => answer?.(new ProblemAnswer(409, 'Conflict', detail)));

    const alert = await screen.findByRole('alert');
    expect(within(alert).getByText(`Could not delete the clip sha256:${NEW_SHA.slice(0, 8)}…${NEW_SHA.slice(-8)}`)).toBeTruthy();
    expect(within(alert).getByText(detail)).toBeTruthy();
    expect(screen.getByText('The clip was not deleted.')).toBeTruthy();
    expect(pressedTimestamps()).toStrictEqual(['2026-11-24 12:00']);
  });

  it('takes a delete that finds the asset already gone as done', async () => {
    const calls = renderAt(`#/library/${OLD_SHA}`, {
      [`DELETE /api/v1/assets/${OLD_SHA}`]: () => new ProblemAnswer(404, 'Not Found', `Asset ${OLD_SHA} does not exist.`),
    });
    await waitFor(() => expect(pressedTimestamps()).toStrictEqual(['2026-11-24 12:00']));

    fireEvent.click(screen.getByRole('button', { name: 'Delete' }));
    fireEvent.click(within(screen.getByRole('dialog', { name: 'Delete this clip?' })).getByRole('button', { name: 'Delete clip' }));

    await screen.findByText('Select an asset to see its provenance.');
    expect(deletes(calls)).toHaveLength(1);
    expect(() => card('2026-11-24T12:00:00Z')).toThrow();
    expect(window.location.hash).toBe('#/library');
    expect(libraryStatus().textContent).toBe('The clip was deleted.');
    expect(screen.queryByRole('alert')).toBeNull();
  });

  it('deletes an image', async () => {
    const image = derived([]);
    renderAt(`#/library/${DERIVED_SHA}`, {
      'GET /api/v1/assets': () => ({ items: [image, ...FIRST_PAGE], next_cursor: null }),
      [`DELETE /api/v1/assets/${DERIVED_SHA}`]: () => new StatusAnswer(204),
    });
    await waitFor(() => expect(pressedTimestamps()).toStrictEqual(['2026-11-26 09:00']));

    fireEvent.click(screen.getByRole('button', { name: 'Delete' }));
    const dialog = screen.getByRole('dialog', { name: 'Delete this image?' });
    expect(dialog.textContent).toContain('Its file (2.0 KB) is deleted from the disk and cannot be restored.');
    fireEvent.click(within(dialog).getByRole('button', { name: 'Delete image' }));

    await screen.findByText('Select an asset to see its provenance.');
    expect(() => card('2026-11-26T09:00:00Z')).toThrow();
    expect(libraryStatus().textContent).toBe('The image was deleted.');
  });

  it('announces each deletion, and keeps Load more once every loaded asset is deleted', async () => {
    renderAt(`#/library/${OLD_SHA}`, {
      [`DELETE /api/v1/assets/${OLD_SHA}`]: () => new StatusAnswer(204),
      [`DELETE /api/v1/assets/${NEW_SHA}`]: () => new StatusAnswer(204),
    });
    await waitFor(() => expect(pressedTimestamps()).toStrictEqual(['2026-11-24 12:00']));
    const status = libraryStatus();

    fireEvent.click(screen.getByRole('button', { name: 'Delete' }));
    fireEvent.click(within(screen.getByRole('dialog', { name: 'Delete this clip?' })).getByRole('button', { name: 'Delete clip' }));
    await waitFor(() => expect(status.textContent).toBe('The clip was deleted.'));

    // The second clip's deletion says the same words, so the live region is emptied as it starts.
    fireEvent.click(card('2026-11-25T12:00:00Z'));
    await waitFor(() => expect(pressedTimestamps()).toStrictEqual(['2026-11-25 12:00']));
    screen.getByRole('button', { name: 'Delete' }).focus();
    fireEvent.click(screen.getByRole('button', { name: 'Delete' }));
    fireEvent.click(within(screen.getByRole('dialog', { name: 'Delete this clip?' })).getByRole('button', { name: 'Delete clip' }));
    expect(status.textContent).toBe('');
    await waitFor(() => expect(status.textContent).toBe('The clip was deleted.'));

    // No card is left, but the core has more: the way to them stays, and the Library does not claim to be empty.
    expect(screen.getByRole('button', { name: 'Load more assets' })).toBeTruthy();
    expect(screen.queryByText('No assets yet')).toBeNull();
    // With no card left, focus goes to the view's heading.
    await waitFor(() => expect(document.activeElement).toBe(screen.getByRole('heading', { name: 'Library', level: 1 })));
  });

  it('keeps a deleted asset out of a page that was requested before the deletion', async () => {
    let answer: ((value: unknown) => void) | undefined;
    let pages = 0;
    renderAt(`#/library/${OLD_SHA}`, {
      'GET /api/v1/assets': () => (pages++ === 0 ? { items: FIRST_PAGE, next_cursor: 'page-2' } : new Promise((resolve) => (answer = resolve))),
      [`DELETE /api/v1/assets/${OLD_SHA}`]: () => new StatusAnswer(204),
    });
    await waitFor(() => expect(pressedTimestamps()).toStrictEqual(['2026-11-24 12:00']));

    fireEvent.click(screen.getByRole('button', { name: 'Load more assets' }));
    await waitFor(() => expect(pages).toBe(2));
    fireEvent.click(screen.getByRole('button', { name: 'Delete' }));
    fireEvent.click(within(screen.getByRole('dialog', { name: 'Delete this clip?' })).getByRole('button', { name: 'Delete clip' }));
    await screen.findByText('Select an asset to see its provenance.');

    // The core answered the page before the deletion went through.
    act(() => answer?.({ items: [asset(OLD_SHA, '2026-11-24T12:00:00Z'), LINKED], next_cursor: null }));
    await waitFor(() => expect(() => card('2026-11-01T08:00:00Z')).not.toThrow());
    expect(() => card('2026-11-24T12:00:00Z')).toThrow();
  });

  it('shows a deleted asset again when a later page lists it, no longer marked as deleted', async () => {
    let pages = 0;
    renderAt(`#/library/${OLD_SHA}`, {
      'GET /api/v1/assets': () =>
        pages++ === 0 ? { items: [derived([OLD_SHA]), ...FIRST_PAGE], next_cursor: 'page-2' } : { items: [asset(OLD_SHA, '2026-11-24T12:00:00Z')], next_cursor: null },
      [`DELETE /api/v1/assets/${OLD_SHA}`]: () => new StatusAnswer(204),
    });
    await waitFor(() => expect(pressedTimestamps()).toStrictEqual(['2026-11-24 12:00']));
    fireEvent.click(screen.getByRole('button', { name: 'Delete' }));
    fireEvent.click(within(screen.getByRole('dialog', { name: 'Delete this clip?' })).getByRole('button', { name: 'Delete clip' }));
    await screen.findByText('Select an asset to see its provenance.');
    fireEvent.click(card('2026-11-26T09:00:00Z'));
    await waitFor(() => expect(provenance('Made from')).toBe(`${shortHash(OLD_SHA)} (deleted)`));

    // Its bytes were uploaded again, or a job that had uploaded them succeeded.
    fireEvent.click(screen.getByRole('button', { name: 'Load more assets' }));
    await waitFor(() => expect(() => card('2026-11-24T12:00:00Z')).not.toThrow());
    expect(provenance('Made from')).toBe(shortHash(OLD_SHA));
  });

  it('says why Delete is unavailable while another asset is being deleted', async () => {
    let answer: ((value: unknown) => void) | undefined;
    renderAt(`#/library/${OLD_SHA}`, { [`DELETE /api/v1/assets/${OLD_SHA}`]: () => new Promise((resolve) => (answer = resolve)) });
    await waitFor(() => expect(pressedTimestamps()).toStrictEqual(['2026-11-24 12:00']));
    fireEvent.click(screen.getByRole('button', { name: 'Delete' }));
    fireEvent.click(within(screen.getByRole('dialog', { name: 'Delete this clip?' })).getByRole('button', { name: 'Delete clip' }));

    fireEvent.click(card('2026-11-25T12:00:00Z'));
    await waitFor(() => expect(pressedTimestamps()).toStrictEqual(['2026-11-25 12:00']));
    expect((screen.getByRole('button', { name: 'Another deletion running' }) as HTMLButtonElement).disabled).toBe(true);

    act(() => answer?.(new StatusAnswer(204)));
    await waitFor(() => expect((screen.getByRole('button', { name: 'Delete' }) as HTMLButtonElement).disabled).toBe(false));
    expect(() => card('2026-11-24T12:00:00Z')).toThrow();
    expect(pressedTimestamps()).toStrictEqual(['2026-11-25 12:00']); // the selection made meanwhile stays
  });

  it('marks a deleted parent in the provenance and keeps its hash', async () => {
    const image = derived([GONE_SHA, OLD_SHA]);
    const calls = renderAt(`#/library/${DERIVED_SHA}`, {
      'GET /api/v1/assets': () => ({ items: [image, ...FIRST_PAGE], next_cursor: null }),
      [`DELETE /api/v1/assets/${OLD_SHA}`]: () => new StatusAnswer(204),
    });

    // The parent the core no longer has (404) is marked; the one in the list is not looked up.
    await waitFor(() => expect(provenance('Made from')).toBe(`${shortHash(GONE_SHA)} (deleted) · ${shortHash(OLD_SHA)}`));
    const assetReads = calls.filter((call) => call.method === 'GET' && call.path.startsWith('/api/v1/assets'));
    expect(assetReads.map((call) => call.path)).toStrictEqual(['/api/v1/assets', `/api/v1/assets/${GONE_SHA}`]);

    // A parent deleted here is marked without asking the core.
    fireEvent.click(card('2026-11-24T12:00:00Z'));
    await waitFor(() => expect(pressedTimestamps()).toStrictEqual(['2026-11-24 12:00']));
    fireEvent.click(screen.getByRole('button', { name: 'Delete' }));
    fireEvent.click(within(screen.getByRole('dialog', { name: 'Delete this clip?' })).getByRole('button', { name: 'Delete clip' }));
    await screen.findByText('Select an asset to see its provenance.');

    fireEvent.click(card('2026-11-26T09:00:00Z'));
    await waitFor(() => expect(provenance('Made from')).toBe(`${shortHash(GONE_SHA)} (deleted) · ${shortHash(OLD_SHA)} (deleted)`));
    expect(calls.filter((call) => call.path === `/api/v1/assets/${OLD_SHA}` && call.method === 'GET')).toHaveLength(0);
    expect(calls.filter((call) => call.path === `/api/v1/assets/${GONE_SHA}`)).toHaveLength(1);
  });

  it('does not mark a parent as deleted when looking it up fails', async () => {
    const calls = renderAt(`#/library/${DERIVED_SHA}`, {
      'GET /api/v1/assets': () => ({ items: [derived([GONE_SHA])], next_cursor: null }),
      [`GET /api/v1/assets/${GONE_SHA}`]: () => new StatusAnswer(503),
    });

    await waitFor(() => expect(calls.map((call) => call.path)).toContain(`/api/v1/assets/${GONE_SHA}`));
    await new Promise((resolve) => window.setTimeout(resolve, 0)); // the failed lookup has been handled
    expect(provenance('Made from')).toBe(shortHash(GONE_SHA));
    expect(screen.queryByRole('alert')).toBeNull();
  });

  describe('Upscale (#147)', () => {
    const upscaler = (modelId: string, scales: number[]) => ({
      capability: 'upscale',
      model_id: modelId,
      model_name: modelId,
      quant: 'bf16',
      limits: { max_frames: 1, min_fps: 1, max_fps: 1, max_resolution: '7680x4320', resolutions: [], scales },
      status: null,
      hosts: ['local'],
      sound: false,
      end_frame: false,
    });

    it('offers no Upscale action without an upscaler in the registry', async () => {
      renderAt(`#/library/${NEW_SHA}`, { 'GET /api/v1/capabilities': () => ({ items: [] }) });
      await screen.findByRole('button', { name: 'Delete' });
      expect(screen.queryByRole('button', { name: 'Upscale' })).toBeNull();
    });

    it('queues an upscale job with the factor chosen from what the upscalers offer', async () => {
      const calls = renderAt(`#/library/${NEW_SHA}`, {
        'GET /api/v1/capabilities': () => ({ items: [upscaler('seedvr2-3b', [1, 2, 3]), upscaler('relayvsr', [2, 4])] }),
        'POST /api/v1/jobs': () => ({ id: 'job-up' }),
      });

      const select = await screen.findByRole('combobox', { name: 'Upscale factor' });
      expect([...select.querySelectorAll('option')].map((option) => option.textContent)).toStrictEqual(['x2', 'x3', 'x4']);
      expect((select as HTMLSelectElement).value).toBe('2');
      fireEvent.change(select, { target: { value: '4' } });
      fireEvent.click(screen.getByRole('button', { name: 'Upscale' }));

      await screen.findByText(/Upscale x4 queued/);
      expect(calls.filter((call) => call.method === 'POST').map((call) => call.body)).toStrictEqual([
        { capability: 'upscale', prompt: 'Upscale x4', inputs: [{ sha256: NEW_SHA, role: 'start' }], params: { scale: 4 },
          data_class: 'private',
          quality: 'balanced',
          priority: 'interactive',
          count: 1,
          candidates: 1,
          cast_loras: true,
        },
      ]);
    });

    it('shows why the core refused the upscale', async () => {
      renderAt(`#/library/${NEW_SHA}`, {
        'GET /api/v1/capabilities': () => ({ items: [upscaler('seedvr2-3b', [1, 2])] }),
        'POST /api/v1/jobs': () => new ProblemAnswer(422, 'No model can run this job', 'seedvr2-3b is not installed'),
      });

      fireEvent.click(await screen.findByRole('button', { name: 'Upscale' }));
      const alert = await screen.findByRole('alert');
      expect(alert.textContent).toContain('Could not upscale');
    });
  });
});

describe('LibraryView enlarged preview', () => {
  const lightbox = () => screen.queryByRole('dialog', { name: 'Enlarged preview' });

  it('enlarges a clip from the corner button with a player, and closes with the close button', async () => {
    renderAt(`#/library/${NEW_SHA}`);
    await waitFor(() => expect(pressedTimestamps()).toStrictEqual(['2026-11-25 12:00']));
    pause.mockClear();

    // A click on the clip itself is the player's.
    const detail = screen.getByRole('complementary', { name: 'Selected asset' });
    fireEvent.click(detail.querySelector('.asset__frame video') as HTMLElement);
    expect(lightbox()).toBeNull();

    fireEvent.click(within(detail).getByRole('button', { name: 'Enlarge preview' }));
    const dialog = lightbox();
    expect(dialog).not.toBeNull();
    expect(pause).toHaveBeenCalled();
    const video = (dialog as HTMLElement).querySelector('video');
    expect(video?.controls).toBe(true);
    expect(video?.getAttribute('src')).toContain(NEW_SHA);

    fireEvent.click(within(dialog as HTMLElement).getByRole('button', { name: 'Close' }));
    expect(lightbox()).toBeNull();
    expect(document.querySelector('.lightbox video')).toBeNull();
  });

  it('enlarges an image on a click and closes on a click beside it, not on the image', async () => {
    renderAt(`#/library/${DERIVED_SHA}`, {
      'GET /api/v1/assets': () => ({ items: [derived([]), ...FIRST_PAGE], next_cursor: null }),
    });
    await waitFor(() => expect(pressedTimestamps()).toStrictEqual(['2026-11-26 09:00']));

    const detail = screen.getByRole('complementary', { name: 'Selected asset' });
    fireEvent.click(detail.querySelector('.asset__frame img') as HTMLElement);
    const dialog = lightbox() as HTMLElement;
    expect(dialog.querySelector('img')?.getAttribute('src')).toContain(DERIVED_SHA);

    fireEvent.click(dialog.querySelector('img') as HTMLElement);
    expect(lightbox()).not.toBeNull();
    fireEvent.click(dialog);
    expect(lightbox()).toBeNull();
  });

  it('closes with Esc', async () => {
    renderAt(`#/library/${NEW_SHA}`);
    await waitFor(() => expect(pressedTimestamps()).toStrictEqual(['2026-11-25 12:00']));
    fireEvent.click(screen.getByRole('button', { name: 'Enlarge preview' }));
    const dialog = lightbox() as HTMLDialogElement;

    // The browser closes a modal dialog on Esc and fires its close event.
    act(() => dialog.close());
    expect(lightbox()).toBeNull();
  });

  it('offers no enlargement for audio', async () => {
    const base = asset(DERIVED_SHA, '2026-11-26T09:00:00Z');
    const audio = { ...base, media_type: 'audio/wav' };
    renderAt(`#/library/${DERIVED_SHA}`, {
      'GET /api/v1/assets': () => ({ items: [audio, ...FIRST_PAGE], next_cursor: null }),
    });
    await waitFor(() => expect(pressedTimestamps()).toStrictEqual(['2026-11-26 09:00']));
    expect(screen.queryByRole('button', { name: 'Enlarge preview' })).toBeNull();
  });
});
