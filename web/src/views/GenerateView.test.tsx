import { act, cleanup, fireEvent, isInaccessible, render, screen, waitFor, within } from '@testing-library/react';
import { describe, expect, it } from 'vitest';

import { ApiError, type Asset, type CapabilityEntry, type CastSummary, type Estimate, type Job, type JobRequest, type Limits, type ModelSummary, type PresetSummary } from '../api/client';
import { EventsProvider } from '../api/events';
import { formatDuration, formatEur } from '../lib/format';
import { ProblemAnswer, StatusAnswer, stubApi, type ApiCall, type Routes } from '../test/api';
import { stubEventSource, type FakeEventSource } from '../test/events';
import { EstimatePanel, GenerateView } from './GenerateView';

const COST_EUR = 3.47;
const ETA_SECONDS = 754;
const COST = formatEur(COST_EUR);
const ETA = formatDuration(ETA_SECONDS);

const ROUTE = { model_id: 'z-image-turbo', quant: 'bf16', host_id: 'local', engine: 'wan2gp' };
const FEASIBLE: Estimate = { feasible: true, requires_approval: true, cost_eur: COST_EUR, eta_seconds: ETA_SECONDS, route: ROUTE, reasons: [] };
const INFEASIBLE: Estimate = {
  feasible: false,
  requires_approval: false,
  cost_eur: COST_EUR,
  eta_seconds: ETA_SECONDS,
  reasons: ['No installed model offers t2v'],
};

function panel(): HTMLElement {
  return screen.getByRole('region', { name: 'Estimate' });
}

/** The screen-reader live region: the sr-only paragraph with role="status". */
function liveRegion(): HTMLElement {
  const region = panel().querySelector<HTMLElement>('p.sr-only[role="status"]');
  if (!region) throw new Error('EstimatePanel has no sr-only status paragraph');
  return region;
}

/** Every element in the panel, the panel included, that a screen reader announces on change. */
function announcedElements(): HTMLElement[] {
  const root = panel();
  const live = [root, ...root.querySelectorAll<HTMLElement>('*')].filter((element) => element.matches('[aria-live]:not([aria-live="off"])'));
  return [...within(root).getAllByRole('status'), ...live];
}

/** The Job panel's note about the result; the panel also holds the copy buttons' own status regions. */
function note(panel: HTMLElement): HTMLElement {
  const element = panel.querySelector<HTMLElement>('p.job__note[role="status"]');
  if (!element) throw new Error('The Job panel has no result note');
  return element;
}

describe('EstimatePanel', () => {
  it('shows a warning of the router, such as a cast entry without a description, as a banner', () => {
    const warning = 'Mara has no description, and a reference model may lose its look without one: describe it in Cast';
    const estimate = { ...FEASIBLE, requires_approval: false, reasons: [`feasibility: wan-2.2-vace-14b takes 1 of the cast's 1 reference images; warning: ${warning}`] };
    render(<EstimatePanel state={{ status: 'done', estimate }} hasRequest />);

    expect(within(panel()).getByText('Check the cast')).toBeTruthy();
    expect(within(panel()).getByText(`${warning.charAt(0).toUpperCase()}${warning.slice(1)}.`)).toBeTruthy();
  });

  it('announces only "can run"; cost and ETA stay out of every status element', () => {
    render(<EstimatePanel state={{ status: 'done', estimate: FEASIBLE }} hasRequest />);

    expect(liveRegion().textContent).toBe('Estimate ready: can run');
    // The values are on screen, so their absence from the status elements means something.
    expect(within(panel()).getByText(COST)).toBeTruthy();
    expect(within(panel()).getByText(ETA)).toBeTruthy();
    const announced = announcedElements();
    // The live region and the approval banner.
    expect(announced.length).toBeGreaterThanOrEqual(2);
    expect(announced.some((element) => element.textContent?.includes('Approval needed'))).toBe(true);
    for (const element of announced) {
      expect(element.textContent).not.toContain(COST);
      expect(element.textContent).not.toContain(ETA);
    }
  });

  it('announces only "no model can run this request" for an infeasible estimate', () => {
    render(<EstimatePanel state={{ status: 'done', estimate: INFEASIBLE }} hasRequest />);

    expect(liveRegion().textContent).toBe('Estimate ready: no model can run this request');
    expect(within(panel()).getByText(COST)).toBeTruthy();
    for (const element of announcedElements()) {
      expect(element.textContent).not.toContain(COST);
      expect(element.textContent).not.toContain(ETA);
    }
  });

  it('announces only "Estimate unavailable" when the estimate failed', () => {
    const error = new ApiError(500, 'Internal Server Error', 'The router failed');
    render(<EstimatePanel state={{ status: 'error', error }} hasRequest />);

    expect(liveRegion().textContent).toBe('Estimate unavailable');
  });
});

// ------------------------------------------------------------------------------------------- the whole view

const LTX = 'ltx-2.3-distilled-22b';
const LTX_NAME = 'LTX-2 2.3 Distilled 22B';
const WAN = 'wan-2.2-t2v-14b';
const WAN_NAME = 'Wan 2.2 Text-to-Video 14B';
// Shortened resolution lists; the grids and frame rates are the registry's.
const LTX_LIMITS: Limits = { resolutions: ['1280x704', '832x448'], max_frames: 737, min_frames: 17, frames_step: 8, fps: [24], max_duration_s: 30 };
const WAN_LIMITS: Limits = { resolutions: ['1280x720', '832x480'], max_frames: 737, min_frames: 5, frames_step: 4, fps: [16], max_duration_s: 46 };
const LICENSE = { name: 'Apache-2.0', commercial_use: true, geo_exclusions: [], url: null };
const CREATED = '2026-11-25T12:00:00Z';
const INPUT_SHA = 'a'.repeat(64);
const OUTPUT_SHA = 'b'.repeat(64);
const JOB_ID = '0193f2a4-7c1e-7b1a-9d3e-5f6a7b8c9d0e';

function entry(
  capability: CapabilityEntry['capability'],
  modelId: string,
  modelName: string,
  limits: Limits,
  endFrame = false,
  endFrameQa: CapabilityEntry['end_frame_qa'] = null,
): CapabilityEntry {
  return {
    capability,
    model_id: modelId,
    model_name: modelName,
    quant: 'int8',
    limits,
    status: null,
    hosts: ['local'],
    sound: false,
    end_frame: endFrame,
    end_frame_experimental: endFrame && endFrameQa === null,
    end_frame_qa: endFrameQa,
    reference_images: 0,
  };
}

function model(id: string, name: string, capabilities: ModelSummary['capabilities']): ModelSummary {
  return {
    id,
    name,
    vendor: 'Vendor',
    family: id,
    capabilities,
    license: LICENSE,
    installed_bytes: 0,
    quantizations: [{ quant: 'int8', install_state: 'installed', size_bytes: 1 }],
  };
}

function feasible(modelId: string): Estimate {
  return {
    feasible: true,
    requires_approval: false,
    cost_eur: 0,
    eta_seconds: null,
    route: { model_id: modelId, quant: 'int8', host_id: 'local', engine: 'wan2gp', reasons: [] },
    reasons: [],
  };
}

const INPUT: Asset = {
  sha256: INPUT_SHA,
  media_type: 'image/png',
  size_bytes: 2048,
  data_class: 'private',
  job_id: null,
  created_at: CREATED,
  favourite: false,
  poster: false,
  provenance: { schema: 'cinewright.provenance/1', asset: { sha256: INPUT_SHA, media_type: 'image/png', size_bytes: 2048 }, created_at: CREATED },
};

/** The job's output as GET /assets/{sha256} answers it. */
function output(mediaType: string): Asset {
  return {
    sha256: OUTPUT_SHA,
    media_type: mediaType,
    size_bytes: 4096,
    data_class: 'private',
    job_id: JOB_ID,
    created_at: CREATED,
    favourite: false,
    poster: false,
    provenance: { schema: 'cinewright.provenance/1', asset: { sha256: OUTPUT_SHA, media_type: mediaType, size_bytes: 4096 }, created_at: CREATED },
  };
}
const OUTPUT_URL = `/api/v1/assets/${OUTPUT_SHA}/content`;
/** The accessible name the Library and the Job panel give an asset's media. */
const outputLabel = (mediaType: string) => `${mediaType} ${OUTPUT_SHA.slice(0, 8)}`;
const RESULT_NOTE = 'The result could not be shown here; it is in the Library.';

/** The result's image or clip in the Job panel, also while it loads out of sight. */
function findResult(panel: HTMLElement): Promise<HTMLElement> {
  return waitFor(() => {
    const media = panel.querySelector<HTMLElement>(`[src="${OUTPUT_URL}"]`);
    if (!media) throw new Error('The Job panel shows no result');
    return media;
  });
}

/** The asset records the view looked up. */
function lookups(calls: ApiCall[]): string[] {
  return calls.filter((call) => call.method === 'GET' && call.path.startsWith('/api/v1/assets/')).map((call) => call.path);
}

function job(request: JobRequest): Job {
  return { id: JOB_ID, kind: 'generation', generation_id: JOB_ID, variation: 0, state: 'queued', request, client: 'ui', created_at: CREATED, outputs: [] };
}

function renderView(routes: Routes): { calls: ApiCall[]; source: () => FakeEventSource } {
  const source = stubEventSource();
  const calls = stubApi(routes);
  render(
    <EventsProvider>
      <GenerateView />
    </EventsProvider>,
  );
  act(() => source().open());
  return { calls, source };
}

function event(kind: string, seq: number, data: Record<string, unknown>, jobId = JOB_ID) {
  return { job_id: jobId, seq, kind, data, created_at: CREATED };
}

function estimates(calls: ApiCall[]): JobRequest[] {
  return calls.filter((call) => call.method === 'POST' && call.path === '/api/v1/estimate').map((call) => call.body as JobRequest);
}

function framesInput(): HTMLInputElement {
  return screen.getByRole('spinbutton', { name: 'Frames' }) as HTMLInputElement;
}

function select(name: string): HTMLSelectElement {
  return screen.getByRole('combobox', { name }) as HTMLSelectElement;
}

function optionTexts(name: string): string[] {
  return [...select(name).options].map((option) => option.text);
}

function setFrames(value: string): void {
  fireEvent.change(framesInput(), { target: { value } });
  fireEvent.blur(framesInput());
}

function enterPrompt(): void {
  fireEvent.change(screen.getByRole('textbox', { name: /^Prompt/ }), { target: { value: 'Harbour at night' } });
}

function pinModel(id: string): void {
  fireEvent.change(screen.getByRole('combobox', { name: /^Model/ }), { target: { value: id } });
}

function chooseFile(file: File): void {
  fireEvent.change(screen.getByLabelText('Start image file'), { target: { files: [file] } });
}

function uploads(calls: ApiCall[]): ApiCall[] {
  return calls.filter((call) => call.method === 'POST' && call.path === '/api/v1/assets');
}

/** The texts of every live status region in the view. */
function statusTexts(): string[] {
  return screen.getAllByRole('status').map((element) => element.textContent ?? '');
}

// Tests that wait for the estimates to settle run on real timers, through several 300 ms debounces.
const SLOW_TEST_MS = 15_000;

/** Wait until no new estimate has been requested for `quietMs` (the debounce is 300 ms); returns the count. */
async function settled(calls: ApiCall[], quietMs = 600): Promise<number> {
  let count = -1;
  while (count !== estimates(calls).length) {
    count = estimates(calls).length;
    await act(() => new Promise((resolve) => window.setTimeout(resolve, quietMs)));
  }
  return count;
}

describe('GenerateView', () => {
  it('uploads a start image, submits the job, shows its progress, preview frames and result, and links the output into the Library', async () => {
    const holder: { source?: () => FakeEventSource } = {};
    const { calls, source } = renderView({
      'GET /api/v1/capabilities': () => ({ items: [entry('i2v', LTX, LTX_NAME, LTX_LIMITS)] }),
      'GET /api/v1/models': () => ({ items: [model(LTX, LTX_NAME, ['i2v'])] }),
      'POST /api/v1/estimate': () => feasible(LTX),
      'POST /api/v1/assets': () => INPUT,
      [`GET /api/v1/assets/${OUTPUT_SHA}`]: () => output('image/jpeg'),
      'POST /api/v1/jobs': (body) => {
        // The worker reports before the submit answer arrives; the view must not lose this event.
        holder.source?.().emit('state', event('state', 2, { state: 'leased', worker_id: 'worker-1' }));
        return job(body as JobRequest);
      },
    });
    holder.source = source;

    // Only i2v is offered, so it is selected; pin the model and enter a prompt.
    await screen.findByRole('option', { name: LTX_NAME });
    expect(select('Capability').value).toBe('i2v');
    fireEvent.change(screen.getByRole('combobox', { name: /^Model/ }), { target: { value: LTX } });
    enterPrompt();
    await screen.findByRole('button', { name: 'Add a start image' });
    expect(screen.getByText(`Choices of ${LTX_NAME}.`)).toBeTruthy();

    // A file without a media type is refused in the view, before any request.
    const untyped = new File([new Uint8Array([1, 2, 3])], 'scan.heic', { type: '' });
    fireEvent.change(screen.getByLabelText('Start image file'), { target: { files: [untyped] } });
    expect(screen.getByRole('alert').textContent).toBe('scan.heic has no known image type, so it is not uploaded; choose a PNG, JPEG or WebP image.');
    expect(calls.some((call) => call.path === '/api/v1/assets')).toBe(false);

    const file = new File([new Uint8Array([137, 80, 78, 71])], 'start.png', { type: 'image/png' });
    // The focused button gives way to the thumbnail; keyboard focus moves on to "Replace image".
    screen.getByRole('button', { name: 'Choose image' }).focus();
    chooseFile(file);
    const preview = await screen.findByRole('img', { name: 'Start image preview' });
    expect(preview.getAttribute('src')).toBe(`/api/v1/assets/${INPUT_SHA}/content`);
    expect(screen.queryByRole('alert')).toBeNull();
    const upload = uploads(calls)[0];
    expect(upload?.query).toStrictEqual({ data_class: 'private' });
    expect(upload?.headers).toStrictEqual({ Accept: 'application/json', 'Content-Type': 'image/png' });
    expect(upload?.rawBody).toBe(file);
    expect(document.activeElement).toBe(screen.getByRole('button', { name: 'Replace image' }));
    expect(statusTexts()).toContain('Start image uploaded');

    fireEvent.click(await screen.findByRole('button', { name: 'Generate' }));
    const panel = await screen.findByRole('region', { name: 'Job' });
    const submitted = calls.find((call) => call.method === 'POST' && call.path === '/api/v1/jobs')?.body as JobRequest;
    expect(submitted).toMatchObject({ capability: 'i2v', model: LTX, prompt: 'Harbour at night', inputs: [{ sha256: INPUT_SHA, role: 'start' }] });
    // Resolution, frames and frame rate stay the model's defaults unless set.
    expect(submitted.params).toStrictEqual({ seed: null });
    expect(within(panel).getByRole('progressbar').getAttribute('aria-label')).toBe('Starting');
    // The submit is announced: the status region existed before the job did.
    expect(statusTexts()).toContain('Job starting');

    act(() => source().emit('state', event('state', 3, { state: 'running' })));
    act(() => source().emit('progress', event('progress', 4, { phase: 'denoise', step: 3, total_steps: 8, percent: 37.5 })));
    // Another job's events do not move this one.
    act(() => source().emit('progress', event('progress', 9, { phase: 'denoise', step: 7, total_steps: 8, percent: 90 }, 'other-job')));
    expect(within(panel).getByRole('progressbar').getAttribute('aria-label')).toBe('Step 3/8');
    expect(within(panel).getByRole('progressbar').getAttribute('aria-valuenow')).toBe('38');

    // Previews repeat the seq of the latest stored event: each one shows, none is dropped as a repeat.
    act(() => source().emit('preview', event('preview', 4, { media_type: 'image/webp', data_base64: 'UklGRgAA' })));
    const frame = () => within(panel).getByRole('img', { name: 'Latest preview frame' }).getAttribute('src');
    expect(frame()).toBe('data:image/webp;base64,UklGRgAA');
    act(() => source().emit('preview', event('preview', 4, { media_type: 'image/jpeg', data_base64: '/9j/4AAQ' })));
    expect(frame()).toBe('data:image/jpeg;base64,/9j/4AAQ');
    // A type outside the allow-list is not rendered.
    act(() => source().emit('preview', event('preview', 4, { media_type: 'image/svg+xml', data_base64: 'PHN2Zz4=' })));
    expect(frame()).toBe('data:image/jpeg;base64,/9j/4AAQ');
    // A replayed stored event is applied once.
    act(() => source().emit('progress', event('progress', 4, { phase: 'denoise', step: 1, total_steps: 8, percent: 12.5 })));
    expect(within(panel).getByRole('progressbar').getAttribute('aria-valuenow')).toBe('38');
    expect(within(panel).queryByRole('link', { name: 'Open in Library' })).toBeNull();

    act(() => source().emit('state', event('state', 5, { state: 'succeeded', outputs: [OUTPUT_SHA] })));
    expect(within(panel).getByRole('link', { name: 'Open in Library' }).getAttribute('href')).toBe(`#/library/${OUTPUT_SHA}`);
    expect(within(panel).getByRole('progressbar').getAttribute('aria-label')).toBe('Done');
    expect(statusTexts()).toContain('Job done');

    // The finished image, as the Library shows it, loads at once and out of sight under the last low-resolution preview
    // frame, then takes its place.
    const result = await findResult(panel);
    expect(result.tagName).toBe('IMG');
    expect(result.getAttribute('loading')).toBe('eager');
    expect(isInaccessible(result)).toBe(true);
    expect(frame()).toBe('data:image/jpeg;base64,/9j/4AAQ');
    fireEvent.load(result);
    expect(within(panel).getByRole('img', { name: outputLabel('image/jpeg') })).toBe(result);
    expect(within(panel).queryByRole('img', { name: 'Latest preview frame' })).toBeNull();
    expect(within(panel).getByRole('link', { name: 'Open in Library' }).getAttribute('href')).toBe(`#/library/${OUTPUT_SHA}`);
    expect(lookups(calls)).toStrictEqual([`/api/v1/assets/${OUTPUT_SHA}`]);
  });

  it('starts from a Library asset: Remix fills the request that made it, with a new seed; Animate takes an image as the start', async () => {
    const remix: JobRequest = {
      capability: 'i2v',
      prompt: 'Harbour at night',
      model: null,
      inputs: [{ sha256: INPUT_SHA, role: 'start' }],
      params: { seed: null },
      priority: 'interactive',
      data_class: 'private',
      quality: 'draft',
      aspect: '9:16',
      count: 1,
      candidates: 1,
      cast_loras: true,
    };
    window.location.hash = `#/generate?remix=${OUTPUT_SHA}`;
    const { calls } = renderView({
      'GET /api/v1/capabilities': () => ({ items: [entry('i2v', LTX, LTX_NAME, LTX_LIMITS)] }),
      'GET /api/v1/models': () => ({ items: [model(LTX, LTX_NAME, ['i2v'])] }),
      'POST /api/v1/estimate': () => feasible(LTX),
      [`GET /api/v1/assets/${OUTPUT_SHA}/remix-request`]: () => remix,
      [`GET /api/v1/assets/${OUTPUT_SHA}`]: () => output('video/mp4'),
      [`GET /api/v1/assets/${INPUT_SHA}`]: () => INPUT,
      'POST /api/v1/jobs': (body) => job(body as JobRequest),
    });
    expect(await screen.findByRole('img', { name: 'Start image preview' })).toBeTruthy();
    expect((screen.getByRole('textbox', { name: /Prompt/ }) as HTMLTextAreaElement).value).toBe('Harbour at night');
    fireEvent.click(await screen.findByRole('button', { name: 'Generate' }));
    await screen.findByRole('region', { name: 'Job' });
    const submitted = calls.find((call) => call.method === 'POST' && call.path === '/api/v1/jobs')?.body as JobRequest;
    expect(submitted).toMatchObject({ capability: 'i2v', inputs: [{ sha256: INPUT_SHA, role: 'start' }], quality: 'draft', aspect: '9:16' });
    expect(submitted.params).toStrictEqual({ seed: null });
    cleanup();

    window.location.hash = `#/generate?animate=${INPUT_SHA}`;
    renderView({
      'GET /api/v1/capabilities': () => ({ items: [entry('i2v', LTX, LTX_NAME, LTX_LIMITS)] }),
      'GET /api/v1/models': () => ({ items: [model(LTX, LTX_NAME, ['i2v'])] }),
      'POST /api/v1/estimate': () => feasible(LTX),
      [`GET /api/v1/assets/${INPUT_SHA}`]: () => INPUT,
    });
    expect(await screen.findByRole('img', { name: 'Start image preview' })).toBeTruthy();
    expect(select('Capability').value).toBe('i2v');
    window.location.hash = '';
  });

  it('keeps the model and quantization a Remix names while that model stays pinned', async () => {
    const remix: JobRequest = {
      capability: 't2v',
      prompt: 'Harbour at night',
      model: LTX,
      quant: 'int8',
      inputs: [],
      params: { seed: null },
      priority: 'interactive',
      data_class: 'private',
      quality: 'balanced',
      aspect: null,
      count: 1,
      candidates: 1,
      cast_loras: true,
    };
    window.location.hash = `#/generate?remix=${OUTPUT_SHA}`;
    const { calls } = renderView({
      'GET /api/v1/capabilities': () => ({ items: [entry('t2v', LTX, LTX_NAME, LTX_LIMITS)] }),
      'GET /api/v1/models': () => ({ items: [model(LTX, LTX_NAME, ['t2v'])] }),
      'POST /api/v1/estimate': () => feasible(LTX),
      [`GET /api/v1/assets/${OUTPUT_SHA}/remix-request`]: () => remix,
      [`GET /api/v1/assets/${OUTPUT_SHA}`]: () => output('video/mp4'),
      'POST /api/v1/jobs': (body) => job(body as JobRequest),
    });
    await waitFor(() => expect((screen.getByRole('textbox', { name: /Prompt/ }) as HTMLTextAreaElement).value).toBe('Harbour at night'));
    await waitFor(() => expect(estimates(calls).at(-1)).toMatchObject({ model: LTX, quant: 'int8' }));
    fireEvent.click(await screen.findByRole('button', { name: 'Generate' }));
    await screen.findByRole('region', { name: 'Job' });
    const submitted = calls.find((call) => call.method === 'POST' && call.path === '/api/v1/jobs')?.body as JobRequest;
    expect(submitted).toMatchObject({ model: LTX, quant: 'int8' });
    cleanup();
    window.location.hash = '';
  });

  it('uploads the input image again when a stricter data class is chosen, also while its first upload runs', async () => {
    // The core answers with the weakest class: the view must go by the class it sent, or it would upload forever.
    const PUBLIC_INPUT: Asset = { ...INPUT, data_class: 'public' };
    let release: ((asset: Asset) => void) | undefined;
    const { calls } = renderView({
      'GET /api/v1/capabilities': () => ({ items: [entry('i2v', LTX, LTX_NAME, LTX_LIMITS), entry('t2v', LTX, LTX_NAME, LTX_LIMITS)] }),
      'GET /api/v1/models': () => ({ items: [model(LTX, LTX_NAME, ['i2v', 't2v'])] }),
      'POST /api/v1/estimate': () => feasible(LTX),
      'POST /api/v1/assets': () => {
        if (uploads(calls).length === 1) return new Promise<Asset>((resolve) => (release = resolve));
        // Ends an upload loop with a refusal, so the counts below fail instead of the test hanging.
        return uploads(calls).length > 8 ? new ProblemAnswer(422, 'Invalid request', 'Too many uploads.') : PUBLIC_INPUT;
      },
    });
    await screen.findByRole('option', { name: LTX_NAME });
    fireEvent.change(select('Capability'), { target: { value: 'i2v' } });
    enterPrompt();
    const file = new File([new Uint8Array([137, 80, 78, 71])], 'face.png', { type: 'image/png' });
    chooseFile(file);
    await screen.findByRole('button', { name: 'Uploading the start image' });

    // Biometric while the first upload (as private) still runs: once it is stored, the same file goes again.
    fireEvent.click(screen.getByRole('radio', { name: 'Biometric' }));
    expect(uploads(calls)).toHaveLength(1);
    act(() => release?.(PUBLIC_INPUT));
    await waitFor(() => expect(uploads(calls)).toHaveLength(2));
    expect(uploads(calls).map((call) => call.query)).toStrictEqual([{ data_class: 'private' }, { data_class: 'biometric' }]);
    expect(uploads(calls)[1]?.rawBody).toBe(file);
    expect(await screen.findByRole('button', { name: 'Generate' })).toBeTruthy();
    await waitFor(() => expect(estimates(calls).at(-1)).toMatchObject({ data_class: 'biometric', inputs: [{ sha256: INPUT_SHA, role: 'start' }] }));

    // A looser class, or the same one again, needs no upload: the core never loosens a stored class.
    fireEvent.click(screen.getByRole('radio', { name: 'Public' }));
    fireEvent.click(screen.getByRole('radio', { name: 'Biometric' }));
    await settled(calls);
    expect(uploads(calls)).toHaveLength(2);

    // Removed, then chosen again as public; focus stays in the field.
    fireEvent.click(screen.getByRole('radio', { name: 'Public' }));
    screen.getByRole('button', { name: 'Remove image' }).focus();
    fireEvent.click(screen.getByRole('button', { name: 'Remove image' }));
    expect(document.activeElement).toBe(screen.getByRole('button', { name: 'Choose image' }));
    chooseFile(file);
    await waitFor(() => expect(uploads(calls)).toHaveLength(3));
    expect(uploads(calls)[2]?.query).toStrictEqual({ data_class: 'public' });
    await screen.findByRole('img', { name: 'Start image preview' });

    // A text-to-video request takes no image, so the stricter class waits until i2v is selected again.
    fireEvent.change(select('Capability'), { target: { value: 't2v' } });
    fireEvent.click(screen.getByRole('radio', { name: 'Private' }));
    await settled(calls);
    expect(uploads(calls)).toHaveLength(3);
    fireEvent.change(select('Capability'), { target: { value: 'i2v' } });
    await waitFor(() => expect(uploads(calls)).toHaveLength(4));
    expect(uploads(calls)[3]?.query).toStrictEqual({ data_class: 'private' });
    expect(await screen.findByRole('button', { name: 'Generate' })).toBeTruthy();
  }, SLOW_TEST_MS);

  it('drops the input image when its upload for a stricter data class fails', async () => {
    const { calls } = renderView({
      'GET /api/v1/capabilities': () => ({ items: [entry('i2v', LTX, LTX_NAME, LTX_LIMITS)] }),
      'GET /api/v1/models': () => ({ items: [model(LTX, LTX_NAME, ['i2v'])] }),
      'POST /api/v1/estimate': () => feasible(LTX),
      'POST /api/v1/assets': () => (uploads(calls).length === 1 ? INPUT : new ProblemAnswer(422, 'Invalid request', 'The upload stalled.')),
    });
    await screen.findByRole('option', { name: LTX_NAME });
    enterPrompt();
    chooseFile(new File([new Uint8Array([137, 80, 78, 71])], 'face.png', { type: 'image/png' }));
    await screen.findByRole('img', { name: 'Start image preview' });

    fireEvent.click(screen.getByRole('radio', { name: 'Biometric' }));
    expect((await screen.findByRole('alert')).textContent).toBe('The upload stalled.');
    // Not tried again, and the image stored as private is no longer used.
    expect(uploads(calls)).toHaveLength(2);
    expect(screen.queryByRole('img', { name: 'Start image preview' })).toBeNull();
    expect(screen.getByRole('button', { name: 'Add a start image' })).toBeTruthy();
  });

  it('shows the full cause of a failed job and offers neither a result nor a Library link', async () => {
    const { calls, source } = renderView({
      'GET /api/v1/capabilities': () => ({ items: [entry('t2v', LTX, LTX_NAME, LTX_LIMITS)] }),
      'GET /api/v1/models': () => ({ items: [model(LTX, LTX_NAME, ['t2v'])] }),
      'POST /api/v1/estimate': () => feasible(LTX),
      'POST /api/v1/jobs': (body) => job(body as JobRequest),
      [`GET /api/v1/assets/${OUTPUT_SHA}`]: () => output('image/png'),
    });
    await screen.findByRole('option', { name: LTX_NAME });
    enterPrompt();
    fireEvent.click(await screen.findByRole('button', { name: 'Generate' }));
    const panel = await screen.findByRole('region', { name: 'Job' });
    expect(statusTexts()).toContain('Job queued');
    act(() => source().emit('preview', event('preview', 1, { media_type: 'image/jpeg', data_base64: '/9j/4AAQ' })));

    const message =
      'Out of memory at step 3 of 8 (denoise). Wan2GP: torch.OutOfMemoryError: CUDA out of memory, unsufficient VRAM for 1280x704 at 241 frames.';
    // Even with an output named, a failed job shows no result: the last preview frame stays and no asset is looked up.
    act(() =>
      source().emit('state', event('state', 2, { state: 'failed', error: { code: 'out_of_memory', message, retryable: false }, outputs: [OUTPUT_SHA] })),
    );
    const alert = within(panel).getByRole('alert');
    expect(within(alert).getByText('The job failed')).toBeTruthy();
    expect(within(alert).getByText(message)).toBeTruthy();
    const bar = within(panel).getByRole('progressbar');
    expect(bar.getAttribute('aria-label')).toBe('Failed');
    expect(bar.getAttribute('data-state')).toBe('fail');
    expect(within(panel).queryByRole('link', { name: /Library/ })).toBeNull();
    expect(within(panel).getByRole('img', { name: 'Latest preview frame' }).getAttribute('src')).toBe('data:image/jpeg;base64,/9j/4AAQ');
    expect(within(panel).queryByRole('img', { name: outputLabel('image/png') })).toBeNull();
    expect(calls.some((call) => call.path.startsWith('/api/v1/assets/'))).toBe(false);
  });

  it('offers the local alternatives of a job that ran out of memory and runs one with a click', async () => {
    const { calls, source } = renderView({
      'GET /api/v1/capabilities': () => ({ items: [entry('t2v', LTX, LTX_NAME, LTX_LIMITS)] }),
      'GET /api/v1/models': () => ({ items: [model(LTX, LTX_NAME, ['t2v'])] }),
      'POST /api/v1/estimate': () => feasible(LTX),
      'POST /api/v1/jobs': (body) => job(body as JobRequest),
    });
    await screen.findByRole('option', { name: LTX_NAME });
    enterPrompt();
    fireEvent.click(await screen.findByRole('button', { name: 'Generate' }));
    const panel = await screen.findByRole('region', { name: 'Job' });
    const route = { model_id: LTX, quant: 'int8', host_id: 'local', engine: 'wan2gp', reasons: [] };
    const alternatives = [
      { label: 'Retry as Balanced', patch: { quality: 'balanced' }, route, eta_seconds: 110 },
      { label: 'Shorter clip: 113 frames', patch: { params: { frames: 113 } }, route, eta_seconds: 50 },
    ];
    const error = { code: 'oom', message: 'Out of memory at step 3 of 8.', retryable: false, alternatives };
    act(() => source().emit('state', event('state', 2, { state: 'failed', error })));

    const retry = within(panel).getByRole('button', { name: /Retry as Balanced/ });
    expect(retry.textContent).toBe('Retry as Balanced · 01:50');
    fireEvent.click(within(panel).getByRole('button', { name: /Shorter clip/ }));
    await waitFor(() => expect(calls.filter((call) => call.method === 'POST' && call.path === '/api/v1/jobs')).toHaveLength(2));
    const [first, second] = calls.filter((call) => call.method === 'POST' && call.path === '/api/v1/jobs').map((call) => call.body as JobRequest);
    expect(second).toStrictEqual({ ...first, params: { ...first?.params, frames: 113 } });
  });

  it('creates with a quality tier, an aspect ratio, a length and variations, showing each tier time and the variations side by side', async () => {
    const tiers = [
      { quality: 'draft', feasible: true, eta_seconds: 48, params: { resolution: '960x512' }, reasons: [] },
      { quality: 'balanced', feasible: true, eta_seconds: 100, params: { resolution: '1280x704' }, reasons: [] },
      { quality: 'best', feasible: false, eta_seconds: null, params: { resolution: '1920x1088' }, reasons: [] },
    ];
    const second = { id: 'job-2', generation_id: JOB_ID, variation: 1, state: 'queued' };
    const { calls } = renderView({
      'GET /api/v1/capabilities': () => ({ items: [entry('t2v', LTX, LTX_NAME, LTX_LIMITS)] }),
      'GET /api/v1/models': () => ({ items: [model(LTX, LTX_NAME, ['t2v'])] }),
      'POST /api/v1/estimate': () => ({ ...feasible(LTX), tiers }),
      'POST /api/v1/jobs': (body) => ({ ...job(body as JobRequest), generation_id: JOB_ID }),
      'GET /api/v1/jobs': () => ({
        items: [{ ...job({} as JobRequest), ...second }, { ...job({} as JobRequest), generation_id: JOB_ID }],
        next_cursor: null,
      }),
    });
    await screen.findByRole('option', { name: LTX_NAME });
    enterPrompt();
    pinModel(LTX);

    // Each tier shows its resolution and the time measured on this PC; one that does not fit says so.
    const quality = screen.getByRole('group', { name: 'Quality' });
    await waitFor(() => expect(within(quality).getByText('01:40')).toBeTruthy());
    expect(within(quality).getByText('00:48')).toBeTruthy();
    expect(within(quality).getByText("Won't run")).toBeTruthy();
    expect(within(quality).getByText('960x512')).toBeTruthy();

    fireEvent.click(within(quality).getByRole('radio', { name: /Draft/ }));
    fireEvent.click(within(screen.getByRole('group', { name: 'Aspect ratio' })).getByRole('button', { name: '9:16' }));
    fireEvent.click(within(screen.getByRole('group', { name: 'Length' })).getByRole('button', { name: '5 s' }));
    fireEvent.change(screen.getByRole('combobox', { name: 'Variations' }), { target: { value: '2' } });
    fireEvent.click(await screen.findByRole('button', { name: 'Generate' }));

    await screen.findByRole('region', { name: 'Job' });
    const submitted = calls.find((call) => call.method === 'POST' && call.path === '/api/v1/jobs')?.body as JobRequest;
    expect(submitted).toMatchObject({ quality: 'draft', aspect: '9:16', count: 2, params: { frames: 121 } }); // 5 s at 24 fps on 17 + 8n
    expect(calls.filter((call) => call.path === '/api/v1/estimate').every((call) => call.query?.tiers === 'true')).toBe(true);
    const strip = await screen.findByRole('region', { name: 'Variations' });
    expect(within(strip).getByText('Variation 1')).toBeTruthy();
    expect(within(strip).getByText('Variation 2')).toBeTruthy();
    expect(calls.some((call) => call.path === '/api/v1/jobs' && call.method === 'GET' && call.query?.generation_id === JOB_ID)).toBe(true);
  });

  it('shows the render of best while its upscale step waits, one generation of two steps', async () => {
    const UPSCALE_ID = 'job-upscale';
    const render = { generation_id: JOB_ID, variation: 0, state: 'running', step: 'render' };
    const upscale = { id: UPSCALE_ID, generation_id: JOB_ID, variation: 1, state: 'queued', step: 'upscale' };
    renderView({
      'GET /api/v1/capabilities': () => ({ items: [entry('t2v', LTX, LTX_NAME, LTX_LIMITS)] }),
      'GET /api/v1/models': () => ({ items: [model(LTX, LTX_NAME, ['t2v'])] }),
      'POST /api/v1/estimate': () => feasible(LTX),
      'POST /api/v1/jobs': (body) => ({ ...job(body as JobRequest), ...upscale }),
      'GET /api/v1/jobs': () => ({
        items: [{ ...job({} as JobRequest), ...upscale }, { ...job({} as JobRequest), ...render }],
        next_cursor: null,
      }),
    });
    await screen.findByRole('option', { name: LTX_NAME });
    enterPrompt();
    pinModel(LTX);
    fireEvent.click(await screen.findByRole('button', { name: 'Generate' }));

    const strip = await screen.findByRole('region', { name: 'Variations' });
    expect(within(strip).getByText('Variation 1')).toBeTruthy();
    expect(within(strip).getByText('Variation 1, upscaled')).toBeTruthy();
    expect(within(strip).getByText('Running')).toBeTruthy();
    expect(within(screen.getByRole('region', { name: 'Job' })).getByText('Waiting for the render')).toBeTruthy();
  });

  it('offers an end image on a model that takes one and sends it as the end frame', async () => {
    const END_SHA = 'e'.repeat(64);
    const PLAIN = 'plain-i2v';
    const { calls } = renderView({
      'GET /api/v1/capabilities': () => ({ items: [entry('i2v', LTX, LTX_NAME, LTX_LIMITS, true), entry('i2v', PLAIN, 'Plain', LTX_LIMITS)] }),
      'GET /api/v1/models': () => ({ items: [model(LTX, LTX_NAME, ['i2v']), model(PLAIN, 'Plain', ['i2v'])] }),
      'POST /api/v1/estimate': () => feasible(LTX),
      'POST /api/v1/assets': () => (uploads(calls).length === 1 ? INPUT : { ...INPUT, sha256: END_SHA }),
    });
    await screen.findByRole('option', { name: LTX_NAME });
    enterPrompt();
    chooseFile(new File([new Uint8Array([137, 80, 78, 71])], 'start.png', { type: 'image/png' }));
    await screen.findByRole('img', { name: 'Start image preview' });
    // With Auto, a model that takes an end frame exists, so the field shows.
    fireEvent.change(screen.getByLabelText('End image file'), { target: { files: [new File([new Uint8Array([137, 80])], 'end.png', { type: 'image/png' })] } });
    await screen.findByRole('img', { name: 'End image preview' });
    await waitFor(() =>
      expect(estimates(calls).at(-1)?.inputs).toStrictEqual([
        { sha256: INPUT_SHA, role: 'start' },
        { sha256: END_SHA, role: 'end' },
      ]),
    );
    // A pinned model without end frames hides the field and drops the end frame from the request.
    pinModel(PLAIN);
    await waitFor(() => expect(screen.queryByLabelText('End image file')).toBeNull());
    await waitFor(() => expect(estimates(calls).at(-1)?.inputs).toStrictEqual([{ sha256: INPUT_SHA, role: 'start' }]));
  });

  it('says which end-frame model Auto takes and marks the others experimental', async () => {
    const FUN = 'wan-2.1-fun-inp-14b';
    const FUN_NAME = 'Wan2.1 Fun InP 14B';
    renderView({
      'GET /api/v1/capabilities': () => ({
        items: [entry('i2v', LTX, LTX_NAME, LTX_LIMITS, true), entry('i2v', FUN, FUN_NAME, WAN_LIMITS, true, 'balanced')],
      }),
      'GET /api/v1/models': () => ({ items: [model(LTX, LTX_NAME, ['i2v']), model(FUN, FUN_NAME, ['i2v'])] }),
      'POST /api/v1/estimate': () => feasible(FUN),
    });
    await screen.findByRole('option', { name: LTX_NAME });
    enterPrompt();
    expect(await screen.findByText(`With an end image, Auto takes ${FUN_NAME} at Balanced or above.`)).toBeTruthy();
    // Pinned to a model whose end frames did not pass the QA, the field says it is experimental.
    pinModel(LTX);
    expect(await screen.findByText(/^Experimental: the models here often fake the motion/)).toBeTruthy();
    // Pinned to the checked model, no note.
    pinModel(FUN);
    await waitFor(() => expect(screen.queryByText(/Experimental:|Auto takes/)).toBeNull());
  });

  it('asks for sound with the clip and shows whether the routed clip has sound', async () => {
    const { calls } = renderView({
      'GET /api/v1/capabilities': () => ({ items: [entry('t2v', LTX, LTX_NAME, LTX_LIMITS)] }),
      'GET /api/v1/models': () => ({ items: [model(LTX, LTX_NAME, ['t2v'])] }),
      'POST /api/v1/estimate': () => ({ ...feasible(LTX), params: { audio: true } }),
    });
    await screen.findByRole('option', { name: LTX_NAME });
    enterPrompt();
    const sound = screen.getByRole('group', { name: 'Sound' });
    expect(within(sound).getByRole('button', { name: 'Model' }).getAttribute('aria-pressed')).toBe('true');
    await waitFor(() => expect(screen.getByText('With sound', { selector: 'dd' })).toBeTruthy());
    expect(estimates(calls).at(-1)?.params).not.toHaveProperty('audio');
    fireEvent.click(within(sound).getByRole('button', { name: 'With sound' }));
    await waitFor(() => expect(estimates(calls).at(-1)?.params).toMatchObject({ audio: true }));
    fireEvent.click(within(sound).getByRole('button', { name: 'Silent' }));
    await waitFor(() => expect(estimates(calls).at(-1)?.params).toMatchObject({ audio: false }));
  });

  /** Submit a t2v job that runs and sends a preview frame; `routes` join the routes the form needs. */
  async function submitWithPreview(routes: Routes) {
    const { calls, source } = renderView({
      'GET /api/v1/capabilities': () => ({ items: [entry('t2v', LTX, LTX_NAME, LTX_LIMITS)] }),
      'GET /api/v1/models': () => ({ items: [model(LTX, LTX_NAME, ['t2v'])] }),
      'POST /api/v1/estimate': () => feasible(LTX),
      'POST /api/v1/jobs': (body) => job(body as JobRequest),
      ...routes,
    });
    await screen.findByRole('option', { name: LTX_NAME });
    enterPrompt();
    fireEvent.click(await screen.findByRole('button', { name: 'Generate' }));
    const panel = await screen.findByRole('region', { name: 'Job' });
    act(() => source().emit('state', event('state', 2, { state: 'running' })));
    act(() => source().emit('preview', event('preview', 2, { media_type: 'image/jpeg', data_base64: '/9j/4AAQ' })));
    const preview = () => within(panel).queryByRole('img', { name: 'Latest preview frame' })?.getAttribute('src') ?? null;
    expect(preview()).toBe('data:image/jpeg;base64,/9j/4AAQ');
    return { calls, source, panel, preview };
  }

  it('extends a finished clip from the feed: image-to-video with the clip as its start, the prompt kept', async () => {
    const { calls, source, panel } = await submitWithPreview({
      'GET /api/v1/capabilities': () => ({ items: [entry('t2v', LTX, LTX_NAME, LTX_LIMITS), entry('i2v', LTX, LTX_NAME, LTX_LIMITS)] }),
      'GET /api/v1/models': () => ({ items: [model(LTX, LTX_NAME, ['t2v', 'i2v'])] }),
      [`GET /api/v1/assets/${OUTPUT_SHA}`]: () => output('video/mp4'),
    });
    act(() => source().emit('state', event('state', 3, { state: 'succeeded', outputs: [OUTPUT_SHA] })));
    fireEvent.click(await within(panel).findByRole('button', { name: 'Extend' }));

    const frame = await screen.findByRole('img', { name: 'Start image: last frame of the clip' });
    expect(frame.getAttribute('src')).toBe(`/api/v1/assets/${OUTPUT_SHA}/last-frame`);
    expect(screen.getByText('Continues the clip from its last frame')).toBeTruthy();
    expect(select('Capability').value).toBe('i2v');
    expect((screen.getByRole('textbox', { name: /^Prompt/ }) as HTMLTextAreaElement).value).toBe('Harbour at night');
    await waitFor(() => expect(estimates(calls).at(-1)).toMatchObject({ capability: 'i2v', inputs: [{ sha256: OUTPUT_SHA, role: 'start' }] }));
  });

  it('offers no Extend for a finished image', async () => {
    const { source, panel } = await submitWithPreview({ [`GET /api/v1/assets/${OUTPUT_SHA}`]: () => output('image/png') });
    act(() => source().emit('state', event('state', 3, { state: 'succeeded', outputs: [OUTPUT_SHA] })));
    fireEvent.load(await findResult(panel));
    expect(within(panel).queryByRole('button', { name: 'Extend' })).toBeNull();
  });

  it('starts from a Library clip with ?extend=, taking the clip prompt', async () => {
    const clip = output('video/mp4');
    clip.provenance = { ...clip.provenance, prompt: 'A door swings open' };
    window.location.hash = `#/create/video?extend=${OUTPUT_SHA}`;
    const { calls } = renderView({
      'GET /api/v1/capabilities': () => ({ items: [entry('i2v', LTX, LTX_NAME, LTX_LIMITS)] }),
      'GET /api/v1/models': () => ({ items: [model(LTX, LTX_NAME, ['i2v'])] }),
      'POST /api/v1/estimate': () => feasible(LTX),
      [`GET /api/v1/assets/${OUTPUT_SHA}`]: () => clip,
    });
    expect(await screen.findByRole('img', { name: 'Start image: last frame of the clip' })).toBeTruthy();
    expect((screen.getByRole('textbox', { name: /^Prompt/ }) as HTMLTextAreaElement).value).toBe('A door swings open');
    await waitFor(() => expect(estimates(calls).at(-1)).toMatchObject({ capability: 'i2v', inputs: [{ sha256: OUTPUT_SHA, role: 'start' }] }));
    window.location.hash = '';
  });

  it('shows a finished clip as a muted player with controls that does not start by itself, once its asset has loaded', async () => {
    let answer: ((asset: Asset) => void) | undefined;
    const { source, panel, preview } = await submitWithPreview({
      [`GET /api/v1/assets/${OUTPUT_SHA}`]: () => new Promise<Asset>((resolve) => (answer = resolve)),
    });

    act(() => source().emit('state', event('state', 3, { state: 'succeeded', outputs: [OUTPUT_SHA] })));
    await waitFor(() => expect(answer).toBeDefined());
    // The media type comes from the asset record; until it arrives the last preview frame stays.
    expect(preview()).toBe('data:image/jpeg;base64,/9j/4AAQ');

    act(() => answer?.(output('video/mp4')));
    const clip = await within(panel).findByLabelText(outputLabel('video/mp4'));
    if (!(clip instanceof HTMLVideoElement)) throw new Error(`The result is a ${clip.tagName}, not a video`);
    expect(clip.getAttribute('src')).toBe(OUTPUT_URL);
    expect(clip.controls).toBe(true);
    expect(clip.muted).toBe(true);
    expect(clip.autoplay).toBe(false);
    expect(clip.preload).toBe('auto');
    // No poster: the player shows the clip's own first frame, not the low-resolution preview.
    expect(clip.poster).toBe('');
    // The clip loads out of sight; the preview stays until its first frame is there.
    expect(isInaccessible(clip)).toBe(true);
    expect(preview()).toBe('data:image/jpeg;base64,/9j/4AAQ');
    fireEvent.loadedData(clip);
    expect(isInaccessible(clip)).toBe(false);
    expect(preview()).toBeNull();
    expect(within(panel).getByRole('link', { name: 'Open in Library' }).getAttribute('href')).toBe(`#/library/${OUTPUT_SHA}`);
  });

  it('keeps the last preview frame and points to the Library when the result does not load', async () => {
    const { calls, source, panel, preview } = await submitWithPreview({
      [`GET /api/v1/assets/${OUTPUT_SHA}`]: () => new ProblemAnswer(500, 'Internal Server Error', 'The asset store could not be read.'),
    });
    // The note's live region is there before the note, so the note is read when it appears.
    expect(note(panel).textContent).toBe('');

    act(() => source().emit('state', event('state', 3, { state: 'succeeded', outputs: [OUTPUT_SHA] })));
    expect(await within(panel).findByText(RESULT_NOTE)).toBeTruthy();
    expect(note(panel).textContent).toBe(RESULT_NOTE);
    expect(lookups(calls)).toStrictEqual([`/api/v1/assets/${OUTPUT_SHA}`]);
    expect(preview()).toBe('data:image/jpeg;base64,/9j/4AAQ');
    expect(panel.querySelector('video')).toBeNull();
    expect(within(panel).getByRole('link', { name: 'Open in Library' }).getAttribute('href')).toBe(`#/library/${OUTPUT_SHA}`);
    // The job itself succeeded, so nothing reads as a failure.
    expect(within(panel).queryByRole('alert')).toBeNull();
    expect(within(panel).getByRole('progressbar').getAttribute('aria-label')).toBe('Done');
  });

  it.each(['image/png', 'video/mp4'])('keeps the last preview frame and points to the Library when the %s itself does not load', async (mediaType) => {
    const { source, panel, preview } = await submitWithPreview({ [`GET /api/v1/assets/${OUTPUT_SHA}`]: () => output(mediaType) });

    act(() => source().emit('state', event('state', 3, { state: 'succeeded', outputs: [OUTPUT_SHA] })));
    const media = await findResult(panel);
    expect(preview()).toBe('data:image/jpeg;base64,/9j/4AAQ');
    // The asset store has the record but cannot send the file, or the browser cannot decode it.
    fireEvent.error(media);
    expect(panel.querySelector(`[src="${OUTPUT_URL}"]`)).toBeNull();
    expect(preview()).toBe('data:image/jpeg;base64,/9j/4AAQ');
    expect(note(panel).textContent).toBe(RESULT_NOTE);
    expect(within(panel).getByRole('link', { name: 'Open in Library' }).getAttribute('href')).toBe(`#/library/${OUTPUT_SHA}`);
    expect(within(panel).queryByRole('alert')).toBeNull();
    expect(within(panel).getByRole('progressbar').getAttribute('aria-label')).toBe('Done');
  });

  it('tries the result again when the stream reopens after it did not load', async () => {
    let reachable = false;
    const { calls, source, panel, preview } = await submitWithPreview({
      [`GET /api/v1/assets/${OUTPUT_SHA}`]: () => (reachable ? output('image/png') : new StatusAnswer(502)),
    });

    act(() => source().emit('state', event('state', 3, { state: 'succeeded', outputs: [OUTPUT_SHA] })));
    expect(await within(panel).findByText(RESULT_NOTE)).toBeTruthy();
    // The core was out of reach; while the stream is down the view does not ask again.
    act(() => source().onerror?.(new Event('error')));
    expect(lookups(calls)).toHaveLength(1);

    reachable = true;
    act(() => source().open());
    fireEvent.load(await findResult(panel));
    expect(within(panel).getByRole('img', { name: outputLabel('image/png') }).getAttribute('src')).toBe(OUTPUT_URL);
    expect(preview()).toBeNull();
    expect(note(panel).textContent).toBe('');
    expect(lookups(calls)).toHaveLength(2);

    // A result that is shown is not looked up again when the stream reopens.
    act(() => source().onerror?.(new Event('error')));
    act(() => source().open());
    await act(() => new Promise((resolve) => window.setTimeout(resolve, 50)));
    expect(lookups(calls)).toHaveLength(2);
    expect(within(panel).getByRole('img', { name: outputLabel('image/png') })).toBeTruthy();
  });

  it('shows the first of several outputs and links each one into the Library', async () => {
    const SECOND_OUTPUT = 'c'.repeat(64);
    const { calls, source, panel } = await submitWithPreview({
      [`GET /api/v1/assets/${OUTPUT_SHA}`]: () => output('image/png'),
      [`GET /api/v1/assets/${SECOND_OUTPUT}`]: () => ({ ...output('image/png'), sha256: SECOND_OUTPUT }),
    });

    act(() => source().emit('state', event('state', 3, { state: 'succeeded', outputs: [OUTPUT_SHA, SECOND_OUTPUT] })));
    fireEvent.load(await findResult(panel));
    expect(within(panel).getAllByRole('img').map((image) => image.getAttribute('src'))).toStrictEqual([OUTPUT_URL]);
    expect(within(panel).getByRole('link', { name: 'Open output 1 in Library' }).getAttribute('href')).toBe(`#/library/${OUTPUT_SHA}`);
    expect(within(panel).getByRole('link', { name: 'Open output 2 in Library' }).getAttribute('href')).toBe(`#/library/${SECOND_OUTPUT}`);
    expect(lookups(calls)).toStrictEqual([`/api/v1/assets/${OUTPUT_SHA}`]);
  });

  it('shows no result for a cancelled job, even one that names an output', async () => {
    const { calls, source, panel, preview } = await submitWithPreview({ [`GET /api/v1/assets/${OUTPUT_SHA}`]: () => output('image/png') });

    act(() => source().emit('state', event('state', 3, { state: 'cancelled', reason: 'Cancelled by the user.', outputs: [OUTPUT_SHA] })));
    expect(within(panel).getByRole('progressbar').getAttribute('aria-label')).toBe('Cancelled');
    expect(preview()).toBe('data:image/jpeg;base64,/9j/4AAQ');
    expect(panel.querySelector(`[src="${OUTPUT_URL}"]`)).toBeNull();
    expect(within(panel).queryByRole('link', { name: /Library/ })).toBeNull();
    expect(lookups(calls)).toStrictEqual([]);
  });

  it('shows nothing of the result of the previous job while the next job runs', async () => {
    const SECOND_JOB = '0193f2a4-7c1e-7b1a-9d3e-000000000002';
    let submits = 0;
    const { source, panel } = await submitWithPreview({
      'POST /api/v1/jobs': (body) => ({ ...job(body as JobRequest), id: submits++ === 0 ? JOB_ID : SECOND_JOB }),
      [`GET /api/v1/assets/${OUTPUT_SHA}`]: () => output('image/png'),
    });
    act(() => source().emit('state', event('state', 3, { state: 'succeeded', outputs: [OUTPUT_SHA] })));
    fireEvent.load(await findResult(panel));
    expect(within(panel).getByRole('img', { name: outputLabel('image/png') })).toBeTruthy();

    fireEvent.click(screen.getByRole('button', { name: 'Generate' }));
    const next = await screen.findByTitle(SECOND_JOB);
    const nextPanel = screen.getByRole('region', { name: 'Job' });
    expect(nextPanel.contains(next)).toBe(true);
    act(() => source().emit('state', event('state', 1, { state: 'running' }, SECOND_JOB)));
    expect(within(nextPanel).getByRole('progressbar').getAttribute('aria-label')).toBe('Running');
    expect(nextPanel.querySelector(`[src="${OUTPUT_URL}"]`)).toBeNull();
    expect(within(nextPanel).getByText('Waiting for a preview frame')).toBeTruthy();
    expect(within(nextPanel).queryByRole('link', { name: /Library/ })).toBeNull();
  });

  it('loads the job again when the stream reopens, as a new stream replays nothing', async () => {
    let submitted: Job | undefined;
    const { calls, source } = renderView({
      'GET /api/v1/capabilities': () => ({ items: [entry('t2v', LTX, LTX_NAME, LTX_LIMITS)] }),
      'GET /api/v1/models': () => ({ items: [model(LTX, LTX_NAME, ['t2v'])] }),
      'POST /api/v1/estimate': () => feasible(LTX),
      'POST /api/v1/jobs': (body) => (submitted = job(body as JobRequest)),
      [`GET /api/v1/jobs/${JOB_ID}`]: () => ({ ...submitted, state: 'succeeded', outputs: [OUTPUT_SHA] }),
      [`GET /api/v1/assets/${OUTPUT_SHA}`]: () => output('video/mp4'),
    });
    await screen.findByRole('option', { name: LTX_NAME });
    enterPrompt();
    fireEvent.click(await screen.findByRole('button', { name: 'Generate' }));
    const panel = await screen.findByRole('region', { name: 'Job' });
    expect(calls.some((call) => call.path === `/api/v1/jobs/${JOB_ID}`)).toBe(false);

    // The stream drops, the job finishes meanwhile, and the stream opens again.
    act(() => source().onerror?.(new Event('error')));
    act(() => source().open());
    const link = await within(panel).findByRole('link', { name: 'Open in Library' });
    expect(link.getAttribute('href')).toBe(`#/library/${OUTPUT_SHA}`);
    expect(within(panel).getByRole('progressbar').getAttribute('aria-label')).toBe('Done');
    expect(calls.filter((call) => call.method === 'GET' && call.path === `/api/v1/jobs/${JOB_ID}`)).toHaveLength(1);
    // A job that finished while the stream was down shows its result too.
    expect((await within(panel).findByLabelText(outputLabel('video/mp4'))).getAttribute('src')).toBe(OUTPUT_URL);
  });

  /** Submit a t2v job; the stream then drops and opens again while the reload of the job waits for `reload`. */
  async function reopenWithHeldReload(before: (source: FakeEventSource) => void = () => undefined) {
    let submitted: Job | undefined;
    // One held answer per reload, in the order the reloads were sent.
    const answers: ((state: Partial<Job>) => void)[] = [];
    const { source } = renderView({
      'GET /api/v1/capabilities': () => ({ items: [entry('t2v', LTX, LTX_NAME, LTX_LIMITS)] }),
      'GET /api/v1/models': () => ({ items: [model(LTX, LTX_NAME, ['t2v'])] }),
      'POST /api/v1/estimate': () => feasible(LTX),
      'POST /api/v1/jobs': (body) => (submitted = job(body as JobRequest)),
      [`GET /api/v1/jobs/${JOB_ID}`]: () => new Promise((resolve) => answers.push((fields) => resolve({ ...submitted, ...fields }))),
    });
    await screen.findByRole('option', { name: LTX_NAME });
    enterPrompt();
    fireEvent.click(await screen.findByRole('button', { name: 'Generate' }));
    const panel = await screen.findByRole('region', { name: 'Job' });
    act(() => before(source()));
    /** The stream drops and opens again, which sends a reload of its own. */
    const reopen = async () => {
      const sent = answers.length;
      act(() => source().onerror?.(new Event('error')));
      act(() => source().open());
      await waitFor(() => expect(answers).toHaveLength(sent + 1));
    };
    await reopen();
    const bar = () => within(panel).getByRole('progressbar');
    /** Answer a held reload, the latest by default, and let the view take it. */
    const reload = async (fields: Partial<Job>, index = answers.length - 1) => {
      answers[index]?.(fields);
      await act(() => new Promise((resolve) => window.setTimeout(resolve, 50)));
    };
    return { source, bar, reload, reopen };
  }

  it('keeps a live state that arrived while the reload after a reopen was on its way', async () => {
    const { source, bar, reload } = await reopenWithHeldReload((stream) => stream.emit('state', event('state', 2, { state: 'leased' })));
    expect(bar().getAttribute('aria-label')).toBe('Starting');

    act(() => source().emit('state', event('state', 3, { state: 'running' })));
    expect(bar().getAttribute('aria-label')).toBe('Running');
    // The core read the job before it started running.
    await reload({ state: 'leased' });
    expect(bar().getAttribute('aria-label')).toBe('Running');

    act(() => source().emit('state', event('state', 4, { state: 'succeeded', outputs: [OUTPUT_SHA] })));
    expect(bar().getAttribute('aria-label')).toBe('Done');
  });

  it('takes the reloaded state but keeps live progress that arrived while the reload was on its way', async () => {
    const { source, bar, reload } = await reopenWithHeldReload();
    expect(bar().getAttribute('aria-label')).toBe('Queued');

    // The stream that opened anew missed "leased" and "running"; progress follows live.
    act(() => source().emit('progress', event('progress', 7, { phase: 'denoise', step: 7, total_steps: 8, percent: 87.5 })));
    await reload({ state: 'running', progress: { phase: 'denoise', step: 5, total_steps: 8, percent: 62.5 } });
    expect(bar().getAttribute('aria-label')).toBe('Step 7/8');
    expect(bar().getAttribute('aria-valuenow')).toBe('88');
  });

  // The guard must not be stricter than "an event arrived meanwhile": a reload may move the state back.
  it('takes a reload that finds the job queued again when no event arrived meanwhile', async () => {
    const { bar, reload } = await reopenWithHeldReload((stream) => stream.emit('state', event('state', 3, { state: 'running' })));
    expect(bar().getAttribute('aria-label')).toBe('Running');

    // The worker was lost while the stream was down, and the scheduler queued the job again.
    await reload({ state: 'queued' });
    expect(bar().getAttribute('aria-label')).toBe('Queued');
  });

  it('takes the reloaded progress when only a log event arrived while the reload was on its way', async () => {
    const { source, bar, reload } = await reopenWithHeldReload((stream) => {
      stream.emit('state', event('state', 2, { state: 'running' }));
      stream.emit('progress', event('progress', 3, { phase: 'denoise', step: 2, total_steps: 8, percent: 25 }));
    });
    expect(bar().getAttribute('aria-label')).toBe('Step 2/8');

    act(() => source().emit('log', event('log', 6, { message: 'Cancel requested; the worker stops the job at its next check.' })));
    await reload({ state: 'running', progress: { phase: 'denoise', step: 5, total_steps: 8, percent: 62.5 } });
    expect(bar().getAttribute('aria-label')).toBe('Step 5/8');
    expect(bar().getAttribute('aria-valuenow')).toBe('63');
  });

  it('takes only the latest reload when the stream reopens again before the first reload answered', async () => {
    const { bar, reload, reopen } = await reopenWithHeldReload((stream) => stream.emit('state', event('state', 2, { state: 'leased' })));
    await reopen();
    expect(bar().getAttribute('aria-label')).toBe('Starting');

    // The newer reload finds the job running; the older one, answered last, read it before it started.
    await reload({ state: 'running' }, 1);
    expect(bar().getAttribute('aria-label')).toBe('Running');
    await reload({ state: 'leased' }, 0);
    expect(bar().getAttribute('aria-label')).toBe('Running');
  });

  it('shows readable upload refusals', async () => {
    let answer: unknown = new StatusAnswer(413);
    renderView({
      'GET /api/v1/capabilities': () => ({ items: [entry('i2v', LTX, LTX_NAME, LTX_LIMITS)] }),
      'GET /api/v1/models': () => ({ items: [model(LTX, LTX_NAME, ['i2v'])] }),
      'POST /api/v1/estimate': () => feasible(LTX),
      'POST /api/v1/assets': () => answer,
    });
    await screen.findByRole('option', { name: LTX_NAME });
    const choose = (name: string, type: string) =>
      fireEvent.change(screen.getByLabelText('Start image file'), { target: { files: [new File([new Uint8Array([1])], name, { type })] } });

    choose('big.png', 'image/png');
    expect((await screen.findByRole('alert')).textContent).toBe('The image is too large for the core, so it was not uploaded.');

    answer = new StatusAnswer(415);
    choose('odd.png', 'image/png');
    await waitFor(() =>
      expect(screen.getByRole('alert').textContent).toBe('The core refused the file type, so the image was not uploaded; choose a PNG, JPEG or WebP image.'),
    );

    // The core's own refusals (422) carry a readable detail.
    answer = new ProblemAnswer(422, 'Invalid request', 'Unsupported media type image/png.');
    choose('odd.png', 'image/png');
    await waitFor(() => expect(screen.getByRole('alert').textContent).toBe('Unsupported media type image/png.'));

    choose('anim.gif', 'image/gif');
    expect(screen.getByRole('alert').textContent).toBe('anim.gif is image/gif, so it is not uploaded; choose a PNG, JPEG or WebP image.');
    expect(screen.queryByRole('img', { name: 'Start image preview' })).toBeNull();
  });

  it('follows a change of the routed model once, fitting the fields to its limits without a loop', async () => {
    // The router picks Wan for private requests and LTX for public ones.
    const { calls } = renderView({
      'GET /api/v1/capabilities': () => ({ items: [entry('t2v', LTX, LTX_NAME, LTX_LIMITS), entry('t2v', WAN, WAN_NAME, WAN_LIMITS)] }),
      'GET /api/v1/models': () => ({ items: [model(LTX, LTX_NAME, ['t2v']), model(WAN, WAN_NAME, ['t2v'])] }),
      'POST /api/v1/estimate': (body) => feasible((body as JobRequest).data_class === 'public' ? LTX : WAN),
    });
    await screen.findByRole('option', { name: WAN_NAME });
    // No model known yet: the fields wait for one.
    expect(framesInput().disabled).toBe(true);
    enterPrompt();

    await screen.findByText(`Choices of ${WAN_NAME}, the model the router picked.`);
    expect(optionTexts('Frame rate')).toStrictEqual(['Model default', '16 fps']);
    expect(optionTexts('Resolution')).toStrictEqual(['Model default', '1280x720', '832x480']);
    fireEvent.change(select('Resolution'), { target: { value: '1280x720' } });
    fireEvent.change(select('Frame rate'), { target: { value: '16' } });
    // 0 is below the grid: the button and the estimate say what the field needs, and leaving it snaps to the minimum.
    fireEvent.change(framesInput(), { target: { value: '0' } });
    expect(screen.getByRole('button', { name: 'Frames must be 5 + a multiple of 4, up to 737' })).toBeTruthy();
    expect(within(screen.getByRole('region', { name: 'Estimate' })).getByText('Frames must be 5 + a multiple of 4, up to 737.')).toBeTruthy();
    fireEvent.blur(framesInput());
    expect(framesInput().value).toBe('5');
    setFrames('30');
    // Off Wan's grid (5 + 4n): snapped when the field is left.
    expect(framesInput().value).toBe('29');
    await settled(calls);
    expect(estimates(calls).at(-1)?.params).toStrictEqual({ seed: null, resolution: '1280x720', frames: 29, fps: 16 });

    // A public request routes to LTX: its limits replace Wan's; what LTX lacks falls back to its default or snaps.
    fireEvent.click(screen.getByRole('radio', { name: 'Public' }));
    await screen.findByText(`Choices of ${LTX_NAME}, the model the router picked.`);
    await waitFor(() => expect(framesInput().value).toBe('33'));
    expect(optionTexts('Frame rate')).toStrictEqual(['Model default', '24 fps']);
    expect(select('Resolution').value).toBe('');
    expect(select('Frame rate').value).toBe('');
    expect(screen.getByText('17 + a multiple of 8, up to 737; empty = model default')).toBeTruthy();

    const before = estimates(calls).length;
    const after = await settled(calls);
    // At most the public request and the fitted one, then quiet.
    expect(after - before).toBeLessThanOrEqual(2);
    expect(estimates(calls).at(-1)).toMatchObject({ data_class: 'public' });
    expect(estimates(calls).at(-1)?.params).toStrictEqual({ seed: null, frames: 33 });
    expect(await screen.findByRole('button', { name: 'Generate' })).toBeTruthy();
  }, SLOW_TEST_MS);

  it('snaps at most once per edit when every snap moves the route to a model with another grid', async () => {
    // Two models whose grids share no count, and a router that answers with the other one on every call:
    // snapping on every route change would never stop.
    const P: Limits = { resolutions: [], max_frames: 400, min_frames: 8, frames_step: 8, fps: [] };
    const Q: Limits = { resolutions: [], max_frames: 404, min_frames: 4, frames_step: 8, fps: [] };
    let call = 0;
    const { calls } = renderView({
      'GET /api/v1/capabilities': () => ({ items: [entry('t2v', 'model-p', 'Model P', P), entry('t2v', 'model-q', 'Model Q', Q)] }),
      'GET /api/v1/models': () => ({ items: [model('model-p', 'Model P', ['t2v']), model('model-q', 'Model Q', ['t2v'])] }),
      'POST /api/v1/estimate': () => feasible(call++ % 2 === 0 ? 'model-p' : 'model-q'),
    });
    await screen.findByRole('option', { name: 'Model Q' });
    enterPrompt();
    await screen.findByText('Choices of Model P, the model the router picked.');

    setFrames('16'); // on P's grid
    await screen.findByText('Choices of Model Q, the model the router picked.');
    await waitFor(() => expect(framesInput().value).toBe('20')); // snapped once, to Q's grid
    await screen.findByText('Choices of Model P, the model the router picked.');

    // Prompt, edit, one snap; then quiet (a slow runner may merge requests, never add any).
    expect(await settled(calls)).toBeLessThanOrEqual(3);
    // Left off P's grid: the request waits for the user instead of snapping again.
    expect(framesInput().value).toBe('20');
    expect(framesInput().getAttribute('aria-invalid')).toBe('true');
    expect(screen.getByRole('button', { name: 'Frames must be 8 + a multiple of 8, up to 400' })).toBeTruthy();
  }, SLOW_TEST_MS);

  it('clears resolution, frames and frame rate when the capability changes, so no kept value blocks the new route', async () => {
    const Z_LIMITS: Limits = { resolutions: ['1440x1440', '1024x1024'], max_frames: null, min_frames: null, frames_step: null, fps: [] };
    // LTX refuses a resolution it does not list, as the router does.
    const { calls } = renderView({
      'GET /api/v1/capabilities': () => ({ items: [entry('t2i', 'z-image-turbo', 'Z-Image Turbo 6B', Z_LIMITS), entry('t2v', LTX, LTX_NAME, LTX_LIMITS)] }),
      'GET /api/v1/models': () => ({ items: [model('z-image-turbo', 'Z-Image Turbo 6B', ['t2i']), model(LTX, LTX_NAME, ['t2v'])] }),
      'POST /api/v1/estimate': (body) => {
        const request = body as JobRequest;
        if (request.capability === 't2i') return feasible('z-image-turbo');
        const resolution = request.params?.resolution;
        if (resolution && !(LTX_LIMITS.resolutions ?? []).includes(resolution))
          return new ProblemAnswer(409, 'No worker can run this request', `ltx-2.3-distilled-22b does not support ${resolution}`);
        return feasible(LTX);
      },
    });
    await screen.findByRole('option', { name: 'Z-Image Turbo 6B' });
    expect(select('Capability').value).toBe('t2i');
    enterPrompt();
    await screen.findByText('Choices of Z-Image Turbo 6B, the model the router picked.');
    fireEvent.change(select('Resolution'), { target: { value: '1440x1440' } });
    await waitFor(() => expect(estimates(calls).at(-1)?.params).toStrictEqual({ seed: null, resolution: '1440x1440' }));

    fireEvent.change(select('Capability'), { target: { value: 't2v' } });
    expect(select('Resolution').value).toBe('');
    await screen.findByText(`Choices of ${LTX_NAME}, the model the router picked.`);
    expect(select('Resolution').disabled).toBe(false);
    expect(estimates(calls).at(-1)).toMatchObject({ capability: 't2v', params: { seed: null } });
    expect(estimates(calls).at(-1)?.params).toStrictEqual({ seed: null });
    expect(await screen.findByRole('button', { name: 'Generate' })).toBeTruthy();
  });

  it('clears resolution, frames and frame rate when unpinning leaves no model to offer them', async () => {
    // Wan is not installed, so no estimate pinned to it routes; LTX refuses a resolution it does not list.
    const { calls } = renderView({
      'GET /api/v1/capabilities': () => ({ items: [entry('t2v', LTX, LTX_NAME, LTX_LIMITS), entry('t2v', WAN, WAN_NAME, WAN_LIMITS)] }),
      'GET /api/v1/models': () => ({ items: [model(LTX, LTX_NAME, ['t2v']), model(WAN, WAN_NAME, ['t2v'])] }),
      'POST /api/v1/estimate': (body) => {
        const request = body as JobRequest;
        if (request.model === WAN) return new ProblemAnswer(409, 'No worker can run this request', 'wan-2.2-t2v-14b has no installed quantization');
        const resolution = request.params?.resolution;
        if (resolution && !(LTX_LIMITS.resolutions ?? []).includes(resolution))
          return new ProblemAnswer(409, 'No worker can run this request', `ltx-2.3-distilled-22b does not support ${resolution}`);
        return feasible(LTX);
      },
    });
    await screen.findByRole('option', { name: WAN_NAME });
    pinModel(WAN);
    enterPrompt();
    await screen.findByText(`Choices of ${WAN_NAME}.`);
    fireEvent.change(select('Resolution'), { target: { value: '1280x720' } });
    fireEvent.change(select('Frame rate'), { target: { value: '16' } });
    setFrames('29');
    await waitFor(() => expect(estimates(calls).at(-1)).toMatchObject({ model: WAN, params: { resolution: '1280x720', frames: 29, fps: 16 } }));
    // No estimate has routed yet, so the hint asks for a pin rather than a prompt.
    pinModel('');
    expect(screen.getByText('Pin a model to set these; no estimate has named a model yet.')).toBeTruthy();

    await screen.findByText(`Choices of ${LTX_NAME}, the model the router picked.`);
    expect(select('Resolution').value).toBe('');
    expect(framesInput().value).toBe('');
    expect(select('Frame rate').value).toBe('');
    expect(estimates(calls).at(-1)).toMatchObject({ model: null });
    expect(estimates(calls).at(-1)?.params).toStrictEqual({ seed: null });
    expect(await screen.findByRole('button', { name: 'Generate' })).toBeTruthy();
  });

  it('hides frames and frame rate for still images and sends neither', async () => {
    const { calls } = renderView({
      'GET /api/v1/capabilities': () => ({ items: [entry('t2i', LTX, LTX_NAME, LTX_LIMITS)] }),
      'GET /api/v1/models': () => ({ items: [model(LTX, LTX_NAME, ['t2i'])] }),
      'POST /api/v1/estimate': () => feasible(LTX),
    });
    await screen.findByRole('option', { name: LTX_NAME });
    enterPrompt();
    await screen.findByText(`Choices of ${LTX_NAME}, the model the router picked.`);
    expect(screen.queryByRole('spinbutton', { name: 'Frames' })).toBeNull();
    expect(screen.queryByRole('combobox', { name: 'Frame rate' })).toBeNull();
    expect(screen.queryByLabelText('Start image file')).toBeNull();
    fireEvent.change(select('Resolution'), { target: { value: '832x448' } });
    await waitFor(() => expect(estimates(calls).at(-1)?.params).toStrictEqual({ seed: null, resolution: '832x448' }));
    expect(await screen.findByRole('button', { name: 'Generate' })).toBeTruthy();
  });

  it('offers only the capabilities a model offers, so no i2i while LTX-2 makes clips and stills only', async () => {
    renderView({
      'GET /api/v1/capabilities': () => ({
        items: [entry('t2i', LTX, LTX_NAME, LTX_LIMITS), entry('t2v', LTX, LTX_NAME, LTX_LIMITS), entry('i2v', LTX, LTX_NAME, LTX_LIMITS)],
      }),
      'GET /api/v1/models': () => ({ items: [model(LTX, LTX_NAME, ['t2v', 'i2v', 't2i'])] }),
      'POST /api/v1/estimate': () => feasible(LTX),
    });
    await screen.findByRole('option', { name: LTX_NAME });
    expect(optionTexts('Capability')).toStrictEqual(['t2i', 't2v', 'i2v']);
  });

  it('answers an i2i request no model offers with the usual reason, not an error', async () => {
    // With no capability listed the view offers every capability, i2i included; the core finds no model for it.
    const NO_MODEL: Estimate = { feasible: false, requires_approval: false, cost_eur: 0, reasons: ['feasibility: no registry model offers i2i'] };
    const { calls } = renderView({
      'GET /api/v1/capabilities': () => ({ items: [] }),
      'GET /api/v1/models': () => ({ items: [] }),
      'POST /api/v1/estimate': () => NO_MODEL,
      'POST /api/v1/assets': () => INPUT,
    });
    await waitFor(() => expect(optionTexts('Capability')).toContain('i2i'));
    fireEvent.change(select('Capability'), { target: { value: 'i2i' } });
    enterPrompt();
    await screen.findByRole('button', { name: 'Add an input image' });
    fireEvent.change(screen.getByLabelText('Input image file'), { target: { files: [new File([new Uint8Array([137, 80, 78, 71])], 'in.png', { type: 'image/png' })] } });

    expect(await screen.findByRole('button', { name: 'No model can run this request' })).toBeTruthy();
    expect(estimates(calls).at(-1)).toMatchObject({ capability: 'i2i', model: null, inputs: [{ sha256: INPUT_SHA, role: 'start' }] });
    expect(screen.getByText('feasibility: no registry model offers i2i')).toBeTruthy();
    expect(screen.queryByRole('alert')).toBeNull();
  });
});

describe('GenerateView presets', () => {
  function preset(id: string, name: string, models: string[], capability: CapabilityEntry['capability'] = 't2v'): PresetSummary {
    return {
      id,
      name,
      recipe: { id, version: 1 },
      description: `${name} description`,
      category: 'camera',
      capability,
      needs_start_frame: false,
      models,
      loras: [],
      model_here: true,
      runs_here: true,
      usage_count: 0,
      bundled: true,
    };
  }
  const routes: Routes = {
    'GET /api/v1/capabilities': () => ({ items: [entry('t2v', LTX, LTX_NAME, LTX_LIMITS), entry('t2v', WAN, WAN_NAME, WAN_LIMITS)] }),
    'GET /api/v1/models': () => ({ items: [model(LTX, LTX_NAME, ['t2v']), model(WAN, WAN_NAME, ['t2v'])] }),
    'GET /api/v1/presets': () => ({
      items: [preset('dolly', 'Dolly in', [LTX, WAN]), preset('orbit', 'Orbit', [WAN]), preset('noir', 'Noir', [LTX], 't2i'), preset('none', 'Nowhere', [])],
    }),
    'POST /api/v1/estimate': () => feasible(LTX),
  };

  it('a tile adds its recipe to the request, and pressing it again takes it out', async () => {
    const { calls } = renderView(routes);
    const dolly = await screen.findByRole('button', { name: /Dolly in/ });
    // Only the presets of the chosen capability with a model that runs them.
    expect(screen.queryByRole('button', { name: /Noir/ })).toBeNull();
    expect(screen.queryByRole('button', { name: /Nowhere/ })).toBeNull();
    enterPrompt();
    fireEvent.click(dolly);
    expect(dolly.getAttribute('aria-pressed')).toBe('true');
    await waitFor(() => expect(estimates(calls).at(-1)).toMatchObject({ recipe: { id: 'dolly', version: 1 } }));
    expect(screen.getByText(/Dolly in description/)).toBeTruthy();
    fireEvent.click(dolly);
    await waitFor(() => expect(estimates(calls).at(-1)?.recipe ?? null).toBeNull());
  });

  it('a pinned model hides the presets that do not run with it, and a hidden preset leaves the request', async () => {
    const { calls } = renderView(routes);
    fireEvent.click(await screen.findByRole('button', { name: /Orbit/ }));
    enterPrompt();
    await waitFor(() => expect(estimates(calls).at(-1)).toMatchObject({ recipe: { id: 'orbit', version: 1 } }));
    pinModel(LTX);
    expect(screen.queryByRole('button', { name: /Orbit/ })).toBeNull();
    expect(screen.getByRole('button', { name: /Dolly in/ })).toBeTruthy();
    await waitFor(() => expect(estimates(calls).at(-1)).toMatchObject({ model: LTX, recipe: null }));
  });

  it('shows no tiles and no error when the presets cannot load', async () => {
    const { calls } = renderView({ ...routes, 'GET /api/v1/presets': () => new ProblemAnswer(500, 'Server error', 'It broke.') });
    enterPrompt();
    await waitFor(() => expect(estimates(calls).length).toBeGreaterThan(0));
    expect(screen.queryByRole('group', { name: 'Preset' })).toBeNull();
    expect(screen.queryByRole('alert')).toBeNull();
  });
});

describe('GenerateView cast', () => {
  function member(id: string, name: string, dataClass: 'private' | 'biometric'): CastSummary {
    return {
      id: id.repeat(32),
      kind: dataClass === 'biometric' ? 'person' : 'fictional',
      name,
      description: null,
      data_class: dataClass,
      references: ['c'.repeat(64)],
      consent: null,
      version: 1,
      shots: 0,
      created_at: CREATED,
      updated_at: CREATED,
    };
  }
  const routes: Routes = {
    'GET /api/v1/capabilities': () => ({ items: [entry('t2v', LTX, LTX_NAME, LTX_LIMITS)] }),
    'GET /api/v1/models': () => ({ items: [model(LTX, LTX_NAME, ['t2v'])] }),
    'GET /api/v1/cast': () => ({ items: [member('a', 'Rook', 'private'), member('b', 'Mara', 'biometric')] }),
    'POST /api/v1/estimate': () => feasible(LTX),
  };

  it('a cast member joins the request, and a real person says the job stays on this PC', async () => {
    const { calls } = renderView(routes);
    const mara = await screen.findByRole('button', { name: 'Mara' });
    enterPrompt();
    fireEvent.click(mara);
    fireEvent.click(screen.getByRole('button', { name: 'Rook' }));
    await waitFor(() => expect(estimates(calls).at(-1)).toMatchObject({ cast: ['b'.repeat(32), 'a'.repeat(32)] }));
    expect(screen.getByText(/A real person is Biometric: this job stays on this PC/)).toBeTruthy();
    fireEvent.click(mara);
    await waitFor(() => expect(estimates(calls).at(-1)).toMatchObject({ cast: ['a'.repeat(32)] }));
  });
});
