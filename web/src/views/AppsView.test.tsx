import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, describe, expect, it } from 'vitest';

import type { AppSummary, Asset, Job, JobRequest } from '../api/client';
import { EventsProvider } from '../api/events';
import { stubApi, type ApiCall, type Routes } from '../test/api';
import { stubEventSource } from '../test/events';
import { AppsView } from './AppsView';

const SHA = 'a'.repeat(64);
const COVER = 'c'.repeat(64);
const CREATED = '2026-12-05T12:00:00Z';
const CAST_ID = 'f'.repeat(32);

function app(id: string, fields: Partial<AppSummary> = {}): AppSummary {
  return {
    id,
    name: id,
    recipe: { id, version: 1 },
    description: null,
    category: 'film',
    icon: null,
    featured: false,
    capability: 'i2v',
    prompt: { label: 'What happens', placeholder: null, default: 'natural motion' },
    inputs: [{ role: 'start', label: 'Photo', media: ['image'], cast: false }],
    parameters: [],
    output: { media: ['video'], description: 'A short clip' },
    steps: [],
    duration_s: null,
    runs_here: true,
    missing: [],
    usage_count: 0,
    bundled: true,
    ...fields,
  };
}

const PHOTO_TO_CLIP = app('photo-to-clip', { name: 'Photo to clip', featured: true });
const LOOP = app('loop-for-socials', { name: 'Loop for socials', category: 'social', runs_here: false, missing: ['i2v'] });
const UPSCALE = app('upscale-and-restore', {
  name: 'Upscale and restore',
  category: 'utility',
  capability: 'upscale',
  prompt: { label: null, placeholder: null, default: 'Upscale and restore' },
  inputs: [{ role: 'start', label: 'Image or clip', media: ['image', 'video'], cast: false }],
  parameters: [{ name: 'scale', label: 'Factor', kind: 'choice', default: 2, choices: [2, 3, 4], minimum: null, maximum: null, description: null }],
  output: { media: ['image', 'video'], description: 'Larger and cleaner' },
});
const SHEET = app('character-sheet', {
  name: 'Character sheet',
  capability: 'i2i',
  prompt: { label: 'Notes', placeholder: null, default: 'same outfit' },
  inputs: [{ role: 'start', label: 'Reference', media: ['image'], cast: true }],
  output: { media: ['image'], description: 'One sheet' },
});
const APPS = [PHOTO_TO_CLIP, LOOP, UPSCALE, SHEET];

function asset(sha256: string, mediaType = 'image/png'): Asset {
  return {
    sha256,
    media_type: mediaType,
    size_bytes: 2048,
    data_class: 'private',
    job_id: null,
    created_at: CREATED,
    favourite: false,
    poster: false,
    provenance: { schema: 'cinewright.provenance/1', asset: { sha256, media_type: mediaType, size_bytes: 2048 }, created_at: CREATED },
  };
}

function job(request: JobRequest): Job {
  return { id: 'job-1', kind: 'generation', generation_id: 'job-1', variation: 0, state: 'queued', request, client: 'ui', created_at: CREATED, outputs: [] };
}

const ESTIMATE = {
  feasible: true,
  route: { host_id: 'local', model_id: 'seedvr2-3b', quant: 'bf16', engine: 'wan2gp' },
  eta_seconds: null,
  cost_eur: 0,
  requires_approval: false,
  reasons: [],
};

function renderView(hash: string, routes: Routes = {}): ApiCall[] {
  window.location.hash = hash;
  const source = stubEventSource();
  const calls = stubApi({ 'GET /api/v1/apps': () => ({ items: APPS }), 'POST /api/v1/estimate': () => ESTIMATE, ...routes });
  render(
    <EventsProvider>
      <AppsView />
    </EventsProvider>,
  );
  act(() => source().open());
  return calls;
}

const posted = (calls: ApiCall[], path: string) => calls.filter((call) => call.method === 'POST' && call.path === path).map((call) => call.body as JobRequest);

describe('AppsView', () => {
  afterEach(() => {
    window.location.hash = '';
  });

  it('shows the featured app large, the others as cards, and filters by category', async () => {
    renderView('#/apps');
    const featured = await screen.findByRole('list', { name: 'Featured app' });
    expect(featured.textContent).toContain('Photo to clip');
    expect(screen.getByRole('list', { name: 'Apps' }).textContent).not.toContain('Photo to clip');
    expect(screen.getByText('Needs a model for image to video')).toBeTruthy();
    const starts = screen.getAllByRole('link', { name: 'Start' }).map((link) => link.getAttribute('href'));
    expect(starts).toContain('#/apps/photo-to-clip');
    fireEvent.click(screen.getByRole('button', { name: 'Social' }));
    expect(screen.queryByRole('list', { name: 'Featured app' })).toBeNull();
    expect(screen.getByRole('heading', { name: 'Loop for socials' })).toBeTruthy();
    expect(screen.queryByRole('heading', { name: 'Character sheet' })).toBeNull();
  });

  it('runs an app that asks for no text: the file, the typed choice and the default prompt go to the recipe', async () => {
    const calls = renderView('#/apps/upscale-and-restore', {
      'POST /api/v1/assets': () => asset(SHA, 'video/mp4'),
      'POST /api/v1/jobs': (body) => job(body as JobRequest),
    });
    expect(await screen.findByRole('heading', { name: 'Upscale and restore' })).toBeTruthy();
    expect(screen.queryByRole('textbox')).toBeNull();
    expect(screen.getByRole('button', { name: 'Add the image or clip' })).toHaveProperty('disabled', true);
    const clip = new File([new Uint8Array([0, 0, 0, 24])], 'clip.mp4', { type: 'video/mp4' });
    fireEvent.change(screen.getByLabelText('Image or clip file'), { target: { files: [clip] } });
    expect(await screen.findByText('Enlarged with its frames and sound')).toBeTruthy();
    fireEvent.change(screen.getByRole('combobox', { name: 'Factor' }), { target: { value: '2' } });
    const start = await screen.findByRole('button', { name: 'Start' });
    await waitFor(() => expect(start).toHaveProperty('disabled', false));
    fireEvent.click(start);
    await waitFor(() => expect(posted(calls, '/api/v1/jobs')).toHaveLength(1));
    const sent = posted(calls, '/api/v1/jobs')[0];
    expect(sent).toMatchObject({
      capability: 'upscale',
      prompt: 'Upscale and restore',
      inputs: [{ sha256: SHA, role: 'start' }],
      recipe: { id: 'upscale-and-restore', version: 1, params: { scale: 4 } },
      cast: [],
    });
    expect(calls.find((call) => call.path === '/api/v1/assets')?.headers['Content-Type']).toBe('video/mp4');
  });

  it('fills an input from a cast entry, whose entry joins the request', async () => {
    const calls = renderView('#/apps/character-sheet', {
      'GET /api/v1/cast': () => ({ items: [{ id: CAST_ID, kind: 'fictional', name: 'Mara', references: [COVER], data_class: 'private', version: 1 }] }),
      [`GET /api/v1/assets/${COVER}`]: () => asset(COVER),
    });
    const pick = await screen.findByRole('combobox', { name: 'Reference from Cast' });
    fireEvent.change(pick, { target: { value: CAST_ID } });
    expect(await screen.findByText('The cover image of Mara; the cast entry joins the job.')).toBeTruthy();
    fireEvent.change(screen.getByRole('textbox', { name: /Notes/ }), { target: { value: 'cartoon style' } });
    await waitFor(() => expect(posted(calls, '/api/v1/estimate').length).toBeGreaterThan(0));
    const estimated = posted(calls, '/api/v1/estimate').at(-1);
    expect(estimated).toMatchObject({ capability: 'i2i', prompt: 'cartoon style', inputs: [{ sha256: COVER, role: 'start' }], cast: [CAST_ID] });
  });

  it('says so when an app does not exist', async () => {
    renderView('#/apps/nothing-here');
    expect(await screen.findByText('This app does not exist')).toBeTruthy();
  });
});
