import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { afterEach, beforeAll, describe, expect, it, vi } from 'vitest';

import type { Asset, CastLora, CastSummary } from '../api/client';
import { ProblemAnswer, StatusAnswer, stubApi, type Routes } from '../test/api';
import { CastView } from './CastView';

vi.mock('../lib/frame', async (original) => ({
  ...(await original<typeof import('../lib/frame')>()),
  // jsdom decodes no video and draws no canvas: the still is a file named like the real one.
  captureFrame: vi.fn(async (_video: HTMLVideoElement, name: string) => new File([new Uint8Array([137, 80, 78, 71])], name, { type: 'image/png' })),
}));

const ITEM = '7'.repeat(64);
const FRAME = '8'.repeat(64);

function libraryItem(fields: Partial<Asset> = {}): Asset {
  return {
    sha256: ITEM,
    media_type: 'image/png',
    size_bytes: 2048,
    data_class: 'public',
    job_id: 'job-1',
    created_at: CREATED,
    favourite: false,
    poster: false,
    provenance: {
      schema: 'cinewright.provenance/1',
      asset: { sha256: ITEM, media_type: 'image/png', size_bytes: 2048 },
      prompt: 'A thief on a rooftop',
      created_at: CREATED,
      job_id: 'job-1',
    },
    ...fields,
  } as Asset;
}

const CREATED = '2026-12-05T08:00:00Z';
const PHOTO = 'c'.repeat(64);
const CONSENT_TEXT = 'This is a real person’s face. The person shown agreed.';

function member(fields: Partial<CastSummary> = {}): CastSummary {
  return {
    id: 'a'.repeat(32),
    kind: 'fictional',
    name: 'Rook',
    description: 'a thief in a grey coat',
    data_class: 'private',
    references: [PHOTO],
    consent: null,
    version: 1,
    shots: 14,
    created_at: CREATED,
    updated_at: CREATED,
    ...fields,
  };
}

function lora(fields: Partial<CastLora> = {}): CastLora {
  return {
    id: 'd'.repeat(32),
    family: 'FLUX.2 Klein 4B',
    model_id: 'flux2-klein-4b',
    models: ['flux2-klein-4b'],
    sha256: 'e'.repeat(64),
    size_bytes: 1000,
    steps: 1500,
    rank: 16,
    images: 6,
    cast_version: 1,
    weight: 1,
    job_id: 'f'.repeat(32),
    created_at: CREATED,
    ...fields,
  };
}

function renderView(routes: Routes) {
  const calls = stubApi({ 'GET /api/v1/cast/consent': () => ({ version: 1, text: CONSENT_TEXT }), ...routes });
  render(<CastView />);
  return calls;
}

function photo(name = 'face.png') {
  return new File([new Uint8Array([137, 80, 78, 71])], name, { type: 'image/png' });
}

afterEach(() => {
  window.location.hash = '';
});

beforeAll(() => {
  // jsdom has no modal dialogs.
  HTMLDialogElement.prototype.showModal = function showModal(this: HTMLDialogElement) {
    this.setAttribute('open', '');
  };
  HTMLDialogElement.prototype.close = function close(this: HTMLDialogElement) {
    this.removeAttribute('open');
    this.dispatchEvent(new Event('close'));
  };
});

describe('CastView', () => {
  it('lists the cast with kind, data class and shots', async () => {
    renderView({ 'GET /api/v1/cast': () => ({ items: [member(), member({ id: 'b'.repeat(32), name: 'Mara', kind: 'person', data_class: 'biometric', shots: 1 })] }) });
    expect(await screen.findByRole('heading', { name: 'Rook' })).toBeTruthy();
    expect(screen.getByText('Fictional · in 14 shots')).toBeTruthy();
    expect(screen.getByText('Real person · in 1 shot')).toBeTruthy();
    expect(screen.getByText('Biometric')).toBeTruthy();
  });

  it('recommends a description and flags an entry without one', async () => {
    renderView({ 'GET /api/v1/cast': () => ({ items: [member({ description: null })] }) });
    expect(await screen.findByText('No description: models that use the photos may not keep the look.')).toBeTruthy();
  });

  it('shows an empty state without entries', async () => {
    renderView({ 'GET /api/v1/cast': () => ({ items: [] }) });
    expect(await screen.findByText('No cast members yet')).toBeTruthy();
  });

  it('a real person needs the consent before saving, and photos upload as Biometric', async () => {
    let created: unknown;
    const calls = renderView({
      'GET /api/v1/cast': () => ({ items: [] }),
      'POST /api/v1/assets': () => ({ sha256: PHOTO, media_type: 'image/png', size_bytes: 4, data_class: 'biometric', created_at: CREATED, provenance: {} }),
      'POST /api/v1/cast': (body) => {
        created = body;
        return member({ kind: 'person', name: 'Mara', data_class: 'biometric' });
      },
    });
    fireEvent.click(await screen.findByRole('button', { name: 'New cast member' }));
    fireEvent.change(screen.getByRole('textbox', { name: 'Name' }), { target: { value: 'Mara' } });
    fireEvent.click(screen.getByRole('button', { name: 'Person' }));
    fireEvent.change(screen.getByLabelText('Photos'), { target: { files: [photo()] } });
    expect(await screen.findByText(CONSENT_TEXT)).toBeTruthy();
    const save = screen.getByRole('button', { name: 'Confirm consent and save' });
    expect(save.hasAttribute('disabled')).toBe(true);
    fireEvent.change(screen.getByRole('textbox', { name: 'Who agreed' }), { target: { value: 'Mara Schmidt' } });
    fireEvent.click(screen.getByRole('checkbox', { name: /I have Mara Schmidt's consent/ }));
    expect(save.hasAttribute('disabled')).toBe(false);
    fireEvent.click(save);
    await waitFor(() => expect(created).toBeDefined());
    expect(calls.find((call) => call.path === '/api/v1/assets')?.query).toEqual({ data_class: 'biometric' });
    expect(created).toEqual({
      kind: 'person',
      name: 'Mara',
      description: null,
      references: [PHOTO],
      data_class: null,
      consent: { subject: 'Mara Schmidt', text_version: 1, confirmed: true },
    });
  });

  it('says why an entry was not saved', async () => {
    renderView({
      'GET /api/v1/cast': () => ({ items: [] }),
      'POST /api/v1/assets': () => ({ sha256: PHOTO, media_type: 'image/png', size_bytes: 4, data_class: 'private', created_at: CREATED, provenance: {} }),
      'POST /api/v1/cast': () => new ProblemAnswer(409, 'Conflict', 'A cast entry named Rook exists already; choose another name.'),
    });
    fireEvent.click(await screen.findByRole('button', { name: 'New cast member' }));
    fireEvent.change(screen.getByRole('textbox', { name: 'Name' }), { target: { value: 'Rook' } });
    fireEvent.change(screen.getByLabelText('Photos'), { target: { files: [photo()] } });
    fireEvent.click(screen.getByRole('button', { name: 'Save' }));
    expect(await screen.findByText(/exists already/)).toBeTruthy();
  });

  it('trains a LoRA for an entry after the estimate names the model', async () => {
    let submitted: unknown;
    renderView({
      'GET /api/v1/cast': () => ({ items: [member()] }),
      'POST /api/v1/estimate': () => ({
        feasible: true,
        route: { model_id: 'flux2-klein-4b', quant: 'bf16', host_id: 'local', engine: 'musubi_tuner', reasons: [] },
        reasons: [],
      }),
      'POST /api/v1/jobs': (body) => {
        submitted = body;
        return { id: 'f'.repeat(32) };
      },
    });
    fireEvent.click(await screen.findByRole('button', { name: 'Train a LoRA' }));
    expect(await screen.findByText('Trains for flux2-klein-4b on 1 photo, on this PC. Create jobs go first.')).toBeTruthy();
    fireEvent.click(screen.getByRole('button', { name: 'Start training' }));
    expect(await screen.findByText(/Training queued/)).toBeTruthy();
    expect(submitted).toEqual({
      capability: 'lora_training',
      prompt: 'Rook, a thief in a grey coat',
      cast: ['a'.repeat(32)],
      priority: 'batch',
      data_class: 'private',
      quality: 'balanced',
      count: 1,
      candidates: 1,
      cast_loras: false,
    });
  });

  it('says why an entry cannot train here', async () => {
    renderView({
      'GET /api/v1/cast': () => ({ items: [member()] }),
      'POST /api/v1/estimate': () => ({ feasible: false, reasons: ['feasibility: no registry model offers lora_training'] }),
    });
    fireEvent.click(await screen.findByRole('button', { name: 'Train a LoRA' }));
    expect(await screen.findByText('Training is not possible here yet')).toBeTruthy();
    expect(screen.getByText('feasibility: no registry model offers lora_training')).toBeTruthy();
  });

  it('lists the trained LoRAs and deletes one after asking', async () => {
    let deleted = false;
    renderView({
      'GET /api/v1/cast': () => ({ items: [member({ loras: [lora(), lora({ id: '9'.repeat(32), steps: 800 })] })] }),
      [`DELETE /api/v1/cast/${'a'.repeat(32)}/loras/${'d'.repeat(32)}`]: () => {
        deleted = true;
        return new StatusAnswer(204);
      },
    });
    expect(await screen.findByText('LoRA: FLUX.2 Klein 4B · 1500 steps · 6 photos')).toBeTruthy();
    expect(screen.getByText('LoRA: FLUX.2 Klein 4B · 800 steps · 6 photos (older)')).toBeTruthy();
    fireEvent.click(screen.getByRole('button', { name: 'Delete LoRA FLUX.2 Klein 4B · 1500 steps · 6 photos' }));
    const dialog = await screen.findByRole('dialog');
    fireEvent.click(within(dialog).getByRole('button', { name: 'Delete' }));
    await waitFor(() => expect(deleted).toBe(true));
  });

  it('links each entry to the Library filtered to it', async () => {
    renderView({ 'GET /api/v1/cast': () => ({ items: [member()] }) });
    const link = await screen.findByRole('link', { name: 'Show in Library' });
    expect(link.getAttribute('href')).toBe(`#/library?cast=${'a'.repeat(32)}`);
    expect(screen.getByRole('link', { name: 'Show Rook in the Library' }).getAttribute('href')).toBe(`#/library?cast=${'a'.repeat(32)}`);
  });

  it('starts an entry from a Library image, which becomes the first photo as it is', async () => {
    window.location.hash = `#/cast?from=${ITEM}`;
    let created: unknown;
    const calls = renderView({
      'GET /api/v1/cast': () => ({ items: [] }),
      [`GET /api/v1/assets/${ITEM}`]: () => libraryItem(),
      'POST /api/v1/assets': () => ({ sha256: PHOTO, media_type: 'image/png', size_bytes: 4, data_class: 'private', created_at: CREATED, provenance: {} }),
      'POST /api/v1/cast': (body) => {
        created = body;
        return member();
      },
    });
    expect(await screen.findByRole('img', { name: `Image ${ITEM.slice(0, 8)}` })).toBeTruthy();
    fireEvent.change(screen.getByRole('textbox', { name: 'Name' }), { target: { value: 'Rook' } });
    fireEvent.change(screen.getByPlaceholderText(/What stays the same/), { target: { value: 'a thief in a grey coat' } });
    fireEvent.change(screen.getByLabelText('Photos'), { target: { files: [photo()] } });
    fireEvent.click(screen.getByRole('button', { name: 'Save' }));
    await waitFor(() => expect(created).toBeDefined());
    expect(created).toEqual({
      kind: 'fictional',
      name: 'Rook',
      description: 'a thief in a grey coat',
      references: [ITEM, PHOTO],
      data_class: 'private',
      consent: null,
    });
    expect(calls.filter((call) => call.method === 'POST' && call.path === '/api/v1/assets')).toHaveLength(1); // the image is not uploaded again
    expect(window.location.hash).toBe('#/cast');
  });

  it('makes a Biometric Library item a Person entry that needs the consent', async () => {
    window.location.hash = `#/cast?from=${ITEM}`;
    let created: unknown;
    renderView({
      'GET /api/v1/cast': () => ({ items: [] }),
      [`GET /api/v1/assets/${ITEM}`]: () => libraryItem({ data_class: 'biometric' }),
      'POST /api/v1/cast': (body) => {
        created = body;
        return member({ kind: 'person' });
      },
    });
    expect(await screen.findByText(/The Library item is Biometric/)).toBeTruthy();
    await waitFor(() => expect(screen.getByRole('button', { name: 'Person' }).getAttribute('aria-pressed')).toBe('true'));
    expect(screen.getByRole('button', { name: 'Fictional' }).hasAttribute('disabled')).toBe(true);
    fireEvent.change(screen.getByRole('textbox', { name: 'Name' }), { target: { value: 'Mara' } });
    const save = screen.getByRole('button', { name: 'Confirm consent and save' });
    expect(save.hasAttribute('disabled')).toBe(true); // no way around the consent
    fireEvent.change(screen.getByRole('textbox', { name: 'Who agreed' }), { target: { value: 'Mara Schmidt' } });
    fireEvent.click(screen.getByRole('checkbox', { name: /I have Mara Schmidt's consent/ }));
    fireEvent.click(save);
    await waitFor(() => expect(created).toBeDefined());
    expect(created).toMatchObject({ kind: 'person', references: [ITEM], data_class: null, consent: { subject: 'Mara Schmidt', text_version: 1 } });
  });

  it('keeps an entry from a Private Library item Private', async () => {
    window.location.hash = `#/cast?from=${ITEM}`;
    renderView({ 'GET /api/v1/cast': () => ({ items: [] }), [`GET /api/v1/assets/${ITEM}`]: () => libraryItem({ data_class: 'private' }) });
    expect(await screen.findByText('The Library item is Private, so the entry is too.')).toBeTruthy();
    expect(screen.getByRole('button', { name: 'Public' }).hasAttribute('disabled')).toBe(true);
  });

  it('starts an entry from a Library clip with the frame its player shows, uploaded first', async () => {
    window.location.hash = `#/cast?from=${ITEM}&t=2.5`;
    let created: unknown;
    const calls = renderView({
      'GET /api/v1/cast': () => ({ items: [] }),
      [`GET /api/v1/assets/${ITEM}`]: () => libraryItem({ media_type: 'video/mp4', data_class: 'private' }),
      'POST /api/v1/assets': () => ({ sha256: FRAME, media_type: 'image/png', size_bytes: 4, data_class: 'private', created_at: CREATED, provenance: {} }),
      'POST /api/v1/cast': (body) => {
        created = body;
        return member();
      },
    });
    expect(await screen.findByLabelText(`Clip ${ITEM.slice(0, 8)}`)).toBeTruthy();
    expect(screen.getByText(/the frame the player shows when you save/)).toBeTruthy();
    fireEvent.change(screen.getByRole('textbox', { name: 'Name' }), { target: { value: 'Rook' } });
    fireEvent.click(screen.getByRole('button', { name: 'Save' }));
    await waitFor(() => expect(created).toBeDefined());
    const upload = calls.find((call) => call.method === 'POST' && call.path === '/api/v1/assets');
    expect(upload?.query).toEqual({ data_class: 'private' });
    expect((upload?.rawBody as File).name).toBe(`${ITEM.slice(0, 8)}-0.00s.png`);
    expect(created).toMatchObject({ references: [FRAME], description: null });
  });

  it('curates the reference photos: make a cover, remove one, take over a shot', async () => {
    const SECOND = '1'.repeat(64);
    const SHOT = '2'.repeat(64);
    const patches: unknown[] = [];
    let references = [PHOTO, SECOND];
    const calls = renderView({
      'GET /api/v1/cast': () => ({ items: [member({ references })] }),
      'GET /api/v1/assets': () => ({ items: [libraryItem({ sha256: PHOTO }), libraryItem({ sha256: SHOT })], next_cursor: null }),
      [`PATCH /api/v1/cast/${'a'.repeat(32)}`]: (body) => {
        patches.push(body);
        references = (body as { references: string[] }).references;
        return member({ references, version: patches.length + 1 });
      },
    });
    fireEvent.click(await screen.findByRole('button', { name: 'Photos · 2' }));
    expect(await screen.findByRole('heading', { name: 'Photos of Rook' })).toBeTruthy();
    expect(window.location.hash).toBe(`#/cast?entry=${'a'.repeat(32)}`);
    expect(calls.find((call) => call.path === '/api/v1/assets')?.query).toMatchObject({ cast: 'a'.repeat(32), media: 'image' });
    // the shot list leaves out photos that are references already
    const shots = await screen.findByRole('list', { name: 'Made with Rook' });
    await waitFor(() => expect(within(shots).getAllByRole('listitem')).toHaveLength(1));

    fireEvent.click(screen.getByRole('button', { name: 'Make cover' }));
    await waitFor(() => expect(patches).toEqual([{ references: [SECOND, PHOTO] }]));
    fireEvent.click(await screen.findByRole('button', { name: 'Use shot 22222222 as a reference' }));
    await waitFor(() => expect(patches[1]).toEqual({ references: [SECOND, PHOTO, SHOT] }));
    expect(await screen.findByRole('button', { name: 'Photos · 3' })).toBeTruthy();
    fireEvent.click(screen.getByRole('button', { name: 'Remove reference photo 2' }));
    await waitFor(() => expect(patches[2]).toEqual({ references: [SECOND, SHOT] }));
  });

  it('keeps the last reference photo', async () => {
    renderView({
      'GET /api/v1/cast': () => ({ items: [member()] }),
      'GET /api/v1/assets': () => ({ items: [], next_cursor: null }),
    });
    fireEvent.click(await screen.findByRole('button', { name: 'Photos · 1' }));
    expect((await screen.findByRole('button', { name: 'Remove reference photo 1' })).hasAttribute('disabled')).toBe(true);
    expect(await screen.findByText('No images made with Rook yet. Pick it in Create to make some.')).toBeTruthy();
  });

  it('uploads more reference photos with the entry data class', async () => {
    let patched: unknown;
    const calls = renderView({
      'GET /api/v1/cast': () => ({ items: [member()] }),
      'GET /api/v1/assets': () => ({ items: [], next_cursor: null }),
      'POST /api/v1/assets': () => ({ sha256: FRAME, media_type: 'image/png', size_bytes: 4, data_class: 'private', created_at: CREATED, provenance: {} }),
      [`PATCH /api/v1/cast/${'a'.repeat(32)}`]: (body) => {
        patched = body;
        return member({ references: [PHOTO, FRAME], version: 2 });
      },
    });
    fireEvent.click(await screen.findByRole('button', { name: 'Photos · 1' }));
    fireEvent.change(await screen.findByLabelText('Upload reference photos'), { target: { files: [photo()] } });
    await waitFor(() => expect(patched).toEqual({ references: [PHOTO, FRAME] }));
    expect(calls.find((call) => call.method === 'POST' && call.path === '/api/v1/assets')?.query).toEqual({ data_class: 'private' });
  });

  it('opens the photos from a training refused for too few reference photos', async () => {
    renderView({
      'GET /api/v1/cast': () => ({ items: [member()] }),
      'GET /api/v1/assets': () => ({ items: [], next_cursor: null }),
      'POST /api/v1/estimate': () => ({
        feasible: false,
        reasons: ['feasibility: training flux2-klein-4b needs at least 4 reference photos of the entry; it has 1'],
      }),
    });
    expect(await screen.findByText('Trains on the 1 reference photo')).toBeTruthy();
    fireEvent.click(screen.getByRole('button', { name: 'Train a LoRA' }));
    expect(await screen.findByText(/Only reference photos count/)).toBeTruthy();
    fireEvent.click(screen.getByRole('button', { name: 'Choose photos' }));
    expect(await screen.findByRole('heading', { name: 'Photos of Rook' })).toBeTruthy();
  });

  it('guides an entry from variants over choosing and training to a test image', async () => {
    window.localStorage.clear();
    const ID = 'a'.repeat(32);
    const submitted: Record<string, unknown>[] = [];
    let references = [PHOTO];
    const variantOutput = (n: number) => String(n).repeat(64);
    const job = (id: string, outputs: string[]) => ({ id, state: 'succeeded', outputs, request: {}, created_at: CREATED, generation_id: id, client: 'web' });
    const jobRoutes: Routes = {};
    for (let n = 1; n <= 8; n += 1) jobRoutes[`GET /api/v1/jobs/variant-${n}`] = () => job(`variant-${n}`, [variantOutput(n)]);
    renderView({
      'GET /api/v1/cast': () => ({ items: [member({ references })] }),
      'POST /api/v1/jobs': (body) => {
        const request = body as Record<string, unknown>;
        submitted.push(request);
        const kind = request.capability === 'i2i' ? `variant-${submitted.length}` : request.capability === 'lora_training' ? 'training' : 'test';
        return { id: kind };
      },
      ...jobRoutes,
      [`PATCH /api/v1/cast/${ID}`]: (body) => {
        references = (body as { references: string[] }).references;
        return member({ references, version: 2 });
      },
      'POST /api/v1/estimate': () => ({
        feasible: true,
        route: { model_id: 'flux2-klein-4b', quant: 'base', host_id: 'local', engine: 'musubi_tuner', reasons: [] },
        eta_seconds: 900,
        reasons: [],
      }),
      'GET /api/v1/jobs/training': () => job('training', []),
      'GET /api/v1/jobs/test': () => job('test', ['9'.repeat(64)]),
    });
    fireEvent.click(await screen.findByRole('button', { name: 'Guide' }));
    expect(window.location.hash).toBe(`#/cast?guided=${ID}`);
    fireEvent.click(await screen.findByRole('button', { name: 'Make 8 variants' }));
    await waitFor(() => expect(submitted).toHaveLength(8));
    expect(submitted[0]).toMatchObject({ capability: 'i2i', inputs: [{ sha256: PHOTO, role: 'start' }], cast: [ID], cast_loras: false, data_class: 'private' });
    expect(await screen.findByText('8 variants made')).toBeTruthy();

    fireEvent.click(screen.getByRole('button', { name: 'Choose photos' }));
    expect(await screen.findByRole('button', { name: `Photo ${PHOTO.slice(0, 8)}` })).toBeTruthy();
    const keep = await screen.findByRole('button', { name: 'Variant 11111111' });
    expect(keep.getAttribute('aria-pressed')).toBe('false');
    const next = screen.getByRole('button', { name: /Use \d photos? and continue/ });
    expect(next.hasAttribute('disabled')).toBe(true); // one photo is too few
    fireEvent.click(keep);
    fireEvent.click(screen.getByRole('button', { name: 'Variant 22222222' }));
    fireEvent.click(screen.getByRole('button', { name: 'Variant 33333333' }));
    expect(screen.getByText('4 chosen · training needs at least 4')).toBeTruthy();
    fireEvent.click(screen.getByRole('button', { name: 'Use 4 photos and continue' }));
    await waitFor(() => expect(references).toEqual([PHOTO, variantOutput(1), variantOutput(2), variantOutput(3)]));

    expect(await screen.findByText(/Trains for flux2-klein-4b on the 4 reference photos, on this PC/)).toBeTruthy();
    fireEvent.click(screen.getByRole('button', { name: 'Start training' }));
    await waitFor(() => expect(submitted.at(-1)).toMatchObject({ capability: 'lora_training', cast: [ID] }));
    fireEvent.click(await screen.findByRole('button', { name: 'Try it' }));
    fireEvent.click(await screen.findByRole('button', { name: 'Make a test image' }));
    await waitFor(() => expect(submitted.at(-1)).toMatchObject({ capability: 't2i', cast: [ID], cast_loras: true }));
    expect(await screen.findByRole('img', { name: `Test image ${'9'.repeat(8)}` })).toBeTruthy();
    expect(screen.getByRole('link', { name: 'Continue in Create' }).getAttribute('href')).toBe(`#/create/image?cast=${ID}`);
    expect(JSON.parse(window.localStorage.getItem(`cinewright.castWizard.${ID}`) ?? '{}')).toMatchObject({ step: 'test', training: 'training', test: 'test' });
    fireEvent.click(screen.getByRole('button', { name: 'Finish' }));
    expect(window.localStorage.getItem(`cinewright.castWizard.${ID}`)).toBeNull();
  });

  it('starts the guide with the new-entry form and continues with the saved entry', async () => {
    window.localStorage.clear();
    renderView({
      'GET /api/v1/cast': () => ({ items: [] }),
      'POST /api/v1/assets': () => ({ sha256: PHOTO, media_type: 'image/png', size_bytes: 4, data_class: 'private', created_at: CREATED, provenance: {} }),
      'POST /api/v1/cast': () => member(),
    });
    fireEvent.click(await screen.findByRole('button', { name: 'New, guided' }));
    expect(screen.getByRole('heading', { name: 'Guided: new cast member' })).toBeTruthy();
    fireEvent.change(screen.getByRole('textbox', { name: 'Name' }), { target: { value: 'Rook' } });
    fireEvent.change(screen.getByLabelText('Photos'), { target: { files: [photo()] } });
    fireEvent.click(screen.getByRole('button', { name: 'Save' }));
    await waitFor(() => expect(window.location.hash).toBe(`#/cast?guided=${'a'.repeat(32)}`));
  });

  it('resumes the guide where it was left', async () => {
    window.localStorage.setItem(`cinewright.castWizard.${'a'.repeat(32)}`, JSON.stringify({ step: 'train', variants: [], training: null, test: null }));
    window.location.hash = `#/cast?guided=${'a'.repeat(32)}`;
    renderView({
      'GET /api/v1/cast': () => ({ items: [member()] }),
      'POST /api/v1/estimate': () => ({ feasible: false, reasons: ['feasibility: training flux2-klein-4b needs at least 4 reference photos of the entry; it has 1'] }),
    });
    expect(await screen.findByText('Training is not possible here yet')).toBeTruthy();
    expect(screen.getByRole('listitem', { current: 'step' }).textContent).toBe('4. Train');
    fireEvent.click(screen.getByRole('button', { name: 'Back to choosing' }));
    expect(await screen.findByText('1 chosen · training needs at least 4')).toBeTruthy();
    window.localStorage.clear();
  });

  it('compares photos side by side and keeps or drops them with the keyboard', async () => {
    const SECOND = '1'.repeat(64);
    const SHOT = '2'.repeat(64);
    const OTHER = '3'.repeat(64);
    const patches: unknown[] = [];
    let references = [PHOTO, SECOND];
    renderView({
      'GET /api/v1/cast': () => ({ items: [member({ references })] }),
      'GET /api/v1/assets': () => ({ items: [libraryItem({ sha256: SHOT }), libraryItem({ sha256: OTHER })], next_cursor: null }),
      [`PATCH /api/v1/cast/${'a'.repeat(32)}`]: (body) => {
        patches.push(body);
        references = (body as { references: string[] }).references;
        return member({ references, version: patches.length + 1 });
      },
    });
    fireEvent.click(await screen.findByRole('button', { name: 'Photos · 2' }));
    fireEvent.click(await screen.findByRole('button', { name: 'Compare shot 22222222' }));
    const dialog = await screen.findByRole('dialog', { name: 'Compare photos of Rook' });
    expect(within(dialog).getByRole('img', { name: 'Candidate 22222222' })).toBeTruthy();
    expect(within(dialog).getByRole('img', { name: `Reference ${PHOTO.slice(0, 8)}` })).toBeTruthy(); // the cover
    expect(within(dialog).getByText('3 of 4 · Not decided')).toBeTruthy();

    expect(document.activeElement).toBe(dialog); // focus on the dialog, not its first button: Enter keeps at once
    fireEvent.keyDown(document.activeElement as Element, { key: 'Enter' });
    await waitFor(() => expect(patches).toEqual([{ references: [PHOTO, SECOND, SHOT] }]));
    expect(await within(dialog).findByText('4 of 4 · Not decided')).toBeTruthy(); // moved on
    fireEvent.keyDown(dialog, { key: 'Delete' }); // a shot that is not a reference is only marked
    expect(within(dialog).getByRole('button', { name: 'Photo 4: Dropped' })).toBeTruthy();
    expect(patches).toHaveLength(1);
    const strip = within(dialog).getByRole('button', { name: 'Photo 4: Dropped' });
    fireEvent.click(strip);
    fireEvent.keyDown(strip, { key: 'Enter' }); // Enter on the film strip keeps the photo too
    await waitFor(() => expect(patches[1]).toEqual({ references: [PHOTO, SECOND, SHOT, OTHER] }));
    fireEvent.click(within(dialog).getByRole('button', { name: 'Photo 4: Reference' }));
    fireEvent.keyDown(dialog, { key: 'Delete' });
    await waitFor(() => expect(patches[2]).toEqual({ references: [PHOTO, SECOND, SHOT] }));

    fireEvent.click(within(dialog).getByRole('button', { name: 'Photo 2: Reference' }));
    expect(within(dialog).getByRole('img', { name: `Candidate ${SECOND.slice(0, 8)}` })).toBeTruthy();
    fireEvent.click(within(dialog).getByRole('button', { name: 'All references' }));
    expect(within(dialog).getAllByRole('button', { name: /Compare with reference/ })).toHaveLength(2); // the others, not itself
    fireEvent.keyDown(dialog, { key: 'Delete' });
    await waitFor(() => expect(patches[3]).toEqual({ references: [PHOTO, SHOT] }));
  });

  it('keeps the chosen photo size', async () => {
    window.localStorage.clear();
    renderView({
      'GET /api/v1/cast': () => ({ items: [member()] }),
      'GET /api/v1/assets': () => ({ items: [], next_cursor: null }),
    });
    fireEvent.click(await screen.findByRole('button', { name: 'Photos · 1' }));
    fireEvent.click(await screen.findByRole('button', { name: 'large photos' }));
    expect(screen.getByRole('list', { name: 'Reference photos' }).className).toContain('asset-grid--large');
    expect(window.localStorage.getItem('cinewright.castGridSize')).toBe('large');
    window.localStorage.clear();
  });

  it('takes photos by drag and drop: files and shots in, a reference onto the cover or out', async () => {
    const SECOND = '1'.repeat(64);
    const SHOT = '2'.repeat(64);
    const patches: unknown[] = [];
    let references = [PHOTO, SECOND];
    renderView({
      'GET /api/v1/cast': () => ({ items: [member({ references })] }),
      'GET /api/v1/assets': () => ({ items: [libraryItem({ sha256: SHOT })], next_cursor: null }),
      'POST /api/v1/assets': () => ({ sha256: FRAME, media_type: 'image/png', size_bytes: 4, data_class: 'private', created_at: CREATED, provenance: {} }),
      [`PATCH /api/v1/cast/${'a'.repeat(32)}`]: (body) => {
        patches.push(body);
        references = (body as { references: string[] }).references;
        return member({ references, version: patches.length + 1 });
      },
    });
    const carrying = (sha256: string, from: string) => ({
      dataTransfer: {
        types: ['application/x-cinewright-asset'],
        files: [],
        getData: (type: string) => (type === 'application/x-cinewright-asset' ? JSON.stringify({ sha256, from }) : ''),
      },
    });
    fireEvent.click(await screen.findByRole('button', { name: 'Photos · 2' }));
    const into = await screen.findByLabelText('Reference photos drop area');
    fireEvent.drop(into, { dataTransfer: { types: ['Files'], files: [photo('new.png')], getData: () => '' } });
    await waitFor(() => expect(patches[0]).toEqual({ references: [PHOTO, SECOND, FRAME] }));
    await screen.findByRole('button', { name: 'Photos · 3' });
    fireEvent.drop(into, carrying(SHOT, 'shot'));
    await waitFor(() => expect(patches[1]).toEqual({ references: [PHOTO, SECOND, FRAME, SHOT] }));
    await screen.findByRole('button', { name: 'Photos · 4' });
    const cover = screen.getByRole('button', { name: 'Compare reference photo 1' }).closest('li') as HTMLElement;
    fireEvent.drop(cover, carrying(FRAME, 'reference'));
    await waitFor(() => expect(patches[2]).toEqual({ references: [FRAME, PHOTO, SECOND, SHOT] }));
    await waitFor(() => expect(screen.getByRole('img', { name: 'Reference photo 1' }).getAttribute('src')).toContain(FRAME));
    fireEvent.drop(screen.getByLabelText('Made with drop area'), carrying(SECOND, 'reference'));
    await waitFor(() => expect(patches[3]).toEqual({ references: [FRAME, PHOTO, SHOT] }));
  });

  it('checks likeness with the local model, shows the scores and sorts the shots by them', async () => {
    const SHOT = '2'.repeat(64);
    const OTHER = '3'.repeat(64);
    let checked: unknown;
    let scored = false;
    renderView({
      'GET /api/v1/cast': () => ({ items: [member()] }),
      'GET /api/v1/assets': () => ({ items: [libraryItem({ sha256: SHOT }), libraryItem({ sha256: OTHER })], next_cursor: null }),
      [`POST /api/v1/cast/${'a'.repeat(32)}/likeness`]: (body) => {
        checked = body;
        return { id: 'likeness-1' };
      },
      'GET /api/v1/jobs/likeness-1': () => {
        scored = true;
        return { id: 'likeness-1', state: 'succeeded', outputs: [], request: {}, created_at: CREATED, generation_id: 'likeness-1', client: 'ui' };
      },
      [`GET /api/v1/cast/${'a'.repeat(32)}/likeness`]: () => ({
        items: scored
          ? [
              { sha256: OTHER, score: 8 / 9, cast_version: 1, references: [PHOTO], scorer: 'Qwen3.5 4B Q8_0', job_id: 'likeness-1', created_at: CREATED },
              { sha256: SHOT, score: 2 / 9, cast_version: 1, references: [PHOTO], scorer: 'Qwen3.5 4B Q8_0', job_id: 'likeness-1', created_at: CREATED },
            ]
          : [],
      }),
    });
    fireEvent.click(await screen.findByRole('button', { name: 'Photos · 1' }));
    await screen.findByRole('button', { name: 'Compare shot 22222222' });
    fireEvent.click(screen.getByRole('button', { name: 'Check likeness' }));
    await waitFor(() => expect(checked).toEqual({ candidates: [SHOT, OTHER, PHOTO] }));
    expect(await screen.findByText('Likeness 8/9')).toBeTruthy();
    expect(screen.getByText('Likeness 2/9')).toBeTruthy();
    fireEvent.click(screen.getByRole('checkbox', { name: 'Most alike first' }));
    const shots = within(screen.getByRole('list', { name: 'Made with Rook' })).getAllByRole('img');
    expect(shots.map((img) => img.getAttribute('alt'))).toEqual(['Shot 33333333', 'Shot 22222222']);
  });
});
