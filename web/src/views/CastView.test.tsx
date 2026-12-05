import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { beforeAll, describe, expect, it } from 'vitest';

import type { CastLora, CastSummary } from '../api/client';
import { ProblemAnswer, StatusAnswer, stubApi, type Routes } from '../test/api';
import { CastView } from './CastView';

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
});
