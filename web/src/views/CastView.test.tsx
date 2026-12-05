import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { describe, expect, it } from 'vitest';

import type { CastSummary } from '../api/client';
import { ProblemAnswer, stubApi, type Routes } from '../test/api';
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

function renderView(routes: Routes) {
  const calls = stubApi({ 'GET /api/v1/cast/consent': () => ({ version: 1, text: CONSENT_TEXT }), ...routes });
  render(<CastView />);
  return calls;
}

function photo(name = 'face.png') {
  return new File([new Uint8Array([137, 80, 78, 71])], name, { type: 'image/png' });
}

describe('CastView', () => {
  it('lists the cast with kind, data class and shots', async () => {
    renderView({ 'GET /api/v1/cast': () => ({ items: [member(), member({ id: 'b'.repeat(32), name: 'Mara', kind: 'person', data_class: 'biometric', shots: 1 })] }) });
    expect(await screen.findByRole('heading', { name: 'Rook' })).toBeTruthy();
    expect(screen.getByText('Fictional · in 14 shots')).toBeTruthy();
    expect(screen.getByText('Real person · in 1 shot')).toBeTruthy();
    expect(screen.getByText('Biometric')).toBeTruthy();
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
});
