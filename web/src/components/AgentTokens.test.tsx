import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { beforeAll, describe, expect, it } from 'vitest';

import type { Agent, AgentCreate } from '../api/client';
import { ProblemAnswer, callSummary, stubApi } from '../test/api';
import { AgentTokens } from './AgentTokens';

const TOKEN = 'cwa_0123456789abcdef0123456789abcdef_secretsecretsecretsecretsecretsecret12';

function agent(fields: Partial<Agent> = {}): Agent {
  return {
    id: '0123456789abcdef0123456789abcdef',
    name: 'Claude Code',
    quota_jobs_per_day: 100,
    budget_eur_per_month: null,
    jobs_last_24h: 3,
    cost_this_month_eur: 0,
    created_at: '2026-12-01T10:00:00.000000+00:00',
    revoked_at: null,
    ...fields,
  };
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

describe('AgentTokens', () => {
  it('creates a token with its limits and shows the token once', async () => {
    let items: Agent[] = [];
    const calls = stubApi({
      'GET /api/v1/agents': () => ({ items }),
      'POST /api/v1/agents': (body) => {
        const spec = body as AgentCreate;
        const created = agent({ name: spec.name, quota_jobs_per_day: spec.quota_jobs_per_day ?? null, budget_eur_per_month: spec.budget_eur_per_month ?? null, jobs_last_24h: 0 });
        items = [created];
        return { agent: created, token: TOKEN };
      },
    });
    render(<AgentTokens />);

    expect(await screen.findByText(/No agent tokens yet/)).toBeTruthy();
    const create = screen.getByRole('button', { name: 'Name the agent' });
    expect(create).toHaveProperty('disabled', true);

    fireEvent.change(screen.getByLabelText(/^Agent name/), { target: { value: ' Studio Bot ' } });
    fireEvent.change(screen.getByLabelText(/^Jobs per day/), { target: { value: '20' } });
    fireEvent.change(screen.getByLabelText(/^Agent budget per month/), { target: { value: '2.5' } });
    fireEvent.click(screen.getByRole('button', { name: 'Create token' }));

    const shown = await screen.findByRole('status', { name: 'New agent token' });
    expect(shown.textContent).toContain('Token for Studio Bot: copy it now, it is shown only once.');
    expect(within(shown).getByText(TOKEN)).toBeTruthy();
    expect(within(shown).getByRole('button', { name: 'Copy agent token' })).toBeTruthy();

    const posts = calls.filter((call) => call.method === 'POST').map(callSummary);
    expect(posts).toStrictEqual([
      { method: 'POST', path: '/api/v1/agents', query: {}, body: { name: 'Studio Bot', quota_jobs_per_day: 20, budget_eur_per_month: 2.5 } },
    ]);
    const listed = await screen.findByRole('listitem', { name: 'Studio Bot' });
    expect(listed.textContent).toContain('20 jobs per 24 h · €2.50 per month');
    expect(listed.textContent).not.toContain('cwa_'); // the list never shows the token
    expect(screen.getByLabelText(/^Agent name/)).toHaveProperty('value', ''); // the form starts over
  });

  it('sends empty limits as null and shows why a token was not created', async () => {
    const calls = stubApi({
      'GET /api/v1/agents': () => ({ items: [agent()] }),
      'POST /api/v1/agents': () => new ProblemAnswer(409, 'Conflict', 'An agent named Claude Code already has a token. Revoke it first or choose another name.'),
    });
    render(<AgentTokens />);
    await screen.findByRole('listitem', { name: 'Claude Code' });

    fireEvent.change(screen.getByLabelText(/^Agent name/), { target: { value: 'Claude Code' } });
    fireEvent.change(screen.getByLabelText(/^Jobs per day/), { target: { value: '' } });
    fireEvent.click(screen.getByRole('button', { name: 'Create token' }));

    expect(await screen.findByText(/already has a token/)).toBeTruthy();
    expect(screen.queryByRole('status', { name: 'New agent token' })).toBeNull();
    expect(calls.find((call) => call.method === 'POST')?.body).toStrictEqual({ name: 'Claude Code', quota_jobs_per_day: null, budget_eur_per_month: null });
  });

  it('refuses invalid names and limits before sending', async () => {
    const calls = stubApi({ 'GET /api/v1/agents': () => ({ items: [] }) });
    render(<AgentTokens />);
    await screen.findByText(/No agent tokens yet/);
    fireEvent.change(screen.getByLabelText(/^Agent name/), { target: { value: 'bad/name' } });
    expect(screen.getByRole('button', { name: 'Fix the marked fields' })).toHaveProperty('disabled', true);
    fireEvent.change(screen.getByLabelText(/^Agent name/), { target: { value: 'ok' } });
    fireEvent.change(screen.getByLabelText(/^Jobs per day/), { target: { value: '0' } });
    expect(screen.getByRole('button', { name: 'Fix the marked fields' })).toHaveProperty('disabled', true);
    expect(calls.filter((call) => call.method === 'POST')).toHaveLength(0);
  });

  it('revokes a token after confirmation and marks it revoked', async () => {
    let items = [agent(), agent({ id: 'f'.repeat(32), name: 'Old Bot', revoked_at: '2026-11-30T08:00:00.000000+00:00' })];
    const calls = stubApi({
      'GET /api/v1/agents': () => ({ items }),
      [`POST /api/v1/agents/${agent().id}/revoke`]: () => {
        items = [agent({ revoked_at: '2026-12-01T12:00:00.000000+00:00' }), items[1] as Agent];
        return items[0];
      },
    });
    render(<AgentTokens />);

    const active = await screen.findByRole('listitem', { name: 'Claude Code' });
    expect(active.textContent).toContain('Active since 2026-12-01T10:00:00+00:00');
    expect(active.textContent).toContain('3 jobs in the last 24 h · €0.00 this month');
    expect(within(screen.getByRole('listitem', { name: 'Old Bot' })).queryByRole('button', { name: 'Revoke' })).toBeNull();

    fireEvent.click(within(active).getByRole('button', { name: 'Revoke' }));
    let dialog = screen.getByRole('dialog', { name: 'Revoke the token of Claude Code?' });
    expect(dialog.textContent).toContain('refused from its next request on');
    fireEvent.click(within(dialog).getByRole('button', { name: 'Cancel' }));
    expect(calls.filter((call) => call.method === 'POST')).toHaveLength(0);

    fireEvent.click(within(active).getByRole('button', { name: 'Revoke' }));
    dialog = screen.getByRole('dialog', { name: 'Revoke the token of Claude Code?' });
    fireEvent.click(within(dialog).getByRole('button', { name: 'Revoke token' }));

    await waitFor(() => expect(screen.getByRole('listitem', { name: 'Claude Code' }).textContent).toContain('Revoked 2026-12-01T12:00:00+00:00'));
    expect(calls.filter((call) => call.method === 'POST').map((call) => call.path)).toStrictEqual([`/api/v1/agents/${agent().id}/revoke`]);
    expect(within(screen.getByRole('listitem', { name: 'Claude Code' })).queryByRole('button', { name: 'Revoke' })).toBeNull();
  });
});
