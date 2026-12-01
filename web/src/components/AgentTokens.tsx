// Agent tokens (Settings): MCP clients such as Claude Code connect to /mcp with a token created here (#7).
// The token is shown once, right after it is created; the core keeps only its hash. Revoking takes effect with the
// client's next request. Each token has a quota (jobs per 24 hours) and a monthly budget; empty means no limit.

import { useState, type FormEvent } from 'react';

import { api, type Agent, type AgentCreated } from '../api/client';
import { formatEur, formatTimestamp } from '../lib/format';
import { useApi } from '../lib/useApi';
import { ConfirmDialog } from './ConfirmDialog';
import { CopyValue } from './CopyValue';
import { ErrorBanner, RetryButton } from './Feedback';

const NAME_PATTERN = /^[A-Za-z0-9][A-Za-z0-9 ._-]{0,63}$/;
const DEFAULT_QUOTA = '100';

interface Draft {
  name: string;
  quota: string;
  budget: string;
}

const EMPTY: Draft = { name: '', quota: DEFAULT_QUOTA, budget: '' };

function nameError(name: string): string | null {
  const trimmed = name.trim();
  if (trimmed === '') return 'Required';
  return NAME_PATTERN.test(trimmed) ? null : 'Letters, digits, space, dot, dash or underscore; 64 at most';
}

function quotaError(text: string): string | null {
  const trimmed = text.trim();
  if (trimmed === '') return null;
  const value = Number(trimmed);
  return Number.isInteger(value) && value >= 1 && value <= 100000 ? null : 'A whole number, 1 or more';
}

function budgetError(text: string): string | null {
  const trimmed = text.trim();
  if (trimmed === '') return null;
  const value = Number(trimmed);
  return Number.isFinite(value) && value >= 0 ? null : 'A number, 0 or more';
}

function limits(agent: Agent): string {
  const quota = agent.quota_jobs_per_day == null ? 'No job limit' : `${agent.quota_jobs_per_day} jobs per 24 h`;
  const budget = agent.budget_eur_per_month == null ? 'no budget limit' : `${formatEur(agent.budget_eur_per_month)} per month`;
  return `${quota} · ${budget}`;
}

function usage(agent: Agent): string {
  const jobs = agent.jobs_last_24h === 1 ? '1 job' : `${agent.jobs_last_24h} jobs`;
  return `${jobs} in the last 24 h · ${formatEur(agent.cost_this_month_eur)} this month`;
}

export function AgentTokens() {
  const agents = useApi((signal) => api.agents(signal));
  const [draft, setDraft] = useState<Draft>(EMPTY);
  const [creating, setCreating] = useState(false);
  const [createError, setCreateError] = useState<unknown>();
  const [created, setCreated] = useState<AgentCreated | null>(null);
  const [confirm, setConfirm] = useState<Agent | null>(null);
  const [revokeError, setRevokeError] = useState<unknown>();

  const errors = { name: nameError(draft.name), quota: quotaError(draft.quota), budget: budgetError(draft.budget) };
  let blocker: string | null = null;
  if (errors.name || errors.quota || errors.budget) blocker = draft.name.trim() === '' ? 'Name the agent' : 'Fix the marked fields';
  else if (creating) blocker = 'Creating';

  const update = (key: keyof Draft, value: string) => setDraft((current) => ({ ...current, [key]: value }));

  const submit = (event: FormEvent) => {
    event.preventDefault();
    if (blocker) return;
    setCreating(true);
    setCreateError(undefined);
    setCreated(null);
    api
      .createAgent({
        name: draft.name.trim(),
        quota_jobs_per_day: draft.quota.trim() === '' ? null : Number(draft.quota),
        budget_eur_per_month: draft.budget.trim() === '' ? null : Number(draft.budget),
      })
      .then((result) => {
        setCreated(result);
        setDraft(EMPTY);
        agents.reload();
      })
      .catch(setCreateError)
      .finally(() => setCreating(false));
  };

  const revoke = (agent: Agent) => {
    setConfirm(null);
    setRevokeError(undefined);
    api
      .revokeAgent(agent.id)
      .then(() => {
        if (created?.agent.id === agent.id) setCreated(null);
        agents.reload();
      })
      .catch(setRevokeError);
  };

  const endpoint = `${window.location.origin}/mcp`;
  const items = agents.data?.items ?? [];

  return (
    <section className="panel stack" aria-labelledby="agent-tokens-title">
      <h2 id="agent-tokens-title" className="panel__title">
        Agent tokens
      </h2>
      <p className="notice__body cw-muted">
        MCP clients such as Claude Code connect to <code>{endpoint}</code> and send a token as the header <code>Authorization: Bearer &lt;token&gt;</code>.
        Jobs and uploads of a client appear under its token&apos;s name.
      </p>

      <form className="stack" onSubmit={submit} noValidate aria-label="Create an agent token">
        <div className="form-row">
          <label className="cw-field field-grow" data-invalid={draft.name && errors.name ? 'true' : undefined}>
            <span className="cw-field__label">Agent name</span>
            <input
              className="cw-input"
              value={draft.name}
              maxLength={64}
              placeholder="Claude Code"
              onChange={(e) => update('name', e.target.value)}
              aria-invalid={Boolean(draft.name && errors.name)}
            />
            <span className="cw-field__hint">{(draft.name && errors.name) || 'Shown in the Queue and in provenance.'}</span>
          </label>
          <label className="cw-field" data-invalid={errors.quota ? 'true' : undefined}>
            <span className="cw-field__label">Jobs per day</span>
            <input
              className="cw-input cw-input--mono number-input"
              inputMode="numeric"
              value={draft.quota}
              onChange={(e) => update('quota', e.target.value)}
              aria-invalid={Boolean(errors.quota)}
            />
            <span className="cw-field__hint">{errors.quota ?? 'Per 24 hours. Empty = no limit.'}</span>
          </label>
          <label className="cw-field" data-invalid={errors.budget ? 'true' : undefined}>
            <span className="cw-field__label">Agent budget per month (€)</span>
            <input
              className="cw-input cw-input--mono number-input"
              inputMode="decimal"
              value={draft.budget}
              onChange={(e) => update('budget', e.target.value)}
              aria-invalid={Boolean(errors.budget)}
            />
            <span className="cw-field__hint">{errors.budget ?? 'Local jobs cost €0. Empty = no limit.'}</span>
          </label>
        </div>
        {createError ? <ErrorBanner title="The token was not created" error={createError} /> : null}
        <div className="form-actions">
          <button type="submit" className="cw-btn cw-btn--primary" disabled={blocker !== null}>
            {blocker ?? 'Create token'}
          </button>
        </div>
      </form>

      {created ? (
        <div className="cw-banner" role="status" aria-label="New agent token">
          <div className="cw-banner__text">
            <p className="cw-banner__title">Token for {created.agent.name}: copy it now, it is shown only once.</p>
            <CopyValue text={created.token} value={created.token} label="Copy agent token" className="cw-mono" />
            <p className="cw-banner__body">Add it to the MCP client as the header Authorization: Bearer &lt;token&gt;.</p>
          </div>
        </div>
      ) : null}

      {agents.error ? <ErrorBanner title="Could not load agent tokens" error={agents.error} action={<RetryButton onClick={agents.reload} />} /> : null}
      {revokeError ? <ErrorBanner title="The token was not revoked" error={revokeError} /> : null}
      {agents.data && items.length === 0 ? <p className="cw-muted">No agent tokens yet. Until one exists, MCP clients are refused.</p> : null}
      {items.length > 0 ? (
        <ul className="notices" aria-label="Agent tokens">
          {items.map((agent) => (
            <li key={agent.id} className="notice" aria-label={agent.name}>
              <div className="notice__head">
                <span className="text-heading">{agent.name}</span>
                <span className="text-caption cw-muted">
                  {agent.revoked_at ? `Revoked ${formatTimestamp(agent.revoked_at)}` : `Active since ${formatTimestamp(agent.created_at)}`}
                </span>
              </div>
              <p className="notice__body">{limits(agent)}</p>
              <p className="notice__body cw-muted">{usage(agent)}</p>
              {agent.revoked_at ? null : (
                <div className="form-actions">
                  <button type="button" className="cw-btn cw-btn--ghost cw-btn--sm" onClick={() => setConfirm(agent)}>
                    Revoke
                  </button>
                </div>
              )}
            </li>
          ))}
        </ul>
      ) : null}

      {confirm ? (
        <ConfirmDialog title={`Revoke the token of ${confirm.name}?`} confirmLabel="Revoke token" onConfirm={() => revoke(confirm)} onCancel={() => setConfirm(null)}>
          <p>The MCP client that uses it is refused from its next request on. This cannot be undone.</p>
          <p>Its jobs keep its name. To connect the client again, create a new token, also under the same name.</p>
        </ConfirmDialog>
      ) : null}
    </section>
  );
}
