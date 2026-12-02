// Local alternatives of a request that did not fit (#142): an infeasible estimate or a job that ran out of memory. Each
// is one click: the request with the alternative's patch applied runs as a new job.

import type { Alternative } from '../api/client';
import { formatDuration } from '../lib/format';

export function Alternatives({
  alternatives,
  onPick,
  disabled = false,
}: {
  alternatives: Alternative[];
  onPick: (alternative: Alternative) => void;
  disabled?: boolean;
}) {
  if (alternatives.length === 0) return null;
  return (
    <div className="alternatives">
      <div className="text-caption cw-muted">Runs on this PC instead</div>
      <div className="alternatives__list">
        {alternatives.map((alternative) => (
          <button
            key={alternative.label}
            type="button"
            className="cw-btn cw-btn--secondary cw-btn--sm"
            onClick={() => onPick(alternative)}
            disabled={disabled}
          >
            {alternative.label}
            {alternative.eta_seconds != null ? <span className="cw-mono"> · {formatDuration(alternative.eta_seconds)}</span> : null}
          </button>
        ))}
      </div>
    </div>
  );
}

/** RFC 7396 JSON merge patch: objects merge key by key, null removes a key, anything else replaces. */
export function applyPatch<T>(target: T, patch: Record<string, unknown>): T {
  const result: Record<string, unknown> = { ...(target as Record<string, unknown>) };
  for (const [key, value] of Object.entries(patch)) {
    if (value === null) delete result[key];
    else if (typeof value === 'object' && !Array.isArray(value)) {
      const current = result[key];
      result[key] = applyPatch(typeof current === 'object' && current !== null ? current : {}, value as Record<string, unknown>);
    } else result[key] = value;
  }
  return result as T;
}
