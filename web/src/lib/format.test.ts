import { afterEach, describe, expect, it, vi } from 'vitest';

import { DASH, formatTimestamp } from './format';

describe('formatTimestamp', () => {
  afterEach(() => {
    vi.unstubAllEnvs();
  });

  it('shows the time in the local zone without seconds', () => {
    vi.stubEnv('TZ', 'Europe/Berlin');
    expect(formatTimestamp('2026-12-08T20:52:39Z')).toBe('2026-12-08 21:52');
    expect(formatTimestamp('2026-12-31T23:30:00.123456+00:00')).toBe('2027-01-01 00:30');
  });

  it('keeps an unreadable value and marks a missing one', () => {
    expect(formatTimestamp('not a time')).toBe('not a time');
    expect(formatTimestamp(null)).toBe(DASH);
  });
});
