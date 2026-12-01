import { fullHash, shortHash } from '../lib/format';
import { CopyValue } from './CopyValue';

/**
 * SHA-256 truncated in the middle, `sha256:<hex>` in the tooltip. The copy button copies the bare hex, the form the
 * API, its path parameters and the MCP tools accept.
 */
export function Hash({ value, label }: { value: string; label: string }) {
  return <CopyValue text={shortHash(value)} value={value} title={fullHash(value)} label={label} className="text-hash hash__value" />;
}
