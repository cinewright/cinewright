// A preset tile (#13): an icon for what it does, its name and one line of facts. Pressed while chosen in Create.

import { ArrowUpFromLine, Brush, Camera, Film, Orbit, Sparkles, ZoomIn, type LucideIcon } from 'lucide-react';

import type { PresetSummary } from '../api/client';

const ICONS: Record<string, LucideIcon> = { orbit: Orbit, 'dolly-in': ZoomIn, 'crane-up': ArrowUpFromLine, film: Film, brush: Brush };
const CATEGORY_ICONS: Record<string, LucideIcon> = { camera: Camera, style: Brush, effect: Sparkles };

/** The tile's facts: its category, a start image it needs, and whether it runs on this PC. */
export function presetMeta(preset: PresetSummary): string {
  const parts: string[] = [preset.category ?? 'preset'];
  if (preset.needs_start_frame) parts.push('start image');
  if (!preset.runs_here) parts.push(preset.model_here ? 'needs a LoRA' : 'not on this PC');
  return parts.join(' · ');
}

export function PresetIcon({ preset }: { preset: PresetSummary }) {
  const Icon = (preset.icon && ICONS[preset.icon]) || (preset.category && CATEGORY_ICONS[preset.category]) || Sparkles;
  return <Icon strokeWidth={1.25} aria-hidden="true" />;
}

export function PresetTile({ preset, pressed, onPress }: { preset: PresetSummary; pressed: boolean; onPress: () => void }) {
  return (
    <button type="button" className="cw-preset" aria-pressed={pressed} title={preset.description ?? undefined} onClick={onPress}>
      <span className="cw-preset__frame">
        <PresetIcon preset={preset} />
      </span>
      <span className="cw-preset__name">{preset.name}</span>
      <span className="cw-preset__meta">{presetMeta(preset)}</span>
    </button>
  );
}
