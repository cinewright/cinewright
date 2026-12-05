// The reference photos of a cast entry (#14, #15): the photos models with reference images use and LoRA training trains on.
// The first is the cover. Shots made with the entry are not references until the user takes one over. These helpers return
// the new reference list for PATCH /cast/{id}; the core checks each photo (an image, a data class the entry may use).

import type { Asset, CastSummary, Estimate, JobRequest } from '../api/client';

export const MAX_REFERENCES = 20;

export const references = (entry: Pick<CastSummary, 'references'>): string[] => entry.references ?? [];

export const isReference = (entry: Pick<CastSummary, 'references'>, sha256: string) => references(entry).includes(sha256);

/** The list with `sha256` added at the end, or null when it is in it already or the entry is full. */
export function withReference(entry: Pick<CastSummary, 'references'>, sha256: string): string[] | null {
  const list = references(entry);
  if (list.includes(sha256) || list.length >= MAX_REFERENCES) return null;
  return [...list, sha256];
}

/** The list without `sha256`, or null when it is not in it or is the entry's only photo. */
export function withoutReference(entry: Pick<CastSummary, 'references'>, sha256: string): string[] | null {
  const list = references(entry);
  if (!list.includes(sha256) || list.length <= 1) return null;
  return list.filter((item) => item !== sha256);
}

/** The list with `sha256` first (the cover), or null when it is not in it or is the cover already. */
export function asCover(entry: Pick<CastSummary, 'references'>, sha256: string): string[] | null {
  const list = references(entry);
  if (!list.includes(sha256) || list[0] === sha256) return null;
  return [sha256, ...list.filter((item) => item !== sha256)];
}

/** The list with `sha256` moved to `index` (0 makes it the cover), or null when it is not in it or stays where it is. */
export function movedReference(entry: Pick<CastSummary, 'references'>, sha256: string, index: number): string[] | null {
  const list = references(entry);
  const from = list.indexOf(sha256);
  if (from < 0 || from === index) return null;
  const rest = list.filter((item) => item !== sha256);
  rest.splice(Math.max(0, Math.min(index, rest.length)), 0, sha256);
  return rest;
}

/** "1 reference photo" / "6 reference photos" */
export const photoCount = (count: number) => (count === 1 ? '1 reference photo' : `${count} reference photos`);

/** The entries whose provenance names this asset as made with them (the shots of those entries). */
export function madeWith(asset: Pick<Asset, 'provenance'>): string[] {
  return (asset.provenance.cast ?? []).map((entry) => entry.id);
}

/** The request that trains a LoRA for `entry`: its photos, its name and description as the caption, the model's defaults. */
export function trainingRequest(entry: CastSummary): JobRequest {
  return {
    capability: 'lora_training',
    prompt: entry.description ? `${entry.name}, ${entry.description}` : entry.name,
    cast: [entry.id],
    priority: 'batch',
    data_class: entry.data_class,
    quality: 'balanced',
    count: 1,
    candidates: 1,
    cast_loras: false,
  };
}

/** Whether a refused training lacks reference photos: the router's reason names them. */
export const needsMorePhotos = (estimate: Estimate) => (estimate.reasons ?? []).some((reason) => reason.includes('reference photo'));
