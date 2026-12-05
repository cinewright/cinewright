// The guided way to a consistent cast member (#14, #15): create the entry from one photo, let an image-edit model make
// variants of it from fixed angles, choose the ones that look right as reference photos, train a LoRA on them and make a
// test image with it. The manual way (Photos, Train a LoRA, Create) stays; the guide only chains the same requests.
// Its progress is kept per entry in localStorage, so the guide can be left and resumed.

import type { CastSummary, JobRequest } from '../api/client';

export type WizardStep = 'variants' | 'choose' | 'train' | 'test';

export const STEPS: readonly { id: WizardStep | 'create'; label: string }[] = [
  { id: 'create', label: 'Create' },
  { id: 'variants', label: 'Variants' },
  { id: 'choose', label: 'Choose' },
  { id: 'train', label: 'Train' },
  { id: 'test', label: 'Try it' },
];

/** The angles of one round of variants for a person or character: each becomes one image-edit job from the cover. */
export const ANGLES: readonly string[] = [
  'front view, head and shoulders',
  'three-quarter view from the left, head and shoulders',
  'three-quarter view from the right, head and shoulders',
  'side profile',
  'full body, standing, front view',
  'medium shot, looking slightly up',
  'soft window light from the side',
  'outdoors in daylight, medium shot',
];

/** The angles for a pet, product, place or look, where faces and head-and-shoulders framing do not fit. */
export const OBJECT_ANGLES: readonly string[] = [
  'front view',
  'seen from the left side',
  'seen from the right side',
  'seen from slightly above',
  'close-up of the details',
  'wide shot with more surroundings',
  'soft window light from the side',
  'outdoors in daylight',
];

export const anglesFor = (entry: Pick<CastSummary, 'kind'>): readonly string[] =>
  entry.kind === 'person' || entry.kind === 'fictional' ? ANGLES : OBJECT_ANGLES;

/** Fewest reference photos the trainers in the registry ask for (`training.min_images`); the estimate names the real limit. */
export const MIN_TRAINING_PHOTOS = 4;

/** One variant: the entry's cover photo edited to show the same subject from `angle`. */
export function variantRequest(entry: CastSummary, angle: string): JobRequest {
  const cover = entry.references?.[0];
  return {
    capability: 'i2i',
    prompt:
      entry.kind === 'person' || entry.kind === 'fictional'
        ? `The same subject as in the image, ${angle}; keep the face, hair, clothes and colours exactly as they are, plain background`
        : `The same subject as in the image, ${angle}; keep its shape, colours, markings and details exactly as they are`,
    inputs: cover ? [{ sha256: cover, role: 'start' }] : [],
    cast: [entry.id],
    cast_loras: false,
    priority: 'interactive',
    data_class: entry.data_class,
    quality: 'balanced',
    count: 1,
    candidates: 1,
  };
}

/** The test image after training: the entry in a new scene, with its newest LoRA. */
export function testRequest(entry: CastSummary): JobRequest {
  return {
    capability: 't2i',
    prompt: `${entry.name} in a new scene, medium shot, natural light`,
    cast: [entry.id],
    cast_loras: true,
    priority: 'interactive',
    data_class: entry.data_class,
    quality: 'balanced',
    count: 1,
    candidates: 1,
  };
}

export interface WizardState {
  step: WizardStep;
  /** Variant jobs of every round, oldest first. */
  variants: string[];
  training: string | null;
  test: string | null;
}

export const FRESH: WizardState = { step: 'variants', variants: [], training: null, test: null };

const key = (entryId: string) => `cinewright.castWizard.${entryId}`;

export function loadWizard(entryId: string): WizardState {
  try {
    const raw = window.localStorage.getItem(key(entryId));
    if (!raw) return FRESH;
    const value = JSON.parse(raw) as Partial<WizardState>;
    const steps: readonly string[] = ['variants', 'choose', 'train', 'test'];
    const step = typeof value.step === 'string' && steps.includes(value.step) ? (value.step as WizardStep) : 'variants';
    return {
      step,
      variants: Array.isArray(value.variants) ? value.variants.filter((id): id is string => typeof id === 'string') : [],
      training: typeof value.training === 'string' ? value.training : null,
      test: typeof value.test === 'string' ? value.test : null,
    };
  } catch {
    return FRESH;
  }
}

export function saveWizard(entryId: string, state: WizardState | null) {
  try {
    if (state === null) window.localStorage.removeItem(key(entryId));
    else window.localStorage.setItem(key(entryId), JSON.stringify(state));
  } catch {
    // Storage may be full or off; the guide then only lasts as long as the page.
  }
}
