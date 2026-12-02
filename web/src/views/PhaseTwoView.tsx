// Presets, Apps and Cast arrive with phase 2 and audio with Studio (phase 3); until then each view is an empty state.

import { EmptyState } from '../components/Feedback';

const COPY = {
  cast: {
    title: 'Cast',
    display: 'Cast arrives in phase 2',
    body: 'Cast entries keep a character consistent across jobs. Entries with real faces are Biometric and run only on hosts you approve.',
  },
  presets: {
    title: 'Presets',
    display: 'Presets arrive in phase 2',
    body: 'Presets are camera moves, effects and styles built on recipes. Each one runs from Create with a click.',
  },
  apps: {
    title: 'Apps',
    display: 'Apps arrive in phase 2',
    body: 'An app is a ready-made workflow: bring your material, get a finished piece. Simple apps come first, complex ones with Studio.',
  },
  audio: {
    title: 'Create audio',
    display: 'Audio arrives with Studio',
    body: 'Music, speech and lip-sync models arrive in phase 3; sound generated with a video comes in phase 2.',
  },
} as const;

export function PhaseTwoView({ kind }: { kind: keyof typeof COPY }) {
  const copy = COPY[kind];
  return (
    <div className="view">
      <header className="view__head">
        <h1 className="view__title">{copy.title}</h1>
      </header>
      <EmptyState title={copy.display} display>
        <p>{copy.body}</p>
      </EmptyState>
    </div>
  );
}
