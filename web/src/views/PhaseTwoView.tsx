// Audio arrives with Studio (phase 3); until then its view is an empty state.

import { EmptyState } from '../components/Feedback';

const COPY = {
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
