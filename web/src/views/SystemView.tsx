// System (#143): setup and calibration, models, hosts and settings, behind one rail item. Each tab is the view it
// was before the content-first shell, unchanged, so texts that name "the Setup view" or "the Models view" stay true.

import type { ReactNode } from 'react';

import { HostsView } from './HostsView';
import { ModelsView } from './ModelsView';
import { SettingsView } from './SettingsView';
import { SetupView } from './SetupView';

export const SYSTEM_TABS: { id: string; label: string; render: () => ReactNode }[] = [
  { id: 'setup', label: 'Setup and calibration', render: () => <SetupView /> },
  { id: 'models', label: 'Models', render: () => <ModelsView /> },
  { id: 'hosts', label: 'Hosts', render: () => <HostsView /> },
  { id: 'settings', label: 'Settings', render: () => <SettingsView /> },
];

export function SystemView({ tab }: { tab: string }) {
  const current = SYSTEM_TABS.find((item) => item.id === tab) ?? (SYSTEM_TABS[0] as (typeof SYSTEM_TABS)[number]);
  return (
    <div className="system">
      <nav className="tabs" aria-label="System">
        {SYSTEM_TABS.map((item) => (
          <a key={item.id} href={`#/system/${item.id}`} aria-current={item.id === current.id ? 'page' : undefined}>
            {item.label}
          </a>
        ))}
      </nav>
      <div key={current.id}>{current.render()}</div>
    </div>
  );
}
