// Presets (#13): camera moves, looks and effects, each a one-step recipe. A card opens Create with the preset chosen,
// exports its file to share, and the view imports a file someone shared. By default it shows only the presets that run
// on this PC: one of their models is installed. That includes presets that only lack a LoRA, since their card installs
// it (the Models view lists models only); progress comes as `lora` events.

import { Download, PackagePlus, Play, Upload } from 'lucide-react';
import { useMemo, useRef, useState } from 'react';

import { api, recipeFileUrl, type PresetSummary, type Schemas } from '../api/client';
import { useSystemEvents } from '../api/events';
import { EmptyState, ErrorBanner, RetryButton } from '../components/Feedback';
import { PresetIcon, presetMeta } from '../components/PresetTile';
import { formatBytes } from '../lib/format';
import { useApi } from '../lib/useApi';

const CATEGORIES: readonly { id: Schemas['PresetCategory'] | null; label: string }[] = [
  { id: null, label: 'All' },
  { id: 'camera', label: 'Camera' },
  { id: 'style', label: 'Style' },
  { id: 'effect', label: 'Effect' },
];
const IMAGE_CAPABILITIES: ReadonlySet<string> = new Set(['t2i', 'i2i']);
const MAX_FILE_BYTES = 256 * 1024;

/** Create with the preset chosen: its medium, its capability and its id in the hash. */
export function createLink(preset: PresetSummary): string {
  const medium = preset.capability && IMAGE_CAPABILITIES.has(preset.capability) ? 'image' : 'video';
  const query = new URLSearchParams({ preset: preset.id });
  if (preset.capability) query.set('capability', preset.capability);
  return `#/create/${medium}?${query.toString()}`;
}

/** A file's text, read with FileReader, which every browser (and the test DOM) has. */
export function readText(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result ?? ''));
    reader.onerror = () => reject(new Error(`${file.name} could not be read, so it was not imported.`));
    reader.readAsText(file);
  });
}

export function PresetsView() {
  const presets = useApi((signal) => api.presets(signal));
  const [hereOnly, setHereOnly] = useState(true);
  const [category, setCategory] = useState<Schemas['PresetCategory'] | null>(null);
  const [importing, setImporting] = useState(false);
  const [importError, setImportError] = useState<unknown>();
  const [imported, setImported] = useState<string | null>(null);
  const fileInput = useRef<HTMLInputElement>(null);
  const loras = useApi((signal) => api.loras(signal));
  const [loraError, setLoraError] = useState<unknown>();
  // Download progress of the LoRAs installing now, by id, from `lora` events.
  const [loraProgress, setLoraProgress] = useState<Record<string, number | null>>({});

  useSystemEvents((event) => {
    const install = event.kind === 'lora' ? event.lora : null;
    if (!install) return;
    if (install.install_state === 'downloading') {
      setLoraProgress((current) => ({ ...current, [install.lora_id]: install.progress?.percent ?? null }));
      return;
    }
    setLoraProgress(({ [install.lora_id]: _ended, ...rest }) => rest);
    loras.reload();
    presets.reload(); // an installed LoRA can make its presets run here
  });

  const installLora = (loraId: string) => {
    setLoraError(undefined);
    setLoraProgress((current) => ({ ...current, [loraId]: null }));
    api.installLora(loraId).catch((error: unknown) => {
      setLoraProgress(({ [loraId]: _failed, ...rest }) => rest);
      setLoraError(error);
    });
  };
  const loraById = new Map((loras.data?.items ?? []).map((lora) => [lora.id, lora]));

  const all = presets.data?.items ?? [];
  const shown = useMemo(
    () => all.filter((preset) => (!hereOnly || preset.model_here) && (category === null || preset.category === category)),
    [all, hereOnly, category],
  );

  const importFile = (file: File) => {
    setImportError(undefined);
    setImported(null);
    if (file.size > MAX_FILE_BYTES) {
      setImportError(new Error(`${file.name} is larger than 256 KiB, so it is no recipe file; it was not imported.`));
      return;
    }
    setImporting(true);
    readText(file)
      .then((text) => api.importRecipe(text))
      .then((result) => {
        setImported(`Imported ${result.recipe.name} as ${result.file}.`);
        presets.reload();
      })
      .catch((error: unknown) => setImportError(error))
      .finally(() => setImporting(false));
  };

  return (
    <div className="view">
      <header className="view__head">
        <div>
          <h1 className="view__title">Presets</h1>
          <p className="cw-muted">Camera moves, looks and effects. Each one runs from Create with a click.</p>
        </div>
        <div>
          <button type="button" className="cw-btn cw-btn--secondary" disabled={importing} onClick={() => fileInput.current?.click()}>
            <Upload strokeWidth={1.5} aria-hidden="true" />
            {importing ? 'Importing' : 'Import a preset file'}
          </button>
          <input
            ref={fileInput}
            type="file"
            accept=".yaml,.yml"
            hidden
            aria-label="Preset file"
            onChange={(event) => {
              const file = event.target.files?.[0];
              event.target.value = ''; // choosing the same file again is a new choice
              if (file) importFile(file);
            }}
          />
        </div>
      </header>

      <div className="library__filters">
        <nav className="seg" aria-label="Category">
          {CATEGORIES.map((item) => (
            <button key={item.label} type="button" aria-pressed={category === item.id} onClick={() => setCategory(item.id)}>
              {item.label}
            </button>
          ))}
        </nav>
        <label className="check">
          <input type="checkbox" checked={hereOnly} onChange={(event) => setHereOnly(event.target.checked)} />
          Runs on this PC
        </label>
      </div>

      <p className="sr-only" role="status">
        {imported ?? ''}
      </p>
      {imported ? <p className="cw-muted">{imported}</p> : null}
      {importError ? <ErrorBanner title="The file was not imported" error={importError} /> : null}
      {loraError ? <ErrorBanner title="The LoRA was not installed" error={loraError} /> : null}
      {presets.error ? <ErrorBanner title="Could not load the presets" error={presets.error} action={<RetryButton onClick={presets.reload} />} /> : null}

      {!presets.loading && !presets.error && shown.length === 0 ? (
        <EmptyState title={hereOnly && all.length > 0 ? 'No preset runs on this PC yet' : 'No presets'}>
          {hereOnly && all.length > 0 ? (
            <>
              <p>A preset shows here once one of its models is installed under System, Models. A LoRA it names installs from its card.</p>
              <button type="button" className="cw-btn cw-btn--secondary cw-btn--sm" onClick={() => setHereOnly(false)}>
                Show all presets
              </button>
            </>
          ) : (
            <p>Import a preset file someone shared with you.</p>
          )}
        </EmptyState>
      ) : null}

      <ul className="preset-grid" aria-label="Presets">
        {shown.map((preset) => (
          <li key={`${preset.id}-${preset.recipe.version}`} className="panel stack">
            <div className="cw-preset__frame">
              <PresetIcon preset={preset} />
            </div>
            <h2 className="panel__title">{preset.name}</h2>
            <p className="text-caption cw-muted">{presetMeta(preset)}</p>
            {preset.description ? <p>{preset.description}</p> : null}
            <p className="text-caption cw-muted">
              {(preset.models ?? []).length > 0 ? `Runs with ${(preset.models ?? []).join(', ')}` : 'No registry model runs it'}
              {preset.usage_count > 0 ? ` · used ${preset.usage_count}×` : ''}
            </p>
            {(preset.loras ?? []).map((loraId) => {
              const lora = loraById.get(loraId);
              if (!lora || lora.install_state === 'installed') return null;
              const progress = loraProgress[loraId];
              const busy = progress !== undefined || lora.install_state === 'downloading';
              return (
                <div key={loraId} className="stack stack--tight">
                  <button type="button" className="cw-btn cw-btn--secondary cw-btn--sm" disabled={busy} onClick={() => installLora(loraId)}>
                    <PackagePlus strokeWidth={1.5} aria-hidden="true" />
                    {busy ? `Installing ${lora.name}${progress != null ? ` · ${Math.round(progress)}%` : ''}` : `Install ${lora.name} (${formatBytes(lora.size_bytes)})`}
                  </button>
                  <span className="text-caption cw-muted">
                    {lora.install_state === 'failed' && lora.error ? lora.error : `LoRA licence: ${lora.license.name}`}
                  </span>
                </div>
              );
            })}
            <div className="form-row">
              <a className="cw-btn cw-btn--primary cw-btn--sm" href={createLink(preset)}>
                <Play strokeWidth={1.5} aria-hidden="true" />
                Use in Create
              </a>
              <a className="cw-btn cw-btn--secondary cw-btn--sm" href={recipeFileUrl(preset.recipe.id, preset.recipe.version)} download>
                <Download strokeWidth={1.5} aria-hidden="true" />
                Export
              </a>
            </div>
          </li>
        ))}
      </ul>
    </div>
  );
}
