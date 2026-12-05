// Drag and drop of photos (#14, #15): a Library item or a cast photo carries its hash under its own type, files from
// the desktop come as files. Drop targets accept either; a Library item dragged into another browser window works too.

import { useState, type DragEvent } from 'react';

export const ASSET_TYPE = 'application/x-cinewright-asset';

export type DragSource = 'library' | 'shot' | 'reference' | 'candidate';

export interface DraggedAsset {
  sha256: string;
  from: DragSource;
}

const IMAGE_TYPES = ['image/png', 'image/jpeg', 'image/webp'];

export function startAssetDrag(event: DragEvent, sha256: string, from: DragSource) {
  event.dataTransfer.setData(ASSET_TYPE, JSON.stringify({ sha256, from }));
  event.dataTransfer.effectAllowed = 'copyMove';
}

/** Whether a drag over a target carries a photo it can take: a cast asset or files. */
export function carriesPhoto(event: DragEvent): boolean {
  const types = Array.from(event.dataTransfer?.types ?? []);
  return types.includes(ASSET_TYPE) || types.includes('Files');
}

/** The asset a drop carries, or null. */
export function droppedAsset(event: DragEvent): DraggedAsset | null {
  try {
    const value = JSON.parse(event.dataTransfer.getData(ASSET_TYPE) || 'null') as Partial<DraggedAsset> | null;
    if (value && typeof value.sha256 === 'string' && /^[0-9a-f]{64}$/.test(value.sha256) && typeof value.from === 'string') {
      return { sha256: value.sha256, from: value.from as DragSource };
    }
  } catch {
    // Not one of ours.
  }
  return null;
}

/** The image files a drop carries (PNG, JPEG, WebP); other files are left out. */
export function droppedImages(event: DragEvent): File[] {
  return Array.from(event.dataTransfer?.files ?? []).filter((file) => IMAGE_TYPES.includes(file.type));
}

/** Props for a drop target and whether a photo hovers over it; `onDrop` gets the dragged asset or the image files. */
export function useDropTarget(onDrop: (drop: { asset: DraggedAsset | null; files: File[] }, event: DragEvent) => void) {
  const [active, setActive] = useState(false);
  const props = {
    onDragOver: (event: DragEvent) => {
      if (!carriesPhoto(event)) return;
      event.preventDefault();
      event.dataTransfer.dropEffect = Array.from(event.dataTransfer.types).includes('Files') ? 'copy' : 'move';
      if (!active) setActive(true);
    },
    onDragLeave: (event: DragEvent) => {
      if (event.currentTarget.contains(event.relatedTarget as Node | null)) return;
      setActive(false);
    },
    onDrop: (event: DragEvent) => {
      if (!carriesPhoto(event)) return;
      event.preventDefault();
      event.stopPropagation();
      setActive(false);
      onDrop({ asset: droppedAsset(event), files: droppedImages(event) }, event);
    },
  };
  return { active, props };
}
