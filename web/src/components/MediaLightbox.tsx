// An image or clip enlarged over the page: at its own size, but at most 75 % of the viewport in either direction, and
// with its aspect ratio kept. Closes with Esc, the close button or a click beside the media.

import { X } from 'lucide-react';
import { useEffect, useRef } from 'react';

import type { Asset } from '../api/client';
import { AssetMedia } from './AssetMedia';

/** Images and clips can be enlarged; audio and other files have nothing to show larger. */
export function canEnlarge(asset: Asset): boolean {
  return asset.media_type.startsWith('image/') || asset.media_type.startsWith('video/');
}

export function MediaLightbox({ asset, onClose }: { asset: Asset | null; onClose: () => void }) {
  const ref = useRef<HTMLDialogElement>(null);
  const open = asset !== null;

  useEffect(() => {
    const dialog = ref.current;
    if (!dialog) return;
    if (open && !dialog.open) dialog.showModal();
    if (!open && dialog.open) dialog.close();
  }, [open]);

  return (
    <dialog
      ref={ref}
      className="lightbox"
      aria-label="Enlarged preview"
      onClose={onClose}
      // A click on the backdrop lands on the dialog itself; a click on the media or its controls does not.
      onClick={(event) => {
        if (event.target === event.currentTarget) onClose();
      }}
    >
      {asset ? (
        <>
          <div className="lightbox__bar">
            <button type="button" className="cw-btn cw-btn--secondary cw-btn--sm" onClick={onClose} aria-label="Close">
              <X strokeWidth={1.5} aria-hidden="true" />
            </button>
          </div>
          {/* Mounted only while open, so a closed lightbox stops streaming its clip. */}
          <div className="lightbox__media">
            <AssetMedia key={asset.sha256} asset={asset} controls eager />
          </div>
        </>
      ) : null}
    </dialog>
  );
}
