// One input image of a job (a start or an end frame, an image to edit): uploaded when chosen, with the data class
// selected then. A stricter class chosen later uploads the same file again, because the core tightens an existing
// asset's class on a repeat upload and never loosens it. Create holds one per input role.

import { useEffect, useRef, useState } from 'react';

import { api, imageTypeProblem, type Asset, type DataClass } from '../api/client';

const DATA_CLASS_ORDER: DataClass[] = ['public', 'private', 'biometric'];

export function stricter(a: DataClass, b: DataClass): DataClass {
  return DATA_CLASS_ORDER.indexOf(a) >= DATA_CLASS_ORDER.indexOf(b) ? a : b;
}

/**
 * An input image, the file it came from (null for an asset taken from the Library by Remix or Animate), and the
 * strictest data class it is stored with.
 */
export interface InputImage {
  asset: Asset;
  file: File | null;
  dataClass: DataClass;
}

export interface InputImageState {
  image: InputImage | null;
  setImage: (image: InputImage | null) => void;
  /** Name of the file being uploaded, or null. */
  uploading: string | null;
  error: unknown;
  setError: (error: unknown) => void;
  /** Stored with a weaker class than the selected one: waits for its repeat upload (or, from the Library, a file). */
  tooLoose: boolean;
  choose: (file: File) => void;
  remove: () => void;
}

/**
 * `active`: the request takes this image now, so a stricter class uploads it again. `onEdit` runs on every choice.
 * `clips`: a clip may be chosen too (an app input that takes clips, #150).
 */
export function useInputImage(dataClass: DataClass, active: boolean, onEdit: () => void = () => undefined, clips = false): InputImageState {
  const [image, setImage] = useState<InputImage | null>(null);
  const [uploading, setUploading] = useState<string | null>(null);
  const [error, setError] = useState<unknown>();
  const uploadCount = useRef(0);
  const tooLoose = image !== null && stricter(image.dataClass, dataClass) !== image.dataClass;

  /** Upload `file` with `uploadClass`; only the latest upload counts. A failed repeat upload drops the image. */
  const upload = (file: File, uploadClass: DataClass, repeat: boolean) => {
    const count = ++uploadCount.current;
    setError(undefined);
    setUploading(file.name);
    api
      .uploadImage(file, uploadClass, clips)
      .then((asset) => {
        // The answer names the stored class, which may be stricter already; the class sent is stored at least.
        if (count === uploadCount.current) setImage({ asset, file, dataClass: stricter(uploadClass, asset.data_class) });
      })
      .catch((failure: unknown) => {
        if (count !== uploadCount.current) return;
        if (repeat) setImage(null);
        setError(failure);
      })
      .finally(() => {
        if (count === uploadCount.current) setUploading(null);
      });
  };

  // Once no upload runs, and while the request takes the image, upload the same file again with the stricter class. Its
  // answer stores at least the selected class, so the condition ends; a failed repeat upload drops the image, so
  // nothing retries in a loop.
  useEffect(() => {
    if (active && image?.file && tooLoose && uploading === null) upload(image.file, dataClass, true);
    // `upload` is a new closure on every render; these values decide when to upload.
  }, [active, image, tooLoose, uploading, dataClass]);

  return {
    image,
    setImage,
    uploading,
    error,
    setError,
    tooLoose,
    choose: (file: File) => {
      onEdit();
      const problem = imageTypeProblem(file, clips);
      if (problem) {
        setError(new Error(problem));
        return;
      }
      upload(file, dataClass, false);
    },
    remove: () => {
      onEdit();
      setImage(null);
      setError(undefined);
    },
  };
}
