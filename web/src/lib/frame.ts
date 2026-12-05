// A still of a clip, taken in the browser: the frame a video element shows, as a PNG file to upload (a cast entry made
// from a Library clip, #14). The clip comes from the core itself (same origin), so the canvas may be read.

/** The frame `video` shows now, as a PNG named after the clip and the time; fails while no frame is decoded. */
export async function captureFrame(video: HTMLVideoElement, name: string): Promise<File> {
  if (video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA || video.videoWidth === 0) {
    throw new Error('The clip has not shown a frame yet; wait until it has loaded, then try again.');
  }
  const canvas = document.createElement('canvas');
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  const context = canvas.getContext('2d');
  if (!context) throw new Error('This browser cannot take a still of the clip.');
  context.drawImage(video, 0, 0, canvas.width, canvas.height);
  const blob = await new Promise<Blob | null>((resolve) => canvas.toBlob(resolve, 'image/png'));
  if (!blob) throw new Error('This browser cannot take a still of the clip.');
  return new File([blob], name, { type: 'image/png' });
}

/** "12.40", the time of a frame in a link, to the hundredth of a second. */
export function frameTime(seconds: number): string {
  return (Math.round(seconds * 100) / 100).toFixed(2);
}
