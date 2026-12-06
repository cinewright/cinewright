# Visual QA rubrics

Fixed rubrics for the `visual-qa` agent (`.claude/agents/visual-qa.md`) and for Gemini through `gemini_judge.py`, which sends the base section and the feature's section. One rubric per feature: its intent, the criteria in the order they are scored, and the pass rule. Every rubric also scores the **base** criteria first.

*must* criteria decide FAIL and HUMAN REVIEW; *should* criteria count toward the rubric's threshold. Change a rubric only in a pull request, so that earlier verdicts stay comparable.

## base

Applies to every output.

1. *must* The file matches the request where it can be measured: media type, resolution (or the input's aspect where the engine keeps it, see the feature), duration or frame count within one frame per second of the request, fps.
2. *must* No technical corruption: no coloured dot patterns, blocky noise, frozen or black frames, tearing, or a half-rendered frame.
3. *must* The subject and scene the prompt names are present and recognisable.
4. *should* No obvious anatomy or object errors (extra limbs, melted faces, unreadable hands in the foreground).
5. *should* Detail and sharpness fit the requested resolution; no smeared or washed-out look across the whole frame.

## preset-camera

Intent: a camera-move preset (Dolly in, Crane up, later camera LoRAs) produces the named camera motion on the prompt's subject.

1. *must* The camera moves as the preset names it, visible across first, 25 %, 50 %, 75 % and last frame: Dolly in = the subject grows in frame and the background narrows; Crane up = the viewpoint rises and looks down on the subject; Orbit = the background turns behind a subject that stays centred.
2. *must* The motion comes from the camera, not only from the subject moving.
3. *should* The motion is steady (no jumps or reversals between sampled frames).
4. *should* The subject stays in frame for the whole clip.
5. *must* Provenance names the preset's recipe id and version.

Pass rule: all *must* pass and at least one of 3 and 4 passes.

## preset-style

Intent: a style preset (Film noir, Watercolor) gives the output the named look while keeping the prompt's content.

1. *must* The look is unmistakable at first glance: Film noir = black and white or nearly so, hard light, deep shadows; Watercolor = paper texture, soft bleeding edges, washed colour.
2. *must* The prompt's subject and scene are kept (the style does not replace the content).
3. *should* The look holds over the whole clip (first and last frame look alike in style).
4. *must* Provenance names the preset's recipe id and version.

Pass rule: all *must* pass.

## end-frame

Intent: an image-to-video clip starts on the start image and ends on the end image.

Reference: the start and end images.

The two images should show the same subject; an end image with a different subject or a very different view invites a cut, so it tests the brief, not the model.

1. *must* The first frame matches the start image (same composition, subject, colours; small encoding differences are fine).
2. *must* The last frame matches the end image in composition and subject.
3. *must* The clip moves plausibly between the two; no cut or crossfade in the middle (a crossfade only fakes the end frame).
4. *must* Provenance lists both images as parents with roles `start` and `end`.

Pass rule: all *must* pass.

## extend

Intent: a clip extended from an earlier clip continues from that clip's last frame.

Reference: the source clip. Extract its last frame and the extension's first frame.

1. *must* The extension's first frame matches the source clip's last frame (same composition, subject, lighting).
2. *must* The extension continues the scene and the prompt; no jump to a different scene or person.
3. *should* The motion direction continues across the seam (compare the source's last two sampled frames with the extension's first two).
4. *must* Provenance lists the source clip (a video asset) as parent with role `start`; that is how Cinewright records an extension (ARCHITECTURE.md, Extend), there is no separate extend marker.

Pass rule: all *must* pass.

## sound

Intent: a clip made with sound carries a soundtrack the model generated with it; a clip made without carries none where the engine allows it.

1. *must* With sound requested: exactly one audio stream, its duration within 0.5 s of the video's.
2. *must* With sound requested: the track is not silent (`volumedetect` mean volume above -50 dB).
3. *must* Provenance records that the clip has sound, and the estimate or route reason named a sound-capable model.
4. *must* The sound fits the scene (the waves, voices or music the prompt implies, in sync with the picture). Gemini listens; without Gemini this is borderline and a human listens once.
5. *should* The picture meets base like any other clip.

Pass rule: all *must* pass.

## image-edit

Intent: an instruction-based edit changes only what the instruction names.

Reference: the input image.

1. *must* The instruction's change is clearly done.
2. *must* Identity is kept: the same person (face, hair, build) or the same object.
3. *must* Everything the instruction does not name stays: background, pose, framing, lighting.
4. *should* No artifacts at the edges of the changed region.

Pass rule: all *must* pass.

## cast-identity

Intent: a job with a cast entry keeps that entry's look.

Reference: the cast entry's reference photos.

1. *must* The person, pet or object is recognisably the same as in the references (face shape, hair, distinctive marks, colours).
2. *should* Identity holds over the whole clip (first, middle and last frame).
3. *must* Provenance names the cast entry (and the LoRA, if one was used).

Pass rule: all *must* pass.

## upscale

Intent: an upscale enlarges by the factor and keeps the content.

Reference: the source asset.

1. *must* Resolution is source x factor; a clip keeps its frame count, fps and soundtrack.
2. *must* Content is unchanged: same composition, no new or lost objects.
3. *should* Visibly sharper than the source at the same display size; no strong hatching or oversharpened halos.

Pass rule: all *must* pass.
