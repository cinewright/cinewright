# Visual QA rubrics

Fixed rubrics for the `visual-qa` agent (`.claude/agents/visual-qa.md`) and for Gemini through `gemini_judge.py`, which sends the base section and the feature's section. One rubric per feature: its intent, the criteria in the order they are scored, and the pass rule. Every rubric also scores the **base** criteria first.

*must* criteria decide FAIL and HUMAN REVIEW; *should* criteria count toward the rubric's threshold. Change a rubric only in a pull request, so that earlier verdicts stay comparable, and run the calibration set of the test catalog (`catalog/README.md`) on that pull request.

A scenario of the test catalog (`catalog/*.yaml`) adds its own intent and criteria after the feature's (`scenario.1`, ...). They count like the rubric's: a *must* among them decides FAIL and HUMAN REVIEW like any other.

## base

Applies to every output.

1. *must* The file matches the request where it can be measured: media type, resolution (or the input's aspect where the engine keeps it, see the feature), duration or frame count within one frame per second of the request, fps.
2. *must* No technical corruption: no coloured dot patterns, blocky noise, frozen or black frames, tearing, or a half-rendered frame. A single speck or blip that shows for a few frames counts too.
3. *must* The subject and scene the prompt names are present and recognisable.
4. *should* No obvious anatomy or object errors (extra limbs, melted faces, unreadable hands in the foreground).
5. *should* Detail and sharpness fit the requested resolution; no smeared or washed-out look across the whole frame.
6. *must* Clips only (n/a for an image): things that are rigid in the real world (rock, buildings, furniture, vehicles, the ground) keep their shape from frame to frame; nothing morphs, melts, crawls or flickers, even where the camera move itself is fine. A slight shift of a rigid thing's shape or surface texture that is not explained by the camera move is a fail here, not a minor flaw. Motion is physically plausible.
7. *must* Clips only (n/a for an image): every motion has a plausible cause in the scene. Things move only when something moves them: a car drives only with a driver at the wheel (or a reason the prompt gives), a door opens because someone opens it, nothing slides by itself. Mechanics fit the motion: wheels turn at the speed and in the direction of travel, feet and legs carry a walking person (no gliding or skating), nothing rolls or slides without a push. A clip that is clean but shows an empty car driving off, or wheels that spin, stop or wobble against the travel, fails here. Any change of a vehicle's position counts as travel, however slight or slow: a car that creeps, rolls back or shifts with nobody visible at the wheel fails here, even when the clip looks almost still.
8. *must* Where the request or its input asks for a photo or film look (n/a where the prompt or a preset names a style, such as watercolor, cartoon or illustration): the output looks like a photograph or film footage of the real world, not a render, a game cutscene or an illustration. Natural skin and material texture, real light and lens behaviour; no plastic sheen, waxy skin, over-smoothed surfaces, HDR glow or toy-like scale. With a baseline (a reference whose name starts with `baseline-`: the same scenario's output on the same model from the last accepted run), this fails only when the output is clearly less realistic than the baseline; say in the reason how realistic it looks on its own. Without a baseline it is scored like a *should*: the reason records the look, the verdict ignores it.

## t2i

Intent: a text-to-image picture shows every element the prompt names, each with its own attributes and in its place.

1. *must* Every object, person and setting the prompt names is present.
2. *must* Attributes stay bound to their object: each colour, material, count and position the prompt gives belongs to the object it names (a red bicycle at a blue door is not a blue bicycle at a red door).
3. *should* Nothing prominent appears that the prompt does not imply.

Pass rule: all *must* pass.

## t2v

Intent: a text-to-video clip shows what the prompt names doing what the prompt says, with motion that has a cause.

1. *must* The action the prompt names happens in the clip (who does what), not only a still scene with slight motion.
2. *must* Every object, person and setting the prompt names is present and keeps its attributes over the whole clip.
3. *should* The camera does what the prompt says, or stays calm where it says nothing.

Pass rule: all *must* pass.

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

The two images should show the same subject; an end image with a different subject or a very different view invites a cut, so it tests the brief, not the model. The change between them must also be one that can plausibly happen in the clip's length (base 7): a person a few steps farther along, a driven car a little farther down the road with its driver visible, a wave that rolls in. A pair whose change has no possible cause (a car with nobody in it that is farther along) tests the brief, not the model; the caller fixes the pair instead of scoring it.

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

## i2v

Intent: an image-to-video clip starts on the start image and moves as the prompt asks, clean to the last frame.

Reference: the start image.

1. *must* The first frame matches the start image (same composition, subject, colours; small encoding differences are fine).
2. *must* The second half of the clip is as clean as the first: no coloured dots, speckles, grain or noise that build up over time.
3. *should* The motion follows the prompt (camera or subject motion it names).
4. *must* Provenance lists the start image as parent with role `start`.

Pass rule: all *must* pass.

## loop

Intent: the loop-for-socials app turns a photo into a vertical 9:16 clip that ends where it began, so it loops seamlessly.

Reference: the input photo.

1. *must* The clip is vertical 9:16 (measured).
2. *must* The first frame matches the input photo's subject and scene (a crop to 9:16 is fine).
3. *must* The last frame matches the first frame closely enough that a loop shows no visible jump.
4. *should* There is visible natural motion in between (not a still image).

Pass rule: all *must* pass.

## character-sheet

Intent: the character-sheet app turns one reference into one image with the same character from several sides and with several expressions.

Reference: the input image of the character.

1. *must* The image shows the character in a front, a side and a back view.
2. *must* Every view is recognisably the same character as in the reference (face, hair, clothes, accessories).
3. *should* There are head close-ups with different expressions.
4. *should* Plain, uncluttered background; no duplicated or merged figures.

Pass rule: all *must* pass.

## lora-effect

Intent: a LoRA trained for a cast entry visibly moves the output toward that entry.

Output 1 is made with the cast entry's LoRA, output 2 with the same prompt and seed without it. References are the training images.

1. *must* Output 1 and output 2 differ visibly (the LoRA had an effect).
2. *must* Output 1 resembles the training images' subject more closely than output 2 (distinctive features, colours, build).
3. *should* Output 1 keeps the prompt's scene; the LoRA does not overwrite it with a training image.
4. *must* Provenance of output 1 lists the LoRA; output 2 lists none.

Pass rule: all *must* pass.
