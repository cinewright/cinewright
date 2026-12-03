"""Print what the pinned Wan2GP reports for model types: capabilities, media inputs, defaults, frame grid, fps,
resolution choices and the text encoder. Loads no weights and uses no GPU memory.

Run it with the engine's own Python, isolated, from any folder:

    <engine env>/Scripts/python.exe -I probe_wan2gp.py <wan2gp checkout> <empty scratch folder> <model_type> [...]

The scratch folder takes Wan2GP's config and output folder, so the user's engine settings stay untouched.
"""

from __future__ import annotations

import json
import os
import sys

DEFAULT_KEYS = (
    "resolution",
    "video_length",
    "num_inference_steps",
    "guidance_scale",
    "guidance_phases",
    "flow_shift",
    "image_prompt_type",
    "sample_solver",
)
DEF_KEYS = (
    "fps",
    "frames_minimum",
    "frames_steps",
    "sliding_window",
    "image_prompt_types_allowed",
    "text_encoder_URLs",
    "text_encoder_folder",
    "preload_URLs",
    "VAE_URLs",
    "lock_inference_steps",
    "video_length_locked",
)


def main() -> None:
    root, scratch, *model_types = sys.argv[1:]
    sys.path.insert(0, root)
    os.chdir(root)
    from shared import api  # Wan2GP's headless API at the pinned commit

    session = api.init(root=root, config_path=os.path.join(scratch, "wgp_config.json"), output_dir=scratch)
    import wgp

    for model_type in model_types:
        metadata = session.get_model_metadata(model_type) or {}
        defaults = session.get_default_settings(model_type) or {}
        model_def = wgp.get_model_def(model_type) or {}
        choices = wgp.get_resolution_choices(None, model_def)
        choices = choices[0] if isinstance(choices, tuple) else choices
        report = {
            "name": metadata.get("name"),
            "capabilities": sorted(key for key, value in (metadata.get("capabilities") or {}).items() if value),
            "media_inputs": metadata.get("media_inputs"),
            "outputs": metadata.get("outputs"),
            "vae_block_size": metadata.get("vae_block_size"),
            "resolution_budget": metadata.get("resolution_budget"),
            "defaults": {key: defaults.get(key) for key in DEFAULT_KEYS},
            "model_def": {key: model_def.get(key) for key in DEF_KEYS},
            "resolutions": [choice[1] if isinstance(choice, (list, tuple)) else choice for choice in choices],
        }
        print(f"== {model_type}")
        print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
