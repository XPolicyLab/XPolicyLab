"""Load recipe settings and resolve installed presets."""

import json
from pathlib import Path
from sysconfig import get_path

from .profiles import preset_profile
from .window import offsets


def load_recipe(path):
    import yaml

    path = Path(path)
    if not path.is_file():
        name = path.with_suffix(".yaml").name
        source = Path(__file__).resolve().parent.parent / "configs" / name
        path = source if source.is_file() else Path(get_path("data")) / "share/motubrain2-sft/configs" / name
    recipe = yaml.safe_load(path.read_text())
    if "profile" in recipe:
        profile = json.loads((path.parent / recipe["profile"]).read_text())
    else:
        profile = preset_profile(recipe)
    video, actions = offsets(recipe)
    if profile["latent_frames"] != (len(video) - 1) // 4 + 1 or profile["action_steps"] != len(actions):
        raise ValueError("Recipe and native profile disagree about horizon")
    if profile.get("observed_frames", 1) != 1:
        raise ValueError("SFT uses one current observed latent")
    return recipe, profile
