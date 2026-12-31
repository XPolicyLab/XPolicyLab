"""Static Codex configuration; launcher settings are defined in disproof_rua.settings."""
from importlib.resources import files
import sys

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib


CODEX_DEFAULTS = tomllib.loads(files("disproof_rua.codex").joinpath("template/defaults.toml").read_text())
