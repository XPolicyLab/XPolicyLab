"""World-action models, with independent lazy imports for each runtime."""

from importlib import import_module

_EXPORTS = {
    "EmbodimentSpecificActionDecoder": ".action_projectors",
    "EmbodimentSpecificActionEncoder": ".action_projectors",
    "EmbodimentSpecificLinear": ".action_projectors",
    "WanRotaryPosEmbed1D": ".transformer_wa",
    "WanTransformer3DModel": ".transformer_wa",
    "CasualWorldActionTransformer": ".transformer_wa_casual",
    "CasualWorldActionTransformer_MoT": ".transformer_wa_casual_mot",
    "GigaWorldPolicy": ".giga_world_policy",
}

__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(_EXPORTS[name], __name__), name)
    globals()[name] = value
    return value
