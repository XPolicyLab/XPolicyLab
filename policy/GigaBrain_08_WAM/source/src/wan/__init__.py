# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
"""Lazy public pipeline imports; core Wan modules do not need pipeline dependencies."""
def __getattr__(name):
    from importlib import import_module
    modules = {"WanI2V": ".image2video", "WanT2V": ".text2video", "WanTI2V": ".textimage2video"}
    if name not in modules:
        raise AttributeError(name)
    value = getattr(import_module(modules[name], __name__), name)
    globals()[name] = value
    return value
