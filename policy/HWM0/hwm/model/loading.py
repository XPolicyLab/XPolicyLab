import torch


def build_model_for_loading(factory, *, device="cpu", torch_dtype=torch.float32, on_meta=False):
    """Construct parameters once, keeping runtime buffers real for checkpoint assignment."""
    if on_meta:
        from accelerate import init_empty_weights

        with init_empty_weights(include_buffers=False):
            model = factory()
        return model.to(dtype=torch_dtype)
    return factory().to(device=device, dtype=torch_dtype)
