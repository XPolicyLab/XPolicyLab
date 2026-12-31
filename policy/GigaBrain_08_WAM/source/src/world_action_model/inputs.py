"""Tensor interface; robot-specific packing and normalization are external."""
import torch

def validate_batch(batch):
    images, state, action, mask = (batch[k] for k in ('images','state','action','action_dim_mask'))
    b = images.shape[0]
    if images.ndim != 5 or images.shape[2] != 3 or images.shape[1] < 5 or (images.shape[1]-1)%4:
        raise ValueError('images must be [B,4k+1,3,H,W], k>=1')
    if any(x%32 for x in images.shape[-2:]):
        raise ValueError('Image height and width must be multiples of 32')
    if state.shape != (b,1,80) or action.shape != (b,32,80):
        raise ValueError('Expected state [B,1,80], action [B,32,80]')
    if mask.shape != (b,80) or mask.dtype != torch.bool or not mask.any(dim=1).all():
        raise ValueError('Expected a nonempty boolean mask [B,80]')
    if len(batch['prompt']) != b or any(not isinstance(x,str) or not x.strip() for x in batch['prompt']):
        raise ValueError('Expected one nonempty prompt per sample')
    for value in (images,state,action):
        if not value.is_floating_point() or not torch.isfinite(value).all():
            raise ValueError('Inputs must be finite floating point tensors')
    if images.abs().max() > 1.00001:
        raise ValueError('images must be normalized to [-1,1]')
    if state.masked_select(~mask[:,None,:]).count_nonzero() or action.masked_select(~mask[:,None,:]).count_nonzero():
        raise ValueError('Inactive state/action slots must be zero')
